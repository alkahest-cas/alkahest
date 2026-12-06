//! Primitive registry — central table mapping function names to their
//! full capability bundles.
//!
//! # Motivation
//!
//! Before this registry existed, adding a new primitive (e.g. `erf`) required
//! editing match arms in `simplify/rules.rs`, `diff/forward.rs`,
//! `diff/reverse.rs`, `jit/mod.rs`, `ball/mod.rs`, and `horner.rs`
//! independently.  The registry collapses that to one call:
//! `registry.register(Box::new(ErfPrimitive))`.
//!
//! # Design
//!
//! Each primitive implements the [`Primitive`] trait.  Every method except
//! [`Primitive::name`] and [`Primitive::pretty`] is optional — returning
//! `None` means "not implemented yet".  Callers fall back gracefully
//! (e.g. `diff_forward` returns a `Derivative(...)` placeholder if the
//! registry returns `None`).
//!
//! The [`Capabilities`] bitfield lets tooling and agents ask
//! "can I JIT this expression?" without attempting the operation.
//!
//! # Example
//!
//! ```rust
//! use alkahest_cas::primitive::{PrimitiveRegistry, Capabilities};
//!
//! let reg = PrimitiveRegistry::default_registry();
//! let caps = reg.capabilities("sin");
//! assert!(caps.contains(Capabilities::NUMERIC_F64));
//! assert!(caps.contains(Capabilities::DIFF_FORWARD));
//!
//! let report = reg.coverage_report();
//! // Every built-in *function* has at least NUMERIC_F64 coverage; the only
//! // exceptions are the Dirac delta `δ`, symbolic complex constructors and
//! // the complex-valued Hankel functions, which deliberately have no
//! // pointwise real `f64` value.
//! for row in &report.rows {
//!     if matches!(
//!         row.name.as_str(),
//!         "diracdelta" | "conjugate" | "re" | "im" | "arg" | "hankel1" | "hankel2"
//!     ) {
//!         continue;
//!     }
//!     assert!(row.caps.contains(Capabilities::NUMERIC_F64));
//! }
//! ```

use crate::ball::ArbBall;
use crate::kernel::{ExprId, ExprPool};
use std::collections::HashMap;
use std::fmt;

pub mod elliptic_fn;
pub mod erfi;
pub mod expint;
mod facts;
pub mod fresnel;
pub mod polylog;
pub mod taylor_support;

pub use facts::{Family, Parity, UnitsRule};
pub use taylor_support::{
    taylor_model_blockers, taylor_model_refusal, taylor_model_supports, taylor_model_supports_call,
};

// ---------------------------------------------------------------------------
// Capability flags
// ---------------------------------------------------------------------------

bitflags::bitflags! {
    /// Bit-field recording which capability bundle slots a primitive has filled.
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
    pub struct Capabilities: u32 {
        const SIMPLIFY      = 1 << 0;
        const DIFF_FORWARD  = 1 << 1;
        const DIFF_REVERSE  = 1 << 2;
        const NUMERIC_F64   = 1 << 3;
        const NUMERIC_BALL  = 1 << 4;
        /// The LLVM backend has a lowering for this primitive (its
        /// `jit::LLVM_UNARY` table). This is a property of the backend, not
        /// of the build: whether *this* build contains the LLVM backend at
        /// all is [`crate::jit::llvm_jit_available`]
        /// (`capabilities()["features"]["llvm_jit"]` from Python).
        const LOWER_LLVM    = 1 << 5;
        const LEAN_THEOREM  = 1 << 6;
        /// The validated-bounds subsystem ([`crate::validated`]) has a
        /// rigorous Taylor-model rule for this primitive, so
        /// `bound_on_box` / `verified_integral` / `verified_no_roots` /
        /// `verified_sign` will not refuse it with `E-VALIDATED-001`.
        ///
        /// **This is not implied by `NUMERIC_BALL`, and does not imply it.**
        /// Pointwise ball arithmetic and a Taylor model with a rigorous
        /// remainder are different pieces of work: `floor` and `ceil` have the
        /// former and not the latter, and `bessel_j0`, `digamma`,
        /// `lambert_w` and four more were in that position until 3.9.0. The
        /// bit is derived by running the evaluator (see
        /// [`taylor_support`]), never from a list.
        const TAYLOR_MODEL  = 1 << 7;
    }
}

impl fmt::Display for Capabilities {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let names = [
            (Capabilities::SIMPLIFY, "simplify"),
            (Capabilities::DIFF_FORWARD, "diff_fwd"),
            (Capabilities::DIFF_REVERSE, "diff_rev"),
            (Capabilities::NUMERIC_F64, "numeric_f64"),
            (Capabilities::NUMERIC_BALL, "numeric_ball"),
            (Capabilities::LOWER_LLVM, "lower_llvm"),
            (Capabilities::LEAN_THEOREM, "lean"),
            (Capabilities::TAYLOR_MODEL, "taylor_model"),
        ];
        let present: Vec<&str> = names
            .iter()
            .filter(|(flag, _)| self.contains(*flag))
            .map(|(_, name)| *name)
            .collect();
        write!(f, "[{}]", present.join(", "))
    }
}

// ---------------------------------------------------------------------------
// Primitive trait
// ---------------------------------------------------------------------------

/// A primitive function that can be registered in [`PrimitiveRegistry`].
///
/// Only [`name`](Primitive::name) and [`pretty`](Primitive::pretty) are
/// required; every other method is optional and defaults to returning `None`.
pub trait Primitive: 'static + Send + Sync {
    /// The canonical name used in `ExprData::Func { name, .. }`.
    fn name(&self) -> &'static str;

    /// Human-readable display.  Called by `ExprDisplay` for `Func` nodes.
    fn pretty(&self, args: &[ExprId], pool: &ExprPool) -> String;

    // ── Optional capability bundle ──────────────────────────────────────────

    /// Algebraic simplification: try to reduce `self(args)` to a simpler form.
    fn simplify(&self, _args: &[ExprId], _pool: &ExprPool) -> Option<ExprId> {
        None
    }

    /// Forward-mode differentiation: `d/d_wrt (self(args))`.
    /// Returns `None` if not implemented (caller should return a placeholder).
    fn diff_forward(&self, _args: &[ExprId], _wrt: ExprId, _pool: &ExprPool) -> Option<ExprId> {
        None
    }

    /// Reverse-mode differentiation: cotangent propagation.
    /// Returns one cotangent per argument, or `None` if not implemented.
    fn diff_reverse(
        &self,
        _args: &[ExprId],
        _cotan: ExprId,
        _pool: &ExprPool,
    ) -> Option<Vec<ExprId>> {
        None
    }

    /// Numerical evaluation at `f64` precision.
    fn numeric_f64(&self, _args: &[f64]) -> Option<f64> {
        None
    }

    /// Rigorous ball-arithmetic evaluation.
    fn numeric_ball(&self, _args: &[ArbBall]) -> Option<ArbBall> {
        None
    }

    /// Name of the Lean 4 / Mathlib theorem that certifies this primitive's
    /// derivative — but only if `alkahest_core::lean`'s certificate emitter
    /// (`emit_lean_expr_wrt` / `diff_rule_to_tactic` / `step_is_certifiable`)
    /// actually produces a non-`sorry` certificate for it *today*.
    ///
    /// This is deliberately narrower than "a Mathlib lemma with this name
    /// exists": several primitives (`tanh`, `acos`, the inverse-hyperbolic
    /// family, `atan2`, `gamma`, …) have a real Mathlib derivative lemma but
    /// the emitter withholds the certificate — either because a side
    /// condition isn't encoded yet, or because the diff step is recorded
    /// under the generic `diff_primitive_registry` rule name with no
    /// closing tactic. Returning `Some` here when the emitter
    /// can't back it up would make the `capabilities()["primitives"]`
    /// agent-contract signal a false promise. When you make a new
    /// primitive's certificate actually typecheck (add a
    /// `diff_rule_to_tactic` / `registry_diff_certificate` arm, wire up the
    /// rule name, etc.), flip this back to `Some` — and verify empirically,
    /// e.g. via `alkahest.to_lean(alkahest.diff(f(x), x))` checked with
    /// `lake env lean`, not by inspection alone.
    fn lean_theorem(&self) -> Option<&'static str> {
        None
    }

    // ── Facts about the name ────────────────────────────────────────────────
    //
    // The defaults read the built-in row for `self.name()` in
    // [`facts::BUILTIN`]; a primitive with no row gets the conservative
    // answer (no arity constraint, no parity, not known real, refused by the
    // units checker, no family).

    /// `(min, max)` argument count; `max == usize::MAX` means unbounded.
    /// `None`: no constraint is known.
    fn arity(&self) -> Option<(usize, usize)> {
        facts::lookup(self.name()).map(|f| f.arity)
    }

    /// Other spellings of this function accepted by the parsers and the arity
    /// table (`ln` for `log`). An alias is never a node name.
    fn aliases(&self) -> &'static [&'static str] {
        facts::lookup(self.name()).map_or(&[], |f| f.aliases)
    }

    /// LaTeX operator name used for a plain call `name(args…)`; `None` means
    /// `\operatorname{name}`. Forms with their own layout (`J_ν(x)`,
    /// `F(φ|m)`, `|x|`) are the renderer's.
    fn latex_head(&self) -> Option<&'static str> {
        facts::lookup(self.name()).and_then(|f| f.latex)
    }

    /// Unicode operator name used for a plain call; `None` means the node name.
    fn unicode_head(&self) -> Option<&'static str> {
        facts::lookup(self.name()).and_then(|f| f.unicode)
    }

    /// Symmetry under `x ↦ −x` (unary functions only).
    fn parity(&self) -> Parity {
        facts::lookup(self.name()).map_or(Parity::Neither, |f| f.parity)
    }

    /// The value is real whenever every argument is real and the function is
    /// defined there (isolated poles allowed, a complex-valued region not).
    /// `false` when that fails anywhere, e.g. the Ferrers
    /// `assoc_legendre_p(1, 1, 2) = −i√3`, or is not known.
    fn real_on_reals(&self) -> bool {
        facts::lookup(self.name()).is_some_and(|f| f.real_on_reals)
    }

    /// How the units checker treats a call.
    fn units_rule(&self) -> UnitsRule {
        facts::lookup(self.name()).map_or(UnitsRule::Unsupported, |f| f.units)
    }

    /// Coarse classification (elementary, special function, …).
    fn family(&self) -> Option<Family> {
        facts::lookup(self.name()).map(|f| f.family)
    }
}

// ---------------------------------------------------------------------------
// Coverage report
// ---------------------------------------------------------------------------

/// One row in the coverage report table.
#[derive(Debug, Clone)]
pub struct CoverageRow {
    pub name: String,
    pub caps: Capabilities,
}

/// Human-readable and machine-readable coverage table for all registered
/// primitives.  Returned by [`PrimitiveRegistry::coverage_report`].
#[derive(Debug, Clone)]
pub struct CoverageReport {
    pub rows: Vec<CoverageRow>,
}

impl CoverageReport {
    /// Render as a Markdown table (suitable for CI PR comments or docs).
    pub fn to_markdown(&self) -> String {
        let header = "| Primitive | simplify | diff_fwd | diff_rev | numeric_f64 | numeric_ball | lower_llvm | lean | taylor_model |\n\
                      |---|---|---|---|---|---|---|---|---|";
        let rows: Vec<String> = self
            .rows
            .iter()
            .map(|r| {
                let tick = |flag: Capabilities| {
                    if r.caps.contains(flag) {
                        "✓"
                    } else {
                        "✗"
                    }
                };
                format!(
                    "| {} | {} | {} | {} | {} | {} | {} | {} | {} |",
                    r.name,
                    tick(Capabilities::SIMPLIFY),
                    tick(Capabilities::DIFF_FORWARD),
                    tick(Capabilities::DIFF_REVERSE),
                    tick(Capabilities::NUMERIC_F64),
                    tick(Capabilities::NUMERIC_BALL),
                    tick(Capabilities::LOWER_LLVM),
                    tick(Capabilities::LEAN_THEOREM),
                    tick(Capabilities::TAYLOR_MODEL),
                )
            })
            .collect();
        format!("{}\n{}", header, rows.join("\n"))
    }
}

// ---------------------------------------------------------------------------
// Registry entry (stores the primitive + probed capabilities)
// ---------------------------------------------------------------------------

struct Entry {
    primitive: Box<dyn Primitive>,
    /// The primitive's name facts, read from its methods once, on first use:
    /// every dispatch call checks the arity, and the printers and oracles ask
    /// the rest per node, but building a registry should not pay for them.
    facts: std::sync::OnceLock<EntryFacts>,
    /// Whether this entry's capabilities are probed at all
    /// ([`PrimitiveRegistry::register_unprobed`] entries report `empty()`).
    probed: bool,
    /// The probed bits, computed on first read. Probing runs every slot of
    /// the primitive (derivatives, simplification, `f64` kernels), and most
    /// registries — the one `simplify` builds to fold `gamma(1)` — never read
    /// a capability bit, so doing it at registration made every such
    /// construction pay for ~60 probes it did not need.
    caps: std::sync::OnceLock<Capabilities>,
}

/// [`Entry`]'s copy of the primitive's fact methods.
struct EntryFacts {
    arity: Option<(usize, usize)>,
    latex: Option<&'static str>,
    unicode: Option<&'static str>,
    parity: Parity,
    real_on_reals: bool,
    units: UnitsRule,
    family: Option<Family>,
}

impl Entry {
    fn new(primitive: Box<dyn Primitive>, probed: bool) -> Self {
        Entry {
            facts: std::sync::OnceLock::new(),
            primitive,
            probed,
            caps: std::sync::OnceLock::new(),
        }
    }

    fn facts(&self) -> &EntryFacts {
        self.facts.get_or_init(|| {
            let p = &*self.primitive;
            EntryFacts {
                arity: p.arity(),
                latex: p.latex_head(),
                unicode: p.unicode_head(),
                parity: p.parity(),
                real_on_reals: p.real_on_reals(),
                units: p.units_rule(),
                family: p.family(),
            }
        })
    }

    fn arity_ok(&self, n: usize) -> bool {
        self.facts()
            .arity
            .map_or(true, |(lo, hi)| (lo..=hi).contains(&n))
    }

    fn caps(&self) -> Capabilities {
        if !self.probed {
            return Capabilities::empty();
        }
        *self.caps.get_or_init(|| probe_caps(&*self.primitive))
    }
}

// ---------------------------------------------------------------------------
// PrimitiveRegistry
// ---------------------------------------------------------------------------

/// Name-keyed maps: looked up on every dispatch and every arity check, with
/// keys fixed at compile time, so the fast fixed-seed hasher (no per-map
/// seeding, nothing an attacker chooses).
type NameMap<V> = HashMap<&'static str, V, foldhash::fast::FixedState>;

/// Central registry mapping function names to their [`Primitive`]
/// implementations.
///
/// Use [`default_registry`](PrimitiveRegistry::default_registry) to get a
/// registry pre-populated with Alkahest's built-in functions.
pub struct PrimitiveRegistry {
    map: NameMap<Entry>,
    /// [`Primitive::aliases`] of every entry, alias → canonical name; built
    /// on first use, so constructing a registry asks no primitive for facts.
    aliases: std::sync::OnceLock<NameMap<&'static str>>,
}

impl PrimitiveRegistry {
    /// Create an empty registry.
    pub fn new() -> Self {
        PrimitiveRegistry {
            map: NameMap::default(),
            aliases: std::sync::OnceLock::new(),
        }
    }

    fn insert(&mut self, p: Box<dyn Primitive>, probed: bool) {
        let name = p.name();
        self.aliases.take();
        self.map.insert(name, Entry::new(p, probed));
    }

    /// Register a primitive.  Its capabilities are probed by calling each
    /// optional method with canonical inputs and recording which ones return
    /// `Some` — on the first read of them, not here (see `Entry::caps`).
    pub fn register(&mut self, p: Box<dyn Primitive>) {
        self.insert(p, true);
    }

    /// Register without probing capabilities.
    ///
    /// For registries used purely to *dispatch* — where the caller invokes a
    /// slot such as `numeric_ball` and takes `None` as "unsupported" — the
    /// probed bits are never read, and probing 41 primitives across six
    /// argument shapes costs ~1.2 ms of one-time work on whatever call happens
    /// to touch the registry first. `capabilities()` on such a registry reports
    /// `empty()`; use [`Self::default_registry`] if you need the bits.
    pub fn register_unprobed(&mut self, p: Box<dyn Primitive>) {
        self.insert(p, false);
    }

    /// Look up a primitive by name.
    pub fn get(&self, name: &str) -> Option<&dyn Primitive> {
        self.map.get(name).map(|e| &*e.primitive)
    }

    /// Return the [`Capabilities`] bitfield for a named primitive.
    /// Returns `Capabilities::empty()` if the primitive is not registered.
    pub fn capabilities(&self, name: &str) -> Capabilities {
        self.map
            .get(name)
            .map(|e| with_lazy_caps(name, e.caps(), &*e.primitive))
            .unwrap_or(Capabilities::empty())
    }

    /// Generate a coverage table for all registered primitives, sorted by
    /// name.
    pub fn coverage_report(&self) -> CoverageReport {
        let mut rows: Vec<CoverageRow> = self
            .map
            .iter()
            .map(|(name, e)| CoverageRow {
                name: name.to_string(),
                caps: with_lazy_caps(name, e.caps(), &*e.primitive),
            })
            .collect();
        rows.sort_by(|a, b| a.name.cmp(&b.name));
        CoverageReport { rows }
    }

    /// Call `diff_forward` on a registered primitive.
    /// Returns `None` if the primitive is unknown or lacks `DIFF_FORWARD`.
    ///
    /// Every dispatch method below also returns `None` for a call at the
    /// wrong arity (`sin()`, `EllipticPi(x)` — see
    /// [`crate::kernel::known_func_arity`]): the primitives index their
    /// arguments by position, and such a node has no value to compute.
    pub fn diff_forward(
        &self,
        name: &str,
        args: &[ExprId],
        wrt: ExprId,
        pool: &ExprPool,
    ) -> Option<ExprId> {
        let entry = self.map.get(name)?;
        if !entry.arity_ok(args.len()) {
            return None;
        }
        entry.primitive.diff_forward(args, wrt, pool)
    }

    /// Call `diff_reverse` on a registered primitive.
    pub fn diff_reverse(
        &self,
        name: &str,
        args: &[ExprId],
        cotan: ExprId,
        pool: &ExprPool,
    ) -> Option<Vec<ExprId>> {
        let entry = self.map.get(name)?;
        if !entry.arity_ok(args.len()) {
            return None;
        }
        entry.primitive.diff_reverse(args, cotan, pool)
    }

    /// Call `numeric_f64` on a registered primitive.
    pub fn numeric_f64(&self, name: &str, args: &[f64]) -> Option<f64> {
        let entry = self.map.get(name)?;
        if !entry.arity_ok(args.len()) {
            return None;
        }
        entry.primitive.numeric_f64(args)
    }

    /// Call `numeric_ball` on a registered primitive.
    pub fn numeric_ball(&self, name: &str, args: &[ArbBall]) -> Option<ArbBall> {
        let entry = self.map.get(name)?;
        if !entry.arity_ok(args.len()) {
            return None;
        }
        entry.primitive.numeric_ball(args)
    }

    /// Return a registry pre-populated with Alkahest's built-in primitives.
    pub fn default_registry() -> Self {
        Self::build(true)
    }

    /// Every built-in primitive, registered without capability probing.
    ///
    /// Same dispatch behaviour as [`Self::default_registry`] — identical names,
    /// identical primitives — but `capabilities()` reports `empty()`. Use it
    /// when you only call a primitive slot and treat `None` as unsupported.
    pub fn dispatch_registry() -> Self {
        Self::build(false)
    }

    fn build(probe: bool) -> Self {
        // Sized for every built-in up front: growing past a power of two
        // re-hashes every name, and this runs on first use of `simplify`,
        // `diff` and interval evaluation.
        let mut reg = PrimitiveRegistry {
            map: NameMap::with_capacity_and_hasher(112, Default::default()),
            aliases: std::sync::OnceLock::new(),
        };
        reg.register_unprobed(Box::new(builtins::SinPrimitive));
        reg.register_unprobed(Box::new(builtins::CosPrimitive));
        reg.register_unprobed(Box::new(builtins::ExpPrimitive));
        reg.register_unprobed(Box::new(builtins::LogPrimitive));
        reg.register_unprobed(Box::new(builtins::SqrtPrimitive));
        // V1-12: expanded registry
        reg.register_unprobed(Box::new(builtins::TanPrimitive));
        reg.register_unprobed(Box::new(builtins::SinhPrimitive));
        reg.register_unprobed(Box::new(builtins::CoshPrimitive));
        reg.register_unprobed(Box::new(builtins::TanhPrimitive));
        reg.register_unprobed(Box::new(builtins::AsinPrimitive));
        reg.register_unprobed(Box::new(builtins::AcosPrimitive));
        reg.register_unprobed(Box::new(builtins::AtanPrimitive));
        reg.register_unprobed(Box::new(builtins::AsinhPrimitive));
        reg.register_unprobed(Box::new(builtins::AcoshPrimitive));
        reg.register_unprobed(Box::new(builtins::AtanhPrimitive));
        reg.register_unprobed(Box::new(builtins::ErfPrimitive));
        reg.register_unprobed(Box::new(builtins::ErfcPrimitive));
        // The imaginary error function, the closed form of `∫e^{x²} dx`.
        reg.register_unprobed(Box::new(erfi::ErfiPrimitive));
        // Elliptic special functions (parameter convention m = k²).
        reg.register_unprobed(Box::new(builtins::EllipticKPrimitive));
        reg.register_unprobed(Box::new(builtins::EllipticEPrimitive));
        reg.register_unprobed(Box::new(builtins::EllipticFPrimitive));
        reg.register_unprobed(Box::new(builtins::EllipticPiPrimitive));
        // Their inverses: Jacobi sn/cn/dn/am and Weierstrass ℘, ℘'
        // (`alkahest-core/src/primitive/elliptic_fn.rs`).
        reg.register_unprobed(Box::new(elliptic_fn::JacobiSnPrimitive));
        reg.register_unprobed(Box::new(elliptic_fn::JacobiCnPrimitive));
        reg.register_unprobed(Box::new(elliptic_fn::JacobiDnPrimitive));
        reg.register_unprobed(Box::new(elliptic_fn::JacobiAmPrimitive));
        reg.register_unprobed(Box::new(elliptic_fn::WeierstrassPPrimitive));
        reg.register_unprobed(Box::new(elliptic_fn::WeierstrassPPrimePrimitive));
        reg.register_unprobed(Box::new(builtins::AbsPrimitive));
        reg.register_unprobed(Box::new(builtins::SignPrimitive));
        reg.register_unprobed(Box::new(builtins::HeavisidePrimitive));
        reg.register_unprobed(Box::new(builtins::DiracDeltaPrimitive));
        reg.register_unprobed(Box::new(builtins::FloorPrimitive));
        reg.register_unprobed(Box::new(builtins::CeilPrimitive));
        reg.register_unprobed(Box::new(builtins::RoundPrimitive));
        reg.register_unprobed(Box::new(builtins::Atan2Primitive));
        reg.register_unprobed(Box::new(builtins::GammaPrimitive));
        reg.register_unprobed(Box::new(builtins::LambertWPrimitive));
        reg.register_unprobed(Box::new(builtins::LambertWm1Primitive));
        reg.register_unprobed(Box::new(builtins::DigammaPrimitive));
        reg.register_unprobed(Box::new(builtins::BesselJ0Primitive));
        reg.register_unprobed(Box::new(builtins::BesselJ1Primitive));
        reg.register_unprobed(Box::new(builtins::MinPrimitive));
        reg.register_unprobed(Box::new(builtins::MaxPrimitive));
        reg.register_unprobed(Box::new(builtins::ConjugatePrimitive));
        reg.register_unprobed(Box::new(builtins::RePrimitive));
        reg.register_unprobed(Box::new(builtins::ImPrimitive));
        reg.register_unprobed(Box::new(builtins::ArgPrimitive));
        // Exponential-integral family (`alkahest-core/src/primitive/expint.rs`).
        // Conventions follow DLMF §6.2; `Ci`, `Chi` and `li` refuse on the
        // negative reals rather than returning the real part of a complex
        // value.
        reg.register_unprobed(Box::new(expint::EiPrimitive));
        reg.register_unprobed(Box::new(expint::LiPrimitive));
        reg.register_unprobed(Box::new(expint::SiPrimitive));
        reg.register_unprobed(Box::new(expint::CiPrimitive));
        reg.register_unprobed(Box::new(expint::ShiPrimitive));
        reg.register_unprobed(Box::new(expint::ChiPrimitive));
        // 3.10.0: trigamma, which is what makes `digamma` differentiable.
        // 3.10.0: Fresnel integrals (normalised π/2 convention), the
        // dilogarithm (principal branch, cut on [1, ∞)) and trigamma, which is
        // what makes `digamma` differentiable.
        reg.register_unprobed(Box::new(fresnel::FresnelSPrimitive));
        reg.register_unprobed(Box::new(fresnel::FresnelCPrimitive));
        reg.register_unprobed(Box::new(polylog::DilogPrimitive));
        reg.register_unprobed(Box::new(builtins::TrigammaPrimitive));
        // G11a: classical orthogonal polynomials (`crate::orthopoly`), one
        // primitive per family, arguments `[n, params…, x]`.
        for family in crate::orthopoly::OrthoFamily::ALL {
            reg.register_unprobed(Box::new(crate::orthopoly::primitives::OrthoPrimitive(
                family,
            )));
        }
        // G11b: Bessel, Airy, zeta and polylogarithm (`crate::specfun`).
        for kernel in crate::specfun::numeric::Kernel::ALL {
            reg.register_unprobed(Box::new(crate::specfun::primitives::SpecFunPrimitive(
                kernel,
            )));
        }
        // G11c: `polygamma(n, x)` and the generalized hypergeometric
        // `hyper(p, q, a…, b…, z)` (`crate::specfun::{gamma, hyper}`).
        reg.register_unprobed(Box::new(crate::specfun::gamma::PolygammaPrimitive));
        reg.register_unprobed(Box::new(crate::specfun::hyper::HyperPrimitive));
        // F11: the Beta function and the incomplete gamma functions
        // (`crate::specfun::incgamma`).
        reg.register_unprobed(Box::new(crate::specfun::incgamma::BetaPrimitive));
        reg.register_unprobed(Box::new(crate::specfun::incgamma::UpperGammaPrimitive));
        reg.register_unprobed(Box::new(crate::specfun::incgamma::LowerGammaPrimitive));
        if probe {
            reg.probe_all();
        }
        reg
    }

    /// Mark every entry as probed; the bits are computed on first read.
    fn probe_all(&mut self) {
        for entry in self.map.values_mut() {
            entry.probed = true;
        }
    }

    /// Returns true if a primitive with this name is registered.
    pub fn is_registered(&self, name: &str) -> bool {
        self.map.contains_key(name)
    }

    /// The canonical name `name` denotes: itself if registered, the primitive
    /// it is an alias of (`ln` → `log`), else `None`.
    pub fn resolve(&self, name: &str) -> Option<&'static str> {
        if let Some((&k, _)) = self.map.get_key_value(name) {
            return Some(k);
        }
        self.alias_map().get(name).copied()
    }

    fn alias_map(&self) -> &NameMap<&'static str> {
        self.aliases.get_or_init(|| {
            let mut m = NameMap::default();
            for (&name, e) in &self.map {
                for &alias in e.primitive.aliases() {
                    m.insert(alias, name);
                }
            }
            m
        })
    }

    /// The primitive `name` denotes, through an alias if need be.
    fn entry_resolved(&self, name: &str) -> Option<&Entry> {
        self.map
            .get(name)
            .or_else(|| self.map.get(self.alias_map().get(name)?))
    }

    /// Every registered name, sorted.
    pub fn names(&self) -> Vec<&'static str> {
        let mut v: Vec<&'static str> = self.map.keys().copied().collect();
        v.sort_unstable();
        v
    }

    /// Every alias with the canonical name it denotes, sorted by alias.
    pub fn aliases(&self) -> Vec<(&'static str, &'static str)> {
        let mut v: Vec<_> = self.alias_map().iter().map(|(&a, &n)| (a, n)).collect();
        v.sort_unstable();
        v
    }

    /// [`Primitive::arity`] of the primitive `name` denotes (aliases resolved).
    pub fn arity(&self, name: &str) -> Option<(usize, usize)> {
        self.entry_resolved(name)?.facts().arity
    }

    /// [`Primitive::parity`] of a registered primitive; `Neither` otherwise.
    pub fn parity(&self, name: &str) -> Parity {
        self.map
            .get(name)
            .map_or(Parity::Neither, |e| e.facts().parity)
    }

    /// [`Primitive::real_on_reals`] of a registered primitive (real at every
    /// all-real argument list where defined); `false` otherwise.
    pub fn real_on_reals(&self, name: &str) -> bool {
        self.map.get(name).is_some_and(|e| e.facts().real_on_reals)
    }

    /// [`Primitive::units_rule`] of the primitive `name` denotes (aliases
    /// resolved); `None` for a name that is not a primitive.
    pub fn units_rule(&self, name: &str) -> Option<UnitsRule> {
        Some(self.entry_resolved(name)?.facts().units)
    }

    /// [`Primitive::family`] of a registered primitive.
    pub fn family(&self, name: &str) -> Option<Family> {
        self.map.get(name)?.facts().family
    }

    /// [`Primitive::latex_head`] of a registered primitive.
    pub fn latex_head(&self, name: &str) -> Option<&'static str> {
        self.map.get(name)?.facts().latex
    }

    /// [`Primitive::unicode_head`] of a registered primitive.
    pub fn unicode_head(&self, name: &str) -> Option<&'static str> {
        self.map.get(name)?.facts().unicode
    }

    /// Iterate over all registered (name, capabilities) pairs.
    pub fn iter(&self) -> impl Iterator<Item = (&str, Capabilities)> {
        self.map
            .iter()
            .map(|(k, e)| (*k, with_lazy_caps(k, e.caps(), &*e.primitive)))
    }
}

impl Default for PrimitiveRegistry {
    fn default() -> Self {
        Self::default_registry()
    }
}

/// The process-wide built-in registry, for questions about a name (its
/// facts, or a slot called as dispatch). Unprobed, like
/// [`PrimitiveRegistry::dispatch_registry`]; build a
/// [`PrimitiveRegistry::default_registry`] for capability bits.
pub(crate) fn builtin() -> &'static PrimitiveRegistry {
    static REGISTRY: std::sync::OnceLock<PrimitiveRegistry> = std::sync::OnceLock::new();
    REGISTRY.get_or_init(PrimitiveRegistry::dispatch_registry)
}

// ---------------------------------------------------------------------------
// Capability probing
// ---------------------------------------------------------------------------

/// Probe which optional methods a primitive has implemented by calling them
/// with a single-element `f64 = 1.0` / `ExprId` argument.  We use an
/// independent `ExprPool` so that probing is side-effect free.
fn probe_caps(p: &dyn Primitive) -> Capabilities {
    let mut caps = Capabilities::empty();

    // Probe with unary, binary, and ternary argument lists so n-ary
    // primitives (e.g. atan2, min, max, EllipticPi) register their
    // capabilities.  We also try a set of small fractional values that lie
    // inside the convergence domain of the elliptic integrals (where larger
    // probe inputs would be rejected as out-of-domain).
    let probe_f64_sets: [&[f64]; 9] = [
        &[1.0],
        &[1.0, 2.0],
        &[1.0, 2.0, 3.0],
        &[0.5],
        &[0.5, 0.3],
        &[0.2, 0.3, 0.4],
        // Four arguments: `jacobi_p(n, a, b, x)`.
        &[2.0, 0.5, 0.5, 0.3],
        // `hyper(0, 1, b, z)` = ₀F₁(; 1; 0.5) (G11c).
        &[0.0, 1.0, 1.0, 0.5],
        // A negative point: `lambert_wm1` is real only on [−1/e, 0).
        &[-0.2],
    ];
    for args in probe_f64_sets {
        if p.numeric_f64(args).is_some() {
            caps |= Capabilities::NUMERIC_F64;
            break;
        }
    }

    // The *same* probe sets as `numeric_f64`, deliberately: a primitive whose
    // two kernels cover the same domain must not be reported as having one and
    // not the other. Probing balls at `1.0` alone did exactly that to `atanh`,
    // whose domain is the open interval `(-1, 1)` — it declined the probe point
    // and lost a `numeric_ball` bit it had earned, while keeping `numeric_f64`
    // because that probe already tried `0.5`.
    // NB: `NUMERIC_BALL` is resolved on *read*, not here — see
    // `ball_supported`. Probing it means running each primitive's real ball
    // kernel, and once `gamma`, `bessel_j*` and `lambert_w` had one those are
    // genuine MPFR evaluations: registry construction went from ~400us to
    // ~767us, on a path `default_registry()` reaches from `diff` and `series`.

    // diff_forward / diff_reverse / simplify: probe with a fresh pool
    let pool = ExprPool::new();
    let x = pool.symbol("_probe", crate::kernel::Domain::Real);
    let y = pool.symbol("_probe_y", crate::kernel::Domain::Real);
    let z = pool.symbol("_probe_z", crate::kernel::Domain::Real);
    let w = pool.symbol("_probe_w", crate::kernel::Domain::Real);
    let probe_id_sets: [Vec<ExprId>; 4] = [vec![x], vec![x, y], vec![x, y, z], vec![x, y, z, w]];

    // A primitive may only differentiate w.r.t. *some* of its arguments
    // (e.g. EllipticPi only has a clean ∂/∂φ), so probe differentiating w.r.t.
    // each argument position, not just the first.
    'fwd: for args in &probe_id_sets {
        for &wrt in args {
            if p.diff_forward(args, wrt, &pool).is_some() {
                caps |= Capabilities::DIFF_FORWARD;
                break 'fwd;
            }
        }
    }
    'rev: for args in &probe_id_sets {
        for &wrt in args {
            if p.diff_reverse(args, wrt, &pool).is_some() {
                caps |= Capabilities::DIFF_REVERSE;
                break 'rev;
            }
        }
    }
    for args in &probe_id_sets {
        if p.simplify(args, &pool).is_some() {
            caps |= Capabilities::SIMPLIFY;
            break;
        }
    }
    if p.lean_theorem().is_some() {
        caps |= Capabilities::LEAN_THEOREM;
    }
    // NB: `TAYLOR_MODEL` is deliberately *not* probed here — see
    // `with_taylor_model`. Probing it at registration cost every caller that
    // builds a registry, which `default_registry()` does on hot paths.
    caps
}

/// Add [`Capabilities::TAYLOR_MODEL`] to a primitive's stored capabilities.
///
/// This bit is resolved when the capabilities are *read*, not when the
/// primitive is registered. It is not a slot on the `Primitive` trait: the
/// validated-bounds subsystem keeps its own per-function rules in
/// `validated::taylor`, and a primitive cannot self-report whether one exists
/// without that claim being able to drift — so the answer comes from asking
/// the evaluator (memoised, see `taylor_support`).
///
/// Asking it at registration time made `PrimitiveRegistry::register` pay a
/// probe per primitive, and `default_registry()` is rebuilt on hot paths such
/// as `diff` and `series` — it cost `series(sin x, 12)` roughly 30% steady
/// state and ~4 ms on the first construction in a process. Reading is rare
/// (`capabilities()`, `bounds_supported`, the coverage report), so the cost
/// belongs here.
fn with_taylor_model(name: &str, caps: Capabilities) -> Capabilities {
    if taylor_support::taylor_model_supports(name) {
        caps | Capabilities::TAYLOR_MODEL
    } else {
        caps
    }
}

/// Does this primitive's ball kernel accept some probe argument list?
///
/// Memoised, and deliberately *not* computed at registration: the probe runs
/// the real kernel, so for `gamma`, `bessel_j0/j1` and `lambert_w` it is an
/// arbitrary-precision evaluation rather than a cheap `Option` check. Doing it
/// per primitive per `PrimitiveRegistry::register` doubled construction cost
/// when those kernels landed in 3.9.0 (~400us -> ~767us), which shows up on
/// every path that builds a registry — `diff` and `series` among them. Reads
/// of the bit (`capabilities()`, the coverage report) are rare by comparison.
///
/// Same probe points as `numeric_f64`, which is what lets `atanh` keep the bit
/// its domain `(-1, 1)` would otherwise cost it at the `1.0` probe.
fn ball_supported(name: &str, p: &dyn Primitive) -> bool {
    use std::collections::HashMap;
    use std::sync::{OnceLock, RwLock};
    static MEMO: OnceLock<RwLock<HashMap<String, bool>>> = OnceLock::new();
    let memo = MEMO.get_or_init(|| RwLock::new(HashMap::new()));
    if let Some(&hit) = memo.read().expect("ball probe memo poisoned").get(name) {
        return hit;
    }
    let probe_f64_sets: [&[f64]; 9] = [
        &[1.0],
        &[1.0, 2.0],
        &[1.0, 2.0, 3.0],
        &[0.5],
        &[0.5, 0.3],
        &[0.2, 0.3, 0.4],
        // Four arguments: `jacobi_p(n, a, b, x)`.
        &[2.0, 0.5, 0.5, 0.3],
        // `hyper(0, 1, b, z)` = ₀F₁(; 1; 0.5) (G11c).
        &[0.0, 1.0, 1.0, 0.5],
        // A negative point: `lambert_wm1` is real only on [−1/e, 0).
        &[-0.2],
    ];
    let answer = probe_f64_sets.iter().any(|args| {
        let balls: Vec<ArbBall> = args.iter().map(|&v| ArbBall::from_f64(v, 128)).collect();
        p.numeric_ball(&balls).is_some()
    });
    memo.write()
        .expect("ball probe memo poisoned")
        .insert(name.to_string(), answer);
    answer
}

/// The capability bits that are resolved when they are read rather than when
/// the primitive is registered: [`Capabilities::TAYLOR_MODEL`],
/// [`Capabilities::NUMERIC_BALL`] and [`Capabilities::LOWER_LLVM`] (which the
/// LLVM backend's lowering table decides; it was never set before).
fn with_lazy_caps(name: &str, caps: Capabilities, p: &dyn Primitive) -> Capabilities {
    let mut caps = with_taylor_model(name, caps);
    // The LLVM backend's own lowering table, not a copy of it.
    if crate::jit::llvm_unary_symbol(name).is_some() {
        caps |= Capabilities::LOWER_LLVM;
    }
    if ball_supported(name, p) {
        caps | Capabilities::NUMERIC_BALL
    } else {
        caps
    }
}

// ---------------------------------------------------------------------------
// Built-in primitives
// ---------------------------------------------------------------------------

pub mod builtins {
    use super::Primitive;
    use crate::ball::ArbBall;
    use crate::kernel::expr::ExprData;
    use crate::kernel::{ExprId, ExprPool};

    /// The single argument of a unary primitive, or `None` if the caller
    /// supplied a different number of them.
    ///
    /// `numeric_ball` is dispatched generically — [`crate::ball::IntervalEval`]
    /// hands the registry whatever argument list the `Func` node carries — so a
    /// unary kernel that reached for `args[0]` unconditionally would answer
    /// `sin(x, y)` with `sin(x)`: a *confidently wrong* rigorous enclosure, the
    /// one failure mode this subsystem must not have. Declining the arity is
    /// the honest answer, and it costs the caller only an `E-EVAL-010`.
    fn unary(args: &[ArbBall]) -> Option<&ArbBall> {
        match args {
            [only] => Some(only),
            _ => None,
        }
    }

    /// The single argument of a unary primitive's `f64` kernel, or `None` if
    /// the caller supplied a different number of them.
    ///
    /// Exactly the argument [`unary`] above makes, one dispatch table over:
    /// `numeric_f64` is reached generically from `eval_interp`, the snapshot
    /// interpreter and `eval::eval_f64`, each of which hands the registry
    /// whatever argument list the `Func` node carries. A kernel that indexed
    /// `args[0]` unconditionally answered `sin(x, y)` with `sin(x)` — a
    /// confident number for an expression that has no value. The special
    /// functions added later (`lambert_w`, `digamma`, `bessel_j*`, the
    /// elliptic family, the exponential integrals) already checked; the
    /// original elementary set did not.
    fn unary_f64(args: &[f64]) -> Option<f64> {
        match args {
            [only] => Some(*only),
            _ => None,
        }
    }

    /// `±2/√π`, the constant in `d/dx erf(x) = (2/√π)·e^{−x²}` — exactly, as
    /// `±2·√π⁻¹`, not as the `f64` literal `1.1283791670955126` it used to be.
    ///
    /// # Why the spelling matters
    ///
    /// `integrate` emits `∫e^{−x²} dx = (√π/2)·erf(x)` carrying *this* `√π`
    /// node (both go through `pool.symbol("pi", Domain::Real)`), so the
    /// residual `d/dx F − f` contains `√π·2⁻¹·2·√π⁻¹`, which ordinary power
    /// arithmetic collapses to `1` and leaves a syntactic zero. Folded into a
    /// single radical — `√(4/π)` — it would be the same number and would
    /// cancel against nothing.
    ///
    /// # The free symbol this introduces
    ///
    /// `π` is an ordinary [`ExprData::Symbol`] in this crate, so a derivative
    /// carrying one used to be a derivative the numeric gates could not
    /// evaluate; that was the stated reason for the float. It stopped being
    /// true when [`crate::eval::eval_f64`] and [`crate::jit::eval_interp`]
    /// learned to resolve named constants themselves — see
    /// [`crate::eval::symbols`].
    fn two_over_sqrt_pi(sign: i32, pool: &ExprPool) -> ExprId {
        let root = pool.func("sqrt", vec![crate::eval::symbols::pi_symbol(pool)]);
        pool.mul(vec![
            pool.integer(2 * sign),
            pool.pow(root, pool.integer(-1_i32)),
        ])
    }

    macro_rules! symbolic_complex_primitive {
        ($type:ident, $name:literal) => {
            pub struct $type;
            impl Primitive for $type {
                fn name(&self) -> &'static str {
                    $name
                }
                fn pretty(&self, args: &[ExprId], pool: &ExprPool) -> String {
                    format!("{}({})", $name, pool.display(args[0]))
                }
            }
        };
    }
    symbolic_complex_primitive!(ConjugatePrimitive, "conjugate");
    symbolic_complex_primitive!(RePrimitive, "re");
    symbolic_complex_primitive!(ImPrimitive, "im");
    symbolic_complex_primitive!(ArgPrimitive, "arg");

    // ── sin ──────────────────────────────────────────────────────────────────

    pub struct SinPrimitive;

    impl Primitive for SinPrimitive {
        fn name(&self) -> &'static str {
            "sin"
        }

        fn pretty(&self, args: &[ExprId], pool: &ExprPool) -> String {
            format!("sin({})", pool.display(args[0]))
        }

        fn diff_forward(&self, args: &[ExprId], wrt: ExprId, pool: &ExprPool) -> Option<ExprId> {
            let x = args[0];
            let dx = crate::diff::diff(x, wrt, pool).ok()?.value;
            let cos_x = pool.func("cos", vec![x]);
            Some(pool.mul(vec![cos_x, dx]))
        }

        fn diff_reverse(
            &self,
            args: &[ExprId],
            cotan: ExprId,
            pool: &ExprPool,
        ) -> Option<Vec<ExprId>> {
            let x = args[0];
            let cos_x = pool.func("cos", vec![x]);
            Some(vec![pool.mul(vec![cotan, cos_x])])
        }

        fn numeric_f64(&self, args: &[f64]) -> Option<f64> {
            Some(unary_f64(args)?.sin())
        }

        fn numeric_ball(&self, args: &[ArbBall]) -> Option<ArbBall> {
            Some(unary(args)?.sin())
        }

        fn lean_theorem(&self) -> Option<&'static str> {
            Some("Real.sin_deriv")
        }
    }

    // ── cos ──────────────────────────────────────────────────────────────────

    pub struct CosPrimitive;

    impl Primitive for CosPrimitive {
        fn name(&self) -> &'static str {
            "cos"
        }

        fn pretty(&self, args: &[ExprId], pool: &ExprPool) -> String {
            format!("cos({})", pool.display(args[0]))
        }

        fn diff_forward(&self, args: &[ExprId], wrt: ExprId, pool: &ExprPool) -> Option<ExprId> {
            let x = args[0];
            let dx = crate::diff::diff(x, wrt, pool).ok()?.value;
            let neg_one = pool.integer(-1_i32);
            let sin_x = pool.func("sin", vec![x]);
            Some(pool.mul(vec![neg_one, sin_x, dx]))
        }

        fn diff_reverse(
            &self,
            args: &[ExprId],
            cotan: ExprId,
            pool: &ExprPool,
        ) -> Option<Vec<ExprId>> {
            let x = args[0];
            let neg_one = pool.integer(-1_i32);
            let sin_x = pool.func("sin", vec![x]);
            Some(vec![pool.mul(vec![cotan, neg_one, sin_x])])
        }

        fn numeric_f64(&self, args: &[f64]) -> Option<f64> {
            Some(unary_f64(args)?.cos())
        }

        fn numeric_ball(&self, args: &[ArbBall]) -> Option<ArbBall> {
            Some(unary(args)?.cos())
        }

        fn lean_theorem(&self) -> Option<&'static str> {
            Some("Real.cos_deriv")
        }
    }

    // ── exp ──────────────────────────────────────────────────────────────────

    pub struct ExpPrimitive;

    impl Primitive for ExpPrimitive {
        fn name(&self) -> &'static str {
            "exp"
        }

        fn pretty(&self, args: &[ExprId], pool: &ExprPool) -> String {
            format!("exp({})", pool.display(args[0]))
        }

        fn diff_forward(&self, args: &[ExprId], wrt: ExprId, pool: &ExprPool) -> Option<ExprId> {
            let x = args[0];
            let dx = crate::diff::diff(x, wrt, pool).ok()?.value;
            let exp_x = pool.func("exp", vec![x]);
            Some(pool.mul(vec![exp_x, dx]))
        }

        fn diff_reverse(
            &self,
            args: &[ExprId],
            cotan: ExprId,
            pool: &ExprPool,
        ) -> Option<Vec<ExprId>> {
            let x = args[0];
            let exp_x = pool.func("exp", vec![x]);
            Some(vec![pool.mul(vec![cotan, exp_x])])
        }

        fn numeric_f64(&self, args: &[f64]) -> Option<f64> {
            Some(unary_f64(args)?.exp())
        }

        fn numeric_ball(&self, args: &[ArbBall]) -> Option<ArbBall> {
            Some(unary(args)?.exp())
        }

        fn lean_theorem(&self) -> Option<&'static str> {
            Some("Real.exp_deriv")
        }
    }

    // ── log ──────────────────────────────────────────────────────────────────

    pub struct LogPrimitive;

    impl Primitive for LogPrimitive {
        fn name(&self) -> &'static str {
            "log"
        }

        fn pretty(&self, args: &[ExprId], pool: &ExprPool) -> String {
            format!("log({})", pool.display(args[0]))
        }

        fn diff_forward(&self, args: &[ExprId], wrt: ExprId, pool: &ExprPool) -> Option<ExprId> {
            let x = args[0];
            let dx = crate::diff::diff(x, wrt, pool).ok()?.value;
            // d/dwrt log(x) = dx / x
            let x_inv = pool.pow(x, pool.integer(-1_i32));
            Some(pool.mul(vec![x_inv, dx]))
        }

        fn diff_reverse(
            &self,
            args: &[ExprId],
            cotan: ExprId,
            pool: &ExprPool,
        ) -> Option<Vec<ExprId>> {
            let x = args[0];
            let x_inv = pool.pow(x, pool.integer(-1_i32));
            Some(vec![pool.mul(vec![cotan, x_inv])])
        }

        fn numeric_f64(&self, args: &[f64]) -> Option<f64> {
            Some(unary_f64(args)?.ln())
        }

        fn numeric_ball(&self, args: &[ArbBall]) -> Option<ArbBall> {
            unary(args)?.log()
        }

        fn lean_theorem(&self) -> Option<&'static str> {
            // `Real.deriv_log (x : ℝ) : deriv log x = x⁻¹` holds unconditionally
            // (Mathlib extends `log` to negatives/zero, and the derivative
            // identity survives), so `lean::diff_step_certificate` now closes
            // `d/dx log(x)` with no side condition — see `diff_rule_to_tactic`.
            Some("Real.deriv_log")
        }
    }

    // ── sqrt ─────────────────────────────────────────────────────────────────

    pub struct SqrtPrimitive;

    impl Primitive for SqrtPrimitive {
        fn name(&self) -> &'static str {
            "sqrt"
        }

        fn pretty(&self, args: &[ExprId], pool: &ExprPool) -> String {
            format!("sqrt({})", pool.display(args[0]))
        }

        fn diff_forward(&self, args: &[ExprId], wrt: ExprId, pool: &ExprPool) -> Option<ExprId> {
            let x = args[0];
            let dx = crate::diff::diff(x, wrt, pool).ok()?.value;
            // d/dwrt sqrt(x) = dx / (2 * sqrt(x))
            let sqrt_x = pool.func("sqrt", vec![x]);
            let two = pool.integer(2_i32);
            let denom = pool.mul(vec![two, sqrt_x]);
            let denom_inv = pool.pow(denom, pool.integer(-1_i32));
            Some(pool.mul(vec![dx, denom_inv]))
        }

        fn diff_reverse(
            &self,
            args: &[ExprId],
            cotan: ExprId,
            pool: &ExprPool,
        ) -> Option<Vec<ExprId>> {
            let x = args[0];
            let sqrt_x = pool.func("sqrt", vec![x]);
            let two = pool.integer(2_i32);
            let denom = pool.mul(vec![two, sqrt_x]);
            let denom_inv = pool.pow(denom, pool.integer(-1_i32));
            Some(vec![pool.mul(vec![cotan, denom_inv])])
        }

        fn numeric_f64(&self, args: &[f64]) -> Option<f64> {
            Some(unary_f64(args)?.sqrt())
        }

        fn numeric_ball(&self, args: &[ArbBall]) -> Option<ArbBall> {
            unary(args)?.sqrt()
        }

        fn lean_theorem(&self) -> Option<&'static str> {
            // `lean::diff_sqrt_certificate` upgrades `d/dx sqrt(x)` to an
            // explicit `(x : ℝ) (hx : 0 < x)` binder and closes it with
            // `Real.hasDerivAt_sqrt hx.ne'` — see `diff_step_certificate`.
            Some("Real.hasDerivAt_sqrt")
        }
    }

    // ── tan ──────────────────────────────────────────────────────────────────

    pub struct TanPrimitive;

    impl Primitive for TanPrimitive {
        fn name(&self) -> &'static str {
            "tan"
        }

        fn pretty(&self, args: &[ExprId], pool: &ExprPool) -> String {
            format!("tan({})", pool.display(args[0]))
        }

        fn diff_forward(&self, args: &[ExprId], wrt: ExprId, pool: &ExprPool) -> Option<ExprId> {
            // d/dx tan(x) = dx / cos²(x) = dx * (1 + tan²(x))
            let x = args[0];
            let dx = crate::diff::diff(x, wrt, pool).ok()?.value;
            let tan_x = pool.func("tan", vec![x]);
            let tan2 = pool.pow(tan_x, pool.integer(2_i32));
            let one = pool.integer(1_i32);
            let sec2 = pool.add(vec![one, tan2]);
            Some(pool.mul(vec![sec2, dx]))
        }

        fn diff_reverse(
            &self,
            args: &[ExprId],
            cotan: ExprId,
            pool: &ExprPool,
        ) -> Option<Vec<ExprId>> {
            let x = args[0];
            let tan_x = pool.func("tan", vec![x]);
            let tan2 = pool.pow(tan_x, pool.integer(2_i32));
            let one = pool.integer(1_i32);
            let sec2 = pool.add(vec![one, tan2]);
            Some(vec![pool.mul(vec![cotan, sec2])])
        }

        fn numeric_f64(&self, args: &[f64]) -> Option<f64> {
            Some(unary_f64(args)?.tan())
        }

        fn numeric_ball(&self, args: &[ArbBall]) -> Option<ArbBall> {
            unary(args)?.tan()
        }

        fn lean_theorem(&self) -> Option<&'static str> {
            // This primitive's diff step is recorded under the generic
            // `diff_primitive_registry` rule; `lean::registry_diff_certificate`
            // now dispatches `tan` specifically to `Real.hasDerivAt_tan` +
            // `Real.inv_one_add_tan_sq` (needs `cos x ≠ 0`) — see
            // `diff_step_certificate`.
            Some("Real.hasDerivAt_tan")
        }
    }

    // ── sinh ─────────────────────────────────────────────────────────────────

    pub struct SinhPrimitive;

    impl Primitive for SinhPrimitive {
        fn name(&self) -> &'static str {
            "sinh"
        }

        fn pretty(&self, args: &[ExprId], pool: &ExprPool) -> String {
            format!("sinh({})", pool.display(args[0]))
        }

        fn diff_forward(&self, args: &[ExprId], wrt: ExprId, pool: &ExprPool) -> Option<ExprId> {
            let x = args[0];
            let dx = crate::diff::diff(x, wrt, pool).ok()?.value;
            let cosh_x = pool.func("cosh", vec![x]);
            Some(pool.mul(vec![cosh_x, dx]))
        }

        fn diff_reverse(
            &self,
            args: &[ExprId],
            cotan: ExprId,
            pool: &ExprPool,
        ) -> Option<Vec<ExprId>> {
            let x = args[0];
            let cosh_x = pool.func("cosh", vec![x]);
            Some(vec![pool.mul(vec![cotan, cosh_x])])
        }

        fn numeric_f64(&self, args: &[f64]) -> Option<f64> {
            Some(unary_f64(args)?.sinh())
        }

        fn numeric_ball(&self, args: &[ArbBall]) -> Option<ArbBall> {
            Some(unary(args)?.sinh())
        }

        fn lean_theorem(&self) -> Option<&'static str> {
            // `diff_primitive_registry` dispatch: `Real.deriv_sinh` holds
            // unconditionally on ℝ. Sums/products with `cosh`/`sin`/`exp`
            // join the everywhere-differentiable fragment.
            Some("Real.deriv_sinh")
        }
    }

    // ── cosh ─────────────────────────────────────────────────────────────────

    pub struct CoshPrimitive;

    impl Primitive for CoshPrimitive {
        fn name(&self) -> &'static str {
            "cosh"
        }

        fn pretty(&self, args: &[ExprId], pool: &ExprPool) -> String {
            format!("cosh({})", pool.display(args[0]))
        }

        fn diff_forward(&self, args: &[ExprId], wrt: ExprId, pool: &ExprPool) -> Option<ExprId> {
            let x = args[0];
            let dx = crate::diff::diff(x, wrt, pool).ok()?.value;
            let sinh_x = pool.func("sinh", vec![x]);
            Some(pool.mul(vec![sinh_x, dx]))
        }

        fn diff_reverse(
            &self,
            args: &[ExprId],
            cotan: ExprId,
            pool: &ExprPool,
        ) -> Option<Vec<ExprId>> {
            let x = args[0];
            let sinh_x = pool.func("sinh", vec![x]);
            Some(vec![pool.mul(vec![cotan, sinh_x])])
        }

        fn numeric_f64(&self, args: &[f64]) -> Option<f64> {
            Some(unary_f64(args)?.cosh())
        }

        fn numeric_ball(&self, args: &[ArbBall]) -> Option<ArbBall> {
            Some(unary(args)?.cosh())
        }

        fn lean_theorem(&self) -> Option<&'static str> {
            Some("Real.deriv_cosh")
        }
    }

    // ── tanh ─────────────────────────────────────────────────────────────────

    pub struct TanhPrimitive;

    impl Primitive for TanhPrimitive {
        fn name(&self) -> &'static str {
            "tanh"
        }

        fn pretty(&self, args: &[ExprId], pool: &ExprPool) -> String {
            format!("tanh({})", pool.display(args[0]))
        }

        fn diff_forward(&self, args: &[ExprId], wrt: ExprId, pool: &ExprPool) -> Option<ExprId> {
            // d/dx tanh(x) = dx * (1 - tanh²(x))
            let x = args[0];
            let dx = crate::diff::diff(x, wrt, pool).ok()?.value;
            let tanh_x = pool.func("tanh", vec![x]);
            let tanh2 = pool.pow(tanh_x, pool.integer(2_i32));
            let one = pool.integer(1_i32);
            let neg_one = pool.integer(-1_i32);
            let sech2 = pool.add(vec![one, pool.mul(vec![neg_one, tanh2])]);
            Some(pool.mul(vec![sech2, dx]))
        }

        fn diff_reverse(
            &self,
            args: &[ExprId],
            cotan: ExprId,
            pool: &ExprPool,
        ) -> Option<Vec<ExprId>> {
            let x = args[0];
            let tanh_x = pool.func("tanh", vec![x]);
            let tanh2 = pool.pow(tanh_x, pool.integer(2_i32));
            let one = pool.integer(1_i32);
            let neg_one = pool.integer(-1_i32);
            let sech2 = pool.add(vec![one, pool.mul(vec![neg_one, tanh2])]);
            Some(vec![pool.mul(vec![cotan, sech2])])
        }

        fn numeric_f64(&self, args: &[f64]) -> Option<f64> {
            Some(unary_f64(args)?.tanh())
        }

        fn numeric_ball(&self, args: &[ArbBall]) -> Option<ArbBall> {
            Some(unary(args)?.tanh())
        }

        fn lean_theorem(&self) -> Option<&'static str> {
            // Mathlib has no `hasDerivAt_tanh`. The emitter constructs
            // the pointwise derivative from `Real.hasDerivAt_sinh` /
            // `Real.hasDerivAt_cosh` via `HasDerivAt.div` and reconciles
            // Alkahest's `1 - tanh²` with `1/cosh²` using
            // `Real.cosh_sq_sub_sinh_sq`. See `registry_diff_certificate`.
            Some("Real.hasDerivAt_sinh")
        }
    }

    // ── asin ─────────────────────────────────────────────────────────────────

    pub struct AsinPrimitive;

    impl Primitive for AsinPrimitive {
        fn name(&self) -> &'static str {
            "asin"
        }

        fn pretty(&self, args: &[ExprId], pool: &ExprPool) -> String {
            format!("asin({})", pool.display(args[0]))
        }

        fn diff_forward(&self, args: &[ExprId], wrt: ExprId, pool: &ExprPool) -> Option<ExprId> {
            // d/dx asin(x) = dx / sqrt(1 - x²)
            let x = args[0];
            let dx = crate::diff::diff(x, wrt, pool).ok()?.value;
            let x2 = pool.pow(x, pool.integer(2_i32));
            let one = pool.integer(1_i32);
            let neg_one = pool.integer(-1_i32);
            let one_minus_x2 = pool.add(vec![one, pool.mul(vec![neg_one, x2])]);
            let denom = pool.func("sqrt", vec![one_minus_x2]);
            Some(pool.mul(vec![dx, pool.pow(denom, pool.integer(-1_i32))]))
        }

        fn diff_reverse(
            &self,
            args: &[ExprId],
            cotan: ExprId,
            pool: &ExprPool,
        ) -> Option<Vec<ExprId>> {
            let x = args[0];
            let x2 = pool.pow(x, pool.integer(2_i32));
            let one = pool.integer(1_i32);
            let neg_one = pool.integer(-1_i32);
            let one_minus_x2 = pool.add(vec![one, pool.mul(vec![neg_one, x2])]);
            let denom = pool.func("sqrt", vec![one_minus_x2]);
            Some(vec![
                pool.mul(vec![cotan, pool.pow(denom, pool.integer(-1_i32))])
            ])
        }

        fn numeric_f64(&self, args: &[f64]) -> Option<f64> {
            Some(unary_f64(args)?.asin())
        }

        fn numeric_ball(&self, args: &[ArbBall]) -> Option<ArbBall> {
            unary(args)?.asin()
        }

        fn lean_theorem(&self) -> Option<&'static str> {
            // Pointwise `d/dx asin(x)` with an explicit
            // `(x : ℝ) (hx : -1 < x ∧ x < 1)` binder, closed by
            // `Real.hasDerivAt_arcsin`. Composites stay withheld.
            Some("Real.hasDerivAt_arcsin")
        }
    }

    // ── acos ─────────────────────────────────────────────────────────────────

    pub struct AcosPrimitive;

    impl Primitive for AcosPrimitive {
        fn name(&self) -> &'static str {
            "acos"
        }

        fn pretty(&self, args: &[ExprId], pool: &ExprPool) -> String {
            format!("acos({})", pool.display(args[0]))
        }

        fn diff_forward(&self, args: &[ExprId], wrt: ExprId, pool: &ExprPool) -> Option<ExprId> {
            // d/dx acos(x) = -dx / sqrt(1 - x²)
            let x = args[0];
            let dx = crate::diff::diff(x, wrt, pool).ok()?.value;
            let x2 = pool.pow(x, pool.integer(2_i32));
            let one = pool.integer(1_i32);
            let neg_one = pool.integer(-1_i32);
            let one_minus_x2 = pool.add(vec![one, pool.mul(vec![neg_one, x2])]);
            let denom = pool.func("sqrt", vec![one_minus_x2]);
            Some(pool.mul(vec![neg_one, dx, pool.pow(denom, pool.integer(-1_i32))]))
        }

        fn diff_reverse(
            &self,
            args: &[ExprId],
            cotan: ExprId,
            pool: &ExprPool,
        ) -> Option<Vec<ExprId>> {
            let x = args[0];
            let x2 = pool.pow(x, pool.integer(2_i32));
            let one = pool.integer(1_i32);
            let neg_one = pool.integer(-1_i32);
            let one_minus_x2 = pool.add(vec![one, pool.mul(vec![neg_one, x2])]);
            let denom = pool.func("sqrt", vec![one_minus_x2]);
            Some(vec![pool.mul(vec![
                cotan,
                neg_one,
                pool.pow(denom, pool.integer(-1_i32)),
            ])])
        }

        fn numeric_f64(&self, args: &[f64]) -> Option<f64> {
            Some(unary_f64(args)?.acos())
        }

        fn numeric_ball(&self, args: &[ArbBall]) -> Option<ArbBall> {
            unary(args)?.acos()
        }
    }

    // ── atan ─────────────────────────────────────────────────────────────────

    pub struct AtanPrimitive;

    impl Primitive for AtanPrimitive {
        fn name(&self) -> &'static str {
            "atan"
        }

        fn pretty(&self, args: &[ExprId], pool: &ExprPool) -> String {
            format!("atan({})", pool.display(args[0]))
        }

        fn diff_forward(&self, args: &[ExprId], wrt: ExprId, pool: &ExprPool) -> Option<ExprId> {
            // d/dx atan(x) = dx / (1 + x²)
            let x = args[0];
            let dx = crate::diff::diff(x, wrt, pool).ok()?.value;
            let x2 = pool.pow(x, pool.integer(2_i32));
            let one = pool.integer(1_i32);
            let denom = pool.add(vec![one, x2]);
            Some(pool.mul(vec![dx, pool.pow(denom, pool.integer(-1_i32))]))
        }

        fn diff_reverse(
            &self,
            args: &[ExprId],
            cotan: ExprId,
            pool: &ExprPool,
        ) -> Option<Vec<ExprId>> {
            let x = args[0];
            let x2 = pool.pow(x, pool.integer(2_i32));
            let one = pool.integer(1_i32);
            let denom = pool.add(vec![one, x2]);
            Some(vec![
                pool.mul(vec![cotan, pool.pow(denom, pool.integer(-1_i32))])
            ])
        }

        fn numeric_f64(&self, args: &[f64]) -> Option<f64> {
            Some(unary_f64(args)?.atan())
        }

        fn numeric_ball(&self, args: &[ArbBall]) -> Option<ArbBall> {
            Some(unary(args)?.atan())
        }

        fn lean_theorem(&self) -> Option<&'static str> {
            // Unconditional on ℝ. Alkahest records `(1+x²)⁻¹`; Mathlib's
            // `Real.hasDerivAt_arctan'` is already in that form.
            Some("Real.hasDerivAt_arctan'")
        }
    }

    // ── asinh ────────────────────────────────────────────────────────────────

    pub struct AsinhPrimitive;

    impl Primitive for AsinhPrimitive {
        fn name(&self) -> &'static str {
            "asinh"
        }

        fn pretty(&self, args: &[ExprId], pool: &ExprPool) -> String {
            format!("asinh({})", pool.display(args[0]))
        }

        fn diff_forward(&self, args: &[ExprId], wrt: ExprId, pool: &ExprPool) -> Option<ExprId> {
            // d/dx asinh(x) = dx / sqrt(x² + 1)
            let x = args[0];
            let dx = crate::diff::diff(x, wrt, pool).ok()?.value;
            let x2 = pool.pow(x, pool.integer(2_i32));
            let one = pool.integer(1_i32);
            let x2_plus_one = pool.add(vec![x2, one]);
            let denom = pool.func("sqrt", vec![x2_plus_one]);
            Some(pool.mul(vec![dx, pool.pow(denom, pool.integer(-1_i32))]))
        }

        fn diff_reverse(
            &self,
            args: &[ExprId],
            cotan: ExprId,
            pool: &ExprPool,
        ) -> Option<Vec<ExprId>> {
            let x = args[0];
            let x2 = pool.pow(x, pool.integer(2_i32));
            let one = pool.integer(1_i32);
            let x2_plus_one = pool.add(vec![x2, one]);
            let denom = pool.func("sqrt", vec![x2_plus_one]);
            Some(vec![
                pool.mul(vec![cotan, pool.pow(denom, pool.integer(-1_i32))])
            ])
        }

        fn numeric_f64(&self, args: &[f64]) -> Option<f64> {
            Some(unary_f64(args)?.asinh())
        }

        fn numeric_ball(&self, args: &[ArbBall]) -> Option<ArbBall> {
            Some(unary(args)?.asinh())
        }

        // NOTE: no `lean_theorem` override — see the `tan` primitive above
        // for why (generic `diff_primitive_registry` rule, never certified).
    }

    // ── acosh ────────────────────────────────────────────────────────────────

    pub struct AcoshPrimitive;

    impl Primitive for AcoshPrimitive {
        fn name(&self) -> &'static str {
            "acosh"
        }

        fn pretty(&self, args: &[ExprId], pool: &ExprPool) -> String {
            format!("acosh({})", pool.display(args[0]))
        }

        fn diff_forward(&self, args: &[ExprId], wrt: ExprId, pool: &ExprPool) -> Option<ExprId> {
            // d/dx acosh(x) = dx / sqrt(x² − 1)
            let x = args[0];
            let dx = crate::diff::diff(x, wrt, pool).ok()?.value;
            let x2 = pool.pow(x, pool.integer(2_i32));
            let neg_one = pool.integer(-1_i32);
            let x2_minus_one = pool.add(vec![x2, neg_one]);
            let denom = pool.func("sqrt", vec![x2_minus_one]);
            Some(pool.mul(vec![dx, pool.pow(denom, pool.integer(-1_i32))]))
        }

        fn diff_reverse(
            &self,
            args: &[ExprId],
            cotan: ExprId,
            pool: &ExprPool,
        ) -> Option<Vec<ExprId>> {
            let x = args[0];
            let x2 = pool.pow(x, pool.integer(2_i32));
            let neg_one = pool.integer(-1_i32);
            let x2_minus_one = pool.add(vec![x2, neg_one]);
            let denom = pool.func("sqrt", vec![x2_minus_one]);
            Some(vec![
                pool.mul(vec![cotan, pool.pow(denom, pool.integer(-1_i32))])
            ])
        }

        fn numeric_f64(&self, args: &[f64]) -> Option<f64> {
            Some(unary_f64(args)?.acosh())
        }

        fn numeric_ball(&self, args: &[ArbBall]) -> Option<ArbBall> {
            unary(args)?.acosh()
        }

        // NOTE: no `lean_theorem` override — see the `tan` primitive above
        // for why (generic `diff_primitive_registry` rule, never certified).
    }

    // ── atanh ────────────────────────────────────────────────────────────────

    pub struct AtanhPrimitive;

    impl Primitive for AtanhPrimitive {
        fn name(&self) -> &'static str {
            "atanh"
        }

        fn pretty(&self, args: &[ExprId], pool: &ExprPool) -> String {
            format!("atanh({})", pool.display(args[0]))
        }

        fn diff_forward(&self, args: &[ExprId], wrt: ExprId, pool: &ExprPool) -> Option<ExprId> {
            // d/dx atanh(x) = dx / (1 − x²)
            let x = args[0];
            let dx = crate::diff::diff(x, wrt, pool).ok()?.value;
            let x2 = pool.pow(x, pool.integer(2_i32));
            let neg_x2 = pool.mul(vec![pool.integer(-1_i32), x2]);
            let denom = pool.add(vec![pool.integer(1_i32), neg_x2]);
            Some(pool.mul(vec![dx, pool.pow(denom, pool.integer(-1_i32))]))
        }

        fn diff_reverse(
            &self,
            args: &[ExprId],
            cotan: ExprId,
            pool: &ExprPool,
        ) -> Option<Vec<ExprId>> {
            let x = args[0];
            let x2 = pool.pow(x, pool.integer(2_i32));
            let neg_x2 = pool.mul(vec![pool.integer(-1_i32), x2]);
            let denom = pool.add(vec![pool.integer(1_i32), neg_x2]);
            Some(vec![
                pool.mul(vec![cotan, pool.pow(denom, pool.integer(-1_i32))])
            ])
        }

        fn numeric_f64(&self, args: &[f64]) -> Option<f64> {
            Some(unary_f64(args)?.atanh())
        }

        fn numeric_ball(&self, args: &[ArbBall]) -> Option<ArbBall> {
            unary(args)?.atanh()
        }

        // NOTE: no `lean_theorem` override — see the `tan` primitive above
        // for why (generic `diff_primitive_registry` rule, never certified).
    }

    // ── erf ──────────────────────────────────────────────────────────────────

    pub struct ErfPrimitive;

    impl Primitive for ErfPrimitive {
        fn name(&self) -> &'static str {
            "erf"
        }

        fn pretty(&self, args: &[ExprId], pool: &ExprPool) -> String {
            format!("erf({})", pool.display(args[0]))
        }

        fn diff_forward(&self, args: &[ExprId], wrt: ExprId, pool: &ExprPool) -> Option<ExprId> {
            // d/dx erf(x) = (2/√π) * exp(-x²) * dx
            let x = args[0];
            let dx = crate::diff::diff(x, wrt, pool).ok()?.value;
            let x2 = pool.pow(x, pool.integer(2_i32));
            let neg_x2 = pool.mul(vec![pool.integer(-1_i32), x2]);
            let exp_neg_x2 = pool.func("exp", vec![neg_x2]);
            let coeff = two_over_sqrt_pi(1, pool);
            Some(pool.mul(vec![coeff, exp_neg_x2, dx]))
        }

        fn diff_reverse(
            &self,
            args: &[ExprId],
            cotan: ExprId,
            pool: &ExprPool,
        ) -> Option<Vec<ExprId>> {
            let x = args[0];
            let x2 = pool.pow(x, pool.integer(2_i32));
            let neg_x2 = pool.mul(vec![pool.integer(-1_i32), x2]);
            let exp_neg_x2 = pool.func("exp", vec![neg_x2]);
            let coeff = two_over_sqrt_pi(1, pool);
            Some(vec![pool.mul(vec![cotan, coeff, exp_neg_x2])])
        }

        fn numeric_f64(&self, args: &[f64]) -> Option<f64> {
            Some(libm::erf(unary_f64(args)?))
        }

        fn numeric_ball(&self, args: &[ArbBall]) -> Option<ArbBall> {
            Some(unary(args)?.erf())
        }
    }

    // ── erfc ─────────────────────────────────────────────────────────────────

    pub struct ErfcPrimitive;

    impl Primitive for ErfcPrimitive {
        fn name(&self) -> &'static str {
            "erfc"
        }

        fn pretty(&self, args: &[ExprId], pool: &ExprPool) -> String {
            format!("erfc({})", pool.display(args[0]))
        }

        fn diff_forward(&self, args: &[ExprId], wrt: ExprId, pool: &ExprPool) -> Option<ExprId> {
            let x = args[0];
            let dx = crate::diff::diff(x, wrt, pool).ok()?.value;
            let x2 = pool.pow(x, pool.integer(2_i32));
            let neg_x2 = pool.mul(vec![pool.integer(-1_i32), x2]);
            let exp_neg_x2 = pool.func("exp", vec![neg_x2]);
            let coeff = two_over_sqrt_pi(-1, pool);
            Some(pool.mul(vec![coeff, exp_neg_x2, dx]))
        }

        fn diff_reverse(
            &self,
            args: &[ExprId],
            cotan: ExprId,
            pool: &ExprPool,
        ) -> Option<Vec<ExprId>> {
            let x = args[0];
            let x2 = pool.pow(x, pool.integer(2_i32));
            let neg_x2 = pool.mul(vec![pool.integer(-1_i32), x2]);
            let exp_neg_x2 = pool.func("exp", vec![neg_x2]);
            let coeff = two_over_sqrt_pi(-1, pool);
            Some(vec![pool.mul(vec![cotan, coeff, exp_neg_x2])])
        }

        fn numeric_f64(&self, args: &[f64]) -> Option<f64> {
            Some(libm::erfc(unary_f64(args)?))
        }

        fn numeric_ball(&self, args: &[ArbBall]) -> Option<ArbBall> {
            Some(unary(args)?.erfc())
        }
    }

    // ── Elliptic integrals ────────────────────────────────────────────────────
    //
    // All five elliptic special functions use the *parameter* convention
    // `m = k²` (matching Mathematica's `EllipticK[m]`, `EllipticF[phi, m]`,
    // …), NOT the *modulus* convention `k`.  So, e.g., the complete integral
    // of the first kind is
    //
    //     K(m) = ∫₀^{π/2} dθ / √(1 − m·sin²θ).
    //
    // Numeric evaluation uses the arithmetic–geometric mean (AGM) for the
    // complete integrals K(m), E(m) and adaptive Simpson quadrature of the
    // defining integrand over [0, φ] for the incomplete integrals
    // F(φ,m), E(φ,m), Π(n,φ,m).  Out-of-domain inputs (where the integrand
    // is singular / complex, i.e. `m·sin²θ ≥ 1`) return `None`.
    //
    // NOTE on AD coverage: the symbolic differentiator `crate::diff::diff`
    // (see `diff/diff_impl.rs`) routes multi-arg `Func` nodes through these
    // primitives' `diff_forward`, so the symbolic path is fully wired.  The
    // dual-number forward-AD (`diff/forward.rs`) and reverse-AD
    // (`diff/reverse.rs`) modes only special-case *single*-argument
    // functions; for multi-arg elliptic functions they fall back to their
    // existing safe behaviour (returning a `ForwardUnknownFunction` error /
    // treating the node as opaque), which is acceptable for this PR.

    /// Build the elliptic "Δ-factor" `√(1 − m·sin²φ)` as an expression.
    fn elliptic_delta(phi: ExprId, m: ExprId, pool: &ExprPool) -> ExprId {
        let sin_phi = pool.func("sin", vec![phi]);
        let sin2 = pool.pow(sin_phi, pool.integer(2_i32));
        let m_sin2 = pool.mul(vec![m, sin2]);
        let neg = pool.mul(vec![pool.integer(-1_i32), m_sin2]);
        let one = pool.integer(1_i32);
        let inside = pool.add(vec![one, neg]);
        pool.func("sqrt", vec![inside])
    }

    /// Numeric AGM-based complete elliptic integral of the first kind K(m).
    /// Returns `None` if `m ≥ 1` (out of the real convergent domain).
    fn agm_k(m: f64) -> Option<f64> {
        if m >= 1.0 {
            return None;
        }
        let mut a = 1.0_f64;
        let mut b = (1.0 - m).sqrt();
        for _ in 0..100 {
            if (a - b).abs() <= 1e-16 * a.abs() {
                break;
            }
            let an = 0.5 * (a + b);
            let bn = (a * b).sqrt();
            a = an;
            b = bn;
        }
        Some(std::f64::consts::PI / (2.0 * a))
    }

    /// Carlson's symmetric integral `R_F(x, y, z)` by the duplication theorem
    /// (DLMF 19.36.1), accurate to a few ulps.  `None` outside its domain
    /// (a negative argument, or two zero arguments).
    fn carlson_rf(x: f64, y: f64, z: f64) -> Option<f64> {
        if !(x >= 0.0 && y >= 0.0 && z >= 0.0) || [x + y, x + z, y + z].contains(&0.0) {
            return None;
        }
        let (mut x, mut y, mut z) = (x, y, z);
        for _ in 0..200 {
            let a = (x + y + z) / 3.0;
            let (dx, dy, dz) = (1.0 - x / a, 1.0 - y / a, 1.0 - z / a);
            if dx.abs().max(dy.abs()).max(dz.abs()) < 1e-4 {
                let e2 = dx * dy - dz * dz;
                let e3 = dx * dy * dz;
                return Some(
                    (1.0 - e2 / 10.0 + e3 / 14.0 + e2 * e2 / 24.0 - 3.0 * e2 * e3 / 44.0)
                        / a.sqrt(),
                );
            }
            let (sx, sy, sz) = (x.sqrt(), y.sqrt(), z.sqrt());
            let lam = sx * sy + sx * sz + sy * sz;
            x = 0.25 * (x + lam);
            y = 0.25 * (y + lam);
            z = 0.25 * (z + lam);
        }
        None
    }

    /// Carlson's `R_D(x, y, z)` by the duplication theorem (DLMF 19.36.2).
    fn carlson_rd(x: f64, y: f64, z: f64) -> Option<f64> {
        if !(x >= 0.0 && y >= 0.0 && z > 0.0) || x + y == 0.0 {
            return None;
        }
        let (mut x, mut y, mut z) = (x, y, z);
        let (mut sum, mut fac) = (0.0_f64, 1.0_f64);
        for _ in 0..200 {
            let (sx, sy, sz) = (x.sqrt(), y.sqrt(), z.sqrt());
            let lam = sx * (sy + sz) + sy * sz;
            sum += fac / (sz * (z + lam));
            fac *= 0.25;
            x = 0.25 * (x + lam);
            y = 0.25 * (y + lam);
            z = 0.25 * (z + lam);
            let ave = 0.2 * (x + y + 3.0 * z);
            let (dx, dy, dz) = ((ave - x) / ave, (ave - y) / ave, (ave - z) / ave);
            if dx.abs().max(dy.abs()).max(dz.abs()) < 1e-4 {
                let (c1, c2, c3, c4) = (3.0 / 14.0, 1.0 / 6.0, 9.0 / 22.0, 3.0 / 26.0);
                let (c5, c6) = (0.25 * c3, 1.5 * c4);
                let ea = dx * dy;
                let eb = dz * dz;
                let ec = ea - eb;
                let ed = ea - 6.0 * eb;
                let ee = ed + ec + ec;
                let series = 1.0
                    + ed * (-c1 + c5 * ed - c6 * dz * ee)
                    + dz * (c2 * ee + dz * (-c3 * ec + dz * c4 * ea));
                return Some(3.0 * sum + fac * series / (ave * ave.sqrt()));
            }
        }
        None
    }

    /// Carlson's degenerate `R_C(x, y)` (`y > 0`) by duplication (DLMF 19.36.2).
    fn carlson_rc(x: f64, y: f64) -> Option<f64> {
        if !(x >= 0.0 && y > 0.0) {
            return None;
        }
        let (mut x, mut y) = (x, y);
        for _ in 0..200 {
            let lam = 2.0 * x.sqrt() * y.sqrt() + y;
            x = 0.25 * (x + lam);
            y = 0.25 * (y + lam);
            let ave = (x + 2.0 * y) / 3.0;
            let s = (y - ave) / ave;
            if s.abs() < 1e-4 {
                let poly = 1.0 + s * s * (0.3 + s * (1.0 / 7.0 + s * (0.375 + s * 9.0 / 22.0)));
                return Some(poly / ave.sqrt());
            }
        }
        None
    }

    /// Carlson's `R_J(x, y, z, p)` for `p > 0` by duplication (DLMF 19.36.2;
    /// Numerical Recipes `rj`).
    fn carlson_rj(x: f64, y: f64, z: f64, p: f64) -> Option<f64> {
        if !(x >= 0.0 && y >= 0.0 && z >= 0.0 && p > 0.0) || [x + y, x + z, y + z].contains(&0.0) {
            return None;
        }
        let (mut x, mut y, mut z, mut p) = (x, y, z, p);
        let (mut sum, mut fac) = (0.0_f64, 1.0_f64);
        for _ in 0..200 {
            let (sx, sy, sz) = (x.sqrt(), y.sqrt(), z.sqrt());
            let lam = sx * (sy + sz) + sy * sz;
            let alpha = (p * (sx + sy + sz) + sx * sy * sz).powi(2);
            let beta = p * (p + lam).powi(2);
            sum += fac * carlson_rc(alpha, beta)?;
            fac *= 0.25;
            x = 0.25 * (x + lam);
            y = 0.25 * (y + lam);
            z = 0.25 * (z + lam);
            p = 0.25 * (p + lam);
            let ave = 0.2 * (x + y + z + p + p);
            let (dx, dy, dz, dp) = (
                (ave - x) / ave,
                (ave - y) / ave,
                (ave - z) / ave,
                (ave - p) / ave,
            );
            if dx.abs().max(dy.abs()).max(dz.abs()).max(dp.abs()) < 1e-4 {
                let (c1, c2, c3, c4) = (3.0 / 14.0, 1.0 / 3.0, 3.0 / 22.0, 3.0 / 26.0);
                let (c5, c6, c7, c8) = (0.75 * c3, 1.5 * c4, 0.5 * c2, c3 + c3);
                let ea = dx * (dy + dz) + dy * dz;
                let eb = dx * dy * dz;
                let ec = dp * dp;
                let ed = ea - 3.0 * ec;
                let ee = eb + 2.0 * dp * (ea - ec);
                let series = 1.0
                    + ed * (-c1 + c5 * ed - c6 * ee)
                    + eb * (c7 + dp * (-c8 + dp * c4))
                    + dp * ea * (c2 - dp * c3)
                    - c2 * dp * ec;
                return Some(3.0 * sum + fac * series / (ave * ave.sqrt()));
            }
        }
        None
    }

    /// Incomplete `Π(n; φ | m)` for `|φ| ≤ π/2` and `1 − n sin²φ > 0`, through
    /// Carlson's forms (DLMF 19.25.14), to a few ulps.  `None` outside that
    /// range (the caller falls back to quadrature).
    fn carlson_pi(n: f64, phi: f64, m: f64) -> Option<f64> {
        if !(n.is_finite() && phi.is_finite() && m.is_finite())
            || phi.abs() > std::f64::consts::FRAC_PI_2
        {
            return None;
        }
        let (s, c) = phi.sin_cos();
        let s2 = s * s;
        let delta2 = 1.0 - m * s2;
        let p = 1.0 - n * s2;
        if delta2 <= 0.0 || p <= 0.0 {
            return None;
        }
        let c2 = (c * c).max(0.0);
        let rf = carlson_rf(c2, delta2, 1.0)?;
        let rj = carlson_rj(c2, delta2, 1.0, p)?;
        Some(s * rf + n / 3.0 * s * s2 * rj)
    }

    /// Incomplete `F(φ | m)` (`second = false`) or `E(φ | m)` (`second = true`)
    /// through Carlson's forms, reducing `φ` to `[−π/2, π/2]` by the
    /// quasi-periodicity `F(φ + nπ) = F(φ) + 2n·K(m)` (and likewise for `E`).
    ///
    /// The adaptive-Simpson quadrature this replaces met only an absolute
    /// tolerance of `1e-11`, so a closed form like `F(1 | 1/4)` was correct to
    /// ten or eleven digits where every other primitive gives fifteen.
    fn carlson_incomplete(phi: f64, m: f64, second: bool) -> Option<f64> {
        if !phi.is_finite() || !m.is_finite() {
            return None;
        }
        let n = (phi / std::f64::consts::PI).round();
        let psi = phi - n * std::f64::consts::PI;
        let (s, c) = psi.sin_cos();
        let delta2 = 1.0 - m * s * s;
        if delta2 <= 0.0 {
            return None;
        }
        let rf = carlson_rf(c * c, delta2, 1.0)?;
        let mut part = s * rf;
        if second {
            part -= m / 3.0 * s * s * s * carlson_rd(c * c, delta2, 1.0)?;
        }
        if n == 0.0 {
            return Some(part);
        }
        if m >= 1.0 {
            return None;
        }
        let complete_rf = carlson_rf(0.0, 1.0 - m, 1.0)?;
        let complete = if second {
            complete_rf - m / 3.0 * carlson_rd(0.0, 1.0 - m, 1.0)?
        } else {
            complete_rf
        };
        Some(2.0 * n * complete + part)
    }

    /// Numeric AGM-based complete elliptic integral of the second kind E(m).
    fn agm_e(m: f64) -> Option<f64> {
        if m >= 1.0 {
            // E(1) = 1 exactly; reject anything beyond.
            if (m - 1.0).abs() < 1e-15 {
                return Some(1.0);
            }
            return None;
        }
        let k = agm_k(m)?;
        let mut a = 1.0_f64;
        let mut b = (1.0 - m).sqrt();
        // E/K = 1 − Σ_{n=0}^∞ 2^(n-1) c_n²  with c_0² = m (Abramowitz & Stegun
        // 17.6).  The n = 0 term contributes 2^(-1)·m = m/2; subsequent terms
        // use c_n = (a_{n-1} − b_{n-1})/2 with weight 2^(n-1) (1, 2, 4, …).
        let mut sum = 0.5 * m;
        let mut weight = 1.0_f64; // 2^(n-1) for n = 1, 2, 3, …
                                  // Iterate until the AGM converges.  We must stop once `c_n` reaches the
                                  // f64 noise floor: otherwise the geometrically growing weight `2^(n-1)`
                                  // amplifies that rounding residue and corrupts the sum.
        for _ in 0..40 {
            let cn = 0.5 * (a - b);
            if cn.abs() <= 1e-15 * a.abs() {
                break;
            }
            let an = 0.5 * (a + b);
            let bn = (a * b).sqrt();
            sum += weight * cn * cn;
            weight *= 2.0;
            a = an;
            b = bn;
        }
        Some(k * (1.0 - sum))
    }

    /// Adaptive Simpson integration of `f` over `[a, b]` to absolute
    /// tolerance `tol`.  Returns `None` if the integrand is non-finite.
    fn adaptive_simpson<F: Fn(f64) -> f64>(f: &F, a: f64, b: f64, tol: f64) -> Option<f64> {
        fn simpson<F: Fn(f64) -> f64>(_f: &F, a: f64, b: f64, fa: f64, fb: f64, fm: f64) -> f64 {
            (b - a) / 6.0 * (fa + 4.0 * fm + fb)
        }
        #[allow(clippy::too_many_arguments)]
        fn recur<F: Fn(f64) -> f64>(
            f: &F,
            a: f64,
            b: f64,
            fa: f64,
            fb: f64,
            fm: f64,
            whole: f64,
            tol: f64,
            depth: u32,
        ) -> Option<f64> {
            let m = 0.5 * (a + b);
            let lm = 0.5 * (a + m);
            let rm = 0.5 * (m + b);
            let flm = f(lm);
            let frm = f(rm);
            if !flm.is_finite() || !frm.is_finite() {
                return None;
            }
            let left = simpson(f, a, m, fa, fm, flm);
            let right = simpson(f, m, b, fm, fb, frm);
            if depth == 0 || (left + right - whole).abs() <= 15.0 * tol {
                return Some(left + right + (left + right - whole) / 15.0);
            }
            let l = recur(f, a, m, fa, fm, flm, left, tol * 0.5, depth - 1)?;
            let r = recur(f, m, b, fm, fb, frm, right, tol * 0.5, depth - 1)?;
            Some(l + r)
        }
        if a == b {
            return Some(0.0);
        }
        let fa = f(a);
        let fb = f(b);
        let m = 0.5 * (a + b);
        let fm = f(m);
        if !fa.is_finite() || !fb.is_finite() || !fm.is_finite() {
            return None;
        }
        let whole = simpson(f, a, b, fa, fb, fm);
        recur(f, a, b, fa, fb, fm, whole, tol, 50)
    }

    /// Check the incomplete-integral integrand is real over `[0, φ]`:
    /// requires `m·sin²θ < 1` for all θ in range.  Since `sin²θ ≤ 1`, the
    /// worst case is where `|sin|` is largest in `[0, φ]`.  We reject when
    /// `m·sin²θ_max ≥ 1`.
    fn incomplete_domain_ok(phi: f64, m: f64) -> bool {
        if m <= 0.0 {
            return true;
        }
        // Largest sin² over [0, φ] (φ may exceed π/2 in either direction).
        let lo = phi.min(0.0);
        let hi = phi.max(0.0);
        let mut max_sin2 = lo.sin().powi(2).max(hi.sin().powi(2));
        // π/2 + kπ inside the interval gives sin² = 1.
        let half_pi = std::f64::consts::FRAC_PI_2;
        let pi = std::f64::consts::PI;
        let kstart = ((lo - half_pi) / pi).ceil() as i64;
        for k in kstart..kstart + 4 {
            let x = half_pi + (k as f64) * pi;
            if x >= lo && x <= hi {
                max_sin2 = 1.0;
                break;
            }
        }
        m * max_sin2 < 1.0
    }

    // ── EllipticK (complete, first kind) ───────────────────────────────────────

    pub struct EllipticKPrimitive;

    impl Primitive for EllipticKPrimitive {
        fn name(&self) -> &'static str {
            "EllipticK"
        }

        fn pretty(&self, args: &[ExprId], pool: &ExprPool) -> String {
            format!("EllipticK({})", pool.display(args[0]))
        }

        fn diff_forward(&self, args: &[ExprId], wrt: ExprId, pool: &ExprPool) -> Option<ExprId> {
            // d/dm K(m) = E(m)/(2m(1−m)) − K(m)/(2m)
            let m = args[0];
            let dm = crate::diff::diff(m, wrt, pool).ok()?.value;
            let e = pool.func("EllipticE", vec![m]);
            let k = pool.func("EllipticK", vec![m]);
            let one_minus_m = pool.add(vec![
                pool.integer(1_i32),
                pool.mul(vec![pool.integer(-1_i32), m]),
            ]);
            let two_m = pool.mul(vec![pool.integer(2_i32), m]);
            let two_m_1mm = pool.mul(vec![pool.integer(2_i32), m, one_minus_m]);
            let term1 = pool.mul(vec![e, pool.pow(two_m_1mm, pool.integer(-1_i32))]);
            let term2 = pool.mul(vec![
                pool.integer(-1_i32),
                k,
                pool.pow(two_m, pool.integer(-1_i32)),
            ]);
            let dkdm = pool.add(vec![term1, term2]);
            Some(pool.mul(vec![dkdm, dm]))
        }

        fn diff_reverse(
            &self,
            args: &[ExprId],
            cotan: ExprId,
            pool: &ExprPool,
        ) -> Option<Vec<ExprId>> {
            let m = args[0];
            let e = pool.func("EllipticE", vec![m]);
            let k = pool.func("EllipticK", vec![m]);
            let one_minus_m = pool.add(vec![
                pool.integer(1_i32),
                pool.mul(vec![pool.integer(-1_i32), m]),
            ]);
            let two_m = pool.mul(vec![pool.integer(2_i32), m]);
            let two_m_1mm = pool.mul(vec![pool.integer(2_i32), m, one_minus_m]);
            let term1 = pool.mul(vec![e, pool.pow(two_m_1mm, pool.integer(-1_i32))]);
            let term2 = pool.mul(vec![
                pool.integer(-1_i32),
                k,
                pool.pow(two_m, pool.integer(-1_i32)),
            ]);
            let dkdm = pool.add(vec![term1, term2]);
            Some(vec![pool.mul(vec![cotan, dkdm])])
        }

        fn numeric_f64(&self, args: &[f64]) -> Option<f64> {
            if args.len() != 1 {
                return None;
            }
            agm_k(args[0])
        }
    }

    // ── EllipticE (complete & incomplete, second kind) ─────────────────────────

    pub struct EllipticEPrimitive;

    impl Primitive for EllipticEPrimitive {
        fn name(&self) -> &'static str {
            "EllipticE"
        }

        fn pretty(&self, args: &[ExprId], pool: &ExprPool) -> String {
            if args.len() == 1 {
                format!("EllipticE({})", pool.display(args[0]))
            } else {
                format!(
                    "EllipticE({}, {})",
                    pool.display(args[0]),
                    pool.display(args[1])
                )
            }
        }

        fn diff_forward(&self, args: &[ExprId], wrt: ExprId, pool: &ExprPool) -> Option<ExprId> {
            if args.len() == 1 {
                // d/dm E(m) = (E(m) − K(m))/(2m)
                let m = args[0];
                let dm = crate::diff::diff(m, wrt, pool).ok()?.value;
                let e = pool.func("EllipticE", vec![m]);
                let k = pool.func("EllipticK", vec![m]);
                let two_m = pool.mul(vec![pool.integer(2_i32), m]);
                let num = pool.add(vec![e, pool.mul(vec![pool.integer(-1_i32), k])]);
                let dedm = pool.mul(vec![num, pool.pow(two_m, pool.integer(-1_i32))]);
                Some(pool.mul(vec![dedm, dm]))
            } else {
                // Incomplete E(φ, m).
                let phi = args[0];
                let m = args[1];
                let dphi = crate::diff::diff(phi, wrt, pool).ok()?.value;
                let dm = crate::diff::diff(m, wrt, pool).ok()?.value;
                // ∂/∂φ E(φ,m) = √(1 − m·sin²φ)
                let delta = elliptic_delta(phi, m, pool);
                let mut terms = vec![pool.mul(vec![delta, dphi])];
                // ∂/∂m E(φ,m) = (E(φ,m) − F(φ,m))/(2m)
                let e = pool.func("EllipticE", vec![phi, m]);
                let f = pool.func("EllipticF", vec![phi, m]);
                let two_m = pool.mul(vec![pool.integer(2_i32), m]);
                let num = pool.add(vec![e, pool.mul(vec![pool.integer(-1_i32), f])]);
                let dedm = pool.mul(vec![num, pool.pow(two_m, pool.integer(-1_i32))]);
                terms.push(pool.mul(vec![dedm, dm]));
                Some(pool.add(terms))
            }
        }

        fn diff_reverse(
            &self,
            args: &[ExprId],
            cotan: ExprId,
            pool: &ExprPool,
        ) -> Option<Vec<ExprId>> {
            if args.len() == 1 {
                let m = args[0];
                let e = pool.func("EllipticE", vec![m]);
                let k = pool.func("EllipticK", vec![m]);
                let two_m = pool.mul(vec![pool.integer(2_i32), m]);
                let num = pool.add(vec![e, pool.mul(vec![pool.integer(-1_i32), k])]);
                let dedm = pool.mul(vec![num, pool.pow(two_m, pool.integer(-1_i32))]);
                Some(vec![pool.mul(vec![cotan, dedm])])
            } else {
                let phi = args[0];
                let m = args[1];
                let delta = elliptic_delta(phi, m, pool);
                let dphi = pool.mul(vec![cotan, delta]);
                let e = pool.func("EllipticE", vec![phi, m]);
                let f = pool.func("EllipticF", vec![phi, m]);
                let two_m = pool.mul(vec![pool.integer(2_i32), m]);
                let num = pool.add(vec![e, pool.mul(vec![pool.integer(-1_i32), f])]);
                let dedm = pool.mul(vec![num, pool.pow(two_m, pool.integer(-1_i32))]);
                Some(vec![dphi, pool.mul(vec![cotan, dedm])])
            }
        }

        fn numeric_f64(&self, args: &[f64]) -> Option<f64> {
            match args.len() {
                1 => agm_e(args[0]),
                2 => {
                    let (phi, m) = (args[0], args[1]);
                    if !incomplete_domain_ok(phi, m) {
                        return None;
                    }
                    carlson_incomplete(phi, m, true).or_else(|| {
                        adaptive_simpson(
                            &|t: f64| (1.0 - m * t.sin().powi(2)).sqrt(),
                            0.0,
                            phi,
                            1e-11,
                        )
                    })
                }
                _ => None,
            }
        }
    }

    // ── EllipticF (incomplete, first kind) ─────────────────────────────────────

    pub struct EllipticFPrimitive;

    impl Primitive for EllipticFPrimitive {
        fn name(&self) -> &'static str {
            "EllipticF"
        }

        fn pretty(&self, args: &[ExprId], pool: &ExprPool) -> String {
            format!(
                "EllipticF({}, {})",
                pool.display(args[0]),
                pool.display(args[1])
            )
        }

        fn diff_forward(&self, args: &[ExprId], wrt: ExprId, pool: &ExprPool) -> Option<ExprId> {
            if args.len() != 2 {
                return None;
            }
            let phi = args[0];
            let m = args[1];
            let dphi = crate::diff::diff(phi, wrt, pool).ok()?.value;
            let dm = crate::diff::diff(m, wrt, pool).ok()?.value;
            // ∂/∂φ F(φ,m) = 1/√(1 − m·sin²φ)
            let delta = elliptic_delta(phi, m, pool);
            let inv_delta = pool.pow(delta, pool.integer(-1_i32));
            let mut terms = vec![pool.mul(vec![inv_delta, dphi])];
            // ∂/∂m F(φ,m) = E(φ,m)/(2m(1−m)) − F(φ,m)/(2m)
            //               − sin(2φ)/(4(1−m)·√(1−m·sin²φ))
            let e = pool.func("EllipticE", vec![phi, m]);
            let f = pool.func("EllipticF", vec![phi, m]);
            let one_minus_m = pool.add(vec![
                pool.integer(1_i32),
                pool.mul(vec![pool.integer(-1_i32), m]),
            ]);
            let two_m = pool.mul(vec![pool.integer(2_i32), m]);
            let two_m_1mm = pool.mul(vec![pool.integer(2_i32), m, one_minus_m]);
            let t1 = pool.mul(vec![e, pool.pow(two_m_1mm, pool.integer(-1_i32))]);
            let t2 = pool.mul(vec![
                pool.integer(-1_i32),
                f,
                pool.pow(two_m, pool.integer(-1_i32)),
            ]);
            let two_phi = pool.mul(vec![pool.integer(2_i32), phi]);
            let sin_2phi = pool.func("sin", vec![two_phi]);
            let four_1mm = pool.mul(vec![pool.integer(4_i32), one_minus_m]);
            let denom = pool.mul(vec![four_1mm, delta]);
            let t3 = pool.mul(vec![
                pool.integer(-1_i32),
                sin_2phi,
                pool.pow(denom, pool.integer(-1_i32)),
            ]);
            let dfdm = pool.add(vec![t1, t2, t3]);
            terms.push(pool.mul(vec![dfdm, dm]));
            Some(pool.add(terms))
        }

        fn diff_reverse(
            &self,
            args: &[ExprId],
            cotan: ExprId,
            pool: &ExprPool,
        ) -> Option<Vec<ExprId>> {
            if args.len() != 2 {
                return None;
            }
            let phi = args[0];
            let m = args[1];
            let delta = elliptic_delta(phi, m, pool);
            let inv_delta = pool.pow(delta, pool.integer(-1_i32));
            let dphi = pool.mul(vec![cotan, inv_delta]);
            let e = pool.func("EllipticE", vec![phi, m]);
            let f = pool.func("EllipticF", vec![phi, m]);
            let one_minus_m = pool.add(vec![
                pool.integer(1_i32),
                pool.mul(vec![pool.integer(-1_i32), m]),
            ]);
            let two_m = pool.mul(vec![pool.integer(2_i32), m]);
            let two_m_1mm = pool.mul(vec![pool.integer(2_i32), m, one_minus_m]);
            let t1 = pool.mul(vec![e, pool.pow(two_m_1mm, pool.integer(-1_i32))]);
            let t2 = pool.mul(vec![
                pool.integer(-1_i32),
                f,
                pool.pow(two_m, pool.integer(-1_i32)),
            ]);
            let two_phi = pool.mul(vec![pool.integer(2_i32), phi]);
            let sin_2phi = pool.func("sin", vec![two_phi]);
            let four_1mm = pool.mul(vec![pool.integer(4_i32), one_minus_m]);
            let denom = pool.mul(vec![four_1mm, delta]);
            let t3 = pool.mul(vec![
                pool.integer(-1_i32),
                sin_2phi,
                pool.pow(denom, pool.integer(-1_i32)),
            ]);
            let dfdm = pool.add(vec![t1, t2, t3]);
            Some(vec![dphi, pool.mul(vec![cotan, dfdm])])
        }

        fn numeric_f64(&self, args: &[f64]) -> Option<f64> {
            if args.len() != 2 {
                return None;
            }
            let (phi, m) = (args[0], args[1]);
            if !incomplete_domain_ok(phi, m) {
                return None;
            }
            carlson_incomplete(phi, m, false).or_else(|| {
                adaptive_simpson(
                    &|t: f64| 1.0 / (1.0 - m * t.sin().powi(2)).sqrt(),
                    0.0,
                    phi,
                    1e-11,
                )
            })
        }
    }

    // ── EllipticPi (incomplete, third kind) ────────────────────────────────────

    /// The three partials `(∂Π/∂φ, ∂Π/∂n, ∂Π/∂m)` of `Π(n, φ, m)`, built as
    /// expressions.  See [`EllipticPiPrimitive::diff_forward`] for the
    /// formulas and their sources.
    fn elliptic_pi_partials(
        n: ExprId,
        phi: ExprId,
        m: ExprId,
        pool: &ExprPool,
    ) -> (ExprId, ExprId, ExprId) {
        let one = pool.integer(1_i32);
        let neg_one = pool.integer(-1_i32);
        let two = pool.integer(2_i32);

        let sin_phi = pool.func("sin", vec![phi]);
        let sin2 = pool.pow(sin_phi, two);
        let one_minus_n_sin2 = pool.add(vec![one, pool.mul(vec![neg_one, n, sin2])]);
        let delta = elliptic_delta(phi, m, pool);
        let sin_2phi = pool.func("sin", vec![pool.mul(vec![two, phi])]);

        let e = pool.func("EllipticE", vec![phi, m]);
        let f = pool.func("EllipticF", vec![phi, m]);
        let pi3 = pool.func("EllipticPi", vec![n, phi, m]);

        let one_minus_m = pool.add(vec![one, pool.mul(vec![neg_one, m])]);
        let m_minus_n = pool.add(vec![m, pool.mul(vec![neg_one, n])]);
        let n_minus_1 = pool.add(vec![n, neg_one]);
        let inv_n = pool.pow(n, neg_one);

        // ∂/∂φ = 1/((1 − n sin²φ)·Δ)
        let d_phi = pool.pow(pool.mul(vec![one_minus_n_sin2, delta]), neg_one);

        // ∂/∂n = [E + ((m−n)/n)F + ((n²−m)/n)Π − n·Δ·sin2φ/(2(1−n sin²φ))]
        //        / (2(n−1)(m−n))
        let n2_minus_m = pool.add(vec![pool.pow(n, two), pool.mul(vec![neg_one, m])]);
        let algebraic_n = pool.mul(vec![
            neg_one,
            n,
            delta,
            sin_2phi,
            pool.pow(pool.mul(vec![two, one_minus_n_sin2]), neg_one),
        ]);
        let num_n = pool.add(vec![
            e,
            pool.mul(vec![m_minus_n, inv_n, f]),
            pool.mul(vec![n2_minus_m, inv_n, pi3]),
            algebraic_n,
        ]);
        let d_n = pool.mul(vec![
            num_n,
            pool.pow(pool.mul(vec![two, n_minus_1, m_minus_n]), neg_one),
        ]);

        // ∂/∂m = [E − (1−m)Π − m·sin2φ/(2Δ)] / (2(1−m)(m−n))
        let algebraic_m = pool.mul(vec![
            neg_one,
            m,
            sin_2phi,
            pool.pow(pool.mul(vec![two, delta]), neg_one),
        ]);
        let num_m = pool.add(vec![
            e,
            pool.mul(vec![neg_one, one_minus_m, pi3]),
            algebraic_m,
        ]);
        let d_m = pool.mul(vec![
            num_m,
            pool.pow(pool.mul(vec![two, one_minus_m, m_minus_n]), neg_one),
        ]);

        (d_phi, d_n, d_m)
    }

    pub struct EllipticPiPrimitive;

    impl Primitive for EllipticPiPrimitive {
        fn name(&self) -> &'static str {
            "EllipticPi"
        }

        fn pretty(&self, args: &[ExprId], pool: &ExprPool) -> String {
            format!(
                "EllipticPi({}, {}, {})",
                pool.display(args[0]),
                pool.display(args[1]),
                pool.display(args[2])
            )
        }

        /// All three partials, matching what `EllipticF`/`EllipticE` already
        /// do (they differentiate w.r.t. *both* of their arguments and sum the
        /// chain-rule contributions; nothing is declined).
        ///
        /// Before 3.10.0 only `∂/∂φ` was implemented and the whole rule bailed
        /// out with `None` the moment `n` or `m` depended on the
        /// differentiation variable — so `diff(EllipticPi(n(x), φ, m), x)`
        /// failed with `E-DIFF-001`, which is what made antiderivatives
        /// carrying `Π` unverifiable.
        ///
        /// With `Δ = √(1 − m·sin²φ)`, in the *parameter* convention `m = k²`
        /// this crate uses throughout:
        ///
        /// ```text
        /// ∂Π/∂φ = 1/((1 − n·sin²φ)·Δ)
        ///
        /// ∂Π/∂n = [ E(φ,m) + ((m−n)/n)·F(φ,m) + ((n²−m)/n)·Π(n,φ,m)
        ///           − n·Δ·sin(2φ)/(2(1 − n·sin²φ)) ] / (2(n−1)(m−n))
        ///
        /// ∂Π/∂m = [ E(φ,m) − (1−m)·Π(n,φ,m) − m·sin(2φ)/(2Δ) ]
        ///         / (2(1−m)(m−n))
        /// ```
        ///
        /// The `∂/∂m` line is DLMF 19.4.7 (`∂Π/∂k`) rewritten with
        /// `∂/∂m = (1/2k)·∂/∂k`; the `∂/∂n` line is the classical reduction
        /// (Byrd & Friedman 710; Gradshteyn–Ryzhik 8.123).  Both were checked
        /// against central differences of the quadrature evaluator at six
        /// `(n, φ, m)` points before being written down — see
        /// `elliptic_pi_partials_match_finite_differences`.
        ///
        /// The denominators vanish at `n = 0`, `n = 1`, `n = m` and `m = 1`,
        /// which are genuine coincidences of the reduction, not of `Π`.  They
        /// are left in the expression rather than special-cased: `EllipticF`'s
        /// `∂/∂m` already carries a `1/(2m)` for the same reason, and folding
        /// them here would be a simplification decision, not a differentiation
        /// one.
        fn diff_forward(&self, args: &[ExprId], wrt: ExprId, pool: &ExprPool) -> Option<ExprId> {
            if args.len() != 3 {
                return None;
            }
            let n = args[0];
            let phi = args[1];
            let m = args[2];
            let dn = crate::diff::diff(n, wrt, pool).ok()?.value;
            let dphi = crate::diff::diff(phi, wrt, pool).ok()?.value;
            let dm = crate::diff::diff(m, wrt, pool).ok()?.value;
            let (p_phi, p_n, p_m) = elliptic_pi_partials(n, phi, m, pool);
            Some(pool.add(vec![
                pool.mul(vec![p_phi, dphi]),
                pool.mul(vec![p_n, dn]),
                pool.mul(vec![p_m, dm]),
            ]))
        }

        fn diff_reverse(
            &self,
            args: &[ExprId],
            cotan: ExprId,
            pool: &ExprPool,
        ) -> Option<Vec<ExprId>> {
            if args.len() != 3 {
                return None;
            }
            let (p_phi, p_n, p_m) = elliptic_pi_partials(args[0], args[1], args[2], pool);
            Some(vec![
                pool.mul(vec![cotan, p_n]),
                pool.mul(vec![cotan, p_phi]),
                pool.mul(vec![cotan, p_m]),
            ])
        }

        fn numeric_f64(&self, args: &[f64]) -> Option<f64> {
            if args.len() != 3 {
                return None;
            }
            let (n, phi, m) = (args[0], args[1], args[2]);
            if !incomplete_domain_ok(phi, m) {
                return None;
            }
            if let Some(v) = carlson_pi(n, phi, m) {
                return Some(v);
            }
            adaptive_simpson(
                &|t: f64| {
                    let s2 = t.sin().powi(2);
                    let pole = 1.0 - n * s2;
                    if pole == 0.0 {
                        return f64::NAN;
                    }
                    1.0 / (pole * (1.0 - m * s2).sqrt())
                },
                0.0,
                phi,
                1e-11,
            )
        }
    }

    // ── abs ──────────────────────────────────────────────────────────────────

    pub struct AbsPrimitive;

    impl Primitive for AbsPrimitive {
        fn name(&self) -> &'static str {
            "abs"
        }

        fn pretty(&self, args: &[ExprId], pool: &ExprPool) -> String {
            format!("|{}|", pool.display(args[0]))
        }

        fn numeric_f64(&self, args: &[f64]) -> Option<f64> {
            Some(unary_f64(args)?.abs())
        }

        fn numeric_ball(&self, args: &[ArbBall]) -> Option<ArbBall> {
            Some(unary(args)?.abs_ball())
        }
    }

    // ── sign ─────────────────────────────────────────────────────────────────

    pub struct SignPrimitive;

    impl Primitive for SignPrimitive {
        fn name(&self) -> &'static str {
            "sign"
        }

        fn pretty(&self, args: &[ExprId], pool: &ExprPool) -> String {
            format!("sign({})", pool.display(args[0]))
        }

        fn numeric_f64(&self, args: &[f64]) -> Option<f64> {
            let x = unary_f64(args)?;
            Some(if x > 0.0 {
                1.0
            } else if x < 0.0 {
                -1.0
            } else {
                0.0
            })
        }

        /// Exact `±1` for a ball that excludes `0`; `None` (no enclosure) for
        /// one that straddles it.  `d/dx log|a| = sign(a)·a′/|a|` is what makes
        /// this reachable.
        fn numeric_ball(&self, args: &[ArbBall]) -> Option<ArbBall> {
            let x = unary(args)?;
            if x.lo() > 0 {
                Some(ArbBall::from_f64(1.0, x.prec))
            } else if x.hi() < 0 {
                Some(ArbBall::from_f64(-1.0, x.prec))
            } else {
                None
            }
        }
    }

    // ── Heaviside (unit step) ──────────────────────────────────────────────────

    /// The Heaviside unit-step function `θ(x)`: `0` for `x < 0`, `1` for `x > 0`.
    ///
    /// The value at `x = 0` is left unspecified (the half-maximum convention
    /// `θ(0) = 1/2` is used for numeric evaluation).  Its distributional
    /// derivative is the [`DiracDeltaPrimitive`].  Registered so the Laplace
    /// transform can recognise shifted steps `θ(t − a)`.
    pub struct HeavisidePrimitive;

    impl Primitive for HeavisidePrimitive {
        fn name(&self) -> &'static str {
            "heaviside"
        }

        fn pretty(&self, args: &[ExprId], pool: &ExprPool) -> String {
            format!("θ({})", pool.display(args[0]))
        }

        fn diff_forward(&self, args: &[ExprId], wrt: ExprId, pool: &ExprPool) -> Option<ExprId> {
            // d/dx θ(g(x)) = δ(g(x))·g'(x)  (distributional derivative).
            let g = args[0];
            let dg = crate::diff::diff(g, wrt, pool).ok()?.value;
            let delta = pool.func("diracdelta", vec![g]);
            Some(pool.mul(vec![delta, dg]))
        }

        fn diff_reverse(
            &self,
            args: &[ExprId],
            cotan: ExprId,
            pool: &ExprPool,
        ) -> Option<Vec<ExprId>> {
            let delta = pool.func("diracdelta", vec![args[0]]);
            Some(vec![pool.mul(vec![cotan, delta])])
        }

        fn numeric_f64(&self, args: &[f64]) -> Option<f64> {
            let x = unary_f64(args)?;
            Some(if x > 0.0 {
                1.0
            } else if x < 0.0 {
                0.0
            } else {
                0.5
            })
        }
    }

    // ── Dirac delta ─────────────────────────────────────────────────────────────

    /// The Dirac delta distribution `δ(x)`: the distributional derivative of the
    /// [`HeavisidePrimitive`], with `∫ δ = 1`.  Not a classical function; numeric
    /// evaluation is intentionally unimplemented.  Registered as a symbol so the
    /// Laplace transform can map `δ(t − a) ↦ e^{−as}`.
    pub struct DiracDeltaPrimitive;

    impl Primitive for DiracDeltaPrimitive {
        fn name(&self) -> &'static str {
            "diracdelta"
        }

        fn pretty(&self, args: &[ExprId], pool: &ExprPool) -> String {
            format!("δ({})", pool.display(args[0]))
        }
    }

    // ── floor ────────────────────────────────────────────────────────────────

    pub struct FloorPrimitive;

    impl Primitive for FloorPrimitive {
        fn name(&self) -> &'static str {
            "floor"
        }

        fn pretty(&self, args: &[ExprId], pool: &ExprPool) -> String {
            format!("floor({})", pool.display(args[0]))
        }

        fn numeric_f64(&self, args: &[f64]) -> Option<f64> {
            Some(unary_f64(args)?.floor())
        }

        fn numeric_ball(&self, args: &[ArbBall]) -> Option<ArbBall> {
            Some(unary(args)?.floor_ball())
        }
    }

    // ── ceil ─────────────────────────────────────────────────────────────────

    pub struct CeilPrimitive;

    impl Primitive for CeilPrimitive {
        fn name(&self) -> &'static str {
            "ceil"
        }

        fn pretty(&self, args: &[ExprId], pool: &ExprPool) -> String {
            format!("ceil({})", pool.display(args[0]))
        }

        fn numeric_f64(&self, args: &[f64]) -> Option<f64> {
            Some(unary_f64(args)?.ceil())
        }

        fn numeric_ball(&self, args: &[ArbBall]) -> Option<ArbBall> {
            Some(unary(args)?.ceil_ball())
        }
    }

    // ── round ────────────────────────────────────────────────────────────────

    pub struct RoundPrimitive;

    impl Primitive for RoundPrimitive {
        fn name(&self) -> &'static str {
            "round"
        }

        fn pretty(&self, args: &[ExprId], pool: &ExprPool) -> String {
            format!("round({})", pool.display(args[0]))
        }

        fn numeric_f64(&self, args: &[f64]) -> Option<f64> {
            Some(unary_f64(args)?.round())
        }
    }

    // ── atan2 ────────────────────────────────────────────────────────────────

    pub struct Atan2Primitive;

    impl Primitive for Atan2Primitive {
        fn name(&self) -> &'static str {
            "atan2"
        }

        fn pretty(&self, args: &[ExprId], pool: &ExprPool) -> String {
            format!(
                "atan2({}, {})",
                pool.display(args[0]),
                pool.display(args[1])
            )
        }

        fn numeric_f64(&self, args: &[f64]) -> Option<f64> {
            if args.len() == 2 {
                Some(args[0].atan2(args[1]))
            } else {
                None
            }
        }

        fn diff_forward(&self, args: &[ExprId], wrt: ExprId, pool: &ExprPool) -> Option<ExprId> {
            // d/dt atan2(y, x) = (x·y' − y·x') / (x² + y²)
            if args.len() != 2 {
                return None;
            }
            let y = args[0];
            let x = args[1];
            let dy = crate::diff::diff(y, wrt, pool).ok()?.value;
            let dx = crate::diff::diff(x, wrt, pool).ok()?.value;

            let neg_one = pool.integer(-1_i32);
            let neg_dx = pool.mul(vec![neg_one, dx]);

            let x_dy = pool.mul(vec![x, dy]);
            let y_dx = pool.mul(vec![y, neg_dx]);
            let numerator = pool.add(vec![x_dy, y_dx]);

            let two = pool.integer(2_i32);
            let x2 = pool.pow(x, two);
            let y2 = pool.pow(y, two);
            let denominator = pool.add(vec![x2, y2]);

            Some(pool.mul(vec![numerator, pool.pow(denominator, neg_one)]))
        }

        /// `∂atan2(y, x)/∂y = x/(x²+y²)`, `∂atan2(y, x)/∂x = −y/(x²+y²)`.
        fn diff_reverse(
            &self,
            args: &[ExprId],
            cotan: ExprId,
            pool: &ExprPool,
        ) -> Option<Vec<ExprId>> {
            if args.len() != 2 {
                return None;
            }
            let (y, x) = (args[0], args[1]);
            let two = pool.integer(2_i32);
            let neg_one = pool.integer(-1_i32);
            let r2 = pool.add(vec![pool.pow(x, two), pool.pow(y, two)]);
            let inv_r2 = pool.pow(r2, neg_one);
            Some(vec![
                pool.mul(vec![cotan, x, inv_r2]),
                pool.mul(vec![cotan, neg_one, y, inv_r2]),
            ])
        }

        // NOTE: no `lean_theorem` override — see the `tan` primitive above
        // for why (generic `diff_primitive_registry` rule, never certified).
    }

    // ── lambert_w ────────────────────────────────────────────────────────────

    pub struct LambertWPrimitive;

    impl Primitive for LambertWPrimitive {
        fn name(&self) -> &'static str {
            "lambert_w"
        }

        fn pretty(&self, args: &[ExprId], pool: &ExprPool) -> String {
            format!("W({})", pool.display(args[0]))
        }

        fn simplify(&self, args: &[ExprId], pool: &ExprPool) -> Option<ExprId> {
            let x = args[0];
            if matches!(pool.get(x), ExprData::Integer(n) if n.0.is_zero()) {
                return Some(pool.integer(0_i32));
            }
            if is_neg_inv_e_literal(x, pool) {
                return Some(pool.integer(-1_i32));
            }
            None
        }

        fn diff_forward(&self, args: &[ExprId], wrt: ExprId, pool: &ExprPool) -> Option<ExprId> {
            let x = args[0];
            let dx = crate::diff::diff(x, wrt, pool).ok()?.value;
            let w = pool.func("lambert_w", vec![x]);
            let denom = pool.mul(vec![x, pool.add(vec![pool.integer(1_i32), w])]);
            Some(pool.mul(vec![w, pool.pow(denom, pool.integer(-1_i32)), dx]))
        }

        fn diff_reverse(
            &self,
            args: &[ExprId],
            cotan: ExprId,
            pool: &ExprPool,
        ) -> Option<Vec<ExprId>> {
            let x = args[0];
            let w = pool.func("lambert_w", vec![x]);
            let denom = pool.mul(vec![x, pool.add(vec![pool.integer(1_i32), w])]);
            Some(vec![pool.mul(vec![
                cotan,
                w,
                pool.pow(denom, pool.integer(-1_i32)),
            ])])
        }

        fn numeric_f64(&self, args: &[f64]) -> Option<f64> {
            if args.len() == 1 {
                crate::special::lambert_w0(args[0])
            } else {
                None
            }
        }

        fn numeric_ball(&self, args: &[ArbBall]) -> Option<ArbBall> {
            unary(args)?.lambert_w0()
        }
    }

    // ── lambert_wm1 ──────────────────────────────────────────────────────────

    /// The lower real branch `W₋₁` of Lambert W, real on `[−1/e, 0)`.
    ///
    /// Together with `lambert_w` (`W₀`) it covers every real solution of
    /// `w·eʷ = x`: two for `−1/e < x < 0`, one (`−1`) at `x = −1/e`.
    pub struct LambertWm1Primitive;

    impl Primitive for LambertWm1Primitive {
        fn name(&self) -> &'static str {
            "lambert_wm1"
        }

        fn pretty(&self, args: &[ExprId], pool: &ExprPool) -> String {
            format!("W₋₁({})", pool.display(args[0]))
        }

        /// `W₋₁(a·eᵃ) = a` for rational `a ≤ −1` (so `W₋₁(−1/e) = −1`,
        /// `W₋₁(−2e⁻²) = −2`) and `W₋₁(−log(2)/2) = −2·log 2`.
        fn simplify(&self, args: &[ExprId], pool: &ExprPool) -> Option<ExprId> {
            let [x] = args else {
                return None;
            };
            if is_neg_inv_e_literal(*x, pool) {
                return Some(pool.integer(-1_i32));
            }
            lambert_wm1_special_value(*x, pool)
        }

        fn diff_forward(&self, args: &[ExprId], wrt: ExprId, pool: &ExprPool) -> Option<ExprId> {
            let x = args[0];
            let dx = crate::diff::diff(x, wrt, pool).ok()?.value;
            let w = pool.func("lambert_wm1", vec![x]);
            let denom = pool.mul(vec![x, pool.add(vec![pool.integer(1_i32), w])]);
            Some(pool.mul(vec![w, pool.pow(denom, pool.integer(-1_i32)), dx]))
        }

        fn diff_reverse(
            &self,
            args: &[ExprId],
            cotan: ExprId,
            pool: &ExprPool,
        ) -> Option<Vec<ExprId>> {
            let x = args[0];
            let w = pool.func("lambert_wm1", vec![x]);
            let denom = pool.mul(vec![x, pool.add(vec![pool.integer(1_i32), w])]);
            Some(vec![pool.mul(vec![
                cotan,
                w,
                pool.pow(denom, pool.integer(-1_i32)),
            ])])
        }

        fn numeric_f64(&self, args: &[f64]) -> Option<f64> {
            crate::special::lambert_wm1(unary_f64(args)?)
        }

        fn numeric_ball(&self, args: &[ArbBall]) -> Option<ArbBall> {
            unary(args)?.lambert_wm1()
        }
    }

    /// `a` when `x` is `a·exp(a)` with rational `a ≤ −1`; `−2·log 2` when `x`
    /// is `−log(2)/2`.
    fn lambert_wm1_special_value(x: ExprId, pool: &ExprPool) -> Option<ExprId> {
        let ExprData::Mul(factors) = pool.get(x) else {
            return None;
        };
        let [c, f] = factors.as_slice() else {
            return None;
        };
        let rat = |e: ExprId| -> Option<rug::Rational> {
            match pool.get(e) {
                ExprData::Integer(n) => Some(rug::Rational::from(n.0.clone())),
                ExprData::Rational(r) => Some(r.0.clone()),
                _ => None,
            }
        };
        let (c, f) = if rat(*c).is_some() {
            (*c, *f)
        } else {
            (*f, *c)
        };
        let a = rat(c)?;
        match pool.get(f) {
            ExprData::Func { name, args } if name == "exp" && args.len() == 1 => {
                if rat(args[0])? == a && a <= -1 {
                    return Some(c);
                }
                None
            }
            ExprData::Func { name, args }
                if name == "log"
                    && args.len() == 1
                    && a == rug::Rational::from((-1, 2))
                    && matches!(pool.get(args[0]), ExprData::Integer(n) if n.0 == 2) =>
            {
                Some(pool.mul(vec![pool.integer(-2_i32), f]))
            }
            _ => None,
        }
    }

    // ── digamma ──────────────────────────────────────────────────────────────

    pub struct DigammaPrimitive;

    impl Primitive for DigammaPrimitive {
        fn name(&self) -> &'static str {
            "digamma"
        }

        fn pretty(&self, args: &[ExprId], pool: &ExprPool) -> String {
            format!("ψ({})", pool.display(args[0]))
        }

        /// Exact values: `ψ(n) = H_{n−1} − γ`, `ψ(½) = −γ − 2 log 2`, and
        /// Gauss's values at thirds, quarters and sixths, shifted by any
        /// integer — with `γ` the named constant `EulerGamma`, never a float
        /// (see `crate::specfun::gamma`).
        fn simplify(&self, args: &[ExprId], pool: &ExprPool) -> Option<ExprId> {
            match args {
                [x] => crate::specfun::gamma::digamma_value(*x, pool),
                _ => None,
            }
        }

        /// `d/dx ψ(x) = ψ₁(x)`, the trigamma function.
        ///
        /// Before 3.10.0 this was `None`, which made every antiderivative
        /// containing `ψ` unverifiable: the gate checks `d/dx F = f`, and it
        /// cannot check what it cannot differentiate.
        fn diff_forward(&self, args: &[ExprId], wrt: ExprId, pool: &ExprPool) -> Option<ExprId> {
            if args.len() != 1 {
                return None;
            }
            let x = args[0];
            let dx = crate::diff::diff(x, wrt, pool).ok()?.value;
            let psi1 = pool.func("trigamma", vec![x]);
            Some(pool.mul(vec![psi1, dx]))
        }

        fn diff_reverse(
            &self,
            args: &[ExprId],
            cotan: ExprId,
            pool: &ExprPool,
        ) -> Option<Vec<ExprId>> {
            if args.len() != 1 {
                return None;
            }
            let psi1 = pool.func("trigamma", vec![args[0]]);
            Some(vec![pool.mul(vec![cotan, psi1])])
        }

        fn numeric_f64(&self, args: &[f64]) -> Option<f64> {
            if args.len() == 1 {
                crate::special::digamma(args[0])
            } else {
                None
            }
        }

        fn numeric_ball(&self, args: &[ArbBall]) -> Option<ArbBall> {
            unary(args)?.digamma()
        }
    }

    // ── trigamma ─────────────────────────────────────────────────────────────

    /// `ψ₁(x) = ψ′(x) = Σ_{k≥0} (x+k)⁻²`.
    ///
    /// The ladder `ψ₁′ = ψ₂`, `ψ₂′ = ψ₃`, … closes on the binary
    /// `polygamma(n, x)` (G11c, `crate::specfun::gamma`): this primitive
    /// differentiates to `polygamma(2, x)`, which differentiates to
    /// `polygamma(3, x)`, and so on. Its `∂/∂n` has no closed form and
    /// declines.
    pub struct TrigammaPrimitive;

    impl Primitive for TrigammaPrimitive {
        fn name(&self) -> &'static str {
            "trigamma"
        }

        fn pretty(&self, args: &[ExprId], pool: &ExprPool) -> String {
            format!("ψ₁({})", pool.display(args[0]))
        }

        /// Exact values: `ψ₁(n) = π²/6 − Σ_{k<n} 1/k²`, `ψ₁(½) = π²/2`,
        /// `ψ₁(¼) = π² + 8·Catalan`, shifted by any integer.
        fn simplify(&self, args: &[ExprId], pool: &ExprPool) -> Option<ExprId> {
            match args {
                [x] => crate::specfun::gamma::polygamma_value(1, *x, pool),
                _ => None,
            }
        }

        /// `d/dx ψ₁(x) = ψ₂(x) = polygamma(2, x)`.
        fn diff_forward(&self, args: &[ExprId], wrt: ExprId, pool: &ExprPool) -> Option<ExprId> {
            let [x] = args else { return None };
            let dx = crate::diff::diff(*x, wrt, pool).ok()?.value;
            let psi2 = crate::specfun::gamma::polygamma_node(2, *x, pool);
            Some(pool.mul(vec![psi2, dx]))
        }

        fn diff_reverse(
            &self,
            args: &[ExprId],
            cotan: ExprId,
            pool: &ExprPool,
        ) -> Option<Vec<ExprId>> {
            let [x] = args else { return None };
            let psi2 = crate::specfun::gamma::polygamma_node(2, *x, pool);
            Some(vec![pool.mul(vec![cotan, psi2])])
        }

        fn numeric_f64(&self, args: &[f64]) -> Option<f64> {
            match args {
                [x] => crate::special::trigamma_f64(*x),
                _ => None,
            }
        }

        fn numeric_ball(&self, args: &[ArbBall]) -> Option<ArbBall> {
            unary(args)?.trigamma()
        }
    }

    // ── bessel_j0 / bessel_j1 ────────────────────────────────────────────────

    pub struct BesselJ0Primitive;

    impl Primitive for BesselJ0Primitive {
        fn name(&self) -> &'static str {
            "bessel_j0"
        }

        fn pretty(&self, args: &[ExprId], pool: &ExprPool) -> String {
            format!("J₀({})", pool.display(args[0]))
        }

        /// `J₀(0) = 1`, `J₁(0) = 0` and parity (`J₀` even, `J₁` odd).
        fn simplify(&self, args: &[ExprId], pool: &ExprPool) -> Option<ExprId> {
            match args {
                [x] => crate::specfun::primitives::j01_canonical("bessel_j0", *x, pool),
                _ => None,
            }
        }

        fn diff_forward(&self, args: &[ExprId], wrt: ExprId, pool: &ExprPool) -> Option<ExprId> {
            let x = args[0];
            let dx = crate::diff::diff(x, wrt, pool).ok()?.value;
            let j1 = pool.func("bessel_j1", vec![x]);
            Some(pool.mul(vec![pool.integer(-1_i32), j1, dx]))
        }

        fn diff_reverse(
            &self,
            args: &[ExprId],
            cotan: ExprId,
            pool: &ExprPool,
        ) -> Option<Vec<ExprId>> {
            let x = args[0];
            let j1 = pool.func("bessel_j1", vec![x]);
            Some(vec![pool.mul(vec![pool.integer(-1_i32), cotan, j1])])
        }

        fn numeric_f64(&self, args: &[f64]) -> Option<f64> {
            if args.len() == 1 {
                Some(crate::special::bessel_j0(args[0]))
            } else {
                None
            }
        }

        fn numeric_ball(&self, args: &[ArbBall]) -> Option<ArbBall> {
            Some(unary(args)?.bessel_jn(0))
        }
    }

    pub struct BesselJ1Primitive;

    impl Primitive for BesselJ1Primitive {
        fn name(&self) -> &'static str {
            "bessel_j1"
        }

        fn pretty(&self, args: &[ExprId], pool: &ExprPool) -> String {
            format!("J₁({})", pool.display(args[0]))
        }

        /// `J₀(0) = 1`, `J₁(0) = 0` and parity (`J₀` even, `J₁` odd).
        fn simplify(&self, args: &[ExprId], pool: &ExprPool) -> Option<ExprId> {
            match args {
                [x] => crate::specfun::primitives::j01_canonical("bessel_j1", *x, pool),
                _ => None,
            }
        }

        fn diff_forward(&self, args: &[ExprId], wrt: ExprId, pool: &ExprPool) -> Option<ExprId> {
            let x = args[0];
            let dx = crate::diff::diff(x, wrt, pool).ok()?.value;
            let j0 = pool.func("bessel_j0", vec![x]);
            let j1 = pool.func("bessel_j1", vec![x]);
            let quot = pool.mul(vec![j1, pool.pow(x, pool.integer(-1_i32))]);
            let deriv = pool.add(vec![j0, pool.mul(vec![pool.integer(-1_i32), quot])]);
            Some(pool.mul(vec![deriv, dx]))
        }

        fn diff_reverse(
            &self,
            args: &[ExprId],
            cotan: ExprId,
            pool: &ExprPool,
        ) -> Option<Vec<ExprId>> {
            let x = args[0];
            let j0 = pool.func("bessel_j0", vec![x]);
            let j1 = pool.func("bessel_j1", vec![x]);
            let quot = pool.mul(vec![j1, pool.pow(x, pool.integer(-1_i32))]);
            let local = pool.add(vec![j0, pool.mul(vec![pool.integer(-1_i32), quot])]);
            Some(vec![pool.mul(vec![cotan, local])])
        }

        fn numeric_f64(&self, args: &[f64]) -> Option<f64> {
            if args.len() == 1 {
                Some(crate::special::bessel_j1(args[0]))
            } else {
                None
            }
        }

        fn numeric_ball(&self, args: &[ArbBall]) -> Option<ArbBall> {
            Some(unary(args)?.bessel_jn(1))
        }
    }

    fn is_neg_inv_e_literal(arg: ExprId, pool: &ExprPool) -> bool {
        match pool.get(arg) {
            ExprData::Float(f) => (f.inner.to_f64() * std::f64::consts::E + 1.0).abs() < 1e-14,
            _ => false,
        }
    }

    // ── gamma ────────────────────────────────────────────────────────────────

    pub struct GammaPrimitive;

    impl Primitive for GammaPrimitive {
        fn name(&self) -> &'static str {
            "gamma"
        }

        fn pretty(&self, args: &[ExprId], pool: &ExprPool) -> String {
            format!("Γ({})", pool.display(args[0]))
        }

        /// `Γ(n) = (n−1)!` at a positive integer and `Γ(m+½) = r·√π` at a
        /// half-integer (see `crate::specfun::gamma`).
        fn simplify(&self, args: &[ExprId], pool: &ExprPool) -> Option<ExprId> {
            match args {
                [x] => crate::specfun::gamma::gamma_value(*x, pool),
                _ => None,
            }
        }

        /// `d/dx Γ(x) = Γ(x)·ψ(x)`.
        ///
        /// The defining identity of the digamma function
        /// (`ψ = Γ′/Γ`, DLMF 5.2.2), so this is exact wherever `Γ` is finite,
        /// which is everywhere off the non-positive integers — the same set
        /// where `ψ` itself is finite, so the product never hides a pole the
        /// factors do not already have.
        ///
        /// Before 3.10.0 `Γ` had no derivative at all and the verification
        /// gate could not check any antiderivative containing it.
        fn diff_forward(&self, args: &[ExprId], wrt: ExprId, pool: &ExprPool) -> Option<ExprId> {
            if args.len() != 1 {
                return None;
            }
            let x = args[0];
            let dx = crate::diff::diff(x, wrt, pool).ok()?.value;
            let g = pool.func("gamma", vec![x]);
            let psi = pool.func("digamma", vec![x]);
            Some(pool.mul(vec![g, psi, dx]))
        }

        fn diff_reverse(
            &self,
            args: &[ExprId],
            cotan: ExprId,
            pool: &ExprPool,
        ) -> Option<Vec<ExprId>> {
            if args.len() != 1 {
                return None;
            }
            let g = pool.func("gamma", vec![args[0]]);
            let psi = pool.func("digamma", vec![args[0]]);
            Some(vec![pool.mul(vec![cotan, g, psi])])
        }

        fn numeric_f64(&self, args: &[f64]) -> Option<f64> {
            Some(libm_gamma(unary_f64(args)?))
        }

        /// Only for `x > 0`: the enclosure rests on `Γ` being convex there
        /// (see [`ArbBall::gamma`]), and the reflection formula that would
        /// carry it between the poles on the negative axis is not written.
        fn numeric_ball(&self, args: &[ArbBall]) -> Option<ArbBall> {
            unary(args)?.gamma()
        }

        // NOTE: no `lean_theorem` override.  As of 3.10.0 `gamma` *is* wired
        // into `diff::diff` (`Γ′ = Γ·ψ`, above), but the derivative step is
        // recorded under the generic `diff_primitive_registry` rule name that
        // `lean::diff_rule_to_tactic` never maps to a tactic, so no
        // certificate is emitted and claiming one here would be a false
        // promise in `capabilities()["primitives"]`.
    }

    // ── min ──────────────────────────────────────────────────────────────────

    pub struct MinPrimitive;

    impl Primitive for MinPrimitive {
        fn name(&self) -> &'static str {
            "min"
        }

        fn pretty(&self, args: &[ExprId], pool: &ExprPool) -> String {
            format!("min({}, {})", pool.display(args[0]), pool.display(args[1]))
        }

        fn numeric_f64(&self, args: &[f64]) -> Option<f64> {
            if args.len() == 2 {
                Some(args[0].min(args[1]))
            } else {
                None
            }
        }
    }

    // ── max ──────────────────────────────────────────────────────────────────

    pub struct MaxPrimitive;

    impl Primitive for MaxPrimitive {
        fn name(&self) -> &'static str {
            "max"
        }

        fn pretty(&self, args: &[ExprId], pool: &ExprPool) -> String {
            format!("max({}, {})", pool.display(args[0]), pool.display(args[1]))
        }

        fn numeric_f64(&self, args: &[f64]) -> Option<f64> {
            if args.len() == 2 {
                Some(args[0].max(args[1]))
            } else {
                None
            }
        }
    }

    // ---------------------------------------------------------------------------
    // Helper: Lanczos approximation for Γ(x), x ∈ ℝ.  Accurate to ~15 digits.
    // Coefficients from Cephes (g = 7, n = 9).
    // ---------------------------------------------------------------------------

    fn libm_gamma(x: f64) -> f64 {
        const G: f64 = 7.0;
        const P: [f64; 9] = [
            0.999_999_999_999_809_9,
            676.520_368_121_885_1,
            -1_259.139_216_722_402_8,
            771.323_428_777_653_1,
            -176.615_029_162_140_6,
            12.507_343_278_686_905,
            -0.138_571_095_265_720_12,
            9.984_369_578_019_572e-6,
            1.505_632_735_149_311_6e-7,
        ];
        // Γ has a simple pole at 0 and at every negative integer, so there is
        // no value to return there.  The reflection formula below cannot see
        // that on its own: `sin(π·x)` is computed from `x` *after* rounding π,
        // so `sin(π · -2.0)` is `2.45e-16` rather than `0` and the quotient
        // came back as a clean, finite, confidently wrong `6.4e15`.  Only
        // `Γ(0)` happened to land on an exact zero and error out.
        //
        // `∞` is the same answer the reflection formula already produced at
        // `x = 0` (`π/(0·Γ(1))`), and `eval_f64` rejects any non-finite result
        // with `E-EVAL-009` — the code `eval_expr(0^-1)` raises — so the pole
        // is reported through the channel callers already handle.  `∞` rather
        // than `NaN` because `1/Γ` is *entire* with a zero at each pole, so
        // `Γ(0)^-1 = 0` is the right value and is what `product_definite`'s
        // Γ-quotient form relies on for `Π_{k=0}^{5} k = 0`.  The pole is not
        // signed — the residues alternate — but no sign is ever consumed: any
        // arithmetic on the value other than taking its reciprocal yields a
        // non-finite result and refuses.
        if x <= 0.0 && x.floor() == x {
            return f64::INFINITY;
        }
        if x < 0.5 {
            // Reflection: Γ(x)Γ(1-x) = π / sin(πx)
            std::f64::consts::PI / ((std::f64::consts::PI * x).sin() * libm_gamma(1.0 - x))
        } else {
            let xm = x - 1.0;
            let mut a = P[0];
            for (i, p) in P.iter().enumerate().skip(1) {
                a += p / (xm + i as f64);
            }
            let t = xm + G + 0.5;
            // `t^(xm+0.5)` overflows `f64` at about `x = 142.3`, while the
            // product with `e^{-t}` stays finite up to `x ≈ 171.6` — so `Γ`
            // used to refuse (`E-EVAL-009`, via the non-finite check) across
            // the last thirty units of its own real domain, e.g. `Γ(170) =
            // 169! = 4.269e304`. The log form has no intermediate to
            // overflow. It is only reached once the direct form has already
            // failed, so every value the direct form produced is unchanged
            // bit for bit.
            let pow = t.powf(xm + 0.5);
            let scale = if pow.is_finite() {
                pow * (-t).exp()
            } else {
                ((xm + 0.5) * t.ln() - t).exp()
            };
            (2.0 * std::f64::consts::PI).sqrt() * scale * a
        }
    }

    // ---------------------------------------------------------------------------
    // Helper: erf via polynomial approximation (Horner-form, max error ≤ 1.5e-7)
    // Abramowitz & Stegun 7.1.26
    // ---------------------------------------------------------------------------
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernel::{Domain, ExprPool};

    #[test]
    fn default_registry_has_builtins() {
        let reg = PrimitiveRegistry::default_registry();
        for name in &["sin", "cos", "exp", "log", "sqrt"] {
            assert!(reg.is_registered(name), "{name} not registered");
            let caps = reg.capabilities(name);
            assert!(
                caps.contains(Capabilities::NUMERIC_F64),
                "{name} missing NUMERIC_F64"
            );
            assert!(
                caps.contains(Capabilities::DIFF_FORWARD),
                "{name} missing DIFF_FORWARD"
            );
            assert!(
                caps.contains(Capabilities::DIFF_REVERSE),
                "{name} missing DIFF_REVERSE"
            );
            assert!(
                caps.contains(Capabilities::NUMERIC_BALL),
                "{name} missing NUMERIC_BALL"
            );
        }
    }

    #[test]
    fn numeric_f64_correct() {
        let reg = PrimitiveRegistry::default_registry();
        let cases: &[(&str, f64, f64)] = &[
            ("sin", 0.0, 0.0),
            ("cos", 0.0, 1.0),
            ("exp", 0.0, 1.0),
            ("log", 1.0, 0.0),
            ("sqrt", 4.0, 2.0),
        ];
        for (name, input, expected) in cases {
            let got = reg.numeric_f64(name, &[*input]).unwrap();
            assert!(
                (got - expected).abs() < 1e-12,
                "{name}({input}) = {got}, expected {expected}"
            );
        }
    }

    #[test]
    fn gamma_has_no_value_at_the_non_positive_integers() {
        // Γ has a simple pole at 0, −1, −2, … — `1/Γ` is entire with zeros
        // exactly there — so no finite value is correct. The reflection formula
        // `π / (sin(πx)·Γ(1−x))` used to return one anyway: `sin(π · −2.0)`
        // evaluates to 2.45e-16 rather than 0 in f64, giving Γ(−2) ≈ 6.4e15.
        // A non-finite result is what `eval_f64` turns into `E-EVAL-009`.
        let reg = PrimitiveRegistry::default_registry();
        for x in [0.0, -1.0, -2.0, -3.0, -10.0, -21.0] {
            let got = reg.numeric_f64("gamma", &[x]).unwrap();
            assert!(
                !got.is_finite(),
                "Γ({x}) returned {got}; the pole has no finite value"
            );
            // `1/Γ` is entire and vanishes at every pole, so the reciprocal
            // stays usable — `Π_{k=0}^{5} k = 0` is read off exactly this.
            assert_eq!(1.0 / got, 0.0, "1/Γ({x}) should be 0");
        }
        // Non-integer negatives are ordinary points and must keep their values:
        // Γ(−½) = −2√π, Γ(−3/2) = 4√π/3.
        let half = reg.numeric_f64("gamma", &[-0.5]).unwrap();
        assert!(
            (half + 2.0 * std::f64::consts::PI.sqrt()).abs() < 1e-9,
            "Γ(-1/2) = {half}, expected -2√π"
        );
        let three_half = reg.numeric_f64("gamma", &[-1.5]).unwrap();
        assert!(
            (three_half - 4.0 * std::f64::consts::PI.sqrt() / 3.0).abs() < 1e-9,
            "Γ(-3/2) = {three_half}, expected 4√π/3"
        );
        // …and the positive side is untouched: Γ(5) = 4! = 24.
        let five = reg.numeric_f64("gamma", &[5.0]).unwrap();
        assert!((five - 24.0).abs() < 1e-9, "Γ(5) = {five}, expected 24");
    }

    #[test]
    fn diff_forward_sin() {
        let reg = PrimitiveRegistry::default_registry();
        let pool = ExprPool::new();
        let x = pool.symbol("x", Domain::Real);
        let result = reg.diff_forward("sin", &[x], x, &pool);
        assert!(result.is_some(), "sin diff_forward returned None");
    }

    #[test]
    fn diff_atan2_full_chain_rule() {
        // d/dx atan2(y, x) = (x·y' - y·x') / (x² + y²), evaluated numerically
        // against a finite-difference approximation for y = x^2, var = x.
        use crate::jit::eval_interp;
        use std::collections::HashMap;

        let pool = ExprPool::new();
        let x = pool.symbol("x", Domain::Real);
        let y = pool.pow(x, pool.integer(2_i32));
        let expr = pool.func("atan2", vec![y, x]);

        let derived = crate::diff::diff(expr, x, &pool).expect("atan2 should be differentiable");

        let h = 1e-6;
        for &xv in &[0.5_f64, 1.0, 2.0, -1.5] {
            let f = |xv: f64| xv.powi(2).atan2(xv);
            let numeric = (f(xv + h) - f(xv - h)) / (2.0 * h);

            let mut env = HashMap::new();
            env.insert(x, xv);
            let analytic = eval_interp(derived.value, &env, &pool)
                .expect("derivative should evaluate numerically");

            assert!(
                (numeric - analytic).abs() < 1e-4,
                "atan2 derivative mismatch at x={xv}: numeric={numeric}, analytic={analytic}"
            );
        }
    }

    #[test]
    fn diff_atan2_simple_case_x_over_constant() {
        // atan2(x, c) for constant c: d/dx atan2(x, c) = c / (c² + x²)
        use crate::jit::eval_interp;
        use std::collections::HashMap;

        let pool = ExprPool::new();
        let x = pool.symbol("x", Domain::Real);
        let c = pool.integer(2_i32);
        let expr = pool.func("atan2", vec![x, c]);

        let derived = crate::diff::diff(expr, x, &pool).expect("atan2 should be differentiable");

        for &xv in &[0.0_f64, 1.0, -3.0, 5.0] {
            let expected = 2.0 / (4.0 + xv * xv);
            let mut env = HashMap::new();
            env.insert(x, xv);
            let got = eval_interp(derived.value, &env, &pool)
                .expect("derivative should evaluate numerically");
            assert!(
                (got - expected).abs() < 1e-9,
                "atan2(x,2) derivative mismatch at x={xv}: got={got}, expected={expected}"
            );
        }
    }

    #[test]
    fn inverse_hyperbolic_registered() {
        let reg = PrimitiveRegistry::default_registry();
        for name in ["asinh", "acosh", "atanh"] {
            assert!(reg.is_registered(name), "{name} should be registered");
        }
    }

    #[test]
    fn inverse_hyperbolic_numeric_f64_matches_std() {
        let reg = PrimitiveRegistry::default_registry();
        // Sample points chosen inside each function's real domain.
        let cases: &[(&str, f64, f64)] = &[
            ("asinh", 0.7, 0.7_f64.asinh()),
            ("asinh", -2.3, (-2.3_f64).asinh()),
            ("acosh", 1.5, 1.5_f64.acosh()),
            ("acosh", 3.2, 3.2_f64.acosh()),
            ("atanh", 0.4, 0.4_f64.atanh()),
            ("atanh", -0.85, (-0.85_f64).atanh()),
        ];
        for (name, input, expected) in cases {
            let got = reg.numeric_f64(name, &[*input]).unwrap();
            assert!(
                (got - expected).abs() < 1e-12,
                "{name}({input}) = {got}, expected {expected}"
            );
        }
    }

    #[test]
    fn inverse_hyperbolic_diff_matches_finite_difference() {
        // d/dx asinh = 1/√(x²+1), acosh = 1/√(x²−1), atanh = 1/(1−x²),
        // checked against a central finite difference at in-domain points.
        use crate::jit::eval_interp;

        let pool = ExprPool::new();
        let x = pool.symbol("x", Domain::Real);
        let h = 1e-6;

        // Reference closed forms and in-domain sample points per function.
        let check = |name: &str, f: fn(f64) -> f64, pts: &[f64]| {
            let expr = pool.func(name, vec![x]);
            let derived = crate::diff::diff(expr, x, &pool)
                .unwrap_or_else(|_| panic!("{name} should be differentiable"));
            for &xv in pts {
                let numeric = (f(xv + h) - f(xv - h)) / (2.0 * h);
                let mut env = HashMap::new();
                env.insert(x, xv);
                let analytic = eval_interp(derived.value, &env, &pool)
                    .expect("derivative should evaluate numerically");
                assert!(
                    (numeric - analytic).abs() < 1e-4,
                    "{name}' mismatch at x={xv}: numeric={numeric}, analytic={analytic}"
                );
            }
        };

        check("asinh", f64::asinh, &[0.3, 0.7, 1.9, -1.2]);
        check("acosh", f64::acosh, &[1.4, 2.1, 3.5]);
        check("atanh", f64::atanh, &[0.2, 0.5, -0.7]);
    }

    #[test]
    fn coverage_report_markdown() {
        let reg = PrimitiveRegistry::default_registry();
        let report = reg.coverage_report();
        let md = report.to_markdown();
        assert!(md.contains("sin"), "coverage report missing sin");
        assert!(md.contains("✓"), "coverage report has no ticks");
    }

    #[test]
    fn custom_primitive_registration() {
        struct TanhPrimitive;
        impl Primitive for TanhPrimitive {
            fn name(&self) -> &'static str {
                "tanh"
            }
            fn pretty(&self, args: &[ExprId], pool: &ExprPool) -> String {
                format!("tanh({})", pool.display(args[0]))
            }
            fn numeric_f64(&self, args: &[f64]) -> Option<f64> {
                Some(args[0].tanh())
            }
        }

        let mut reg = PrimitiveRegistry::new();
        reg.register(Box::new(TanhPrimitive));
        assert!(reg.is_registered("tanh"));
        let caps = reg.capabilities("tanh");
        assert!(caps.contains(Capabilities::NUMERIC_F64));
        assert!(!caps.contains(Capabilities::DIFF_FORWARD));

        let got = reg.numeric_f64("tanh", &[0.0]).unwrap();
        assert!((got - 0.0).abs() < 1e-12);
    }

    #[test]
    fn heaviside_and_dirac_registered() {
        use crate::kernel::{Domain, ExprData, ExprPool};
        let reg = PrimitiveRegistry::default_registry();
        assert!(reg.is_registered("heaviside"));
        assert!(reg.is_registered("diracdelta"));

        // Heaviside numeric: θ(−1)=0, θ(0)=1/2, θ(1)=1.
        assert_eq!(reg.numeric_f64("heaviside", &[-1.0]), Some(0.0));
        assert_eq!(reg.numeric_f64("heaviside", &[0.0]), Some(0.5));
        assert_eq!(reg.numeric_f64("heaviside", &[1.0]), Some(1.0));

        // Dirac delta has no pointwise f64 value (it is a distribution).
        assert_eq!(reg.numeric_f64("diracdelta", &[0.0]), None);

        // d/dx θ(x) = δ(x): the forward derivative is a δ-function node.
        let pool = ExprPool::new();
        let x = pool.symbol("x", Domain::Real);
        let dh = reg.diff_forward("heaviside", &[x], x, &pool).unwrap();
        let dh = crate::simplify::simplify(dh, &pool).value;
        match pool.get(dh) {
            ExprData::Func { name, args } => {
                assert_eq!(name, "diracdelta");
                assert_eq!(args, vec![x]);
            }
            other => panic!("expected diracdelta(x), got {other:?}"),
        }
    }

    #[test]
    fn lambert_w_registered_and_numeric() {
        let reg = PrimitiveRegistry::default_registry();
        assert!(reg.is_registered("lambert_w"));
        assert_eq!(reg.numeric_f64("lambert_w", &[0.0]), Some(0.0));
        let w1 = reg.numeric_f64("lambert_w", &[1.0]).unwrap();
        assert!((w1 * w1.exp() - 1.0).abs() < 1e-12);
        assert!(reg.numeric_f64("lambert_w", &[-1.0]).is_none()); // < -1/e
    }

    // ── Elliptic special functions ─────────────────────────────────────────────

    /// Evaluate an expression to `f64` with `var := val`, `NaN` for anything
    /// the interpreter cannot value.
    ///
    /// This used to be a hand-rolled tree walk that answered `NaN` for every
    /// symbol other than `var` — which was fine while the derivative rules
    /// spelled their constants as floats, and started reporting `S′(0) = NaN`
    /// the moment `π` became a symbol in one. [`crate::jit::eval_interp`] is the
    /// interpreter these tests were imitating, and it resolves `π` itself, so
    /// there is no second implementation to keep in step.
    fn eval_expr_f64(expr: ExprId, var: ExprId, val: f64, pool: &ExprPool) -> f64 {
        let env = std::collections::HashMap::from([(var, val)]);
        crate::jit::eval_interp(expr, &env, pool).unwrap_or(f64::NAN)
    }

    #[test]
    fn elliptic_complete_numeric() {
        let reg = PrimitiveRegistry::default_registry();
        let half_pi = std::f64::consts::FRAC_PI_2;
        // K(0) = E(0) = π/2.
        assert!((reg.numeric_f64("EllipticK", &[0.0]).unwrap() - half_pi).abs() < 1e-9);
        assert!((reg.numeric_f64("EllipticE", &[0.0]).unwrap() - half_pi).abs() < 1e-9);
        // Reference values (parameter convention m).
        assert!((reg.numeric_f64("EllipticK", &[0.5]).unwrap() - 1.854_074_677_3).abs() < 1e-6);
        assert!((reg.numeric_f64("EllipticE", &[0.5]).unwrap() - 1.350_643_881_0).abs() < 1e-6);
    }

    #[test]
    fn elliptic_incomplete_numeric() {
        let reg = PrimitiveRegistry::default_registry();
        let qpi = std::f64::consts::FRAC_PI_4;
        // Reference (scipy/Mathematica, parameter convention m):
        //   EllipticF(π/4, 1/2) = 0.8260178762, EllipticE(π/4, 1/2) = 0.7481865042.
        assert!((reg.numeric_f64("EllipticF", &[qpi, 0.5]).unwrap() - 0.826_017_876).abs() < 1e-6);
        assert!((reg.numeric_f64("EllipticE", &[qpi, 0.5]).unwrap() - 0.748_186_504).abs() < 1e-6);
        // φ = 0 gives 0 for both incomplete integrals.
        assert!(reg.numeric_f64("EllipticF", &[0.0, 0.5]).unwrap().abs() < 1e-12);
        assert!(reg.numeric_f64("EllipticE", &[0.0, 0.5]).unwrap().abs() < 1e-12);
    }

    #[test]
    fn elliptic_incomplete_numeric_is_full_precision() {
        // mpmath.ellipf / ellipe at 30 digits; |φ| > π/2 exercises the
        // quasi-periodic reduction, m > 1 the restricted real range.
        let reg = PrimitiveRegistry::default_registry();
        let cases = [
            (1.0, 0.25, 1.037_356_120_002_177_3, 0.964_876_454_268_627_5),
            (
                -2.5,
                0.7,
                -3.476_875_190_644_891_6,
                -1.871_329_430_383_858_8,
            ),
            (5.0, -3.0, 3.380_082_932_613_584, 7.835_653_634_007_764),
            (0.3, 4.0, 0.321_243_014_549_783, 0.281_248_556_340_456_2),
        ];
        for (phi, m, f, e) in cases {
            let gf = reg.numeric_f64("EllipticF", &[phi, m]).unwrap();
            let ge = reg.numeric_f64("EllipticE", &[phi, m]).unwrap();
            assert!(
                (gf - f).abs() <= 4e-15 * f.abs(),
                "F({phi}|{m}) = {gf}, want {f}"
            );
            assert!(
                (ge - e).abs() <= 4e-15 * e.abs(),
                "E({phi}|{m}) = {ge}, want {e}"
            );
        }
    }

    #[test]
    fn elliptic_pi_numeric_is_full_precision() {
        // mpmath.ellippi(n, φ, m) at 30 digits: n < 0, 0 < n < 1, n > 1 with
        // n·sin²φ < 1, and the complete case φ = π/2 (Carlson R_J).
        let reg = PrimitiveRegistry::default_registry();
        let hp = std::f64::consts::FRAC_PI_2;
        let cases = [
            (0.5, 1.0, 0.3, 1.239_108_021_705_843_3),
            (-2.0, 1.2, 0.7, 0.886_774_003_384_988_8),
            (1.5, 0.6, 0.5, 0.773_090_195_281_177_2),
            (0.25, hp, 0.5, 2.167_619_360_766_556),
            (-0.75, hp, 0.9, 1.810_173_096_337_450_6),
        ];
        for (n, phi, m, want) in cases {
            let got = reg.numeric_f64("EllipticPi", &[n, phi, m]).unwrap();
            assert!(
                (got - want).abs() <= 4e-15 * want.abs(),
                "Pi({n}; {phi}|{m}) = {got}, want {want}"
            );
        }
    }

    #[test]
    fn elliptic_pi_numeric() {
        let reg = PrimitiveRegistry::default_registry();
        // Π(0, φ, m) = F(φ, m).
        let qpi = std::f64::consts::FRAC_PI_4;
        let pi0 = reg.numeric_f64("EllipticPi", &[0.0, qpi, 0.5]).unwrap();
        let f = reg.numeric_f64("EllipticF", &[qpi, 0.5]).unwrap();
        assert!((pi0 - f).abs() < 1e-7, "Π(0,φ,m)={pi0} F(φ,m)={f}");
    }

    #[test]
    fn elliptic_out_of_domain() {
        let reg = PrimitiveRegistry::default_registry();
        // K(m) diverges for m ≥ 1.
        assert!(reg.numeric_f64("EllipticK", &[1.0]).is_none());
        // F(π/2, 1) integrand singular at the endpoint.
        let half_pi = std::f64::consts::FRAC_PI_2;
        assert!(reg.numeric_f64("EllipticF", &[half_pi, 1.0]).is_none());
    }

    #[test]
    fn elliptic_f_parse_roundtrip() {
        use crate::kernel::{Domain, ExprData};
        let pool = ExprPool::new();
        let x = pool.symbol("x", Domain::Real);
        let mut syms = std::collections::HashMap::from([("x".to_owned(), x)]);
        let e = crate::parse::parse("EllipticF(x, 1/2)", &pool, &mut syms).unwrap();
        pool.with(e, |data| match data {
            ExprData::Func { name, args } => {
                assert_eq!(name, "EllipticF");
                assert_eq!(args.len(), 2);
            }
            _ => panic!("expected a 2-arg EllipticF Func node"),
        });
    }

    #[test]
    fn elliptic_f_diff_phi() {
        use crate::kernel::Domain;
        let pool = ExprPool::new();
        let x = pool.symbol("x", Domain::Real);
        let m = pool.rational(1_i32, 2_i32);
        let f = pool.func("EllipticF", vec![x, m]);
        let d = crate::diff::diff(f, x, &pool).unwrap().value;
        // d/dx F(x, 1/2) = 1/√(1 − (1/2)·sin²x); check numerically at x=0.7.
        let xv = 0.7_f64;
        let got = eval_expr_f64(d, x, xv, &pool);
        let expect = 1.0 / (1.0 - 0.5 * xv.sin().powi(2)).sqrt();
        assert!((got - expect).abs() < 1e-9, "got {got} expect {expect}");
    }

    #[test]
    fn elliptic_e_incomplete_diff_phi() {
        use crate::kernel::Domain;
        let pool = ExprPool::new();
        let x = pool.symbol("x", Domain::Real);
        let m = pool.rational(1_i32, 2_i32);
        let e = pool.func("EllipticE", vec![x, m]);
        let d = crate::diff::diff(e, x, &pool).unwrap().value;
        // d/dx E(x, 1/2) = √(1 − (1/2)·sin²x).
        let xv = 0.7_f64;
        let got = eval_expr_f64(d, x, xv, &pool);
        let expect = (1.0 - 0.5 * xv.sin().powi(2)).sqrt();
        assert!((got - expect).abs() < 1e-9, "got {got} expect {expect}");
    }

    #[test]
    fn elliptic_pi_diff_phi() {
        use crate::kernel::Domain;
        let pool = ExprPool::new();
        let x = pool.symbol("x", Domain::Real);
        let n = pool.rational(1_i32, 4_i32);
        let m = pool.rational(1_i32, 2_i32);
        let p = pool.func("EllipticPi", vec![n, x, m]);
        let d = crate::diff::diff(p, x, &pool).unwrap().value;
        // ∂/∂φ Π(n,φ,m) = 1/((1 − n·sin²φ)·√(1 − m·sin²φ)).
        let xv = 0.6_f64;
        let got = eval_expr_f64(d, x, xv, &pool);
        let s2 = xv.sin().powi(2);
        let expect = 1.0 / ((1.0 - 0.25 * s2) * (1.0 - 0.5 * s2).sqrt());
        assert!((got - expect).abs() < 1e-9, "got {got} expect {expect}");
    }

    #[test]
    fn elliptic_k_diff_m_finite_difference() {
        use crate::kernel::Domain;
        let pool = ExprPool::new();
        let mvar = pool.symbol("m", Domain::Real);
        let k = pool.func("EllipticK", vec![mvar]);
        let d = crate::diff::diff(k, mvar, &pool).unwrap().value;
        let reg = PrimitiveRegistry::default_registry();
        let m0 = 0.4_f64;
        let analytic = eval_expr_f64(d, mvar, m0, &pool);
        let h = 1e-6;
        let kp = reg.numeric_f64("EllipticK", &[m0 + h]).unwrap();
        let km = reg.numeric_f64("EllipticK", &[m0 - h]).unwrap();
        let fd = (kp - km) / (2.0 * h);
        assert!((analytic - fd).abs() < 1e-5, "analytic {analytic} fd {fd}");
    }

    #[test]
    fn elliptic_e_complete_diff_m_finite_difference() {
        use crate::kernel::Domain;
        let pool = ExprPool::new();
        let mvar = pool.symbol("m", Domain::Real);
        let e = pool.func("EllipticE", vec![mvar]);
        let d = crate::diff::diff(e, mvar, &pool).unwrap().value;
        let reg = PrimitiveRegistry::default_registry();
        let m0 = 0.4_f64;
        let analytic = eval_expr_f64(d, mvar, m0, &pool);
        let h = 1e-6;
        let ep = reg.numeric_f64("EllipticE", &[m0 + h]).unwrap();
        let em = reg.numeric_f64("EllipticE", &[m0 - h]).unwrap();
        let fd = (ep - em) / (2.0 * h);
        assert!((analytic - fd).abs() < 1e-5, "analytic {analytic} fd {fd}");
    }

    #[test]
    fn special_functions_numeric_and_folds() {
        use crate::kernel::Domain;
        use crate::special::EULER_GAMMA;

        let reg = PrimitiveRegistry::default_registry();
        let pool = ExprPool::new();

        assert_eq!(reg.numeric_f64("lambert_w", &[0.0]).unwrap(), 0.0);
        let em = crate::special::lambert_w0_domain_min();
        assert!((reg.numeric_f64("lambert_w", &[em]).unwrap() + 1.0).abs() < 1e-12);
        assert!(reg.numeric_f64("lambert_w", &[em - 0.1]).is_none());

        let psi1 = reg.numeric_f64("digamma", &[1.0]).unwrap();
        assert!((psi1 + EULER_GAMMA).abs() < 1e-12);

        assert!((reg.numeric_f64("bessel_j0", &[0.0]).unwrap() - 1.0).abs() < 1e-12);
        assert!(reg.numeric_f64("bessel_j1", &[0.0]).unwrap().abs() < 1e-15);

        assert_eq!(
            reg.get("lambert_w")
                .unwrap()
                .simplify(&[pool.integer(0_i32)], &pool)
                .unwrap(),
            pool.integer(0_i32)
        );

        let neg_em = pool.float(em, 53);
        assert_eq!(
            reg.get("lambert_w")
                .unwrap()
                .simplify(&[neg_em], &pool)
                .unwrap(),
            pool.integer(-1_i32)
        );

        let psi3 = reg
            .get("digamma")
            .unwrap()
            .simplify(&[pool.integer(3_i32)], &pool)
            .unwrap();
        // ψ(3) = 3/2 − γ, with γ the exact constant `EulerGamma` — before
        // G11c it was the float −0.5772…, a float in an exact path.
        let gamma = crate::eval::symbols::euler_gamma_symbol(&pool);
        let expected = pool.add(vec![
            pool.rational(3, 2),
            pool.mul(vec![pool.integer(-1_i32), gamma]),
        ]);
        assert_eq!(psi3, expected, "expected the harmonic − γ fold");
        assert!(!crate::specfun::gamma::contains_float(psi3, &pool));

        let x = pool.symbol("x", Domain::Real);
        let j0 = pool.func("bessel_j0", vec![x]);
        let dj0 = crate::diff::diff(j0, x, &pool).unwrap().value;
        let expected = pool.mul(vec![pool.integer(-1_i32), pool.func("bessel_j1", vec![x])]);
        assert_eq!(dj0, expected);
    }

    #[test]
    fn lambert_w_ball_capability() {
        use crate::ball::ArbBall;
        use crate::primitive::{Capabilities, PrimitiveRegistry};

        let reg = PrimitiveRegistry::default_registry();
        let b = ArbBall::from_f64(1.0, 128);
        assert!(
            reg.numeric_ball("lambert_w", std::slice::from_ref(&b))
                .is_some(),
            "lambert_w ball eval at 1.0 should succeed"
        );
        assert!(reg
            .capabilities("lambert_w")
            .contains(Capabilities::NUMERIC_BALL));
    }

    #[test]
    fn lambert_w_diff_finite_difference() {
        use crate::jit::eval_interp;
        use crate::kernel::Domain;
        use std::collections::HashMap;

        let pool = ExprPool::new();
        let x = pool.symbol("x", Domain::Real);
        let w = pool.func("lambert_w", vec![x]);
        let d = crate::diff::diff(w, x, &pool).unwrap().value;
        let reg = PrimitiveRegistry::default_registry();
        let x0 = 0.5_f64;
        let h = 1e-6;
        let wp = reg.numeric_f64("lambert_w", &[x0 + h]).unwrap();
        let wm = reg.numeric_f64("lambert_w", &[x0 - h]).unwrap();
        let fd = (wp - wm) / (2.0 * h);
        let mut env = HashMap::new();
        env.insert(x, x0);
        let analytic = eval_interp(d, &env, &pool).unwrap();
        assert!((analytic - fd).abs() < 1e-4, "analytic {analytic} fd {fd}");
    }

    #[test]
    fn lambert_wm1_registered_numeric_diff_and_special_values() {
        use crate::jit::eval_interp;
        use crate::kernel::Domain;
        use std::collections::HashMap;

        let reg = PrimitiveRegistry::default_registry();
        assert!(reg.is_registered("lambert_wm1"));
        let w = reg.numeric_f64("lambert_wm1", &[-0.1]).unwrap();
        assert!((w + 3.577_152_063_957_297).abs() < 1e-13);
        assert!(reg.numeric_f64("lambert_wm1", &[0.1]).is_none());
        assert!(reg.numeric_f64("lambert_wm1", &[-0.5]).is_none());
        assert!(reg
            .numeric_ball("lambert_wm1", &[ArbBall::from_f64(-0.2, 128)])
            .is_some());

        let pool = ExprPool::new();
        let x = pool.symbol("x", Domain::Real);
        let wx = pool.func("lambert_wm1", vec![x]);
        let d = crate::diff::diff(wx, x, &pool).unwrap().value;
        let (x0, h) = (-0.2_f64, 1e-6);
        let fd = (reg.numeric_f64("lambert_wm1", &[x0 + h]).unwrap()
            - reg.numeric_f64("lambert_wm1", &[x0 - h]).unwrap())
            / (2.0 * h);
        let env: HashMap<_, _> = [(x, x0)].into_iter().collect();
        let analytic = eval_interp(d, &env, &pool).unwrap();
        assert!((analytic - fd).abs() < 1e-5, "analytic {analytic} fd {fd}");

        // W₋₁(a·eᵃ) = a for a ≤ −1, W₋₁(−log 2/2) = −2 log 2; W₋₁(−e⁻¹/2) stays.
        let simp = |e| crate::simplify::engine::simplify(e, &pool).value;
        let two = pool.integer(-2_i32);
        let arg = pool.mul(vec![two, pool.func("exp", vec![two])]);
        assert_eq!(simp(pool.func("lambert_wm1", vec![arg])), two);
        let m1 = pool.integer(-1_i32);
        let arg = pool.mul(vec![m1, pool.func("exp", vec![m1])]);
        assert_eq!(simp(pool.func("lambert_wm1", vec![arg])), m1);
        let arg = pool.mul(vec![
            pool.rational(-1, 2),
            pool.func("log", vec![pool.integer(2_i32)]),
        ]);
        let v = simp(pool.func("lambert_wm1", vec![arg]));
        let got = eval_interp(v, &HashMap::new(), &pool).unwrap();
        assert!((got + 2.0 * std::f64::consts::LN_2).abs() < 1e-15, "{got}");
        // a = −1/2 > −1 is on the principal branch, not W₋₁.
        let h = pool.rational(-1, 2);
        let arg = pool.mul(vec![h, pool.func("exp", vec![h])]);
        let kept = simp(pool.func("lambert_wm1", vec![arg]));
        assert!(pool.display(kept).to_string().contains("lambert_wm1"));
    }

    // ── 3.10.0: the three derivatives that were missing ──────────────────

    /// `Γ′ = Γ·ψ`, checked against a central difference of the numeric kernel
    /// rather than against itself.
    #[test]
    fn gamma_derivative_is_gamma_times_digamma() {
        use crate::kernel::Domain;
        let pool = ExprPool::new();
        let x = pool.symbol("x", Domain::Real);
        let d = crate::diff::diff(pool.func("gamma", vec![x]), x, &pool)
            .expect("gamma must differentiate")
            .value;
        let reg = PrimitiveRegistry::default_registry();
        for x0 in [0.4_f64, 1.0, 1.5, 2.7, 5.0] {
            let analytic = eval_expr_f64(d, x, x0, &pool);
            let h = 1e-6;
            let fd = (reg.numeric_f64("gamma", &[x0 + h]).unwrap()
                - reg.numeric_f64("gamma", &[x0 - h]).unwrap())
                / (2.0 * h);
            assert!(
                (analytic - fd).abs() < 1e-5 * analytic.abs().max(1.0),
                "Γ′({x0}): analytic {analytic} fd {fd}"
            );
        }
    }

    /// `ψ′ = ψ₁`.
    #[test]
    fn digamma_derivative_is_trigamma() {
        use crate::kernel::Domain;
        let pool = ExprPool::new();
        let x = pool.symbol("x", Domain::Real);
        let d = crate::diff::diff(pool.func("digamma", vec![x]), x, &pool)
            .expect("digamma must differentiate")
            .value;
        let reg = PrimitiveRegistry::default_registry();
        for x0 in [0.4_f64, 1.0, 2.5, 9.0] {
            let analytic = eval_expr_f64(d, x, x0, &pool);
            let h = 1e-6;
            let fd = (reg.numeric_f64("digamma", &[x0 + h]).unwrap()
                - reg.numeric_f64("digamma", &[x0 - h]).unwrap())
                / (2.0 * h);
            assert!(
                (analytic - fd).abs() < 1e-4 * analytic.abs().max(1.0),
                "ψ′({x0}): analytic {analytic} fd {fd}"
            );
        }
    }

    /// `ψ₁` used to be where the polygamma ladder stopped (it declined with
    /// `E-DIFF-001`). G11c's `polygamma(n, x)` closes the ladder, so this test
    /// is flipped rather than deleted: `ψ₁′ = ψ₂`, and the order-derivative is
    /// what declines now.
    #[test]
    fn trigamma_differentiates_into_polygamma() {
        use crate::kernel::Domain;
        let pool = ExprPool::new();
        let x = pool.symbol("x", Domain::Real);
        let n = pool.symbol("n", Domain::Real);
        use crate::errors::AlkahestError;
        let d = crate::diff::diff(pool.func("trigamma", vec![x]), x, &pool)
            .expect("ψ₁′ = ψ₂")
            .value;
        assert_eq!(d, pool.func("polygamma", vec![pool.integer(2_i32), x]));
        let err = crate::diff::diff(pool.func("polygamma", vec![n, x]), n, &pool)
            .expect_err("∂/∂n has no closed form");
        assert_eq!(err.code(), "E-DIFF-001");
        // …but it evaluates, which is what `Γ″ = Γ(ψ² + ψ₁)` needs of it.
        let reg = PrimitiveRegistry::default_registry();
        let psi1_of_1 = reg.numeric_f64("trigamma", &[1.0]).unwrap();
        let pi2_6 = std::f64::consts::PI * std::f64::consts::PI / 6.0;
        assert!((psi1_of_1 - pi2_6).abs() < 1e-14, "ψ₁(1) = π²/6");
        // ψ₁(2) = π²/6 − 1 (Abramowitz & Stegun 6.4.2 with n = 1).
        let psi1_of_2 = reg.numeric_f64("trigamma", &[2.0]).unwrap();
        assert!((psi1_of_2 - (pi2_6 - 1.0)).abs() < 1e-14);
        // Double poles at the non-positive integers.
        for pole in [0.0_f64, -1.0, -2.0] {
            assert!(reg.numeric_f64("trigamma", &[pole]).is_none(), "{pole}");
        }
        // …and the reflection formula covers the gaps between them:
        // ψ₁(−1/2) = π²/2 − ψ₁(3/2) and ψ₁(3/2) = π²/2 − 4.
        let got = reg.numeric_f64("trigamma", &[-0.5]).unwrap();
        let want = std::f64::consts::PI.powi(2) / 2.0 + 4.0;
        assert!((got - want).abs() < 1e-12, "ψ₁(−1/2): {got} vs {want}");
    }

    /// All three partials of `Π(n; φ | m)`, each against a central difference
    /// of the quadrature evaluator.  Before 3.10.0 only `∂/∂φ` existed and the
    /// rule declined outright whenever `n` or `m` depended on the
    /// differentiation variable.
    #[test]
    fn elliptic_pi_partials_match_finite_differences() {
        use crate::jit::eval_interp;
        use crate::kernel::Domain;
        use std::collections::HashMap;

        let pool = ExprPool::new();
        let n = pool.symbol("n", Domain::Real);
        let phi = pool.symbol("phi", Domain::Real);
        let m = pool.symbol("m", Domain::Real);
        let p = pool.func("EllipticPi", vec![n, phi, m]);
        let reg = PrimitiveRegistry::default_registry();

        for (n0, phi0, m0) in [
            (0.3_f64, 0.7_f64, 0.5_f64),
            (0.2, 1.0, 0.4),
            (-0.5, 0.9, 0.3),
            (0.6, 0.4, 0.8),
        ] {
            for (slot, var) in [(0usize, n), (1, phi), (2, m)] {
                let d = crate::diff::diff(p, var, &pool)
                    .unwrap_or_else(|e| panic!("∂Π/∂{slot} must exist: {e}"))
                    .value;
                let mut env = HashMap::new();
                env.insert(n, n0);
                env.insert(phi, phi0);
                env.insert(m, m0);
                let analytic = eval_interp(d, &env, &pool).expect("partial evaluates");

                let h = 1e-6;
                let mut args_p = [n0, phi0, m0];
                let mut args_m = [n0, phi0, m0];
                args_p[slot] += h;
                args_m[slot] -= h;
                let fd = (reg.numeric_f64("EllipticPi", &args_p).unwrap()
                    - reg.numeric_f64("EllipticPi", &args_m).unwrap())
                    / (2.0 * h);
                assert!(
                    (analytic - fd).abs() < 1e-4 * analytic.abs().max(1.0),
                    "∂Π/∂arg{slot} at ({n0}, {phi0}, {m0}): analytic {analytic} fd {fd}"
                );
            }
        }
    }

    /// The new primitives are registered, differentiate (except `trigamma`,
    /// deliberately) and evaluate.
    #[test]
    fn the_new_special_functions_are_registered() {
        let reg = PrimitiveRegistry::default_registry();
        for name in ["fresnels", "fresnelc", "dilog", "trigamma"] {
            assert!(reg.is_registered(name), "`{name}` is not registered");
            let caps = reg.capabilities(name);
            assert!(caps.contains(Capabilities::NUMERIC_F64), "{name}: f64");
            assert!(caps.contains(Capabilities::NUMERIC_BALL), "{name}: ball");
            assert!(caps.contains(Capabilities::TAYLOR_MODEL), "{name}: taylor");
        }
        for name in ["fresnels", "fresnelc", "dilog", "gamma", "digamma"] {
            let caps = reg.capabilities(name);
            assert!(caps.contains(Capabilities::DIFF_FORWARD), "{name}: fwd");
            assert!(caps.contains(Capabilities::DIFF_REVERSE), "{name}: rev");
        }
        // Since G11c `ψ₁′ = polygamma(2, x)`.
        assert!(reg
            .capabilities("trigamma")
            .contains(Capabilities::DIFF_FORWARD));
    }

    /// The Fresnel derivative round trip the verification gate depends on:
    /// `d/dx S(x)` must *numerically* be `sin(πx²/2)`, and `d/dx C(x)` must be
    /// `cos(πx²/2)`.
    #[test]
    fn fresnel_derivatives_round_trip_through_evaluation() {
        use crate::kernel::Domain;
        let pool = ExprPool::new();
        let x = pool.symbol("x", Domain::Real);
        for (name, is_sin) in [("fresnels", true), ("fresnelc", false)] {
            let d = crate::diff::diff(pool.func(name, vec![x]), x, &pool)
                .unwrap()
                .value;
            for x0 in [0.0_f64, 0.3, 1.0, 2.6, 7.5, -1.4] {
                let got = eval_expr_f64(d, x, x0, &pool);
                let t = std::f64::consts::FRAC_PI_2 * x0 * x0;
                let want = if is_sin { t.sin() } else { t.cos() };
                assert!((got - want).abs() < 1e-13, "{name}′({x0}): {got} vs {want}");
            }
        }
    }

    /// Is there an inexact literal anywhere in `expr`?
    fn has_float(expr: ExprId, pool: &ExprPool) -> bool {
        use crate::kernel::ExprData;
        pool.with(expr, |data| match data {
            ExprData::Float(_) => true,
            ExprData::Add(args) | ExprData::Mul(args) | ExprData::Func { args, .. } => {
                args.iter().any(|&a| has_float(a, pool))
            }
            ExprData::Pow { base, exp } => has_float(*base, pool) || has_float(*exp, pool),
            _ => false,
        })
    }

    /// `d/dx erf(x)` carries `2/√π` as *that number*, not as
    /// `1.1283791670955126`.
    ///
    /// Pinned in two directions, because a constant that is exact and *wrong*
    /// is worse than a float: no `Float` node anywhere in the rule's output,
    /// **and** the rule still evaluates to `2/√π·e^{−x²}` at real points.
    #[test]
    fn the_erf_and_erfc_derivative_constants_are_exact_and_right() {
        use crate::kernel::Domain;
        let pool = ExprPool::new();
        let x = pool.symbol("x", Domain::Real);

        for (name, sign) in [("erf", 1.0_f64), ("erfc", -1.0)] {
            let d = crate::diff::diff(pool.func(name, vec![x]), x, &pool)
                .unwrap()
                .value;
            assert!(
                !has_float(d, &pool),
                "d/dx {name}(x) must carry no float literal, got {}",
                pool.display(d)
            );
            let shown = pool.display(d).to_string();
            assert!(
                shown.contains("sqrt") && shown.contains("pi"),
                "the constant should be a radical of π, got {shown}"
            );
            // …and the registry's reverse rule, which carries its own copy
            // of the constant and would otherwise be pinned by nothing.  (It
            // is reached through `PrimitiveRegistry::diff_reverse`, not
            // through `diff::grad`: `grad` keeps a hard-coded table of its own
            // that has never known `erf`.)
            let rev = PrimitiveRegistry::default_registry()
                .diff_reverse(name, &[x], pool.integer(1_i32), &pool)
                .expect("a reverse rule");
            assert!(
                !has_float(rev[0], &pool),
                "reverse {name}(x) must carry no float literal, got {}",
                pool.display(rev[0])
            );

            for x0 in [0.0_f64, 0.37, 1.4, -2.6, 3.9] {
                let want = sign * 2.0 / std::f64::consts::PI.sqrt() * (-x0 * x0).exp();
                for (which, e) in [("forward", d), ("reverse", rev[0])] {
                    let got = eval_expr_f64(e, x, x0, &pool);
                    assert!(
                        (got - want).abs() < 1e-15,
                        "{which} {name}′({x0}): {got} vs {want}"
                    );
                }
            }
        }
    }

    /// The payoff: `d/dx[(√π/2)·erf(x)] − e^{−x²}` reaches a **syntactic**
    /// zero, which is what upgrades the Gaussian antiderivatives from
    /// `Numeric` to `Exact` at the integrator's gate.  With the float
    /// coefficient the residual was `0.886…·1.128… − 1` — a true statement
    /// about no expression `simplify` could reduce.
    #[test]
    fn the_exact_constant_is_what_makes_the_erf_residual_collapse() {
        use crate::kernel::Domain;
        let pool = ExprPool::new();
        let x = pool.symbol("x", Domain::Real);

        let sqrt_pi = pool.func("sqrt", vec![crate::eval::symbols::pi_symbol(&pool)]);
        let f = pool.mul(vec![
            pool.rational(1, 2),
            sqrt_pi,
            pool.func("erf", vec![x]),
        ]);
        let d = crate::diff::diff(f, x, &pool).unwrap().value;
        let want = pool.func(
            "exp",
            vec![pool.mul(vec![pool.integer(-1_i32), pool.pow(x, pool.integer(2_i32))])],
        );
        let residual = pool.add(vec![d, pool.mul(vec![pool.integer(-1_i32), want])]);
        assert_eq!(
            crate::simplify::engine::simplify(residual, &pool).value,
            pool.integer(0_i32),
            "d/dx[(√π/2)·erf(x)] − e^{{−x²}} did not reduce to 0; it is {}",
            pool.display(crate::simplify::engine::simplify(residual, &pool).value)
        );
    }

    /// `d/dx Li₂(x) = −log(1−x)/x`, evaluated rather than pattern-matched.
    #[test]
    fn dilog_derivative_round_trips_through_evaluation() {
        use crate::kernel::Domain;
        let pool = ExprPool::new();
        let x = pool.symbol("x", Domain::Real);
        let d = crate::diff::diff(pool.func("dilog", vec![x]), x, &pool)
            .unwrap()
            .value;
        for x0 in [-3.0_f64, -0.4, 0.25, 0.8, 0.99] {
            let got = eval_expr_f64(d, x, x0, &pool);
            let want = -(1.0 - x0).ln() / x0;
            assert!((got - want).abs() < 1e-12, "Li₂′({x0}): {got} vs {want}");
        }
    }
}

#[cfg(test)]
mod gamma_range_tests {
    use super::PrimitiveRegistry;
    use std::sync::OnceLock;

    fn gamma(x: f64) -> Option<f64> {
        static REG: OnceLock<PrimitiveRegistry> = OnceLock::new();
        REG.get_or_init(PrimitiveRegistry::dispatch_registry)
            .numeric_f64("gamma", &[x])
    }

    /// `Γ` is finite on the reals up to `x ≈ 171.61`, but the Lanczos form
    /// computes `t^(x-0.5)·e^{-t}` as two factors and the first one overflows
    /// at about `x = 142.3`. The result was a non-finite value, which
    /// `eval_expr` reports as `E-EVAL-009` — an honest refusal, but a refusal
    /// across thirty units of the function's own domain.
    #[test]
    fn gamma_is_finite_across_the_whole_range_f64_can_hold() {
        // Γ(n) = (n-1)!, computed independently below, so these are not read
        // off the implementation under test.
        let mut factorial = 1.0f64; // 0! = Γ(1)
        for n in 1..=171u32 {
            let g = gamma(f64::from(n)).expect("gamma is registered");
            assert!(
                g.is_finite(),
                "Γ({n}) = {}! is {factorial:e} and finite, but the kernel returned {g:?}",
                n - 1
            );
            let rel = (g - factorial).abs() / factorial;
            assert!(rel < 1e-11, "Γ({n}) off by {rel:e}: {g:e} vs {factorial:e}");
            factorial *= f64::from(n);
        }
        // Γ(172) = 171! ≈ 1.24e309 genuinely overflows; refusing there is right.
        assert!(!gamma(172.0).expect("registered").is_finite());
    }

    /// The values the direct path already produced must be untouched: the log
    /// form is only reached once `t^(x-0.5)` has overflowed.
    ///
    /// Reference values from `mpmath` at 40 digits, not from this kernel.
    #[test]
    fn gamma_below_the_overflow_point_is_unchanged() {
        for (x, want) in [
            (0.5f64, 1.772_453_850_905_516f64),
            (1.0, 1.0),
            (5.0, 24.0),
            (10.5, 1_133_278.388_948_785_6),
            (142.2, 5.111_424_205_935_494e243),
        ] {
            let g = gamma(x).expect("registered");
            let rel = (g - want).abs() / want.abs();
            assert!(
                rel < 1e-11,
                "Γ({x}) = {g:e}, expected {want:e} (rel {rel:e})"
            );
        }
    }
}

#[cfg(test)]
mod arity_tests {
    use super::PrimitiveRegistry;
    use std::sync::OnceLock;

    fn reg() -> &'static PrimitiveRegistry {
        static REG: OnceLock<PrimitiveRegistry> = OnceLock::new();
        REG.get_or_init(PrimitiveRegistry::dispatch_registry)
    }

    /// A unary kernel handed two arguments used to ignore the second and
    /// answer as if it had been called correctly: `sin(x, y)` evaluated to
    /// `sin(x)`. The ball kernels already declined — the `unary` helper and
    /// its comment are older than this — so the two halves of the same
    /// registry disagreed about whether the call had a value.
    #[test]
    fn a_unary_kernel_declines_a_binary_call() {
        const UNARY: [&str; 30] = [
            "sin",
            "cos",
            "exp",
            "log",
            "sqrt",
            "tan",
            "sinh",
            "cosh",
            "tanh",
            "asin",
            "acos",
            "atan",
            "asinh",
            "acosh",
            "atanh",
            "erf",
            "erfc",
            "abs",
            "sign",
            "heaviside",
            "floor",
            "ceil",
            "round",
            "gamma",
            "lambert_w",
            "digamma",
            "bessel_j0",
            "bessel_j1",
            "Si",
            "Ei",
        ];
        for name in UNARY {
            assert!(
                reg().numeric_f64(name, &[0.5]).is_some(),
                "{name} should evaluate with one argument"
            );
            assert_eq!(
                reg().numeric_f64(name, &[0.5, 3.0]),
                None,
                "{name}(x, y) must decline, not answer {name}(x)"
            );
            assert_eq!(reg().numeric_f64(name, &[]), None, "{name}() must decline");
        }
    }

    /// The genuinely n-ary primitives keep working, and decline the arities
    /// they do not have — the guard above must not become "always one".
    #[test]
    fn n_ary_kernels_keep_their_own_arities() {
        for name in ["atan2", "min", "max"] {
            assert!(reg().numeric_f64(name, &[1.0, 2.0]).is_some(), "{name}");
            assert_eq!(reg().numeric_f64(name, &[1.0]), None, "{name}");
        }
        // EllipticE and EllipticF are complete/incomplete pairs.
        assert!(reg().numeric_f64("EllipticE", &[0.5]).is_some());
        assert!(reg().numeric_f64("EllipticE", &[0.5, 0.3]).is_some());
        assert!(reg().numeric_f64("EllipticPi", &[0.2, 0.3, 0.4]).is_some());
    }

    /// The `f64` and ball kernels must agree about which calls have a value,
    /// since a gate may reach for either.
    #[test]
    fn f64_and_ball_kernels_agree_on_arity() {
        use crate::ball::ArbBall;
        let one = ArbBall::from_f64(0.5, 128);
        for name in ["sin", "cos", "exp", "log", "sqrt", "tan", "abs", "floor"] {
            let f64_two = reg().numeric_f64(name, &[0.5, 3.0]).is_some();
            let ball_two = reg()
                .numeric_ball(name, &[one.clone(), one.clone()])
                .is_some();
            assert_eq!(f64_two, ball_two, "{name} disagrees on the binary call");
            assert!(!f64_two, "{name}(x, y) has no value");
        }
    }
}

#[cfg(test)]
mod lower_llvm_tests {
    use super::{Capabilities, PrimitiveRegistry};

    /// `LOWER_LLVM` is set exactly for the primitives the LLVM backend's
    /// lowering table names (it was never set, so every primitive reported
    /// `lower_llvm: false`).
    #[test]
    fn lower_llvm_is_the_backend_table() {
        let reg = PrimitiveRegistry::default_registry();
        let mut lowered = Vec::new();
        for (name, caps) in reg.iter() {
            let in_table = crate::jit::llvm_unary_symbol(name).is_some();
            assert_eq!(caps.contains(Capabilities::LOWER_LLVM), in_table, "{name}");
            if in_table {
                lowered.push(name.to_string());
            }
        }
        assert_eq!(lowered.len(), crate::jit::LLVM_UNARY.len());
        assert_eq!(lowered.len(), 18);
        for name in ["sin", "exp", "sqrt", "abs", "atanh"] {
            assert!(reg.capabilities(name).contains(Capabilities::LOWER_LLVM));
        }
        for name in ["tan", "erf", "gamma", "bessel_j"] {
            assert!(!reg.capabilities(name).contains(Capabilities::LOWER_LLVM));
        }
    }

    /// `real_on_reals` must hold at every all-real argument list: the Ferrers
    /// `assoc_legendre_p(1, 1, 2) = −i√3`, and `polygamma` / the orthogonal
    /// polynomials leave ℝ for non-integer order or degree.
    #[test]
    fn real_on_reals_excludes_the_parametric_families() {
        let reg = PrimitiveRegistry::dispatch_registry();
        for name in [
            "assoc_legendre_p",
            "legendre_p",
            "chebyshev_t",
            "jacobi_p",
            "gegenbauer_c",
            "polygamma",
        ] {
            assert!(!reg.real_on_reals(name), "{name}");
        }
        for name in ["sin", "atan2", "min", "beta", "erfc"] {
            assert!(reg.real_on_reals(name), "{name}");
        }
    }
}
