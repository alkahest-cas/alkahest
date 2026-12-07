//! Per-primitive facts: one row per registered primitive.
//!
//! Every question the rest of the crate asks *about a function name* — how
//! many arguments it takes, how it is typeset, whether it is odd, whether it
//! stays real on the reals, what the units checker does with it, whether the
//! Lean emitter should call it a special function — is answered here, through
//! the defaulted [`Primitive`](super::Primitive) methods that read this table
//! and the [`PrimitiveRegistry`](super::PrimitiveRegistry) accessors built on
//! them. Before this table each of those answers was a separate `match` on the
//! name in the module that needed it, and the copies had drifted (two parity
//! lists that disagreed, a parser that did not know `heaviside`, a units list
//! that spelled Bessel `besselj`).
//!
//! Adding a primitive is: implement it, register it in
//! [`PrimitiveRegistry::build`](super::PrimitiveRegistry), add its row here.
//! `facts_cover_exactly_the_registered_primitives` fails until all three agree.
//!
//! What is deliberately *not* here: anything that is the mathematics of one
//! function (its derivative, values, integration rules — those are the
//! primitive's own slots or the subsystem's rules), and the per-target codegen
//! spellings (Cranelift, LLVM, NVPTX, StableHLO, C), which differ by target.

/// Symmetry of a unary function under `x ↦ −x`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Parity {
    /// `f(−x) = −f(x)`.
    Odd,
    /// `f(−x) = f(x)`.
    Even,
    /// Neither, not known, or not a unary function.
    Neither,
}

/// How [`crate::units::dimension_of`] treats a call.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum UnitsRule {
    /// Every argument must be a pure number (dimensionless, scale 1); the
    /// value is a pure number. `exp`, `sin`, every special function.
    PureNumber,
    /// Any argument (it must have *some* unit); the value is a pure number.
    /// `sign`, `heaviside`, `arg`.
    PureValue,
    /// The value has the unit of its single argument. `abs`, `re`, `im`,
    /// `conjugate`.
    SameUnit,
    /// The value has the unit of its argument to the power ½. `sqrt`.
    SquareRoot,
    /// All arguments share one unit, which is the value's. `min`, `max`.
    CommonUnit,
    /// All arguments share one unit; the value is a pure number. `atan2`.
    CommonThenPure,
    /// The checker refuses the call (`E-UNIT-005`). `diracdelta`, whose value
    /// has the reciprocal unit of its argument.
    Unsupported,
}

/// Coarse classification of a primitive.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Family {
    /// `exp`, `log`, `sqrt`, the trigonometric and hyperbolic functions and
    /// their inverses, `atan2`.
    Elementary,
    /// `abs`, `sign`, `heaviside`, `diracdelta`, `floor`, `ceil`, `round`.
    Piecewise,
    /// `conjugate`, `re`, `im`, `arg`.
    ComplexPart,
    /// `min`, `max`.
    Extremum,
    /// The classical orthogonal polynomials (`crate::orthopoly`).
    OrthogonalPolynomial,
    /// Every non-elementary special function.
    Special,
}

/// One primitive's facts. Read through the `Primitive` methods, not directly.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Facts {
    pub(crate) name: &'static str,
    /// `(min, max)` argument count; `max == usize::MAX` means unbounded.
    pub(crate) arity: (usize, usize),
    /// Other spellings that denote this primitive at parse time and in the
    /// arity table (`ln` for `log`). They are never node names.
    pub(crate) aliases: &'static [&'static str],
    /// LaTeX operator name; `None` typesets as `\operatorname{name}`.
    pub(crate) latex: Option<&'static str>,
    /// Unicode operator name; `None` prints the node name.
    pub(crate) unicode: Option<&'static str>,
    pub(crate) parity: Parity,
    /// The value is real whenever **every** argument is real and the
    /// function is defined there (isolated poles allowed; a region where the
    /// value turns complex, like `log` or `sqrt` on the negatives, is not).
    /// Not set for the orthogonal polynomials or `polygamma`: they are real
    /// for integer degree/order, but the Ferrers `assoc_legendre_p(1, 1, 2)
    /// = −i√3`, and non-integer degrees leave ℝ off `[−1, 1]`.
    pub(crate) real_on_reals: bool,
    pub(crate) units: UnitsRule,
    pub(crate) family: Family,
}

const UNBOUNDED: usize = usize::MAX;

const fn row(name: &'static str, arity: (usize, usize), family: Family) -> Facts {
    Facts {
        name,
        arity,
        aliases: &[],
        latex: None,
        unicode: None,
        parity: Parity::Neither,
        real_on_reals: false,
        units: UnitsRule::PureNumber,
        family,
    }
}

const fn unary(name: &'static str, family: Family) -> Facts {
    row(name, (1, 1), family)
}

impl Facts {
    const fn latex(self, s: &'static str) -> Self {
        Facts {
            latex: Some(s),
            ..self
        }
    }
    const fn unicode(self, s: &'static str) -> Self {
        Facts {
            unicode: Some(s),
            ..self
        }
    }
    const fn odd(self) -> Self {
        Facts {
            parity: Parity::Odd,
            ..self
        }
    }
    const fn even(self) -> Self {
        Facts {
            parity: Parity::Even,
            ..self
        }
    }
    const fn real(self) -> Self {
        Facts {
            real_on_reals: true,
            ..self
        }
    }
    const fn units(self, units: UnitsRule) -> Self {
        Facts { units, ..self }
    }
    const fn aliases(self, aliases: &'static [&'static str]) -> Self {
        Facts { aliases, ..self }
    }
}

use Family::{ComplexPart, Elementary, Extremum, OrthogonalPolynomial, Piecewise, Special};

/// The built-in primitives' facts, one row per name registered by
/// [`super::PrimitiveRegistry::default_registry`].
pub(crate) static BUILTIN: &[Facts] = &[
    // ── Elementary ──────────────────────────────────────────────────────────
    unary("sin", Elementary).latex(r"\sin").odd().real(),
    unary("cos", Elementary).latex(r"\cos").even().real(),
    unary("tan", Elementary).latex(r"\tan").odd().real(),
    unary("sinh", Elementary).latex(r"\sinh").odd().real(),
    unary("cosh", Elementary).latex(r"\cosh").even().real(),
    unary("tanh", Elementary).latex(r"\tanh").odd().real(),
    unary("asin", Elementary)
        .latex(r"\arcsin")
        .unicode("arcsin")
        .odd(),
    unary("acos", Elementary)
        .latex(r"\arccos")
        .unicode("arccos"),
    unary("atan", Elementary)
        .latex(r"\arctan")
        .unicode("arctan")
        .odd()
        .real(),
    unary("asinh", Elementary)
        .latex(r"\operatorname{arsinh}")
        .odd()
        .real(),
    unary("acosh", Elementary).latex(r"\operatorname{arcosh}"),
    unary("atanh", Elementary)
        .latex(r"\operatorname{artanh}")
        .odd(),
    unary("exp", Elementary).real(),
    unary("log", Elementary)
        .latex(r"\ln")
        .unicode("ln")
        .aliases(&["ln"]),
    unary("sqrt", Elementary).units(UnitsRule::SquareRoot),
    row("atan2", (2, 2), Elementary)
        .real()
        .units(UnitsRule::CommonThenPure),
    // ── Piecewise ───────────────────────────────────────────────────────────
    unary("abs", Piecewise)
        .even()
        .real()
        .units(UnitsRule::SameUnit)
        .aliases(&["Abs"]),
    unary("sign", Piecewise)
        .latex(r"\operatorname{sign}")
        .odd()
        .real()
        .units(UnitsRule::PureValue),
    unary("heaviside", Piecewise)
        .real()
        .units(UnitsRule::PureValue),
    unary("diracdelta", Piecewise)
        .even()
        .units(UnitsRule::Unsupported),
    unary("floor", Piecewise).real(),
    unary("ceil", Piecewise).real(),
    unary("round", Piecewise)
        .latex(r"\operatorname{round}")
        .real(),
    // ── Complex parts ───────────────────────────────────────────────────────
    unary("conjugate", ComplexPart)
        .odd()
        .real()
        .units(UnitsRule::SameUnit),
    unary("re", ComplexPart)
        .odd()
        .real()
        .units(UnitsRule::SameUnit),
    unary("im", ComplexPart)
        .odd()
        .real()
        .units(UnitsRule::SameUnit),
    unary("arg", ComplexPart).real().units(UnitsRule::PureValue),
    // ── Extrema ─────────────────────────────────────────────────────────────
    row("min", (2, UNBOUNDED), Extremum)
        .real()
        .units(UnitsRule::CommonUnit),
    row("max", (2, UNBOUNDED), Extremum)
        .real()
        .units(UnitsRule::CommonUnit),
    // ── Error functions, Gamma family, Lambert W ───────────────────────────
    unary("erf", Special)
        .latex(r"\operatorname{erf}")
        .odd()
        .real(),
    unary("erfc", Special).latex(r"\operatorname{erfc}").real(),
    unary("erfi", Special).odd().real(),
    unary("gamma", Special).latex(r"\Gamma").unicode("Γ").real(),
    unary("digamma", Special).latex(r"\psi").unicode("ψ").real(),
    unary("trigamma", Special)
        .latex(r"\psi_1")
        .unicode("ψ₁")
        .real(),
    row("polygamma", (2, 2), Special),
    unary("loggamma", Special),
    row("beta", (2, 2), Special)
        .latex(r"\mathrm{B}")
        .unicode("B")
        .real(),
    row("uppergamma", (2, 2), Special)
        .latex(r"\Gamma")
        .unicode("Γ"),
    row("lowergamma", (2, 2), Special)
        .latex(r"\gamma")
        .unicode("γ"),
    unary("lambert_w", Special).latex("W").unicode("W"),
    unary("lambert_wm1", Special)
        .latex(r"W_{-1}")
        .unicode("W₋₁"),
    // ── Bessel, Airy, zeta, polylogarithm ──────────────────────────────────
    unary("bessel_j0", Special)
        .latex("J_0")
        .unicode("J₀")
        .even()
        .real(),
    unary("bessel_j1", Special)
        .latex("J_1")
        .unicode("J₁")
        .odd()
        .real(),
    row("bessel_j", (2, 2), Special),
    row("bessel_y", (2, 2), Special),
    row("bessel_i", (2, 2), Special),
    row("bessel_k", (2, 2), Special),
    row("spherical_jn", (2, 2), Special),
    row("spherical_yn", (2, 2), Special),
    row("hankel1", (2, 2), Special),
    row("hankel2", (2, 2), Special),
    unary("airy_ai", Special).real(),
    unary("airy_bi", Special).real(),
    unary("airy_ai_prime", Special).real(),
    unary("airy_bi_prime", Special).real(),
    unary("zeta", Special).real(),
    unary("zeta_prime", Special).real(),
    row("zeta_deriv", (2, 2), Special),
    row("hurwitz_zeta", (2, 2), Special),
    row("polylog", (2, 2), Special),
    unary("dilog", Special)
        .latex(r"\operatorname{Li}_2")
        .unicode("Li₂"),
    // ── Exponential-integral family, Fresnel integrals ─────────────────────
    unary("Ei", Special)
        .latex(r"\operatorname{Ei}")
        .unicode("Ei")
        .real(),
    unary("li", Special)
        .latex(r"\operatorname{li}")
        .unicode("li"),
    unary("Si", Special)
        .latex(r"\operatorname{Si}")
        .unicode("Si")
        .odd()
        .real(),
    unary("Ci", Special)
        .latex(r"\operatorname{Ci}")
        .unicode("Ci"),
    unary("Shi", Special)
        .latex(r"\operatorname{Shi}")
        .unicode("Shi")
        .odd()
        .real(),
    unary("Chi", Special)
        .latex(r"\operatorname{Chi}")
        .unicode("Chi"),
    unary("fresnels", Special)
        .latex("S")
        .unicode("S")
        .odd()
        .real(),
    unary("fresnelc", Special)
        .latex("C")
        .unicode("C")
        .odd()
        .real(),
    // ── Elliptic integrals and functions ───────────────────────────────────
    unary("EllipticK", Special),
    row("EllipticE", (1, 2), Special),
    row("EllipticF", (2, 2), Special),
    row("EllipticPi", (3, 3), Special),
    row("JacobiSN", (2, 2), Special),
    row("JacobiCN", (2, 2), Special),
    row("JacobiDN", (2, 2), Special),
    row("JacobiAmplitude", (2, 2), Special),
    row("WeierstrassP", (3, 3), Special),
    row("WeierstrassPPrime", (3, 3), Special),
    // ── Generalized hypergeometric `hyper(p, q, a…, b…, z)` ────────────────
    // The count must also equal `p + q + 3`, which `crate::specfun::hyper`
    // checks (a malformed node is kept and declined, never indexed).
    row("hyper", (3, UNBOUNDED), Special),
    // ── Orthogonal polynomials `[n, params…, x]` ───────────────────────────
    row("legendre_p", (2, 2), OrthogonalPolynomial),
    row("hermite_h", (2, 2), OrthogonalPolynomial),
    row("hermite_he", (2, 2), OrthogonalPolynomial),
    row("laguerre_l", (2, 2), OrthogonalPolynomial),
    row("chebyshev_t", (2, 2), OrthogonalPolynomial),
    row("chebyshev_u", (2, 2), OrthogonalPolynomial),
    row("assoc_legendre_p", (3, 3), OrthogonalPolynomial),
    row("assoc_laguerre_l", (3, 3), OrthogonalPolynomial),
    row("gegenbauer_c", (3, 3), OrthogonalPolynomial),
    row("jacobi_p", (4, 4), OrthogonalPolynomial),
];

/// The row for `name` (a canonical primitive name, not an alias).
pub(crate) fn lookup(name: &str) -> Option<&'static Facts> {
    use std::collections::HashMap;
    use std::sync::OnceLock;
    type Index = HashMap<&'static str, &'static Facts, foldhash::fast::FixedState>;
    static INDEX: OnceLock<Index> = OnceLock::new();
    INDEX
        .get_or_init(|| BUILTIN.iter().map(|f| (f.name, f)).collect())
        .get(name)
        .copied()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::primitive::PrimitiveRegistry;
    use std::collections::BTreeSet;

    #[test]
    fn facts_cover_exactly_the_registered_primitives() {
        let reg = PrimitiveRegistry::dispatch_registry();
        let registered: BTreeSet<String> = reg
            .coverage_report()
            .rows
            .into_iter()
            .map(|r| r.name)
            .collect();
        let rows: BTreeSet<String> = BUILTIN.iter().map(|f| f.name.to_string()).collect();
        assert_eq!(
            BUILTIN.len(),
            rows.len(),
            "a primitive has two rows in primitive::facts::BUILTIN"
        );
        let missing: Vec<_> = registered.difference(&rows).collect();
        let extra: Vec<_> = rows.difference(&registered).collect();
        assert!(
            missing.is_empty() && extra.is_empty(),
            "primitive::facts::BUILTIN out of step with the registry: \
             registered without a row {missing:?}, row without a primitive {extra:?}"
        );
    }

    #[test]
    fn aliases_are_not_node_names() {
        for f in BUILTIN {
            for a in f.aliases {
                assert!(
                    lookup(a).is_none(),
                    "alias {a} of {} is a primitive",
                    f.name
                );
            }
        }
    }

    #[test]
    fn parity_is_only_claimed_for_unary_functions() {
        for f in BUILTIN {
            if f.parity != Parity::Neither {
                assert_eq!(f.arity, (1, 1), "{}", f.name);
            }
        }
    }
}
