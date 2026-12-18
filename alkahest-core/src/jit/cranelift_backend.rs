//! Cranelift Tier-1 JIT backend for symbolic expression evaluation.
//!
//! Cranelift (the Wasmtime code generator) is written in pure Rust and requires
//! no system LLVM installation, making it suitable for inclusion in the default
//! PyPI wheel.  It compiles ~10× faster than LLVM at the cost of ~10–20% slower
//! generated code — the right trade-off for interactive notebook use.
//!
//! # Architecture
//!
//! ```text
//! ExprId ──► topo_sort ──► codegen_node ──► Cranelift IR ──► JITModule
//!                                                          ──► fn(*const f64, u64) -> f64
//! ```
//!
//! Math functions (sin, cos, exp, log, sqrt, tan, abs, pow) are implemented as
//! `extern "C"` trampolines and registered with the `JITBuilder` so Cranelift
//! can call them as imported symbols.

use super::{
    registry, topo_sort, CompileTier, CompiledFn, CompiledFnInner, JitColsFn, JitError, JitScalarFn,
};
use crate::kernel::eval_const::{
    has_hw_fma, pow_f64_narrow, powi_with, small_integer_exponent, sqrt_pow_with, FloatOps,
};
use crate::kernel::{integer_to_f64, rational_to_f64, ExprData, ExprId, ExprPool, IdSet};
use crate::primitive::Primitive;
use cranelift_codegen::ir::{
    condcodes::{FloatCC, IntCC},
    types, AbiParam, BlockArg, InstBuilder, MemFlags, StackSlot, StackSlotData, StackSlotKind,
    Value,
};
use cranelift_codegen::{settings, settings::Configurable};
use cranelift_frontend::{FunctionBuilder, FunctionBuilderContext};
use cranelift_jit::{JITBuilder, JITModule};
use cranelift_module::{default_libcall_names, FuncId, Linkage, Module};
use std::collections::HashMap;
use std::ops::{Deref, DerefMut};

// ---------------------------------------------------------------------------
// Owned JIT module — frees its code pages on drop
// ---------------------------------------------------------------------------

/// A [`JITModule`] that returns its memory to the OS when it is dropped.
///
/// `cranelift_jit` cannot know whether a function pointer it handed out is
/// still in use, so its own `Drop` deliberately *leaks* every mapping
/// (`mem::forget` on each allocation) and leaves releasing them to the
/// `unsafe` [`JITModule::free_memory`]. Nothing called that, so every
/// compile-and-drop kept its code, read-only and writable pages mapped for
/// the life of the process: about 4 kB resident per compile, so 20 000
/// compiles grew the process by 80 MB.
///
/// Freeing is sound here because of where the pointers live. The scalar and
/// bulk entry points of a compiled function are stored only inside the
/// [`CompiledFnInner::Cranelift`] variant that also owns this module; they
/// are never handed out, and every call goes through `&CompiledFn`. The module
/// is therefore dropped only once no call can be in flight and none can start.
///
/// The wrapper is taken on as soon as the module exists, so a compile that
/// fails half-way (after some functions were already defined) frees its pages
/// too.
pub(super) struct OwnedJitModule(Option<JITModule>);

impl OwnedJitModule {
    fn new(module: JITModule) -> Self {
        Self(Some(module))
    }
}

impl Deref for OwnedJitModule {
    type Target = JITModule;
    fn deref(&self) -> &JITModule {
        self.0.as_ref().expect("JIT module used after it was freed")
    }
}

impl DerefMut for OwnedJitModule {
    fn deref_mut(&mut self) -> &mut JITModule {
        self.0.as_mut().expect("JIT module used after it was freed")
    }
}

impl Drop for OwnedJitModule {
    fn drop(&mut self) {
        if let Some(module) = self.0.take() {
            // SAFETY: see the type's documentation — every pointer into this
            // module's memory is owned by the value being dropped.
            unsafe { module.free_memory() };
            #[cfg(test)]
            FREED_MODULES.with(|n| n.set(n.get() + 1));
        }
    }
}

#[cfg(test)]
thread_local! {
    /// Modules freed on this thread — lets a test observe the release path
    /// without depending on RSS, which parallel tests make noisy.
    static FREED_MODULES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

// ---------------------------------------------------------------------------
// Math trampolines — extern "C" wrappers called by JIT-compiled code
// ---------------------------------------------------------------------------

extern "C" fn tramp_sin(x: f64) -> f64 {
    x.sin()
}
extern "C" fn tramp_cos(x: f64) -> f64 {
    x.cos()
}
extern "C" fn tramp_exp(x: f64) -> f64 {
    x.exp()
}
extern "C" fn tramp_log(x: f64) -> f64 {
    x.ln()
}
extern "C" fn tramp_sqrt(x: f64) -> f64 {
    x.sqrt()
}
extern "C" fn tramp_tan(x: f64) -> f64 {
    x.tan()
}
extern "C" fn tramp_abs(x: f64) -> f64 {
    x.abs()
}
/// `pow_f64_narrow`: the interpreter's kernel for an exponent known only at
/// run time (a constant exponent is specialised at compile time instead).
extern "C" fn tramp_pow(base: f64, exp: f64) -> f64 {
    pow_f64_narrow(base, exp)
}
extern "C" fn tramp_sinh(x: f64) -> f64 {
    x.sinh()
}
extern "C" fn tramp_cosh(x: f64) -> f64 {
    x.cosh()
}
extern "C" fn tramp_tanh(x: f64) -> f64 {
    x.tanh()
}
extern "C" fn tramp_asin(x: f64) -> f64 {
    x.asin()
}
extern "C" fn tramp_acos(x: f64) -> f64 {
    x.acos()
}
extern "C" fn tramp_atan(x: f64) -> f64 {
    x.atan()
}
extern "C" fn tramp_asinh(x: f64) -> f64 {
    x.asinh()
}
extern "C" fn tramp_acosh(x: f64) -> f64 {
    x.acosh()
}
extern "C" fn tramp_atanh(x: f64) -> f64 {
    x.atanh()
}
extern "C" fn tramp_floor(x: f64) -> f64 {
    x.floor()
}
extern "C" fn tramp_ceil(x: f64) -> f64 {
    x.ceil()
}
extern "C" fn tramp_round(x: f64) -> f64 {
    x.round()
}
extern "C" fn tramp_fma(a: f64, b: f64, c: f64) -> f64 {
    crate::kernel::eval_const::fma_exact(a, b, c)
}
/// Matches `SignPrimitive::numeric_f64`: `0` for `x == 0`, `±1` otherwise.
extern "C" fn tramp_sign(x: f64) -> f64 {
    if x > 0.0 {
        1.0
    } else if x < 0.0 {
        -1.0
    } else {
        0.0
    }
}

// ---------------------------------------------------------------------------
// Registry primitives with no dedicated trampoline
// ---------------------------------------------------------------------------

/// Evaluate a one-argument registry primitive for compiled code.
///
/// `prim` points at a `&'static dyn Primitive` owned by the compiled function
/// (see [`CraneliftCode::prims`]); `fail` is set to 1 when the kernel has no
/// value at this point — the interpreter's `None`, which turns the whole
/// evaluation into `NaN` — and to 0 otherwise. A panic in a kernel is caught
/// here (unwinding out of an `extern "C"` function would abort the process)
/// and reported as a failure.
extern "C" fn tramp_prim1(prim: *const &'static dyn Primitive, a: f64, fail: *mut u8) -> f64 {
    // SAFETY: `prim` is the address of an element of the boxed slice that the
    // compiled function owns for as long as its code can run; `fail` is a
    // stack slot of the calling frame.
    let p: &'static dyn Primitive = unsafe { *prim };
    let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| p.numeric_f64(&[a])))
        .ok()
        .flatten();
    unsafe { *fail = u8::from(r.is_none()) };
    r.unwrap_or(f64::NAN)
}

/// [`tramp_prim1`] for any other arity: `args` points at `n` values.
extern "C" fn tramp_primn(
    prim: *const &'static dyn Primitive,
    args: *const f64,
    n: u64,
    fail: *mut u8,
) -> f64 {
    // SAFETY: as in `tramp_prim1`; `args` is a stack slot of the calling frame
    // holding `n` initialised values.
    let p: &'static dyn Primitive = unsafe { *prim };
    let vals = unsafe { std::slice::from_raw_parts(args, n as usize) };
    let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| p.numeric_f64(vals)))
        .ok()
        .flatten();
    unsafe { *fail = u8::from(r.is_none()) };
    r.unwrap_or(f64::NAN)
}

// ---------------------------------------------------------------------------
// Helper: declared function IDs for math imports
// ---------------------------------------------------------------------------

struct MathFuncIds {
    sin_id: FuncId,
    cos_id: FuncId,
    exp_id: FuncId,
    log_id: FuncId,
    sqrt_id: FuncId,
    tan_id: FuncId,
    abs_id: FuncId,
    pow_id: FuncId,
    sinh_id: FuncId,
    cosh_id: FuncId,
    tanh_id: FuncId,
    asin_id: FuncId,
    acos_id: FuncId,
    atan_id: FuncId,
    asinh_id: FuncId,
    acosh_id: FuncId,
    atanh_id: FuncId,
    floor_id: FuncId,
    ceil_id: FuncId,
    round_id: FuncId,
    sign_id: FuncId,
    prim1_id: FuncId,
    primn_id: FuncId,
}

impl MathFuncIds {
    /// The dedicated trampoline for a one-argument head, if it has one.
    fn unary(&self, name: &str) -> Option<FuncId> {
        Some(match name {
            "sin" => self.sin_id,
            "cos" => self.cos_id,
            "exp" => self.exp_id,
            "log" => self.log_id,
            "sqrt" => self.sqrt_id,
            "tan" => self.tan_id,
            "abs" => self.abs_id,
            "sinh" => self.sinh_id,
            "cosh" => self.cosh_id,
            "tanh" => self.tanh_id,
            "asin" => self.asin_id,
            "acos" => self.acos_id,
            "atan" => self.atan_id,
            "asinh" => self.asinh_id,
            "acosh" => self.acosh_id,
            "atanh" => self.atanh_id,
            "floor" => self.floor_id,
            "ceil" => self.ceil_id,
            "round" => self.round_id,
            "sign" => self.sign_id,
            _ => return None,
        })
    }
}

/// True when `node` is a `Func` that is evaluated through its registry
/// primitive (no dedicated trampoline), and so can fail at a point.
fn is_generic_call(node: ExprId, pool: &ExprPool, math: &MathFuncIds) -> bool {
    pool.with(node, |d| match d {
        ExprData::Func { name, .. } if name == crate::poly::root_of::ROOT_OF => false,
        ExprData::Func { name, args } => !(args.len() == 1 && math.unary(name).is_some()),
        _ => false,
    })
}

// ---------------------------------------------------------------------------
// FloatOps over Cranelift IR — the shared power kernels, emitted inline
// ---------------------------------------------------------------------------

/// The lane type of the two-point SIMD loop.
const VEC: types::Type = types::F64X2;

/// An `f64` constant, splatted to both lanes in vector code.
fn konst_v(builder: &mut FunctionBuilder<'_>, v: f64, vec: bool) -> Value {
    let c = builder.ins().f64const(v);
    if vec {
        builder.ins().splat(VEC, c)
    } else {
        c
    }
}

/// `if mask { a } else { b }`: a scalar `select`, or a lane-wise
/// `bitselect` on a vector comparison mask.
fn select_v(
    builder: &mut FunctionBuilder<'_>,
    mask: Value,
    a: Value,
    b: Value,
    vec: bool,
) -> Value {
    if vec {
        let m = builder.ins().bitcast(
            VEC,
            MemFlags::new().with_endianness(cranelift_codegen::ir::Endianness::Little),
            mask,
        );
        builder.ins().bitselect(m, a, b)
    } else {
        builder.ins().select(mask, a, b)
    }
}

struct ClifOps<'a, 'b> {
    builder: &'a mut FunctionBuilder<'b>,
    /// Emit two-lane vector code (every operation lane-wise, so each lane
    /// rounds exactly as the scalar code does).
    vec: bool,
}

impl FloatOps for ClifOps<'_, '_> {
    type V = Value;
    fn konst(&mut self, v: f64) -> Value {
        konst_v(self.builder, v, self.vec)
    }
    fn add(&mut self, a: Value, b: Value) -> Value {
        self.builder.ins().fadd(a, b)
    }
    fn mul(&mut self, a: Value, b: Value) -> Value {
        self.builder.ins().fmul(a, b)
    }
    fn div(&mut self, a: Value, b: Value) -> Value {
        self.builder.ins().fdiv(a, b)
    }
    fn neg(&mut self, a: Value) -> Value {
        self.builder.ins().fneg(a)
    }
    fn fma(&mut self, a: Value, b: Value, c: Value) -> Value {
        self.builder.ins().fma(a, b, c)
    }
    fn sqrt(&mut self, a: Value) -> Value {
        self.builder.ins().sqrt(a)
    }
    fn select_finite(&mut self, t: Value, a: Value, b: Value) -> Value {
        let abs = self.builder.ins().fabs(t);
        let inf = konst_v(self.builder, f64::INFINITY, self.vec);
        let c = self.builder.ins().fcmp(FloatCC::LessThan, abs, inf);
        select_v(self.builder, c, a, b, self.vec)
    }
    fn select_finite_nonzero(&mut self, t: Value, a: Value, b: Value) -> Value {
        let abs = self.builder.ins().fabs(t);
        let inf = konst_v(self.builder, f64::INFINITY, self.vec);
        let zero = konst_v(self.builder, 0.0, self.vec);
        let finite = self.builder.ins().fcmp(FloatCC::LessThan, abs, inf);
        // `NotEqual` is true for NaN, which `finite` excludes anyway (and
        // matches Rust's `!=`); `OrderedNotEqual` has no aarch64 lowering.
        let nonzero = self.builder.ins().fcmp(FloatCC::NotEqual, t, zero);
        let c = self.builder.ins().band(finite, nonzero);
        select_v(self.builder, c, a, b, self.vec)
    }
    fn select_neg_inf(&mut self, t: Value, a: Value, b: Value) -> Value {
        let ninf = konst_v(self.builder, f64::NEG_INFINITY, self.vec);
        let c = self.builder.ins().fcmp(FloatCC::Equal, t, ninf);
        select_v(self.builder, c, a, b, self.vec)
    }
}

// ---------------------------------------------------------------------------
// codegen_node — emit Cranelift IR for a single DAG node
// ---------------------------------------------------------------------------

/// Everything node emission needs besides the builder.
struct Codegen<'a> {
    pool: &'a ExprPool,
    math: &'a MathFuncIds,
    /// Address of each generic primitive's slot in [`CraneliftCode::prims`].
    prim_addr: &'a HashMap<String, i64>,
    /// One 8-byte slot the generic trampolines report failure through, and
    /// one for their arguments (sized for the widest call), if any.
    fail_slot: Option<StackSlot>,
    args_slot: Option<StackSlot>,
    /// `Add` nodes whose `Mul` arguments may be fused into the running sum
    /// with a hardware multiply-add (the Horner links of
    /// [`super::optimize`]); empty when nothing may be fused.
    fma_adds: &'a IdSet,
    /// Emit two-lane vector code (see [`simd_eligible`]).
    vec: bool,
    /// Emit `sqrt` as the instruction rather than a trampoline call (see
    /// [`SQRT_CALL_MIN_NODES`]).
    sqrt_inline: bool,
    /// Sums with at least this many arguments are folded as their
    /// arguments are emitted ([`WideSums`]).
    wide_sum_min_args: usize,
}

/// How [`compile_cranelift_code_with`] lowers a DAG. None of the choices
/// changes a result bit; they trade compile time against run time.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Lowering {
    /// Give the column entry point a two-lane vector loop
    /// ([`simd_eligible`]).
    simd: bool,
    /// See [`Codegen::sqrt_inline`].
    sqrt_inline: bool,
    /// See [`Codegen::wide_sum_min_args`].
    wide_sum_min_args: usize,
    /// Define the one-point entry as a function of its own. When `false`, a
    /// point runs as a one-point batch of the column entry
    /// ([`SCALAR_ENTRY_MAX_NODES`]).
    scalar_entry: bool,
}

impl Lowering {
    /// The choices [`compile_cranelift_code`] makes for a DAG.
    fn for_profile(profile: &DagProfile) -> Self {
        let simd = simd_eligible(profile);
        Lowering {
            simd,
            sqrt_inline: !profile.sqrt_call(),
            wide_sum_min_args: WIDE_SUM_MIN_ARGS,
            scalar_entry: !(simd && profile.calls == 0 && profile.nodes > SCALAR_ENTRY_MAX_NODES),
        }
    }
}

/// Above this many nodes, an **arithmetic-only** DAG (no trampoline calls)
/// that gets the vector column loop gets no separate one-point entry: a point
/// is a one-point batch of the column entry, whose tail splats it into both
/// lanes and keeps lane 0 — the same rounding, bit for bit.
///
/// Both entries are one large call-free block, and register allocation of
/// such a block is superlinear in its size: compiling the scalar entry cost
/// about as much as the column entry for the 2000-term arithmetic expressions
/// of #609 (`sqrt`-only and rational), which is why those still compiled about
/// twice as slowly as in 3.14 while evaluating 2–3× faster.
///
/// The price is the one-point call: it runs the two-lane body, so every
/// operation is done on both lanes — measured +15–45% per call on those
/// expressions (bigarith 3.9 → 5.6 µs). A DAG with trampoline calls keeps its
/// scalar entry: in vector code each call is made once per lane, which made a
/// one-point call +77% on an `exp`-carrying DAG, and such DAGs compile with
/// calls splitting the block anyway. Batch evaluation never uses the scalar
/// entry.
pub(super) const SCALAR_ENTRY_MAX_NODES: usize = 4096;

/// Call a math trampoline: directly, or once per lane in vector code (the
/// lanes are split out, evaluated by the same scalar function, and
/// reassembled).
fn call_math(
    builder: &mut FunctionBuilder<'_>,
    module: &mut JITModule,
    func_id: FuncId,
    args: &[Value],
    vec: bool,
) -> Value {
    let fref = module.declare_func_in_func(func_id, builder.func);
    if !vec {
        let call = builder.ins().call(fref, args);
        return builder.inst_results(call)[0];
    }
    let mut lanes = [None, None];
    for (l, slot) in lanes.iter_mut().enumerate() {
        let a: Vec<Value> = args
            .iter()
            .map(|&v| builder.ins().extractlane(v, l as u8))
            .collect();
        let call = builder.ins().call(fref, &a);
        *slot = Some(builder.inst_results(call)[0]);
    }
    let (l0, l1) = (lanes[0].expect("lane 0"), lanes[1].expect("lane 1"));
    let v = builder.ins().scalar_to_vector(VEC, l0);
    builder.ins().insertlane(v, l1, 1)
}

/// The one-argument heads with a dedicated trampoline (as
/// [`MathFuncIds::unary`]).
fn has_trampoline(name: &str) -> bool {
    matches!(
        name,
        "sin"
            | "cos"
            | "exp"
            | "log"
            | "sqrt"
            | "tan"
            | "abs"
            | "sinh"
            | "cosh"
            | "tanh"
            | "asin"
            | "acos"
            | "atan"
            | "asinh"
            | "acosh"
            | "atanh"
            | "floor"
            | "ceil"
            | "round"
            | "sign"
    )
}

/// Largest DAG (in nodes) given a vector loop.
const SIMD_MAX_NODES: usize = 20_000;

/// The vector loop needs at least this many arithmetic operations per
/// trampoline call (see [`DagProfile::call_heavy`]).
///
/// A call in the two-lane loop is two calls, with the lanes split out and
/// put back and every live vector spilled around them, so it saves nothing
/// and costs more; only the arithmetic between calls runs twice as fast.
/// Measured on lambda-lab-machine (Zen 2), per point, vector vs scalar
/// loop: 2000 damped oscillatory terms (9 operations per call)
/// 24.5 vs 18.6 µs; `trig30` (3.6) 650 vs 600 ns; 200 such terms (9.3)
/// break even; a rational sum with 32 `sin` calls (26 per call) 360 vs
/// 400 ns, with 8 (95) 118 vs 193 ns. A vector body also takes longer to
/// compile than a scalar one.
pub(super) const SIMD_MIN_OPS_PER_CALL: usize = 16;

/// A call-heavy function (see [`DagProfile::call_heavy`]) larger than this
/// many nodes calls the `sqrt` trampoline instead of emitting the
/// instruction.
///
/// In a large single-block function the calls are what keeps Cranelift's
/// register allocator fast: everything live is spilled around a call, so
/// live ranges are split there. Inlining `sqrt` leaves long call-free
/// stretches, and allocating them is superlinear in the function size. For
/// the 2000-term expression of the `jit_compile_large` benchmark (a third
/// of its terms are `w·sqrt(…)·log(…)`, the `log` shared) the inline
/// instruction cost 2.3 µs per point less to evaluate (18.5 vs 20.8 µs) and
/// 230 ms more to compile (two functions, 2 × ~210 vs 2 × ~95 ms of
/// register allocation). Below this size the allocator is cheap either way
/// (200 terms: 22 ms both ways) and the instruction is kept. Both compute
/// the correctly rounded square root, so the results are the same bits.
pub(super) const SQRT_CALL_MIN_NODES: usize = 4096;

/// What the code of a DAG will spend its time on, for the choices of
/// [`compile_cranelift_code`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct DagProfile {
    /// Distinct nodes below the outputs (inputs included).
    pub(super) nodes: usize,
    /// Trampoline calls per point: one-argument math functions other than
    /// `abs`, `sqrt` and `sign`, powers with an exponent that is not a small
    /// integer or `1/2`, and generic primitives.
    pub(super) calls: usize,
    /// Arithmetic operations per point (an estimate: an `n`-ary sum `n`, an
    /// `n`-ary product `n − 1`, an integer power about `log₂ n + 1`).
    pub(super) ops: usize,
    /// Every node has a two-lane lowering: a number, an input or constant
    /// symbol, `Add`, `Mul`, `Pow` or a one-argument math function with a
    /// trampoline (no generic primitive that can fail at a point, no
    /// `RootOf`), and there are at most [`SIMD_MAX_NODES`] nodes.
    pub(super) vectorisable: bool,
}

impl DagProfile {
    pub(super) fn of(outputs: &[ExprId], inputs: &[ExprId], pool: &ExprPool) -> Self {
        let mut p = DagProfile {
            nodes: 0,
            calls: 0,
            ops: 0,
            vectorisable: true,
        };
        let inputs: IdSet = inputs.iter().copied().collect();
        let mut seen = IdSet::default();
        for &root in outputs {
            for node in topo_sort(root, pool) {
                if !seen.insert(node) || inputs.contains(&node) {
                    continue;
                }
                pool.with(node, |d| {
                    let (vector, calls, ops) = match d {
                        ExprData::Symbol { name, .. } => (
                            crate::eval::symbols::constant_value_f64(name).is_some(),
                            0,
                            0,
                        ),
                        ExprData::Integer(_) | ExprData::Rational(_) | ExprData::Float(_) => {
                            (true, 0, 0)
                        }
                        ExprData::Add(a) => (true, 0, a.len()),
                        ExprData::Mul(a) => (true, 0, a.len().saturating_sub(1)),
                        ExprData::Pow { exp, .. } => {
                            let (calls, ops) = match pool.with(*exp, constant_f64) {
                                Some(0.5) => (0, 1),
                                // As `codegen_node` lowers it: without a
                                // hardware FMA only `-1..=2` is inlined.
                                Some(v) => match small_integer_exponent(v) {
                                    Some(n) if (-1..=2).contains(&n) || has_hw_fma() => {
                                        (0, n.unsigned_abs().max(2).ilog2() as usize + 1)
                                    }
                                    _ => (1, 0),
                                },
                                None => (1, 0),
                            };
                            (true, calls, ops)
                        }
                        ExprData::Func { name, args } => {
                            let vector = name != crate::poly::root_of::ROOT_OF
                                && args.len() == 1
                                && has_trampoline(name);
                            match name.as_str() {
                                "abs" | "sqrt" | "sign" => (vector, 0, 1),
                                _ => (vector, 1, 0),
                            }
                        }
                        _ => (false, 0, 0),
                    };
                    p.vectorisable &= vector;
                    p.calls += calls;
                    p.ops += ops;
                });
            }
        }
        p.nodes = seen.len();
        p.vectorisable &= p.nodes <= SIMD_MAX_NODES;
        p
    }

    /// Fewer than [`SIMD_MIN_OPS_PER_CALL`] operations per trampoline call:
    /// the time per point is mostly the calls'.
    pub(super) fn call_heavy(&self) -> bool {
        self.ops < SIMD_MIN_OPS_PER_CALL * self.calls
    }

    /// `sqrt` is called through its trampoline ([`SQRT_CALL_MIN_NODES`]).
    pub(super) fn sqrt_call(&self) -> bool {
        self.call_heavy() && self.nodes > SQRT_CALL_MIN_NODES
    }
}

/// The value of a numeric literal.
fn constant_f64(d: &ExprData) -> Option<f64> {
    match d {
        ExprData::Integer(n) => Some(integer_to_f64(&n.0)),
        ExprData::Rational(r) => Some(rational_to_f64(&r.0)),
        ExprData::Float(f) => Some(f.inner.to_f64()),
        _ => None,
    }
}

/// Whether the column loop of `outputs` gets a two-lane vector body: the DAG
/// must be [vectorisable](DagProfile::vectorisable) and not
/// [call-heavy](DagProfile::call_heavy), the host must have a hardware FMA
/// (the fused sums and power kernels emit it), and the environment variable
/// `ALKAHEST_JIT_SIMD` must not be `0`/`false`/`off`/`no`.
///
/// Each lane executes exactly the scalar loop's operation sequence (IEEE
/// lane-wise arithmetic, the same constants, the same fused multiply-adds,
/// the same trampolines), so the vector loop's results are bitwise those
/// of the scalar loop.
fn simd_eligible(profile: &DagProfile) -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let on = *ENABLED.get_or_init(|| {
        !matches!(
            std::env::var("ALKAHEST_JIT_SIMD")
                .map(|v| v.to_ascii_lowercase())
                .as_deref(),
            Ok("0" | "false" | "off" | "no")
        )
    });
    on && has_hw_fma()
        && cfg!(target_arch = "x86_64")
        && profile.vectorisable
        && !profile.call_heavy()
}

/// How an `Add` node is accumulated: the order its arguments are folded
/// into the running sum, and whether its products are fused into it.
///
/// A plain sum is seeded with `+0.0` (like the interpreter, so an
/// all-(-0.0) sum is `+0.0` in both) and adds its arguments in order. A sum
/// in `fma_adds` — a Horner link, or a sum common-pair elimination rewrote —
/// was reassociated by the optimiser, so fusing its products is as
/// legitimate as the rewrite itself: it adds its non-product arguments
/// first, then multiply-adds its products. The products' own `fmul` chains
/// become dead and are removed. No `+0.0` seed either: a reassociated sum
/// does not preserve the sign of a zero result anyway. Without a hardware
/// FMA the products are multiplied and added separately.
///
/// [`codegen_node`] folds a sum in one go once every argument is emitted;
/// [`emit_point`] folds a wide one argument by argument as the arguments
/// are emitted. Both go through [`SumPlan::fold`], so they emit the same
/// operations on the same operands in the same order.
struct SumPlan {
    fused: bool,
    order: Vec<ExprId>,
}

impl SumPlan {
    fn new(node: ExprId, args: &[ExprId], cg: &Codegen<'_>) -> Self {
        if !cg.fma_adds.contains(&node) {
            return SumPlan {
                fused: false,
                order: args.to_vec(),
            };
        }
        let is_product = |a: &ExprId| {
            cg.pool
                .with(*a, |d| matches!(d, ExprData::Mul(fs) if fs.len() >= 2))
        };
        let mut order: Vec<ExprId> = args.iter().copied().filter(|a| !is_product(a)).collect();
        order.extend(args.iter().copied().filter(is_product));
        SumPlan { fused: true, order }
    }

    /// The running sum before the first argument.
    fn seed(&self, builder: &mut FunctionBuilder<'_>, vec: bool) -> Option<Value> {
        (!self.fused).then(|| konst_v(builder, 0.0, vec))
    }

    /// Add argument `a` (already emitted) to the running sum `acc`.
    fn fold(
        &self,
        acc: Option<Value>,
        a: ExprId,
        cg: &Codegen<'_>,
        values: &HashMap<ExprId, Value>,
        builder: &mut FunctionBuilder<'_>,
    ) -> Result<Value, JitError> {
        let get = |id: &ExprId, what: &str| -> Result<Value, JitError> {
            values
                .get(id)
                .copied()
                .ok_or_else(|| JitError::CompilationFailed(format!("missing {what}")))
        };
        let factors = if self.fused {
            cg.pool.with(a, |d| match d {
                ExprData::Mul(fs) if fs.len() >= 2 => Some(fs.clone()),
                _ => None,
            })
        } else {
            None
        };
        let Some(fs) = factors else {
            let v = get(&a, "Add child")?;
            return Ok(match acc {
                None => v,
                Some(s) => builder.ins().fadd(s, v),
            });
        };
        let fuse = has_hw_fma();
        let (last, rest) = fs.split_last().unwrap_or_else(|| unreachable!());
        let mut p = get(&rest[0], "Mul child")?;
        for f in &rest[1..] {
            let v = get(f, "Mul child")?;
            p = builder.ins().fmul(p, v);
        }
        let l = get(last, "Mul child")?;
        Ok(match acc {
            None => builder.ins().fmul(p, l),
            // x86's `vfmadd213` overwrites its first operand. In a
            // two-factor link `v·acc` the canonical order puts the
            // variable `v` (older, smaller id) first, and `v` stays
            // live for the rest of the scheme, so every link paid a
            // register copy. The running value `acc` dies here:
            // passing it first lets the result take its register.
            // The product is exact inside an FMA, so the order of the
            // factors does not change the result.
            Some(s) if fuse && rest.len() == 1 => builder.ins().fma(l, p, s),
            Some(s) if fuse => builder.ins().fma(p, l, s),
            Some(s) => {
                let m = builder.ins().fmul(p, l);
                builder.ins().fadd(s, m)
            }
        })
    }

    /// The value of the sum once every argument is folded in.
    fn finish(&self, acc: Option<Value>, builder: &mut FunctionBuilder<'_>, vec: bool) -> Value {
        acc.unwrap_or_else(|| konst_v(builder, 0.0, vec))
    }
}

/// The emitted value of a node, and — for a generic call — its failure flag.
struct Emitted {
    value: Value,
    fail: Option<Value>,
}

fn codegen_node(
    node: ExprId,
    cg: &Codegen<'_>,
    values: &HashMap<ExprId, Value>,
    builder: &mut FunctionBuilder,
    module: &mut JITModule,
) -> Result<Emitted, JitError> {
    let pool = cg.pool;
    let math = cg.math;
    let get = |id: &ExprId, what: &str| -> Result<Value, JitError> {
        values
            .get(id)
            .copied()
            .ok_or_else(|| JitError::CompilationFailed(format!("missing {what}")))
    };
    let plain = |value| Ok(Emitted { value, fail: None });
    let vec = cg.vec;
    match pool.get(node) {
        ExprData::Integer(n) => plain(konst_v(builder, integer_to_f64(&n.0), vec)),
        ExprData::Rational(r) => plain(konst_v(builder, rational_to_f64(&r.0), vec)),
        ExprData::Float(f) => plain(konst_v(builder, f.inner.to_f64(), vec)),
        // `π` is a constant, not an input.  `load_inputs` has already
        // populated `values` for every declared input and the caller skips
        // those nodes, so an input *named* `pi` still wins; this arm is only
        // reached for a `pi` nobody declared.  Without it the compiled function
        // and [`crate::jit::eval_interp`] disagree about `sin(π·x)` — one
        // answers, the other refuses — and the agreement tests exist precisely
        // to stop that. `EulerGamma`, `Catalan` and `Glaisher` likewise.
        ExprData::Symbol { name, .. } => match crate::eval::symbols::constant_value_f64(&name) {
            Some(v) => plain(konst_v(builder, v, vec)),
            None => Err(JitError::UnsupportedNode(format!(
                "unbound symbol '{name}'"
            ))),
        },
        ExprData::Add(args) => {
            let plan = SumPlan::new(node, &args, cg);
            let mut acc = plan.seed(builder, vec);
            for &a in &plan.order {
                acc = Some(plan.fold(acc, a, cg, values, builder)?);
            }
            plain(plan.finish(acc, builder, vec))
        }
        ExprData::Mul(args) => {
            // The interpreter's `1.0 · a · …` seed is the identity on every
            // value (`1·x` is `x`, signed zeros and NaN included), so it is
            // not emitted.
            let mut acc: Option<Value> = None;
            for a in &args {
                let v = get(a, "Mul child")?;
                acc = Some(match acc {
                    None => v,
                    Some(p) => builder.ins().fmul(p, v),
                });
            }
            plain(acc.unwrap_or_else(|| konst_v(builder, 1.0, vec)))
        }
        ExprData::Pow { base, exp } => {
            let b = get(&base, "Pow base")?;
            // A constant exponent picks its kernel now, exactly as
            // `pow_f64_narrow` would at run time.
            let konst = match pool.get(exp) {
                ExprData::Integer(n) => Some(integer_to_f64(&n.0)),
                ExprData::Rational(r) => Some(rational_to_f64(&r.0)),
                ExprData::Float(f) => Some(f.inner.to_f64()),
                _ => None,
            };
            if let Some(v) = konst {
                if let Some(n) = small_integer_exponent(v) {
                    // Exactly the choice `powi_f64` makes at run time.
                    if (-1..=2).contains(&n) || has_hw_fma() {
                        return plain(powi_with(&mut ClifOps { builder, vec }, b, n));
                    }
                }
                if v == 0.5 {
                    return plain(sqrt_pow_with(&mut ClifOps { builder, vec }, b));
                }
            }
            let e = get(&exp, "Pow exp")?;
            plain(call_math(builder, module, math.pow_id, &[b, e], vec))
        }
        // A real algebraic number is a constant, computed now exactly as the
        // interpreter does; a non-real one has no `f64` value, which — like
        // the interpreter's `None` — makes every output reaching it `NaN`.
        ExprData::Func { .. } if vec && is_generic_call(node, pool, math) => Err(
            JitError::UnsupportedNode("a generic call in vector code".into()),
        ),
        ExprData::Func { name, .. } if vec && name == crate::poly::root_of::ROOT_OF => {
            Err(JitError::UnsupportedNode("RootOf in vector code".into()))
        }
        ExprData::Func { name, .. } if name == crate::poly::root_of::ROOT_OF => {
            match crate::poly::root_of::root_of_real_f64(node, pool) {
                Some(v) => plain(builder.ins().f64const(v)),
                None => Ok(Emitted {
                    value: builder.ins().f64const(f64::NAN),
                    fail: Some(builder.ins().iconst(types::I8, 1)),
                }),
            }
        }
        ExprData::Func { name, args } => {
            if args.len() == 1 {
                if let Some(func_id) = math.unary(&name) {
                    let a = get(&args[0], "Func arg")?;
                    // Inline what one instruction does exactly as the
                    // trampoline would (`f64::abs`, IEEE `sqrt`, the
                    // `tramp_sign` branches): no call, and vectorisable.
                    return plain(match name.as_str() {
                        "abs" => builder.ins().fabs(a),
                        "sqrt" if cg.sqrt_inline => builder.ins().sqrt(a),
                        "sign" => {
                            let zero = konst_v(builder, 0.0, vec);
                            let one = konst_v(builder, 1.0, vec);
                            let m_one = konst_v(builder, -1.0, vec);
                            let gt = builder.ins().fcmp(FloatCC::GreaterThan, a, zero);
                            let lt = builder.ins().fcmp(FloatCC::LessThan, a, zero);
                            let neg = select_v(builder, lt, m_one, zero, vec);
                            select_v(builder, gt, one, neg, vec)
                        }
                        _ => call_math(builder, module, func_id, &[a], vec),
                    });
                }
            }
            // Any other registered head runs its own `numeric_f64` kernel —
            // the one the interpreter calls — through a generic trampoline.
            let &addr = cg
                .prim_addr
                .get(name.as_str())
                .ok_or_else(|| JitError::UnsupportedNode(format!("function '{name}'")))?;
            let (fail_slot, ptr_ty) = (
                cg.fail_slot
                    .ok_or_else(|| JitError::CompilationFailed("no fail slot".into()))?,
                types::I64,
            );
            let prim = builder.ins().iconst(ptr_ty, addr);
            let fail_addr = builder.ins().stack_addr(ptr_ty, fail_slot, 0);
            let call = if args.len() == 1 {
                let a = get(&args[0], "Func arg")?;
                let r = module.declare_func_in_func(math.prim1_id, builder.func);
                builder.ins().call(r, &[prim, a, fail_addr])
            } else {
                let args_slot = cg
                    .args_slot
                    .ok_or_else(|| JitError::CompilationFailed("no args slot".into()))?;
                for (k, a) in args.iter().enumerate() {
                    let v = get(a, "Func arg")?;
                    builder.ins().stack_store(v, args_slot, (k * 8) as i32);
                }
                let args_addr = builder.ins().stack_addr(ptr_ty, args_slot, 0);
                let n = builder.ins().iconst(types::I64, args.len() as i64);
                let r = module.declare_func_in_func(math.primn_id, builder.func);
                builder.ins().call(r, &[prim, args_addr, n, fail_addr])
            };
            let value = builder.inst_results(call)[0];
            let fail = builder.ins().stack_load(types::I8, fail_slot, 0);
            Ok(Emitted {
                value,
                fail: Some(fail),
            })
        }
        other => Err(JitError::UnsupportedNode(format!("{other:?}"))),
    }
}

// ---------------------------------------------------------------------------
// Emitting the outputs of one evaluation point
// ---------------------------------------------------------------------------

/// What is being compiled: the output roots, their input variables, and the
/// pool they all live in.
#[derive(Clone, Copy)]
struct EvalTarget<'a> {
    outputs: &'a [ExprId],
    inputs: &'a [ExprId],
    pool: &'a ExprPool,
}

/// A sum with at least this many arguments is folded as its arguments are
/// emitted ([`WideSums`]).
const WIDE_SUM_MIN_ARGS: usize = 32;

/// Every this many arguments folded, a wide sum's running value is stored
/// to a scratch stack slot ([`WideSums`]).
const WIDE_SUM_PIN_EVERY: usize = 8;

/// A wide sum being folded: its plan, the running value and how far it got.
/// (See [`WideSums`].)
struct WideSum {
    plan: SumPlan,
    acc: Option<Value>,
    next: usize,
    folds: usize,
}

/// Wide sums being folded while their arguments are emitted.
///
/// Emitted in DAG order, a sum of `n` terms is added up only once all `n`
/// are computed, so all `n` are live at once; for the 2000 terms of the
/// `jit_compile_large` benchmark that makes Cranelift's register allocation
/// of the one-block function the bulk of the compile time. A sum with at
/// least [`Codegen::wide_sum_min_args`] arguments is instead folded into its
/// running value as soon as its next argument (in [`SumPlan`] order) has
/// been emitted. Cranelift's mid-end would still sink the pure additions to
/// the end, next to their only use, so every [`WIDE_SUM_PIN_EVERY`] folds
/// the running value is also stored to a scratch stack slot nothing reads:
/// the store is a side effect, which fixes where the additions before it
/// are computed. The additions are the ones [`codegen_node`] would emit, on
/// the same operands in the same order, so the result is the same bits.
#[derive(Default)]
struct WideSums {
    sums: Vec<WideSum>,
    by_node: HashMap<ExprId, usize>,
    /// Sums waiting for a node: their next argument.
    waiting: HashMap<ExprId, Vec<usize>>,
    pin: Option<StackSlot>,
}

impl WideSums {
    fn open(
        &mut self,
        node: ExprId,
        cg: &Codegen<'_>,
        values: &HashMap<ExprId, Value>,
        builder: &mut FunctionBuilder<'_>,
    ) -> Result<(), JitError> {
        if self.by_node.contains_key(&node) {
            return Ok(());
        }
        let Some(args) = cg.pool.with(node, |d| match d {
            ExprData::Add(a) if a.len() >= cg.wide_sum_min_args => Some(a.clone()),
            _ => None,
        }) else {
            return Ok(());
        };
        let plan = SumPlan::new(node, &args, cg);
        let acc = plan.seed(builder, cg.vec);
        let i = self.sums.len();
        self.sums.push(WideSum {
            plan,
            acc,
            next: 0,
            folds: 0,
        });
        self.by_node.insert(node, i);
        self.advance(i, cg, values, builder)
    }

    fn advance(
        &mut self,
        i: usize,
        cg: &Codegen<'_>,
        values: &HashMap<ExprId, Value>,
        builder: &mut FunctionBuilder<'_>,
    ) -> Result<(), JitError> {
        loop {
            let s = &mut self.sums[i];
            let Some(&a) = s.plan.order.get(s.next) else {
                return Ok(());
            };
            if !values.contains_key(&a) {
                self.waiting.entry(a).or_default().push(i);
                return Ok(());
            }
            let v = s.plan.fold(s.acc, a, cg, values, builder)?;
            s.acc = Some(v);
            s.next += 1;
            s.folds += 1;
            if s.folds % WIDE_SUM_PIN_EVERY == 0 && s.next < s.plan.order.len() {
                let slot = *self.pin.get_or_insert_with(|| {
                    builder.create_sized_stack_slot(StackSlotData::new(
                        StackSlotKind::ExplicitSlot,
                        16,
                        4,
                    ))
                });
                builder.ins().stack_store(v, slot, 0);
            }
        }
    }

    fn ready(
        &mut self,
        node: ExprId,
        cg: &Codegen<'_>,
        values: &HashMap<ExprId, Value>,
        builder: &mut FunctionBuilder<'_>,
    ) -> Result<(), JitError> {
        if let Some(ws) = self.waiting.remove(&node) {
            for i in ws {
                self.advance(i, cg, values, builder)?;
            }
        }
        Ok(())
    }

    fn close(
        &mut self,
        node: ExprId,
        cg: &Codegen<'_>,
        values: &HashMap<ExprId, Value>,
        builder: &mut FunctionBuilder<'_>,
    ) -> Result<Option<Value>, JitError> {
        let Some(&i) = self.by_node.get(&node) else {
            return Ok(None);
        };
        self.advance(i, cg, values, builder)?;
        let s = &self.sums[i];
        if s.next < s.plan.order.len() {
            return Err(JitError::CompilationFailed("wide sum not folded".into()));
        }
        Ok(Some(s.plan.finish(s.acc, builder, cg.vec)))
    }
}

/// Emit every output of one point, given the input values. Shared nodes are
/// emitted once and reused by every output that reaches them. An output that
/// reaches a generic call whose kernel failed is `NaN`, as the interpreter's
/// `None` is; outputs that do not reach it are unaffected.
fn emit_point(
    target: EvalTarget<'_>,
    cg: &Codegen<'_>,
    input_values: &[Value],
    builder: &mut FunctionBuilder,
    module: &mut JITModule,
) -> Result<Vec<Value>, JitError> {
    let EvalTarget {
        outputs,
        inputs,
        pool,
    } = target;
    let mut values: HashMap<ExprId, Value> = HashMap::new();
    // A symbol listed twice takes its value from the *last* position, as the
    // interpreter's environment does.
    for (&var, &v) in inputs.iter().zip(input_values) {
        values.insert(var, v);
    }
    let mut fails: HashMap<ExprId, Value> = HashMap::new();
    let mut sums = WideSums::default();
    for &root in outputs {
        let order = topo_sort(root, pool);
        for &node in &order {
            if !values.contains_key(&node) {
                sums.open(node, cg, &values, builder)?;
            }
        }
        for node in order {
            if values.contains_key(&node) {
                continue;
            }
            let value = match sums.close(node, cg, &values, builder)? {
                Some(v) => v,
                None => {
                    let e = codegen_node(node, cg, &values, builder, module)?;
                    if let Some(f) = e.fail {
                        fails.insert(node, f);
                    }
                    e.value
                }
            };
            values.insert(node, value);
            sums.ready(node, cg, &values, builder)?;
        }
    }
    let mut results = Vec::with_capacity(outputs.len());
    for &root in outputs {
        let r = *values
            .get(&root)
            .ok_or_else(|| JitError::CompilationFailed("root node not emitted".to_string()))?;
        if fails.is_empty() {
            results.push(r);
            continue;
        }
        let mut mask: Option<Value> = None;
        for node in topo_sort(root, pool) {
            if let Some(&f) = fails.get(&node) {
                mask = Some(match mask {
                    None => f,
                    Some(m) => builder.ins().bor(m, f),
                });
            }
        }
        results.push(match mask {
            None => r,
            Some(m) => {
                let nan = builder.ins().f64const(f64::NAN);
                builder.ins().select(m, nan, r)
            }
        })
    }
    Ok(results)
}

// ---------------------------------------------------------------------------
// compile — public entry points
// ---------------------------------------------------------------------------

/// The code Cranelift produced for a set of outputs, and what keeps it valid.
pub(super) struct CraneliftCode {
    /// `fn(*const f64, n) -> f64` for the first output (single-output
    /// compiles only).
    pub(super) scalar: Option<JitScalarFn>,
    /// The column entry point, see [`JitColsFn`].
    pub(super) cols: JitColsFn,
    /// Owns the code pages both pointers point into.
    pub(super) module: Box<OwnedJitModule>,
    /// The primitives the code calls through [`tramp_prim1`] /
    /// [`tramp_primn`]; the code holds the address of each element.
    pub(super) prims: Box<[&'static dyn Primitive]>,
}

/// Compile `expr` to a native function using the Cranelift JIT backend.
///
/// Returns a [`CompiledFn`] wrapping the generated code and keeping the
/// [`JITModule`] alive so the code pages remain valid. (The compile pipeline
/// calls [`compile_cranelift_fused`]; this unfused form serves the tests.)
#[cfg(test)]
pub fn compile_cranelift(
    expr: ExprId,
    inputs: &[ExprId],
    pool: &ExprPool,
) -> Result<CompiledFn, JitError> {
    compile_cranelift_fused(expr, inputs, pool, &IdSet::default())
}

/// [`compile_cranelift`], fusing the multiply-adds of the `Add` nodes in
/// `fma_adds` where the CPU has an FMA instruction.
pub(super) fn compile_cranelift_fused(
    expr: ExprId,
    inputs: &[ExprId],
    pool: &ExprPool,
    fma_adds: &IdSet,
) -> Result<CompiledFn, JitError> {
    let code = compile_cranelift_code(&[expr], inputs, pool, true, fma_adds)?;
    Ok(CompiledFn {
        inner: CompiledFnInner::Cranelift {
            fn_ptr: code.scalar,
            cols_fn: code.cols,
            _prims: code.prims,
            _module: code.module,
        },
        n_inputs: inputs.len(),
        tier: CompileTier::Cranelift,
        complex: None,
    })
}

/// Compile several outputs into one column entry point (shared
/// subexpressions are evaluated once per point).
pub(super) fn compile_cranelift_many(
    outputs: &[ExprId],
    inputs: &[ExprId],
    pool: &ExprPool,
    fma_adds: &IdSet,
) -> Result<CraneliftCode, JitError> {
    compile_cranelift_code(outputs, inputs, pool, false, fma_adds)
}

/// Compile with the two-lane vector column loop where the DAG allows it
/// ([`simd_eligible`]); should the vector code fail to compile, compile again
/// with the scalar loop alone.
fn compile_cranelift_code(
    outputs: &[ExprId],
    inputs: &[ExprId],
    pool: &ExprPool,
    want_scalar: bool,
    fma_adds: &IdSet,
) -> Result<CraneliftCode, JitError> {
    let lowering = Lowering::for_profile(&DagProfile::of(outputs, inputs, pool));
    if lowering.simd {
        if let Ok(code) =
            compile_cranelift_code_with(outputs, inputs, pool, want_scalar, fma_adds, lowering)
        {
            return Ok(code);
        }
    }
    let scalar = Lowering {
        simd: false,
        scalar_entry: true,
        ..lowering
    };
    compile_cranelift_code_with(outputs, inputs, pool, want_scalar, fma_adds, scalar)
}

fn compile_cranelift_code_with(
    outputs: &[ExprId],
    inputs: &[ExprId],
    pool: &ExprPool,
    want_scalar: bool,
    fma_adds: &IdSet,
    lowering: Lowering,
) -> Result<CraneliftCode, JitError> {
    let Lowering {
        simd,
        sqrt_inline,
        wide_sum_min_args,
        scalar_entry,
    } = lowering;
    let target = EvalTarget {
        outputs,
        inputs,
        pool,
    };

    // ------------------------------------------------------------------
    // 1. ISA — native host architecture, speed optimised
    // ------------------------------------------------------------------
    let mut flag_builder = settings::builder();
    // Disable PIC; we're doing in-process JIT so we don't need it.
    flag_builder.set("is_pic", "false").unwrap();
    // Use colocated call stubs for imports.
    flag_builder.set("use_colocated_libcalls", "false").unwrap();
    flag_builder.set("opt_level", "speed").unwrap();
    let flags = settings::Flags::new(flag_builder);

    let isa_builder = cranelift_native::builder()
        .map_err(|e| JitError::LlvmInitError(format!("Cranelift ISA builder: {e}")))?;
    let isa = isa_builder
        .finish(flags)
        .map_err(|e| JitError::CompilationFailed(format!("Cranelift ISA finish: {e}")))?;

    // ------------------------------------------------------------------
    // 2. JIT module — register math trampolines as known symbols
    // ------------------------------------------------------------------
    let mut jit_builder = JITBuilder::with_isa(isa, default_libcall_names());
    jit_builder.symbol("alkahest_sin", tramp_sin as *const u8);
    jit_builder.symbol("alkahest_cos", tramp_cos as *const u8);
    jit_builder.symbol("alkahest_exp", tramp_exp as *const u8);
    jit_builder.symbol("alkahest_log", tramp_log as *const u8);
    jit_builder.symbol("alkahest_sqrt", tramp_sqrt as *const u8);
    jit_builder.symbol("alkahest_tan", tramp_tan as *const u8);
    jit_builder.symbol("alkahest_abs", tramp_abs as *const u8);
    jit_builder.symbol("alkahest_pow", tramp_pow as *const u8);
    jit_builder.symbol("alkahest_sinh", tramp_sinh as *const u8);
    jit_builder.symbol("alkahest_cosh", tramp_cosh as *const u8);
    jit_builder.symbol("alkahest_tanh", tramp_tanh as *const u8);
    jit_builder.symbol("alkahest_asin", tramp_asin as *const u8);
    jit_builder.symbol("alkahest_acos", tramp_acos as *const u8);
    jit_builder.symbol("alkahest_atan", tramp_atan as *const u8);
    jit_builder.symbol("alkahest_asinh", tramp_asinh as *const u8);
    jit_builder.symbol("alkahest_acosh", tramp_acosh as *const u8);
    jit_builder.symbol("alkahest_atanh", tramp_atanh as *const u8);
    jit_builder.symbol("alkahest_floor", tramp_floor as *const u8);
    jit_builder.symbol("alkahest_ceil", tramp_ceil as *const u8);
    jit_builder.symbol("alkahest_round", tramp_round as *const u8);
    jit_builder.symbol("alkahest_sign", tramp_sign as *const u8);
    jit_builder.symbol("alkahest_prim1", tramp_prim1 as *const u8);
    // Where the ISA has no FMA instruction Cranelift lowers `fma` to a call to
    // the libcall `fma`; route it to the crate's exactly rounded one, not to
    // whatever the C library provides (MinGW's is not fused).
    jit_builder.symbol("fma", tramp_fma as *const u8);
    jit_builder.symbol("alkahest_primn", tramp_primn as *const u8);

    let mut module = OwnedJitModule::new(JITModule::new(jit_builder));

    // ------------------------------------------------------------------
    // 3. Declare imported math functions
    // ------------------------------------------------------------------
    let ptr_type = module.target_config().pointer_type();
    let mut f1_sig = module.make_signature();
    f1_sig.params.push(AbiParam::new(types::F64));
    f1_sig.returns.push(AbiParam::new(types::F64));

    let mut f2_sig = module.make_signature();
    f2_sig.params.push(AbiParam::new(types::F64));
    f2_sig.params.push(AbiParam::new(types::F64));
    f2_sig.returns.push(AbiParam::new(types::F64));

    let mut prim1_sig = module.make_signature();
    prim1_sig.params.push(AbiParam::new(ptr_type));
    prim1_sig.params.push(AbiParam::new(types::F64));
    prim1_sig.params.push(AbiParam::new(ptr_type));
    prim1_sig.returns.push(AbiParam::new(types::F64));

    let mut primn_sig = module.make_signature();
    primn_sig.params.push(AbiParam::new(ptr_type));
    primn_sig.params.push(AbiParam::new(ptr_type));
    primn_sig.params.push(AbiParam::new(types::I64));
    primn_sig.params.push(AbiParam::new(ptr_type));
    primn_sig.returns.push(AbiParam::new(types::F64));

    let decl = |module: &mut JITModule, name: &str, sig| {
        module
            .declare_function(name, Linkage::Import, sig)
            .map_err(|e| JitError::CompilationFailed(e.to_string()))
    };

    let math = MathFuncIds {
        sin_id: decl(&mut module, "alkahest_sin", &f1_sig)?,
        cos_id: decl(&mut module, "alkahest_cos", &f1_sig)?,
        exp_id: decl(&mut module, "alkahest_exp", &f1_sig)?,
        log_id: decl(&mut module, "alkahest_log", &f1_sig)?,
        sqrt_id: decl(&mut module, "alkahest_sqrt", &f1_sig)?,
        tan_id: decl(&mut module, "alkahest_tan", &f1_sig)?,
        abs_id: decl(&mut module, "alkahest_abs", &f1_sig)?,
        pow_id: decl(&mut module, "alkahest_pow", &f2_sig)?,
        sinh_id: decl(&mut module, "alkahest_sinh", &f1_sig)?,
        cosh_id: decl(&mut module, "alkahest_cosh", &f1_sig)?,
        tanh_id: decl(&mut module, "alkahest_tanh", &f1_sig)?,
        asin_id: decl(&mut module, "alkahest_asin", &f1_sig)?,
        acos_id: decl(&mut module, "alkahest_acos", &f1_sig)?,
        atan_id: decl(&mut module, "alkahest_atan", &f1_sig)?,
        asinh_id: decl(&mut module, "alkahest_asinh", &f1_sig)?,
        acosh_id: decl(&mut module, "alkahest_acosh", &f1_sig)?,
        atanh_id: decl(&mut module, "alkahest_atanh", &f1_sig)?,
        floor_id: decl(&mut module, "alkahest_floor", &f1_sig)?,
        ceil_id: decl(&mut module, "alkahest_ceil", &f1_sig)?,
        round_id: decl(&mut module, "alkahest_round", &f1_sig)?,
        sign_id: decl(&mut module, "alkahest_sign", &f1_sig)?,
        prim1_id: decl(&mut module, "alkahest_prim1", &prim1_sig)?,
        primn_id: decl(&mut module, "alkahest_primn", &primn_sig)?,
    };

    // ------------------------------------------------------------------
    // 4. Resolve the generic heads to their primitives, up front: the code
    //    embeds the address of each one's slot.
    // ------------------------------------------------------------------
    let mut prim_names: Vec<String> = Vec::new();
    let mut max_arity = 0usize;
    let mut seen = crate::kernel::IdSet::default();
    for &root in outputs {
        for node in topo_sort(root, pool) {
            if !seen.insert(node) || !is_generic_call(node, pool, &math) {
                continue;
            }
            pool.with(node, |d| {
                if let ExprData::Func { name, args } = d {
                    if !prim_names.iter().any(|n| n == name) {
                        prim_names.push(name.clone());
                    }
                    if args.len() > 1 {
                        max_arity = max_arity.max(args.len());
                    }
                }
            });
        }
    }
    let prims: Box<[&'static dyn Primitive]> = prim_names
        .iter()
        .map(|name| {
            registry()
                .get(name)
                .ok_or_else(|| JitError::UnsupportedNode(format!("function '{name}'")))
        })
        .collect::<Result<Vec<_>, _>>()?
        .into_boxed_slice();
    let prim_addr: HashMap<String, i64> = prim_names
        .iter()
        .zip(prims.iter())
        .map(|(n, p)| (n.clone(), p as *const &'static dyn Primitive as i64))
        .collect();
    let has_generic = !prims.is_empty();
    let make_codegen = |builder: &mut FunctionBuilder| {
        let mut slot = |bytes: usize| {
            builder.create_sized_stack_slot(StackSlotData::new(
                StackSlotKind::ExplicitSlot,
                bytes as u32,
                3,
            ))
        };
        let fail_slot = has_generic.then(|| slot(8));
        let args_slot = (max_arity > 0).then(|| slot(max_arity * 8));
        (fail_slot, args_slot)
    };

    // ------------------------------------------------------------------
    // 5. Scalar eval: fn(*const f64, i64) -> f64 (single output only)
    // ------------------------------------------------------------------
    let mut scalar_id = None;
    if want_scalar && scalar_entry {
        let mut eval_sig = module.make_signature();
        eval_sig.params.push(AbiParam::new(ptr_type));
        eval_sig.params.push(AbiParam::new(types::I64));
        eval_sig.returns.push(AbiParam::new(types::F64));

        let id = module
            .declare_function("alkahest_eval", Linkage::Export, &eval_sig)
            .map_err(|e| JitError::CompilationFailed(e.to_string()))?;

        let mut scalar_ctx = module.make_context();
        scalar_ctx.func.signature = eval_sig;
        {
            let mut func_ctx = FunctionBuilderContext::new();
            let mut builder = FunctionBuilder::new(&mut scalar_ctx.func, &mut func_ctx);
            let block = builder.create_block();
            builder.append_block_params_for_function_params(block);
            builder.switch_to_block(block);
            builder.seal_block(block);
            let inputs_ptr = builder.block_params(block)[0];
            let input_values: Vec<Value> = (0..inputs.len())
                .map(|i| {
                    builder.ins().load(
                        types::F64,
                        MemFlags::trusted(),
                        inputs_ptr,
                        (i * std::mem::size_of::<f64>()) as i32,
                    )
                })
                .collect();
            let (fail_slot, args_slot) = make_codegen(&mut builder);
            let cg = Codegen {
                pool,
                math: &math,
                prim_addr: &prim_addr,
                fail_slot,
                args_slot,
                fma_adds,
                vec: false,
                sqrt_inline,
                wide_sum_min_args,
            };
            let result = emit_point(
                EvalTarget {
                    outputs: &outputs[..1],
                    ..target
                },
                &cg,
                &input_values,
                &mut builder,
                &mut module,
            )?;
            builder.ins().return_(&result[..1]);
            builder.finalize();
        }
        module
            .define_function(id, &mut scalar_ctx)
            .map_err(|e| JitError::CompilationFailed(e.to_string()))?;
        module.clear_context(&mut scalar_ctx);
        scalar_id = Some(id);
    }

    // ------------------------------------------------------------------
    // 6. Column eval: fn(cols, outs, start, end) -> ()
    // ------------------------------------------------------------------
    let mut cols_sig = module.make_signature();
    cols_sig.params.push(AbiParam::new(ptr_type));
    cols_sig.params.push(AbiParam::new(ptr_type));
    cols_sig.params.push(AbiParam::new(types::I64));
    cols_sig.params.push(AbiParam::new(types::I64));

    let cols_id = module
        .declare_function("alkahest_eval_cols", Linkage::Export, &cols_sig)
        .map_err(|e| JitError::CompilationFailed(e.to_string()))?;

    let mut cols_ctx = module.make_context();
    cols_ctx.func.signature = cols_sig;
    {
        let mut func_ctx = FunctionBuilderContext::new();
        let mut builder = FunctionBuilder::new(&mut cols_ctx.func, &mut func_ctx);
        let entry = builder.create_block();
        builder.append_block_params_for_function_params(entry);
        builder.switch_to_block(entry);
        let cols_ptr = builder.block_params(entry)[0];
        let outs_ptr = builder.block_params(entry)[1];
        let start = builder.block_params(entry)[2];
        let end = builder.block_params(entry)[3];
        // Column and output base pointers are loop-invariant.
        let col_bases: Vec<Value> = (0..inputs.len())
            .map(|i| {
                builder
                    .ins()
                    .load(ptr_type, MemFlags::trusted(), cols_ptr, (i * 8) as i32)
            })
            .collect();
        let out_bases: Vec<Value> = (0..outputs.len())
            .map(|k| {
                builder
                    .ins()
                    .load(ptr_type, MemFlags::trusted(), outs_ptr, (k * 8) as i32)
            })
            .collect();
        let (fail_slot, args_slot) = make_codegen(&mut builder);
        let cg = Codegen {
            pool,
            math: &math,
            prim_addr: &prim_addr,
            fail_slot,
            args_slot,
            fma_adds,
            vec: simd,
            sqrt_inline,
            wide_sum_min_args,
        };
        let loop_hdr = builder.create_block();
        builder.append_block_param(loop_hdr, types::I64);
        let exit = builder.create_block();
        let start_arg = BlockArg::from(start);
        builder
            .ins()
            .jump(loop_hdr, std::slice::from_ref(&start_arg));
        builder.switch_to_block(loop_hdr);
        let idx = builder.block_params(loop_hdr)[0];

        if simd {
            // Two points per iteration (lane `l` of every value is point
            // `idx + l`) while two remain; a last odd point runs the same
            // body with the point in both lanes and keeps lane 0. One copy
            // of the code, not a vector body plus a scalar tail: compile time
            // grows faster than the code does.
            let full = builder.create_block();
            let tail_check = builder.create_block();
            let tail = builder.create_block();
            let body = builder.create_block();
            let store_both = builder.create_block();
            let store_first = builder.create_block();
            builder.append_block_param(body, types::I64);
            builder.append_block_param(body, types::I8);
            for _ in 0..inputs.len() {
                builder.append_block_param(body, VEC);
            }

            let next2 = builder.ins().iadd_imm(idx, 2);
            let fits = builder
                .ins()
                .icmp(IntCC::UnsignedLessThanOrEqual, next2, end);
            builder.ins().brif(fits, full, &[], tail_check, &[]);

            // Columns are 8-byte aligned only: unaligned vector accesses.
            let flags = MemFlags::new().with_notrap();
            builder.switch_to_block(full);
            let byte_off = builder.ins().ishl_imm(idx, 3);
            let mut args = vec![BlockArg::from(idx)];
            args.push(BlockArg::from(builder.ins().iconst(types::I8, 1)));
            for &base in &col_bases {
                let addr = builder.ins().iadd(base, byte_off);
                args.push(BlockArg::from(builder.ins().load(VEC, flags, addr, 0)));
            }
            builder.ins().jump(body, &args);

            builder.switch_to_block(tail_check);
            let more = builder.ins().icmp(IntCC::UnsignedLessThan, idx, end);
            builder.ins().brif(more, tail, &[], exit, &[]);

            builder.switch_to_block(tail);
            let byte_off = builder.ins().ishl_imm(idx, 3);
            let mut args = vec![BlockArg::from(idx)];
            args.push(BlockArg::from(builder.ins().iconst(types::I8, 0)));
            for &base in &col_bases {
                let addr = builder.ins().iadd(base, byte_off);
                let v = builder.ins().load(types::F64, MemFlags::trusted(), addr, 0);
                args.push(BlockArg::from(builder.ins().splat(VEC, v)));
            }
            builder.ins().jump(body, &args);

            builder.switch_to_block(body);
            let params = builder.block_params(body).to_vec();
            let (at, both, input_values) = (params[0], params[1], &params[2..]);
            let results = emit_point(target, &cg, input_values, &mut builder, &mut module)?;
            builder.ins().brif(both, store_both, &[], store_first, &[]);

            builder.switch_to_block(store_both);
            let byte_off = builder.ins().ishl_imm(at, 3);
            for (&base, &r) in out_bases.iter().zip(&results) {
                let addr = builder.ins().iadd(base, byte_off);
                builder.ins().store(flags, r, addr, 0);
            }
            let next = builder.ins().iadd_imm(at, 2);
            let next_arg = BlockArg::from(next);
            builder
                .ins()
                .jump(loop_hdr, std::slice::from_ref(&next_arg));

            builder.switch_to_block(store_first);
            let byte_off = builder.ins().ishl_imm(at, 3);
            for (&base, &r) in out_bases.iter().zip(&results) {
                let addr = builder.ins().iadd(base, byte_off);
                let lane0 = builder.ins().extractlane(r, 0);
                builder.ins().store(MemFlags::trusted(), lane0, addr, 0);
            }
            builder.ins().jump(exit, &[]);
        } else {
            let loop_body = builder.create_block();
            let done = builder
                .ins()
                .icmp(IntCC::UnsignedGreaterThanOrEqual, idx, end);
            builder.ins().brif(done, exit, &[], loop_body, &[]);

            builder.switch_to_block(loop_body);
            let byte_off = builder.ins().ishl_imm(idx, 3);
            let input_values: Vec<Value> = col_bases
                .iter()
                .map(|&base| {
                    let addr = builder.ins().iadd(base, byte_off);
                    builder.ins().load(types::F64, MemFlags::trusted(), addr, 0)
                })
                .collect();
            let results = emit_point(target, &cg, &input_values, &mut builder, &mut module)?;
            for (&base, &r) in out_bases.iter().zip(&results) {
                let addr = builder.ins().iadd(base, byte_off);
                builder.ins().store(MemFlags::trusted(), r, addr, 0);
            }
            let next = builder.ins().iadd_imm(idx, 1);
            let next_arg = BlockArg::from(next);
            builder
                .ins()
                .jump(loop_hdr, std::slice::from_ref(&next_arg));
        }

        builder.switch_to_block(exit);
        builder.seal_all_blocks();
        builder.ins().return_(&[]);
        builder.finalize();
    }
    module
        .define_function(cols_id, &mut cols_ctx)
        .map_err(|e| JitError::CompilationFailed(e.to_string()))?;
    module.clear_context(&mut cols_ctx);

    module
        .finalize_definitions()
        .map_err(|e| JitError::CompilationFailed(e.to_string()))?;

    let scalar = scalar_id.map(|id| {
        let p = module.get_finalized_function(id);
        // SAFETY: defined above with exactly this signature.
        unsafe { std::mem::transmute::<*const u8, JitScalarFn>(p) }
    });
    let cols_raw = module.get_finalized_function(cols_id);
    // SAFETY: defined above with exactly this signature.
    let cols: JitColsFn = unsafe { std::mem::transmute::<*const u8, JitColsFn>(cols_raw) };

    Ok(CraneliftCode {
        scalar,
        cols,
        module: Box::new(module),
        prims,
    })
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernel::{Domain, ExprPool};

    fn p() -> ExprPool {
        ExprPool::new()
    }

    /// `cranelift_jit`'s `Drop` leaks a module's code pages by design; every
    /// compile-and-drop used to keep them mapped for the life of the process
    /// (about 4 kB resident per compile). Dropping a compiled
    /// function — or a compile that fails part-way — must release them.
    #[test]
    fn dropping_a_compiled_function_frees_its_code_pages() {
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        let expr = pool.func("sin", vec![pool.add(vec![x, pool.integer(1_i32)])]);
        let freed = || FREED_MODULES.with(|n| n.get());

        let before = freed();
        for i in 0..4 {
            let f = compile_cranelift(expr, &[x], &pool).unwrap();
            assert_eq!(f.call(&[0.5]), 1.5_f64.sin());
            assert_eq!(freed(), before + i, "still alive: not freed yet");
            drop(f);
            assert_eq!(freed(), before + i + 1, "freed on drop");
        }

        // An unbound symbol is refused by codegen after the module exists.
        let y = pool.symbol("y", Domain::Real);
        let before = freed();
        assert!(compile_cranelift(pool.add(vec![x, y]), &[x], &pool).is_err());
        assert_eq!(freed(), before + 1, "a failed compile frees its module too");
    }

    #[test]
    fn cranelift_constant() {
        let pool = p();
        let five = pool.integer(5_i32);
        let f = compile_cranelift(five, &[], &pool).unwrap();
        assert!((f.call(&[]) - 5.0).abs() < 1e-10);
    }

    #[test]
    fn cranelift_identity() {
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        let f = compile_cranelift(x, &[x], &pool).unwrap();
        assert!((f.call(&[3.7]) - 3.7).abs() < 1e-10);
    }

    #[test]
    fn cranelift_add() {
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        let y = pool.symbol("y", Domain::Real);
        let expr = pool.add(vec![x, y]);
        let f = compile_cranelift(expr, &[x, y], &pool).unwrap();
        assert!((f.call(&[2.0, 3.0]) - 5.0).abs() < 1e-10);
    }

    #[test]
    fn cranelift_polynomial() {
        // f(x) = x² + 2x + 1 = (x+1)²
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        let x2 = pool.pow(x, pool.integer(2_i32));
        let two_x = pool.mul(vec![pool.integer(2_i32), x]);
        let one = pool.integer(1_i32);
        let expr = pool.add(vec![x2, two_x, one]);
        let f = compile_cranelift(expr, &[x], &pool).unwrap();
        // f(3) = 9 + 6 + 1 = 16
        assert!((f.call(&[3.0]) - 16.0).abs() < 1e-10);
    }

    #[test]
    fn cranelift_sin() {
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        let sin_x = pool.func("sin", vec![x]);
        let f = compile_cranelift(sin_x, &[x], &pool).unwrap();
        let pi_2 = std::f64::consts::PI / 2.0;
        assert!((f.call(&[pi_2]) - 1.0).abs() < 1e-10);
    }

    #[test]
    fn cranelift_exp() {
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        let exp_x = pool.func("exp", vec![x]);
        let f = compile_cranelift(exp_x, &[x], &pool).unwrap();
        assert!((f.call(&[0.0]) - 1.0).abs() < 1e-10);
        assert!((f.call(&[1.0]) - std::f64::consts::E).abs() < 1e-10);
    }

    #[test]
    fn cranelift_pow() {
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        let expr = pool.pow(x, pool.integer(3_i32));
        let f = compile_cranelift(expr, &[x], &pool).unwrap();
        assert!((f.call(&[2.0]) - 8.0).abs() < 1e-10);
    }

    #[test]
    fn cranelift_multivariate() {
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        let y = pool.symbol("y", Domain::Real);
        let x2 = pool.pow(x, pool.integer(2_i32));
        let y2 = pool.pow(y, pool.integer(2_i32));
        let expr = pool.add(vec![x2, y2]);
        let f = compile_cranelift(expr, &[x, y], &pool).unwrap();
        // Pythagorean triple: f(3,4) = 25
        assert!((f.call(&[3.0, 4.0]) - 25.0).abs() < 1e-10);
    }

    #[test]
    fn cranelift_shared_dag_node() {
        // expr = (x+1) * (x+1)  — shares the same ExprId for (x+1)
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        let xp1 = pool.add(vec![x, pool.integer(1_i32)]);
        let expr = pool.mul(vec![xp1, xp1]); // xp1 appears twice, same ExprId
        let f = compile_cranelift(expr, &[x], &pool).unwrap();
        // f(4) = 5 * 5 = 25
        assert!((f.call(&[4.0]) - 25.0).abs() < 1e-10);
    }

    #[test]
    #[should_panic(expected = "expected 1 inputs")]
    fn cranelift_wrong_n_inputs_panics() {
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        let f = compile_cranelift(x, &[x], &pool).unwrap();
        f.call(&[]);
    }

    /// The newly-registered unary math trampolines (sinh, cosh, tanh, asin,
    /// acos, atan, asinh, acosh, atanh, floor, ceil, round, sign) all compile
    /// and evaluate correctly via the Cranelift backend.
    #[test]
    fn cranelift_unary_math_trampolines() {
        let pool = p();
        let x = pool.symbol("x", Domain::Real);

        let cases: &[(&str, f64, f64)] = &[
            ("sinh", 0.5, 0.5_f64.sinh()),
            ("cosh", 0.5, 0.5_f64.cosh()),
            ("tanh", 0.5, 0.5_f64.tanh()),
            ("asin", 0.5, 0.5_f64.asin()),
            ("acos", 0.5, 0.5_f64.acos()),
            ("atan", 0.5, 0.5_f64.atan()),
            ("asinh", 0.5, 0.5_f64.asinh()),
            ("acosh", 1.5, 1.5_f64.acosh()),
            ("atanh", 0.5, 0.5_f64.atanh()),
            ("floor", 1.7, 1.0),
            ("ceil", 1.2, 2.0),
            ("round", 1.5, 2.0),
            ("sign", -3.0, -1.0),
        ];
        for &(name, input, expected) in cases {
            let expr = pool.func(name, vec![x]);
            let f = compile_cranelift(expr, &[x], &pool).unwrap();
            let got = f.call(&[input]);
            assert!(
                (got - expected).abs() < 1e-12,
                "{name}({input}): got {got}, expected {expected}"
            );
        }
    }

    // -----------------------------------------------------------------
    // Lowering choices (compile time only: none may change a result bit)
    // -----------------------------------------------------------------

    /// The `jit_compile_large` benchmark's shape: `n` damped oscillatory
    /// terms in `x, y, z` (seeded), a third of them `w·sqrt(…)·log(2 + z²)`
    /// with the `log` shared.
    fn damped_terms(pool: &ExprPool, xs: [ExprId; 3], n: usize) -> ExprId {
        let [x, y, z] = xs;
        let mut s = 0x2545_f491_4f6c_dd1d_u64;
        let mut r = |lo: i64, hi: i64| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            pool.rational(lo + (s % (hi - lo) as u64) as i64, 1000)
        };
        let sq = |e: ExprId| pool.pow(e, pool.integer(2_i32));
        let one = pool.integer(1_i32);
        let terms = (0..n)
            .map(|k| {
                let (w, a, b) = (r(100, 1500), r(-2000, 2000), r(1, 2000));
                match k % 3 {
                    0 => {
                        let arg = pool.add(vec![pool.mul(vec![a, x]), pool.mul(vec![b, y])]);
                        let damp = pool.mul(vec![pool.integer(-1_i32), b, sq(z)]);
                        pool.mul(vec![
                            w,
                            pool.func("sin", vec![arg]),
                            pool.func("exp", vec![damp]),
                        ])
                    }
                    1 => {
                        let arg = pool.add(vec![pool.mul(vec![a, x, y]), b]);
                        let den = pool.add(vec![one, pool.mul(vec![b, sq(z)])]);
                        pool.mul(vec![
                            w,
                            pool.func("cos", vec![arg]),
                            pool.pow(den, pool.integer(-1_i32)),
                        ])
                    }
                    _ => {
                        let rad = pool.add(vec![one, pool.mul(vec![sq(a), sq(x)]), sq(y)]);
                        let log = pool.add(vec![pool.integer(2_i32), sq(z)]);
                        pool.mul(vec![
                            w,
                            pool.func("sqrt", vec![rad]),
                            pool.func("log", vec![log]),
                        ])
                    }
                }
            })
            .collect();
        pool.add(terms)
    }

    /// `(scalar results, column results)` of `outputs` compiled with
    /// `lowering`, on `n` points spread over `[-2.5, 2.5]` per input (the
    /// column call covers all `n`, so an odd `n` runs a vector loop's tail).
    fn run_lowered(
        outputs: &[ExprId],
        inputs: &[ExprId],
        pool: &ExprPool,
        fma_adds: &IdSet,
        lowering: Lowering,
        n: usize,
    ) -> (Vec<f64>, Vec<f64>) {
        let code = compile_cranelift_code_with(outputs, inputs, pool, true, fma_adds, lowering)
            .expect("compile");
        let cols: Vec<Vec<f64>> = (0..inputs.len())
            .map(|j| {
                (0..n)
                    .map(|i| -2.5 + 5.0 * ((i * (2 * j + 3)) % n) as f64 / n as f64)
                    .collect()
            })
            .collect();
        let mut out = vec![0.0; n];
        let col_ptrs: Vec<*const f64> = cols.iter().map(|c| c.as_ptr()).collect();
        let out_ptrs = [out.as_mut_ptr()];
        let scalar = code.scalar.expect("scalar entry");
        // SAFETY: the column entry was compiled for `inputs.len()` input
        // columns and one output column, each holding `n` points.
        unsafe { (code.cols)(col_ptrs.as_ptr(), out_ptrs.as_ptr(), 0, n as u64) };
        let one = (0..n)
            .map(|i| {
                let pt: Vec<f64> = cols.iter().map(|c| c[i]).collect();
                // SAFETY: one point of `inputs.len()` values.
                unsafe { scalar(pt.as_ptr(), pt.len() as u64) }
            })
            .collect();
        (one, out)
    }

    fn assert_same_bits(a: &[f64], b: &[f64], what: &str) {
        assert_eq!(a.len(), b.len(), "{what}");
        for (i, (u, v)) in a.iter().zip(b).enumerate() {
            assert!(
                u.to_bits() == v.to_bits() || (u.is_nan() && v.is_nan()),
                "{what}: point {i}: {u:?} vs {v:?}"
            );
        }
    }

    /// Folding wide sums as their arguments are emitted (with the pinning
    /// stores), calling the `sqrt` trampoline instead of emitting the
    /// instruction, and the vector loop with its one-body tail all compute
    /// exactly the bits the plain lowering computes: for plain sums, and for
    /// the fused sums the Horner and pair-elimination passes produce.
    #[test]
    fn lowering_choices_do_not_change_a_bit() {
        let pool = p();
        let xs = [
            pool.symbol("x", Domain::Real),
            pool.symbol("y", Domain::Real),
            pool.symbol("z", Domain::Real),
        ];
        let [x, y, _] = xs;
        // 36 terms (i + j ≤ 7): a wide sum the Horner pass rewrites.
        let mut terms = Vec::new();
        for i in 0..=7i64 {
            for j in 0..=(7 - i) {
                terms.push(pool.mul(vec![
                    pool.integer((i + 1) * (j + 2) - 5),
                    pool.pow(x, pool.integer(i)),
                    pool.pow(y, pool.integer(j)),
                ]));
            }
        }
        let dense = pool.add(terms);
        let damped = damped_terms(&pool, xs, 120);
        let base = Lowering {
            simd: false,
            sqrt_inline: true,
            wide_sum_min_args: usize::MAX,
            scalar_entry: true,
        };
        // As written; through the Horner and pair-elimination passes; and as
        // written with the top-level sum marked reassociated, which makes the
        // backend fuse its products (as it does a sum the passes rewrote).
        for (name, e, mode) in [
            ("damped", damped, 0),
            ("dense", dense, 0),
            ("dense_optimised", dense, 1),
            ("damped_optimised", damped, 1),
            ("damped_fused", damped, 2),
            ("dense_fused", dense, 2),
        ] {
            let mut lowered = if mode == 1 {
                super::super::optimize::lower(&[e], &xs, &pool, true, true)
            } else {
                super::super::optimize::Lowered::identity(&[e])
            };
            if mode == 2 {
                lowered.fma_adds.insert(e);
            }
            let (outs, fma) = (&lowered.outputs, &lowered.fma_adds);
            for n in [1usize, 2, 7, 64, 257] {
                let (want_one, want_cols) = run_lowered(outs, &xs, &pool, fma, base, n);
                assert_same_bits(&want_one, &want_cols, &format!("{name} n={n} plain"));
                for lowering in [
                    Lowering {
                        wide_sum_min_args: 2,
                        ..base
                    },
                    Lowering {
                        wide_sum_min_args: WIDE_SUM_MIN_ARGS,
                        ..base
                    },
                    Lowering {
                        sqrt_inline: false,
                        ..base
                    },
                    Lowering { simd: true, ..base },
                    Lowering {
                        simd: true,
                        sqrt_inline: false,
                        wide_sum_min_args: 2,
                        scalar_entry: true,
                    },
                ] {
                    if lowering.simd && !(has_hw_fma() && cfg!(target_arch = "x86_64")) {
                        continue;
                    }
                    let what = format!("{name} n={n} {lowering:?}");
                    let (one, cols) = run_lowered(outs, &xs, &pool, fma, lowering, n);
                    assert_same_bits(&want_one, &one, &format!("{what} scalar"));
                    assert_same_bits(&want_cols, &cols, &format!("{what} columns"));
                }
            }
        }
    }

    /// A large arithmetic DAG that gets the vector loop gets no scalar entry;
    /// a one-point call then runs as a one-point batch of the column entry
    /// and returns exactly the scalar entry's bits.
    #[test]
    fn a_point_through_the_columns_is_the_scalar_entry() {
        let pool = p();
        let xs = [
            pool.symbol("x", Domain::Real),
            pool.symbol("y", Domain::Real),
            pool.symbol("z", Domain::Real),
        ];
        let [x, y, z] = xs;
        // 1000 terms `c·(a·x + b·y)·(1 + d·z²)/(1 + e·x²)` with integer
        // coefficients: arithmetic only, vectorisable, well over the limit.
        let mut s = 0x9e37_79b9_7f4a_7c15_u64;
        let mut r = || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            pool.integer((s % 997) as i64 + 1)
        };
        let terms: Vec<ExprId> = (0..1000)
            .map(|_| {
                let num = pool.add(vec![pool.mul(vec![r(), x]), pool.mul(vec![r(), y])]);
                let zz = pool.add(vec![
                    pool.integer(1),
                    pool.mul(vec![r(), pool.pow(z, pool.integer(2))]),
                ]);
                let den = pool.add(vec![
                    pool.integer(1),
                    pool.mul(vec![r(), pool.pow(x, pool.integer(2))]),
                ]);
                pool.mul(vec![r(), num, zz, pool.pow(den, pool.integer(-1))])
            })
            .collect();
        let e = pool.add(terms);
        let profile = DagProfile::of(&[e], &xs, &pool);
        assert!(
            profile.nodes > SCALAR_ENTRY_MAX_NODES && profile.vectorisable,
            "{profile:?}"
        );
        let lowering = Lowering::for_profile(&profile);
        assert_eq!(lowering.scalar_entry, !lowering.simd, "{lowering:?}");
        // With a trampoline call in it the scalar entry stays: a one-point
        // call of vector code would make every call on both lanes.
        let with_call = pool.add(vec![e, pool.func("exp", vec![x])]);
        let called = DagProfile::of(&[with_call], &xs, &pool);
        assert!(
            called.calls > 0 && called.nodes > SCALAR_ENTRY_MAX_NODES,
            "{called:?}"
        );
        assert!(Lowering::for_profile(&called).scalar_entry);
        if !lowering.simd || !(has_hw_fma() && cfg!(target_arch = "x86_64")) {
            return;
        }
        let with_entry = Lowering {
            scalar_entry: true,
            ..lowering
        };
        let n = 9;
        let (want, _) = run_lowered(&[e], &xs, &pool, &IdSet::default(), with_entry, n);
        let f = compile_cranelift(e, &xs, &pool).expect("compile");
        assert!(
            matches!(f.inner, CompiledFnInner::Cranelift { fn_ptr: None, .. }),
            "no scalar entry expected"
        );
        for (i, w) in want.iter().enumerate() {
            let pt: Vec<f64> = (0..3)
                .map(|j| -2.5 + 5.0 * ((i * (2 * j + 3)) % n) as f64 / n as f64)
                .collect();
            let got = f.call(&pt);
            assert!(
                got.to_bits() == w.to_bits() || (got.is_nan() && w.is_nan()),
                "point {i}: {got:?} vs {w:?}"
            );
        }
    }

    /// The benchmark-shaped expression is call-heavy: no vector loop (it
    /// would be slower) and, being large, `sqrt` through the trampoline.
    /// Arithmetic with the odd call keeps both.
    #[test]
    fn call_density_picks_the_lowering() {
        let pool = p();
        let xs = [
            pool.symbol("x", Domain::Real),
            pool.symbol("y", Domain::Real),
            pool.symbol("z", Domain::Real),
        ];
        let large = DagProfile::of(&[damped_terms(&pool, xs, 900)], &xs, &pool);
        assert!(large.nodes > SQRT_CALL_MIN_NODES, "{large:?}");
        assert!(
            large.vectorisable && large.call_heavy() && large.sqrt_call(),
            "{large:?}"
        );
        let lowering = Lowering::for_profile(&large);
        assert!(!lowering.simd && !lowering.sqrt_inline, "{lowering:?}");

        let small = DagProfile::of(&[damped_terms(&pool, xs, 30)], &xs, &pool);
        assert!(small.call_heavy() && !small.sqrt_call(), "{small:?}");

        let [x, y, _] = xs;
        let poly = pool.add(
            (0..40)
                .map(|k| {
                    pool.mul(vec![
                        pool.integer(k + 1),
                        pool.pow(x, pool.integer(k % 7)),
                        pool.pow(y, pool.integer(k / 7)),
                    ])
                })
                .chain([pool.func("sin", vec![x]), pool.func("sqrt", vec![y])])
                .collect(),
        );
        let arith = DagProfile::of(&[poly], &xs, &pool);
        assert!(!arith.call_heavy() && !arith.sqrt_call(), "{arith:?}");
        let lowering = Lowering::for_profile(&arith);
        assert!(lowering.sqrt_inline);
        // `simd_eligible` also honours `ALKAHEST_JIT_SIMD` and the host.
        assert!(arith.vectorisable, "{arith:?}");
        assert_eq!(lowering.simd, simd_eligible(&arith));
    }
}
