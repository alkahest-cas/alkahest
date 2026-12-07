//! V1-5 acceptance: 1000 random-expression round-trip test.
//!
//! Emits each expression as high-level `alkahest` dialect text, parses it
//! back into an `ExprId`, and checks that the two evaluate to the same
//! number at several sampled points.

use alkahest_core::jit::eval_interp;
use alkahest_core::kernel::{Domain, ExprId, ExprPool};
use alkahest_mlir::{emit_dialect, parse_dialect, EmitOptions};
use proptest::prelude::*;
use std::collections::HashMap;

#[derive(Debug, Clone)]
enum ExprTree {
    Var(u8), // 0 → x, 1 → y
    Const(i32),
    Add(Box<ExprTree>, Box<ExprTree>),
    Mul(Box<ExprTree>, Box<ExprTree>),
    Pow(Box<ExprTree>, u8), // exponent 1..=5
    Call(&'static str, Box<ExprTree>),
}

fn expr_tree_strategy() -> impl Strategy<Value = ExprTree> {
    let leaf = prop_oneof![
        (0u8..=1).prop_map(ExprTree::Var),
        (-5i32..=5).prop_map(ExprTree::Const),
    ];
    leaf.prop_recursive(4, 40, 3, |inner| {
        prop_oneof![
            (inner.clone(), inner.clone())
                .prop_map(|(a, b)| ExprTree::Add(Box::new(a), Box::new(b))),
            (inner.clone(), inner.clone())
                .prop_map(|(a, b)| ExprTree::Mul(Box::new(a), Box::new(b))),
            (inner.clone(), 1u8..=5).prop_map(|(a, n)| ExprTree::Pow(Box::new(a), n)),
            (prop_oneof![Just("sin"), Just("cos"), Just("exp")], inner,)
                .prop_map(|(name, a)| ExprTree::Call(name, Box::new(a))),
        ]
    })
}

/// Build the expression; `trig_args` collects the argument of every `sin` /
/// `cos` call, for the conditioning guard in the property.
fn build(
    tree: &ExprTree,
    x: ExprId,
    y: ExprId,
    pool: &ExprPool,
    trig_args: &mut Vec<ExprId>,
) -> ExprId {
    match tree {
        ExprTree::Var(0) => x,
        ExprTree::Var(_) => y,
        ExprTree::Const(n) => pool.integer(*n),
        ExprTree::Add(a, b) => {
            let a = build(a, x, y, pool, trig_args);
            let b = build(b, x, y, pool, trig_args);
            pool.add(vec![a, b])
        }
        ExprTree::Mul(a, b) => {
            let a = build(a, x, y, pool, trig_args);
            let b = build(b, x, y, pool, trig_args);
            pool.mul(vec![a, b])
        }
        ExprTree::Pow(a, n) => {
            let a = build(a, x, y, pool, trig_args);
            pool.pow(a, pool.integer(*n as i32))
        }
        ExprTree::Call(name, a) => {
            let a = build(a, x, y, pool, trig_args);
            if *name != "exp" {
                trig_args.push(a);
            }
            pool.func(*name, vec![a])
        }
    }
}

/// Largest `|argument|` of `sin`/`cos` at which a relative rounding difference
/// of the argument (≤ ~1e-15 per operation) still leaves the value well inside
/// the property's 1e-9 tolerance.
const TRIG_ARG_MAX: f64 = 1e4;

proptest! {
    #![proptest_config(ProptestConfig {
        cases: 1000,
        .. ProptestConfig::default()
    })]
    #[test]
    fn dialect_roundtrip_preserves_semantics(tree in expr_tree_strategy()) {
        let pool = ExprPool::new();
        let x = pool.symbol("x", Domain::Real);
        let y = pool.symbol("y", Domain::Real);
        let mut trig_args = Vec::new();
        let expr = build(&tree, x, y, &pool, &mut trig_args);

        let text = emit_dialect(expr, &[x, y], &EmitOptions::default(), &pool);
        let back = parse_dialect(&text, &[x, y], &pool)
            .expect("parser should accept its own emitter's output");

        // Sample a few points; skip any where the original or round-trip
        // produces non-finite floats (e.g. `exp(large)` overflow).
        let samples = [(0.25f64, 1.5), (1.0, -0.5), (-1.25, 2.0)];
        for (xv, yv) in samples {
            let mut env = HashMap::new();
            env.insert(x, xv);
            env.insert(y, yv);
            let va = eval_interp(expr, &env, &pool).unwrap_or(f64::NAN);
            let vb = eval_interp(back, &env, &pool).unwrap_or(f64::NAN);
            if !va.is_finite() || !vb.is_finite() {
                continue;
            }
            // The emitter may evaluate an expanded polynomial in Horner form,
            // so the two sides agree to rounding, not bit for bit. `sin`/`cos`
            // of a huge argument turns a rounding difference of that argument
            // into an O(1)-relative one in the value: one ulp of 1e12 moves
            // `sin` by ~1e-4.
            // That is the conditioning of the expression, not a round-trip
            // defect; such points prove nothing either way.
            let ill_conditioned = trig_args.iter().any(|&a| {
                eval_interp(a, &env, &pool).is_none_or(|v| v.abs() > TRIG_ARG_MAX)
            });
            if ill_conditioned {
                continue;
            }
            let rel = (va - vb).abs() / (1.0 + va.abs());
            prop_assert!(
                rel < 1e-9,
                "mismatch at (x={xv}, y={yv}): orig={va}, roundtrip={vb}"
            );
        }
    }
}

/// The conditioning guard is what the property needs, not slack. The emitter
/// lifts an already-expanded polynomial into Horner form, which agrees with
/// the sum as written to rounding, not bit for bit. Here the argument
/// `Σ_{k≤60} x^k` is about 1e10 at `x = 1.5`: the two arguments agree to
/// 1e-12 relative, and `sin` of them can still differ far beyond the
/// property's 1e-9 — that is the conditioning of `sin` at 1e10, which the
/// guard excludes. (Products and powers of sums are no longer expanded at all:
/// `(x−1)^5·((x+5)^5)^5` expanded gave −64 at x = 1 instead of 0; see
/// `emit::tests::a_product_of_sums_is_not_expanded`.)
#[test]
fn a_huge_trig_argument_is_only_rounding_apart() {
    let pool = ExprPool::new();
    let x = pool.symbol("x", Domain::Real);
    let y = pool.symbol("y", Domain::Real);
    let arg = pool.add((0..=60).map(|k| pool.pow(x, pool.integer(k))).collect());
    let text = emit_dialect(arg, &[x, y], &EmitOptions::default(), &pool);
    assert!(text.contains("alkahest.horner"), "{text}");
    let back = parse_dialect(&text, &[x, y], &pool).expect("round trip");
    let mut env = HashMap::new();
    env.insert(x, 1.5);
    env.insert(y, 0.0);
    let (a0, a1) = (
        eval_interp(arg, &env, &pool).unwrap(),
        eval_interp(back, &env, &pool).unwrap(),
    );
    assert!(a0.abs() > TRIG_ARG_MAX);
    assert!((a0 - a1).abs() <= 1e-12 * a0.abs(), "{a0} vs {a1}");
}
