//! Tests for the many-body leaves (`R`, `R2`, `P`, `P2`): template IR,
//! fused jets and parameter Jacobians against symbolic `diff`, the
//! Calogero–Moser and Moshinsky ground states as exact zeros of the
//! log-form operator, symmetry, coincidence guards and the per-point hooks.

#![allow(clippy::needless_range_loop)]

use std::collections::HashMap;

use super::*;
use crate::diff::diff;
use crate::errors::AlkahestError;
use crate::jit::eval_interp;
use crate::kernel::{Domain, ExprId, ExprPool};

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    fn unif(&mut self, lo: f64, hi: f64) -> f64 {
        lo + (hi - lo) * ((self.next() >> 11) as f64 / (1u64 << 53) as f64)
    }
    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
}

fn coords(pool: &ExprPool, d: usize) -> Vec<ExprId> {
    (0..d)
        .map(|i| pool.symbol(format!("x{i}"), Domain::Real))
        .collect()
}

fn close(a: f64, b: f64, rtol: f64) -> bool {
    (a - b).abs() <= rtol * (1.0 + a.abs().max(b.abs()))
}

fn blank(d: usize) -> Problem {
    Problem::new(
        d,
        PdeOperator::poisson(),
        ScalarField::Zero,
        ScalarField::Zero,
    )
    .unwrap()
}

/// Points with every pair and every particle well separated from zero.
fn separated(rng: &mut Rng, n: usize, np: usize, pd: usize) -> Vec<f64> {
    let mut out = Vec::with_capacity(n * np * pd);
    while out.len() < n * np * pd {
        let x: Vec<f64> = (0..np * pd).map(|_| rng.unif(-1.5, 1.5)).collect();
        let ok_pairs = (0..np).all(|i| {
            (i + 1..np).all(|j| {
                (0..pd)
                    .map(|a| (x[i * pd + a] - x[j * pd + a]).powi(2))
                    .sum::<f64>()
                    > 0.04
            })
        });
        let ok_rad = (0..np).all(|m| (0..pd).map(|a| x[m * pd + a].powi(2)).sum::<f64>() > 0.04);
        if ok_pairs && ok_rad {
            out.extend(x);
        }
    }
    out
}

const SMOOTH_MB: [UnaryOp; 8] = [
    UnaryOp::Zero,
    UnaryOp::One,
    UnaryOp::Id,
    UnaryOp::Sq,
    UnaryOp::Exp,
    UnaryOp::Sin,
    UnaryOp::Log,
    UnaryOp::Tanh,
];

/// Fused `u, ∇u, Δu` and the full jet Jacobian against symbolic `diff` of
/// `instantiate_with` at one point.
fn check_against_symbolic(t: &Template, e: &[usize], th: &[f64], x: &[f64]) {
    let d = t.dim();
    let pool = ExprPool::new();
    let xs = coords(&pool, d);
    let psyms: Vec<ExprId> = (0..t.n_params())
        .map(|k| pool.symbol(format!("th{k}"), Domain::Real))
        .collect();
    let usym = t.instantiate_with(e, &psyms, &xs, &pool).unwrap();
    let mut env = HashMap::new();
    for (s, v) in xs.iter().zip(x) {
        env.insert(*s, *v);
    }
    for (s, v) in psyms.iter().zip(th) {
        env.insert(*s, *v);
    }
    let at = |ex: ExprId| eval_interp(ex, &env, &pool).expect("evaluable");
    let ev = Evaluator::new(t, &blank(d), x, &[]).unwrap();
    let jets = ev.jets_at(e, th, x).unwrap();
    let jj = ev.jet_jacobian_at(e, th, x).unwrap();
    let np = t.n_params();
    let desc = t.describe(e).unwrap();
    let u_ref = at(usym);
    assert!(
        close(jets.u[0], u_ref, 1e-10),
        "{desc}: u {} vs {u_ref}",
        jets.u[0]
    );
    let mut grads = Vec::new();
    let mut lap_terms = Vec::new();
    for i in 0..d {
        let gi = diff(usym, xs[i], &pool).unwrap().value;
        let g_ref = at(gi);
        assert!(
            close(jets.grad[i], g_ref, 1e-9),
            "{desc}: grad[{i}] {} vs {g_ref}",
            jets.grad[i]
        );
        lap_terms.push(diff(gi, xs[i], &pool).unwrap().value);
        grads.push(gi);
    }
    let lap = pool.add(lap_terms);
    let lap_ref = at(lap);
    assert!(
        close(jets.lap[0], lap_ref, 1e-9),
        "{desc}: lap {} vs {lap_ref}",
        jets.lap[0]
    );
    let rows: Vec<ExprId> = std::iter::once(usym)
        .chain(std::iter::once(lap))
        .chain(grads.iter().copied())
        .collect();
    for (ri, &row) in rows.iter().enumerate() {
        for k in 0..np {
            let want = at(diff(row, psyms[k], &pool).unwrap().value);
            let got = jj[ri * np + k];
            assert!(
                close(got, want, 1e-8),
                "{desc}: J[{ri}][{k}] {got} vs {want}"
            );
        }
    }
}

#[test]
fn many_body_template_layout() {
    let t = Template::many_body("B(P,R2)", &SMOOTH_MB, &PAPER_BINARY, 4, 3).unwrap();
    assert_eq!(t.dim(), 12);
    assert_eq!(t.particles(), Some((4, 3)));
    assert_eq!(t.shape(), "B(P,R2)");
    assert_eq!(t.n_params(), 2 + 2);
    assert_eq!(t.leaf_kind(0), Some(LeafKind::Pair));
    assert_eq!(t.leaf_kind(1), None);
    assert_eq!(t.leaf_kind(2), Some(LeafKind::RadialSq));
    assert!(t.has_invariant_leaves());
    assert_eq!(t.describe(&[6, 0, 2]).unwrap(), "(P[log] + R2[id])");
    // A coordinate leaf keeps d + 1 parameters next to invariant ones.
    let t2 = Template::many_body("B(L,P2)", &SMOOTH_MB, &PAPER_BINARY, 3, 2).unwrap();
    assert_eq!(t2.n_params(), 7 + 2);
    assert_eq!(t2.slots()[2].param_offset, 7);
    // Lower-case tokens parse; invariant leaves need a layout.
    let t3 = Template::many_body("u(b(p2,r))", &SMOOTH_MB, &PAPER_BINARY, 2, 2).unwrap();
    assert_eq!(t3.shape(), "U(B(P2,R))");
    let err = Template::new("B(P,L)", &SMOOTH_MB, &PAPER_BINARY, 6).unwrap_err();
    assert_eq!(err.code(), "E-FEX-001");
    assert!(Template::many_body("P", &SMOOTH_MB, &PAPER_BINARY, 0, 3).is_err());
    assert_eq!(LeafKind::parse("p2"), Some(LeafKind::PairSq));
    assert_eq!(LeafKind::PairSq.token(), "P2");
}

#[test]
fn many_body_jets_match_symbolic_diff() {
    let mut rng = Rng(0x51ab_77c3_0123_9e01);
    for &(np, pd) in &[(2usize, 1usize), (3, 1), (3, 2), (2, 3), (4, 3)] {
        for shape in [
            "B(P,R2)",
            "U(B(P2,R))",
            "B(U(P),U(R2))",
            "B(P,L)",
            "U(B(U(P),R))",
        ] {
            let t = Template::many_body(shape, &SMOOTH_MB, &PAPER_BINARY, np, pd).unwrap();
            let x = separated(&mut rng, 1, np, pd);
            for _ in 0..4 {
                let e: Vec<usize> = t.slot_arities().iter().map(|&k| rng.below(k)).collect();
                let th: Vec<f64> = (0..t.n_params()).map(|_| rng.unif(-0.6, 0.6)).collect();
                // A log inner node over a possibly negative argument is
                // scored +∞; only compare finite candidates.
                let ev = Evaluator::new(&t, &blank(t.dim()), &x, &[]).unwrap();
                let jets = ev.jets_at(&e, &th, &x).unwrap();
                if !(jets.u[0].is_finite() && jets.lap[0].is_finite()) {
                    continue;
                }
                check_against_symbolic(&t, &e, &th, &x);
            }
        }
    }
}

#[test]
fn every_leaf_kind_and_operator_matches_symbolic_diff() {
    let mut rng = Rng(99);
    for &(np, pd) in &[(3usize, 1usize), (3, 3)] {
        for kind in ["P", "P2", "R", "R2"] {
            let t = Template::many_body(kind, &SMOOTH_MB, &PAPER_BINARY, np, pd).unwrap();
            let x = separated(&mut rng, 1, np, pd);
            for op in 0..SMOOTH_MB.len() {
                let th = [0.7, -0.3];
                check_against_symbolic(&t, &[op], &th, &x);
            }
        }
    }
}

/// `v = λ Σ_{i<j} log r_ij − (ω/2) Σ |x_m|²` and the log-form operator
/// `−½(Δv + |∇v|²) + V` for `H = −½Δ + Σ ω²|x_m|²/2 + Σ λ(λ−1)/r_ij²`.
fn calogero_problem(np: usize, omega: f64, lam: f64, pool: &ExprPool) -> (Problem, JetSymbols) {
    let js = JetSymbols::new(pool, np, false);
    let half = pool.rational(1, 2);
    let neg_half = pool.rational(-1, 2);
    let g2: Vec<ExprId> = js
        .grad
        .iter()
        .map(|&g| pool.pow(g, pool.integer(2)))
        .collect();
    let mut terms = vec![
        pool.mul(vec![neg_half, js.lap]),
        pool.mul(vec![neg_half, pool.add(g2)]),
    ];
    let w2 = pool.float(omega * omega, 53);
    for &x in &js.coords {
        terms.push(pool.mul(vec![half, w2, pool.pow(x, pool.integer(2))]));
    }
    let g = pool.float(lam * (lam - 1.0), 53);
    for i in 0..np {
        for j in i + 1..np {
            let d = pool.add(vec![
                js.coords[i],
                pool.mul(vec![pool.integer(-1), js.coords[j]]),
            ]);
            terms.push(pool.mul(vec![g, pool.pow(d, pool.integer(-2))]));
        }
    }
    let op = PdeOperator::from_expr(pool.add(terms), &js, None, pool).unwrap();
    let prob = Problem::new(np, op, ScalarField::Zero, ScalarField::Zero)
        .unwrap()
        .with_loss(LossKind::CenteredLeastSquares)
        .with_bc_weight(0.0)
        .with_particles(np, 1)
        .unwrap();
    (prob, js)
}

#[test]
fn calogero_moser_ground_state_is_an_exact_zero() {
    let ops = [UnaryOp::Zero, UnaryOp::Id, UnaryOp::Log, UnaryOp::Sq];
    let (omega, lam) = (1.0, 2.0);
    for np in [3usize, 5, 8] {
        let pool = ExprPool::new();
        let (prob, _) = calogero_problem(np, omega, lam, &pool);
        let t = Template::many_body("B(P,R2)", &ops, &[BinaryOp::Add], np, 1).unwrap();
        let mut rng = Rng(7 + np as u64);
        let xi = separated(&mut rng, 200, np, 1);
        let ev = Evaluator::new(&t, &prob, &xi, &[]).unwrap();
        let e = [2, 0, 1]; // P[log] + R2[id]
        let th = [lam, 0.0, -omega / 2.0, 0.0];
        let loss = ev.loss(&e, &th).unwrap();
        assert!(loss < 1e-20, "N = {np}: centred loss {loss}");
        // The mean residual is the energy E0 = ωN/2 + ωλN(N−1)/2.
        let jets = ev.jets_at(&e, &th, &xi).unwrap();
        let mut mean = 0.0;
        for p in 0..200 {
            let x = &xi[p * np..(p + 1) * np];
            let g2: f64 = jets.grad[p * np..(p + 1) * np].iter().map(|v| v * v).sum();
            let mut v = 0.5 * omega * omega * x.iter().map(|y| y * y).sum::<f64>();
            for i in 0..np {
                for j in i + 1..np {
                    v += lam * (lam - 1.0) / (x[i] - x[j]).powi(2);
                }
            }
            mean += -0.5 * (jets.lap[p] + g2) + v;
        }
        mean /= 200.0;
        let nf = np as f64;
        let e0 = omega * nf / 2.0 + omega * lam * nf * (nf - 1.0) / 2.0;
        assert!(close(mean, e0, 1e-10), "N = {np}: E {mean} vs {e0}");
        // LM from a perturbed start recovers it.
        let th0 = [1.6, 0.1, -0.3, 0.2];
        let res = fit(&ev, &e, &th0, &FitOptions::default()).unwrap();
        assert!(res.loss < 1e-20, "N = {np}: fitted loss {}", res.loss);
        assert!(close(res.theta[0], lam, 1e-8));
        assert!(close(res.theta[2], -omega / 2.0, 1e-8));
        check_jacobian(&ev, &e, &[1.3, 0.2, -0.4, 0.1]);
    }
}

#[test]
fn moshinsky_ground_state_is_an_exact_zero() {
    // H = Σ(−½Δ_m + ½ω²|x_m|²) + ½k Σ_{i<j} r_ij² in D = 3; the ground state
    // is v = −(ω/2)Σ|x_m|² − (Ω − ω)/(2N) Σ r_ij², Ω = √(ω² + kN), with
    // E0 = (D/2)(ω + (N − 1)Ω).
    let (omega, k, pd) = (1.0, 0.75, 3usize);
    for np in [2usize, 4] {
        let d = np * pd;
        let pool = ExprPool::new();
        let js = JetSymbols::new(&pool, d, false);
        let neg_half = pool.rational(-1, 2);
        let g2: Vec<ExprId> = js
            .grad
            .iter()
            .map(|&g| pool.pow(g, pool.integer(2)))
            .collect();
        let mut terms = vec![
            pool.mul(vec![neg_half, js.lap]),
            pool.mul(vec![neg_half, pool.add(g2)]),
        ];
        let w = pool.float(0.5 * omega * omega, 53);
        for &x in &js.coords {
            terms.push(pool.mul(vec![w, pool.pow(x, pool.integer(2))]));
        }
        let kk = pool.float(0.5 * k, 53);
        for i in 0..np {
            for j in i + 1..np {
                for a in 0..pd {
                    let dd = pool.add(vec![
                        js.coords[i * pd + a],
                        pool.mul(vec![pool.integer(-1), js.coords[j * pd + a]]),
                    ]);
                    terms.push(pool.mul(vec![kk, pool.pow(dd, pool.integer(2))]));
                }
            }
        }
        let op = PdeOperator::from_expr(pool.add(terms), &js, None, &pool).unwrap();
        let prob = Problem::new(d, op, ScalarField::Zero, ScalarField::Zero)
            .unwrap()
            .with_loss(LossKind::CenteredLeastSquares)
            .with_bc_weight(0.0)
            .with_particles(np, pd)
            .unwrap();
        let ops = [UnaryOp::Zero, UnaryOp::Id, UnaryOp::Sq];
        let t = Template::many_body("B(P2,R2)", &ops, &[BinaryOp::Add], np, pd).unwrap();
        let mut rng = Rng(3 + np as u64);
        let xi: Vec<f64> = (0..150 * d).map(|_| rng.unif(-2.0, 2.0)).collect();
        let ev = Evaluator::new(&t, &prob, &xi, &[]).unwrap();
        let big = (omega * omega + k * np as f64).sqrt();
        let e = [1, 0, 1];
        let th = [-(big - omega) / (2.0 * np as f64), 0.0, -omega / 2.0, 0.0];
        assert!(ev.loss(&e, &th).unwrap() < 1e-20);
        // The log-form equation is also solved by the growing modes
        // v = −½xᵀAx with A = ±ωP ± Ω(I − P) (P the centre-of-mass
        // projector): LM lands on one of the four sign choices.
        let res = fit(&ev, &e, &[0.1, 0.0, -0.1, 0.0], &FitOptions::default()).unwrap();
        assert!(res.loss < 1e-20);
        let nf = np as f64;
        let roots: Vec<(f64, f64)> = [(1.0, 1.0), (1.0, -1.0), (-1.0, 1.0), (-1.0, -1.0)]
            .iter()
            .map(|&(s1, s2)| (-(s2 * big - s1 * omega) / (2.0 * nf), -s1 * omega / 2.0))
            .collect();
        assert!(
            roots
                .iter()
                .any(|&(a, b)| close(res.theta[0], a, 1e-8) && close(res.theta[2], b, 1e-8)),
            "N = {np}: {:?} is not one of {roots:?}",
            res.theta
        );
        check_jacobian(&ev, &e, &[-0.2, 0.3, -0.4, 0.1]);
    }
}

fn check_jacobian(ev: &Evaluator, e: &[usize], th: &[f64]) {
    let m = ev.n_residuals();
    let np = th.len();
    let mut r = vec![0.0; m];
    let mut j = vec![0.0; m * np];
    assert!(ev
        .residual_and_jacobian(e, th, &mut r, Some(&mut j))
        .unwrap());
    let h = 1e-6;
    for k in 0..np {
        let (mut a, mut b) = (th.to_vec(), th.to_vec());
        a[k] += h;
        b[k] -= h;
        let (mut ra, mut rb) = (vec![0.0; m], vec![0.0; m]);
        ev.residual_and_jacobian(e, &a, &mut ra, None).unwrap();
        ev.residual_and_jacobian(e, &b, &mut rb, None).unwrap();
        for row in 0..m {
            let fd = (ra[row] - rb[row]) / (2.0 * h);
            assert!(
                (fd - j[row * np + k]).abs() < 1e-5 * (1.0 + fd.abs()),
                "row {row} param {k}: fd {fd} vs J {}",
                j[row * np + k]
            );
        }
    }
}

#[test]
fn pooled_leaves_are_permutation_and_rotation_invariant() {
    let (np, pd) = (4usize, 3usize);
    let t = Template::many_body("U(B(P,R2))", &SMOOTH_MB, &PAPER_BINARY, np, pd).unwrap();
    let mut rng = Rng(5);
    let x = separated(&mut rng, 1, np, pd);
    // Permute particles (3 0 2 1), and rotate every particle by the same
    // orthogonal matrix (a rotation about z, then a reflection of x).
    let perm = [3usize, 0, 2, 1];
    let mut xp = vec![0.0; np * pd];
    for (m, &src) in perm.iter().enumerate() {
        xp[m * pd..(m + 1) * pd].copy_from_slice(&x[src * pd..(src + 1) * pd]);
    }
    let (c, s) = (0.6f64, 0.8f64);
    let mut xr = vec![0.0; np * pd];
    for m in 0..np {
        let (a, b, z) = (x[m * pd], x[m * pd + 1], x[m * pd + 2]);
        xr[m * pd] = -(c * a - s * b);
        xr[m * pd + 1] = s * a + c * b;
        xr[m * pd + 2] = z;
    }
    let ev = Evaluator::new(&t, &blank(np * pd), &x, &[]).unwrap();
    let e = [4, 0, 5, 7]; // tanh(P[exp] + R2[sin])
    let th = [0.3, 0.1, -0.2, 0.4, 0.9, 0.05];
    let j0 = ev.jets_at(&e, &th, &x).unwrap();
    let jp = ev.jets_at(&e, &th, &xp).unwrap();
    let jr = ev.jets_at(&e, &th, &xr).unwrap();
    assert!(close(j0.u[0], jp.u[0], 1e-13) && close(j0.u[0], jr.u[0], 1e-13));
    assert!(close(j0.lap[0], jp.lap[0], 1e-12) && close(j0.lap[0], jr.lap[0], 1e-12));
    for (m, &src) in perm.iter().enumerate() {
        for a in 0..pd {
            assert!(close(jp.grad[m * pd + a], j0.grad[src * pd + a], 1e-12));
        }
    }
}

#[test]
fn coincident_particles_score_infinity() {
    let (np, pd) = (3usize, 2usize);
    let mut rng = Rng(11);
    let mut x = separated(&mut rng, 20, np, pd);
    // Point 5: particles 0 and 2 coincide.
    let p = 5 * np * pd;
    x[p + 2 * pd] = x[p];
    x[p + 2 * pd + 1] = x[p + 1];
    let ops = [UnaryOp::Zero, UnaryOp::Id, UnaryOp::Log, UnaryOp::Sq];
    let t = Template::many_body("B(P,R2)", &ops, &[BinaryOp::Add], np, pd).unwrap();
    let ev = Evaluator::new(&t, &blank(np * pd), &x, &[]).unwrap();
    for e in [[2usize, 0, 1], [1, 0, 1]] {
        // P[log] (log 0) and P[id] (∇r undefined at r = 0) are refused …
        let th = [0.5, 0.0, -0.5, 0.0];
        assert_eq!(ev.loss(&e, &th).unwrap(), f64::INFINITY);
        let mut g = vec![1.0; 4];
        assert_eq!(ev.loss_and_grad(&e, &th, &mut g).unwrap(), f64::INFINITY);
        assert!(g.iter().all(|&v| v == 0.0));
    }
    // … while the smooth P2 leaf is finite there.
    let t2 = Template::many_body("B(P2,R2)", &ops, &[BinaryOp::Add], np, pd).unwrap();
    let ev2 = Evaluator::new(&t2, &blank(np * pd), &x, &[]).unwrap();
    assert!(ev2
        .loss(&[1, 0, 1], &[0.5, 0.0, -0.5, 0.0])
        .unwrap()
        .is_finite());
}

#[test]
fn canonical_keys_keep_leaf_kinds_apart() {
    let ops = [UnaryOp::Zero, UnaryOp::Id, UnaryOp::Log];
    let t = Template::many_body("B(P,L)", &ops, &PAPER_BINARY, 3, 1).unwrap();
    assert_eq!(canonical_key(&t, &[2, 0, 2]).unwrap(), "(L[log] + P[log])");
    let t2 = Template::many_body("B(P,P)", &ops, &PAPER_BINARY, 3, 1).unwrap();
    assert_eq!(canonical_key(&t2, &[2, 0, 2]).unwrap(), "P[log]");
    let t3 = Template::many_body("B(P,P2)", &ops, &PAPER_BINARY, 3, 1).unwrap();
    assert_eq!(
        canonical_key(&t3, &[2, 0, 2]).unwrap(),
        "(P[log] + P2[log])"
    );
    // Constant φ pins the shared weight; the right bias of a sum is pinned.
    let rp = redundant_params(&t3, &[0, 0, 2]).unwrap();
    assert_eq!(rp, vec![Some(0.0), None, None, Some(0.0)]);
    // P[1] is the constant N(N−1)/2·α + β.
    let ops1 = [UnaryOp::Zero, UnaryOp::One, UnaryOp::Id];
    let t4 = Template::many_body("B(P,P2)", &ops1, &PAPER_BINARY, 3, 1).unwrap();
    let ev = Evaluator::new(&t4, &blank(3), &[0.1, 0.5, -0.4], &[]).unwrap();
    let j = ev
        .jets_at(&[1, 0, 0], &[2.0, 0.5, 0.0, 0.25], &[0.1, 0.5, -0.4])
        .unwrap();
    assert!(close(j.u[0], 2.0 * 3.0 + 0.5 + 0.25, 1e-15));
}

#[test]
fn many_body_problems_are_checked() {
    let ops = [UnaryOp::Zero, UnaryOp::Id];
    let t = Template::many_body("B(P,R)", &ops, &PAPER_BINARY, 3, 2).unwrap();
    let x = vec![0.5; 6];
    let timed = blank(6).with_time(0).unwrap();
    assert_eq!(
        Evaluator::new(&t, &timed, &x, &[]).err().unwrap().code(),
        "E-FEX-007"
    );
    let other = blank(6).with_particles(2, 3).unwrap();
    assert_eq!(
        Evaluator::new(&t, &other, &x, &[]).err().unwrap().code(),
        "E-FEX-007"
    );
    assert!(blank(6).with_particles(4, 2).is_err());
    let general = blank(6)
        .with_second_order(SecondOrderForm::diagonal(vec![0.5; 6]))
        .unwrap();
    assert_eq!(
        Evaluator::new(&t, &general, &x, &[]).err().unwrap().code(),
        "E-FEX-007"
    );
    // The plain Laplacian written out is accepted.
    let plain = blank(6)
        .with_second_order(SecondOrderForm::diagonal(vec![1.0; 6]))
        .unwrap();
    assert!(Evaluator::new(&t, &plain, &x, &[]).is_ok());
}

#[test]
fn per_point_hooks_match_the_jet_jacobian() {
    let (np, pd) = (3usize, 2usize);
    let t = Template::many_body("U(B(P,R2))", &SMOOTH_MB, &PAPER_BINARY, np, pd).unwrap();
    let mut rng = Rng(21);
    let pts = separated(&mut rng, 300, np, pd);
    let ev = Evaluator::new(&t, &blank(np * pd), &pts[..np * pd], &[]).unwrap();
    let e = [4, 0, 2, 5]; // sin(P[exp] + R2[id])
    let th = [0.2, 0.1, -0.3, 0.05, 0.7, 0.1];
    let st = np * pd + 2;
    let n = 300;
    let seeds: Vec<f64> = (0..n * st).map(|_| rng.unif(-1.0, 1.0)).collect();
    let got = ev.jet_vjp_at(&e, &th, &pts, &seeds).unwrap();
    let vj = ev.value_jacobian_at(&e, &th, &pts).unwrap();
    let mut want = vec![0.0; th.len()];
    for p in 0..n {
        let jj = ev
            .jet_jacobian_at(&e, &th, &pts[p * np * pd..(p + 1) * np * pd])
            .unwrap();
        for c in 0..st {
            for k in 0..th.len() {
                want[k] += seeds[p * st + c] * jj[c * th.len() + k];
            }
        }
        for k in 0..th.len() {
            assert!(close(vj[p * th.len() + k], jj[k], 1e-12));
        }
    }
    for k in 0..th.len() {
        assert!(
            close(got[k], want[k], 1e-10),
            "{k}: {} vs {}",
            got[k],
            want[k]
        );
    }
    assert!(ev.jet_vjp_at(&e, &th, &pts, &seeds[1..]).is_err());
}

#[test]
fn parallel_jets_at_matches_one_point_at_a_time() {
    // jets_at evaluates its points in parallel chunks (of 128) and tabulates
    // only the candidate's own many-body leaves: the batch must equal the
    // points evaluated one by one, in order, across several chunks.
    const CH: usize = 128;
    let (np, pd) = (4usize, 3usize);
    let t = Template::many_body("U(B(P,R2))", &SMOOTH_MB, &PAPER_BINARY, np, pd).unwrap();
    let mut rng = Rng(33);
    let n = 3 * CH + 17;
    let pts = separated(&mut rng, n, np, pd);
    let ev = Evaluator::new(&t, &blank(np * pd), &pts[..np * pd], &[]).unwrap();
    let e = [4, 0, 2, 5];
    let th = [0.2, 0.1, -0.3, 0.05, 0.7, 0.1];
    let d = np * pd;
    let all = ev.jets_at(&e, &th, &pts).unwrap();
    assert_eq!(all.u.len(), n);
    assert_eq!(all.grad.len(), n * d);
    for p in [0, 1, CH - 1, CH, 2 * CH + 5, n - 1] {
        let one = ev.jets_at(&e, &th, &pts[p * d..(p + 1) * d]).unwrap();
        assert_eq!(all.u[p], one.u[0]);
        assert_eq!(all.lap[p], one.lap[0]);
        assert_eq!(&all.grad[p * d..(p + 1) * d], &one.grad[..]);
    }
}

#[test]
fn log_abs_sin_derivatives_match_finite_differences() {
    let op = UnaryOp::LogAbsSin;
    assert_eq!(UnaryOp::parse("logsin").unwrap(), op);
    assert_eq!(op.name(), "logsin");
    let h = 1e-6;
    for &s in &[0.3, 1.1, 2.0, -0.7, 4.0] {
        let [f, f1, f2, f3] = op.eval4(s);
        assert!(close(f, s.sin().abs().ln(), 1e-14));
        let [fp, f1p, f2p, _] = op.eval4(s + h);
        let [fm, f1m, f2m, _] = op.eval4(s - h);
        assert!(close(f1, (fp - fm) / (2.0 * h), 1e-7), "f' at {s}");
        assert!(close(f2, (f1p - f1m) / (2.0 * h), 1e-7), "f'' at {s}");
        assert!(close(f3, (f2p - f2m) / (2.0 * h), 1e-6), "f''' at {s}");
    }
    // a zero of sin is not finite (the candidate scores +inf)
    assert!(op.eval4(0.0)[0].is_nan());
}

#[test]
fn scaled_pair_leaf_layout() {
    let t = Template::many_body("B(Ps,R2)", &SMOOTH_MB, &PAPER_BINARY, 4, 1).unwrap();
    assert_eq!(t.shape(), "B(Ps,R2)");
    assert_eq!(t.leaf_kind(0), Some(LeafKind::PairScaled));
    // α, β, c for Ps; α, β for R2
    assert_eq!(t.n_params(), 3 + 2);
    assert_eq!(t.slots()[2].param_offset, 3);
    assert_eq!(LeafKind::parse("ps"), Some(LeafKind::PairScaled));
    assert_eq!(LeafKind::PairScaled.token(), "Ps");
    assert!(LeafKind::PairScaled.is_pair() && LeafKind::PairScaled.has_scale());
    let t2 = Template::many_body("u(b(ps,p))", &SMOOTH_MB, &PAPER_BINARY, 3, 2).unwrap();
    assert_eq!(t2.shape(), "U(B(Ps,P))");
    // the scale is pinned where it is redundant (φ = id, log), free for sin
    let id = SMOOTH_MB.iter().position(|&u| u == UnaryOp::Id).unwrap();
    let sn = SMOOTH_MB.iter().position(|&u| u == UnaryOp::Sin).unwrap();
    let t1 = Template::many_body("Ps", &SMOOTH_MB, &PAPER_BINARY, 3, 1).unwrap();
    assert_eq!(t1.redundant_params(&[id]).unwrap()[2], Some(1.0));
    assert_eq!(t1.redundant_params(&[sn]).unwrap()[2], None);
}

#[test]
fn scaled_pair_leaf_matches_symbolic_diff() {
    let ops = [
        UnaryOp::Zero,
        UnaryOp::Id,
        UnaryOp::Sq,
        UnaryOp::Exp,
        UnaryOp::Sin,
        UnaryOp::Log,
        UnaryOp::Tanh,
        UnaryOp::LogAbsSin,
    ];
    let mut rng = Rng(0x5ca1_ed00_7777_0001);
    for &(np, pd) in &[(2usize, 1usize), (3, 1), (3, 2), (2, 3)] {
        for shape in ["Ps", "B(Ps,R2)", "U(B(Ps,L))", "B(Ps,P)"] {
            let t = Template::many_body(shape, &ops, &PAPER_BINARY, np, pd).unwrap();
            let x = separated(&mut rng, 1, np, pd);
            for _ in 0..6 {
                let e: Vec<usize> = t.slot_arities().iter().map(|&k| rng.below(k)).collect();
                let mut th: Vec<f64> = (0..t.n_params()).map(|_| rng.unif(-0.6, 0.6)).collect();
                th[2] = rng.unif(0.3, 1.2); // the scale of the first Ps leaf
                let ev = Evaluator::new(&t, &blank(t.dim()), &x, &[]).unwrap();
                let jets = ev.jets_at(&e, &th, &x).unwrap();
                if !(jets.u[0].is_finite() && jets.lap[0].is_finite()) {
                    continue;
                }
                check_against_symbolic(&t, &e, &th, &x);
            }
        }
    }
}

#[test]
fn scaled_pair_leaf_residual_jacobian_matches_finite_differences() {
    // the Sutherland Jastrow leaf λ Σ log|sin(c r_ij)| under a Poisson
    // residual: the c-column of the Jacobian against finite differences
    let (np, lam, c) = (3usize, 2.0f64, 0.5f64);
    let ops = [UnaryOp::Zero, UnaryOp::Id, UnaryOp::LogAbsSin];
    let t = Template::many_body("Ps", &ops, &PAPER_BINARY, np, 1).unwrap();
    let mut rng = Rng(5);
    let x = separated(&mut rng, 40, np, 1);
    let ev = Evaluator::new(&t, &blank(np), &x, &[]).unwrap();
    check_jacobian(&ev, &[2], &[lam, 0.1, c]);
}
