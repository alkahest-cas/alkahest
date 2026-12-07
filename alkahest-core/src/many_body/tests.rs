//! Validation ladder for the antisymmetry layer: free fermions in a 1D
//! harmonic trap (N = 2…6, exact), Calogero at λ = 1, 2D oscillator closed
//! shells (N = 3, 6), helium-like spin structure, symbolic-N forms, the
//! log-determinant identities and the float64 evaluator, and negative tests.

#![allow(clippy::needless_range_loop)]

use std::collections::HashMap;

use rug::Rational;

use super::*;
use crate::ball::{ArbBall, IntervalEval};
use crate::errors::AlkahestError;
use crate::jit::eval_interp;
use crate::kernel::{Domain, ExprId, ExprPool};

fn sym(pool: &ExprPool, name: &str) -> ExprId {
    pool.symbol(name, Domain::Real)
}

fn int(pool: &ExprPool, k: i64) -> ExprId {
    pool.integer(k)
}

fn pw(pool: &ExprPool, b: ExprId, k: i64) -> ExprId {
    pool.pow(b, pool.integer(k))
}

fn neg(pool: &ExprPool, e: ExprId) -> ExprId {
    pool.mul(vec![pool.integer(-1), e])
}

fn sub(pool: &ExprPool, a: ExprId, b: ExprId) -> ExprId {
    pool.add(vec![a, neg(pool, b)])
}

fn exp(pool: &ExprPool, e: ExprId) -> ExprId {
    pool.func("exp", vec![e])
}

fn half(pool: &ExprPool) -> ExprId {
    pool.rational(1, 2)
}

/// Probabilists' Hermite polynomials He_0..He_5 in `x`.
fn hermite_he(pool: &ExprPool, n: usize, x: ExprId) -> ExprId {
    let c = |k: i64| int(pool, k);
    match n {
        0 => c(1),
        1 => x,
        2 => pool.add(vec![pw(pool, x, 2), c(-1)]),
        3 => pool.add(vec![pw(pool, x, 3), pool.mul(vec![c(-3), x])]),
        4 => pool.add(vec![
            pw(pool, x, 4),
            pool.mul(vec![c(-6), pw(pool, x, 2)]),
            c(3),
        ]),
        5 => pool.add(vec![
            pw(pool, x, 5),
            pool.mul(vec![c(-10), pw(pool, x, 3)]),
            pool.mul(vec![c(15), x]),
        ]),
        _ => unreachable!(),
    }
}

fn particles_1d(pool: &ExprPool, n: usize) -> Vec<Vec<ExprId>> {
    (1..=n).map(|i| vec![sym(pool, &format!("x{i}"))]).collect()
}

/// `−x²/2`.
fn gauss_exponent(pool: &ExprPool, vars: &[ExprId]) -> ExprId {
    let s = pool.add(vars.iter().map(|&v| pw(pool, v, 2)).collect());
    pool.mul(vec![pool.rational(-1, 2), s])
}

fn ho_slater_1d(pool: &ExprPool, n: usize) -> SlaterDeterminant {
    let x = sym(pool, "x");
    let g = exp(pool, gauss_exponent(pool, &[x]));
    let orbitals = (0..n)
        .map(|a| {
            let h = hermite_he(pool, a, x);
            pool.mul(vec![h, g])
        })
        .collect();
    SlaterDeterminant::new(orbitals, vec![x], particles_1d(pool, n), pool).unwrap()
}

fn ho_potential(pool: &ExprPool, particles: &[Vec<ExprId>]) -> ExprId {
    let all: Vec<ExprId> = particles.iter().flatten().copied().collect();
    pool.mul(vec![
        half(pool),
        pool.add(all.iter().map(|&v| pw(pool, v, 2)).collect()),
    ])
}

// ---------------------------------------------------------------------------
// Free fermions in a 1D harmonic trap
// ---------------------------------------------------------------------------

#[test]
fn free_fermions_1d_trap_vandermonde_and_energy_n2_to_6() {
    for n in 2..=6usize {
        let pool = ExprPool::new();
        let s = ho_slater_1d(&pool, n);
        let cf = s.closed_form(&pool).unwrap();
        assert_eq!(cf.kind, ClosedFormKind::Vandermonde, "N={n}");
        // Monic Hermite polynomials: coefficient 1.
        assert_eq!(cf.coefficient, pool.integer(1));
        let pot = ho_potential(&pool, &s.particles);
        let e = pool.rational((n * n) as i64, 2);
        let chk = s.verify_eigenstate(pot, e, &pool).unwrap();
        assert_eq!(chk.status, ClaimStatus::Proved, "N={n}: H psi = N^2/2 psi");
        // A wrong energy is refuted with an exact point.
        let wrong = pool.rational((n * n) as i64 + 1, 2);
        let bad = s.verify_eigenstate(pot, wrong, &pool).unwrap();
        assert_eq!(bad.status, ClaimStatus::Refuted);
        assert!(bad.witness.is_some() && bad.witness_value.unwrap() != 0);
    }
}

#[test]
fn vandermonde_product_form_is_an_eigenstate_and_antisymmetric() {
    for n in 2..=6usize {
        let pool = ExprPool::new();
        let ps = particles_1d(&pool, n);
        let xs: Vec<ExprId> = ps.iter().map(|p| p[0]).collect();
        let mut f = Vec::new();
        for i in 0..n {
            for j in i + 1..n {
                f.push(sub(&pool, xs[i], xs[j]));
            }
        }
        f.push(exp(&pool, gauss_exponent(&pool, &xs)));
        let psi = pool.mul(f);
        let chk = verify_eigenstate(
            psi,
            &xs,
            ho_potential(&pool, &ps),
            pool.rational((n * n) as i64, 2),
            &pool,
        )
        .unwrap();
        assert_eq!(chk.status, ClaimStatus::Proved);
        let rep = check_exchange(psi, &ps, None, &pool).unwrap();
        assert_eq!(rep.antisymmetric.status, ClaimStatus::Proved);
        assert_eq!(rep.symmetric.status, ClaimStatus::Refuted);
        assert!(rep.swaps.iter().all(|s| s.sign == SwapSign::Minus));
    }
}

#[test]
fn vandermonde_closed_form_matches_expanded_determinant() {
    let pool = ExprPool::new();
    let x = sym(&pool, "x");
    // Non-monic, unsorted degrees: 3x^2+1, 2, x  → sign of the degree sort.
    let orb = vec![
        pool.add(vec![
            pool.mul(vec![int(&pool, 3), pw(&pool, x, 2)]),
            int(&pool, 1),
        ]),
        int(&pool, 2),
        x,
    ];
    let s = SlaterDeterminant::new(orb, vec![x], particles_1d(&pool, 3), &pool).unwrap();
    let cf = s.closed_form(&pool).unwrap();
    assert_eq!(cf.kind, ClosedFormKind::Vandermonde);
    let direct = s.matrix(&pool).det(&pool).unwrap();
    let diff = sub(&pool, cf.value, direct);
    let vars: Vec<ExprId> = s.particles.iter().flatten().copied().collect();
    let p = super::qpoly::QPoly::from_expr(diff, &vars, &pool).unwrap();
    assert!(
        p.is_zero(),
        "closed form differs from the cofactor expansion"
    );
}

#[test]
fn symbolic_omega_trap_proved_for_every_omega() {
    // ψ = V(x)·exp(−ω Σx²/2), H = −½Δ + ω²Σx²/2, E = ω N²/2, ω a parameter.
    let pool = ExprPool::new();
    let n = 4;
    let w = pool.symbol("omega", Domain::Positive);
    let ps = particles_1d(&pool, n);
    let xs: Vec<ExprId> = ps.iter().map(|p| p[0]).collect();
    let mut f = Vec::new();
    for i in 0..n {
        for j in i + 1..n {
            f.push(sub(&pool, xs[i], xs[j]));
        }
    }
    f.push(exp(&pool, pool.mul(vec![w, gauss_exponent(&pool, &xs)])));
    let psi = pool.mul(f);
    let pot = pool.mul(vec![pw(&pool, w, 2), ho_potential(&pool, &ps)]);
    let e = pool.mul(vec![w, pool.rational((n * n) as i64, 2)]);
    let chk = verify_eigenstate(psi, &xs, pot, e, &pool).unwrap();
    assert_eq!(chk.status, ClaimStatus::Proved);
}

#[test]
fn calogero_at_lambda_one_is_free_fermions() {
    // E_Cal = ωN/2 + ωλN(N−1)/2 at λ = ω = 1 equals N²/2, and g = λ(λ−1) = 0,
    // so H_Cal is the free trap; ψ_Cal = ∏|x_i − x_j| e^{−Σx²/2} = |ψ_F|.
    for n in 2..=6i64 {
        let e_cal = Rational::from((n, 2)) + Rational::from((n * (n - 1), 2));
        assert_eq!(e_cal, Rational::from((n * n, 2)));
    }
    let pool = ExprPool::new();
    let n = 3;
    let ps = particles_1d(&pool, n);
    let xs: Vec<ExprId> = ps.iter().map(|p| p[0]).collect();
    let mut vf = Vec::new();
    let mut af = Vec::new();
    for i in 0..n {
        for j in i + 1..n {
            vf.push(sub(&pool, xs[i], xs[j]));
            af.push(pool.func("abs", vec![sub(&pool, xs[i], xs[j])]));
        }
    }
    let g = exp(&pool, gauss_exponent(&pool, &xs));
    vf.push(g);
    af.push(g);
    let psi_f = pool.mul(vf);
    let psi_cal = pool.mul(af);
    let rf = check_exchange(psi_f, &ps, None, &pool).unwrap();
    let rc = check_exchange(psi_cal, &ps, None, &pool).unwrap();
    assert_eq!(rf.antisymmetric.status, ClaimStatus::Proved);
    assert_eq!(rc.symmetric.status, ClaimStatus::Proved);
    assert_eq!(rc.antisymmetric.status, ClaimStatus::Refuted);
    // |ψ_F| = ψ_Cal at a point (rigorous enclosure).
    let mut ev = IntervalEval::new(128);
    for (k, &x) in xs.iter().enumerate() {
        ev.bind(
            x,
            ArbBall::from_rational(&Rational::from((2 * k as i64 - 3, 7)), 128),
        );
    }
    let a = ev.eval(pool.func("abs", vec![psi_f]), &pool).unwrap();
    let b = ev.eval(psi_cal, &pool).unwrap();
    assert!((a.mid_f64() - b.mid_f64()).abs() <= a.rad_f64() + b.rad_f64() + 1e-30);
}

// ---------------------------------------------------------------------------
// 2D harmonic-oscillator closed shells
// ---------------------------------------------------------------------------

fn ho_2d_shells(pool: &ExprPool, n: usize) -> SlaterDeterminant {
    let x = sym(pool, "x");
    let y = sym(pool, "y");
    let g = exp(pool, gauss_exponent(pool, &[x, y]));
    // shell 0: 1; shell 1: x, y; shell 2: x^2, xy, y^2 (polynomial parts;
    // lower-shell admixtures do not change the determinant).
    let monos = [
        int(pool, 1),
        x,
        y,
        pw(pool, x, 2),
        pool.mul(vec![x, y]),
        pw(pool, y, 2),
    ];
    let orb = monos[..n].iter().map(|&m| pool.mul(vec![m, g])).collect();
    let ps: Vec<Vec<ExprId>> = (1..=n)
        .map(|i| vec![sym(pool, &format!("x{i}")), sym(pool, &format!("y{i}"))])
        .collect();
    SlaterDeterminant::new(orb, vec![x, y], ps, pool).unwrap()
}

#[test]
fn closed_shell_2d_oscillator_n3_n6() {
    // Hermite-correct orbitals: He2(x) = x^2 − 1 etc. differ from x^2 by a
    // lower-shell orbital, so the determinant is the same; the energies are
    // Σ (n_x + n_y + 1): N=3 → 1+2+2 = 5, N=6 → 5+3·3 = 14.
    for (n, e) in [(3usize, 5i64), (6, 14)] {
        let pool = ExprPool::new();
        let s = ho_2d_shells(&pool, n);
        let cf = s.closed_form(&pool).unwrap();
        assert_eq!(cf.kind, ClosedFormKind::PolynomialTimesCommonFactor);
        let pot = ho_potential(&pool, &s.particles);
        let ok = s.verify_eigenstate(pot, int(&pool, e), &pool).unwrap();
        assert_eq!(ok.status, ClaimStatus::Proved, "N={n}, E={e}");
        let bad = s.verify_eigenstate(pot, int(&pool, e - 1), &pool).unwrap();
        assert_eq!(bad.status, ClaimStatus::Refuted);
        let rep = check_exchange(cf.value, &s.particles, None, &pool).unwrap();
        assert_eq!(rep.antisymmetric.status, ClaimStatus::Proved);
    }
}

// ---------------------------------------------------------------------------
// Helium-like spin structure
// ---------------------------------------------------------------------------

fn radius(pool: &ExprPool, v: &[ExprId]) -> ExprId {
    pool.func(
        "sqrt",
        vec![pool.add(v.iter().map(|&c| pw(pool, c, 2)).collect())],
    )
}

#[test]
fn helium_singlet_and_triplet() {
    let pool = ExprPool::new();
    let r1: Vec<ExprId> = ["x1", "y1", "z1"].iter().map(|n| sym(&pool, n)).collect();
    let r2: Vec<ExprId> = ["x2", "y2", "z2"].iter().map(|n| sym(&pool, n)).collect();
    let o: Vec<ExprId> = ["x", "y", "z"].iter().map(|n| sym(&pool, n)).collect();
    let r = radius(&pool, &o);
    let phi1s = exp(&pool, pool.mul(vec![int(&pool, -2), r]));
    let phi2s = pool.mul(vec![
        sub(&pool, int(&pool, 1), r),
        exp(&pool, neg(&pool, r)),
    ]);
    let d12: Vec<ExprId> = r1
        .iter()
        .zip(&r2)
        .map(|(a, b)| sub(&pool, *a, *b))
        .collect();
    let r12 = radius(&pool, &d12);
    let u = pool.mul(vec![half(&pool), r12]);
    // Singlet: det↑ = φ(r1), det↓ = φ(r2), J = e^{r12/2}.
    let sj = SlaterJastrow {
        up: Some(SlaterDeterminant::new(vec![phi1s], o.clone(), vec![r1.clone()], &pool).unwrap()),
        down: Some(
            SlaterDeterminant::new(vec![phi1s], o.clone(), vec![r2.clone()], &pool).unwrap(),
        ),
        jastrow_exponent: u,
    };
    let spin = sj.check_exchange(&pool).unwrap();
    assert!(spin.swaps.is_empty(), "blocks of size one");
    assert_eq!(spin.antisymmetric.status, ClaimStatus::Proved);
    let psi = sj.expr(&pool).unwrap();
    let parts = vec![r1.clone(), r2.clone()];
    let spatial = check_exchange(psi, &parts, None, &pool).unwrap();
    assert_eq!(
        spatial.symmetric.status,
        ClaimStatus::Proved,
        "singlet spatial part is symmetric"
    );
    assert_eq!(spatial.antisymmetric.status, ClaimStatus::Refuted);
    // Triplet 1s2s: one determinant over both electrons — antisymmetric.
    let trip = SlaterDeterminant::new(vec![phi1s, phi2s], o, parts.clone(), &pool).unwrap();
    assert!(
        trip.closed_form(&pool).is_err(),
        "different exponential factors"
    );
    let tpsi = trip.expand(&pool).unwrap();
    let rt = check_exchange(tpsi, &parts, None, &pool).unwrap();
    assert_eq!(rt.antisymmetric.status, ClaimStatus::Proved);
    assert_eq!(rt.symmetric.status, ClaimStatus::Refuted);
}

// ---------------------------------------------------------------------------
// Spin sectors and negative tests
// ---------------------------------------------------------------------------

#[test]
fn spin_resolved_blocks() {
    // (N↑, N↓) = (2, 1) in 1D: ψ = (x2 − x1)·1·e^{−Σx²/2}.
    let pool = ExprPool::new();
    let ps = particles_1d(&pool, 3);
    let xs: Vec<ExprId> = ps.iter().map(|p| p[0]).collect();
    let psi = pool.mul(vec![
        sub(&pool, xs[1], xs[0]),
        exp(&pool, gauss_exponent(&pool, &xs)),
    ]);
    let blocks = vec![vec![0, 1], vec![2]];
    let rep = check_exchange(psi, &ps, Some(&blocks), &pool).unwrap();
    assert_eq!(rep.antisymmetric.status, ClaimStatus::Proved);
    let all = check_exchange(psi, &ps, None, &pool).unwrap();
    assert_eq!(all.antisymmetric.status, ClaimStatus::Refuted);
    // Malformed blocks are refused.
    let err = check_exchange(psi, &ps, Some(&[vec![0, 1]]), &pool).unwrap_err();
    assert_eq!(err.code(), "E-MB-100");
}

#[test]
fn symmetric_function_claimed_antisymmetric_is_refuted_with_a_swap() {
    let pool = ExprPool::new();
    let ps = particles_1d(&pool, 3);
    let xs: Vec<ExprId> = ps.iter().map(|p| p[0]).collect();
    // e_2 = x1 x2 + x1 x3 + x2 x3 times a Gaussian: symmetric.
    let e2 = pool.add(vec![
        pool.mul(vec![xs[0], xs[1]]),
        pool.mul(vec![xs[0], xs[2]]),
        pool.mul(vec![xs[1], xs[2]]),
    ]);
    let psi = pool.mul(vec![e2, exp(&pool, gauss_exponent(&pool, &xs))]);
    let rep = check_exchange(psi, &ps, None, &pool).unwrap();
    assert_eq!(rep.symmetric.status, ClaimStatus::Proved);
    assert_eq!(rep.antisymmetric.status, ClaimStatus::Refuted);
    let w = rep.antisymmetric.witness.unwrap();
    assert_eq!(w.swap, (0, 1));
    // The defect ψ(τx) + ψ(x) = 2ψ(x) is certified non-zero at the point.
    let (m, r) = w.defect;
    assert!(m.abs() > r);
    assert!((m - 2.0 * w.psi.0).abs() <= 1e-12 * m.abs().max(1e-300) + r + w.psi.1 * 2.0);
    assert_eq!(w.point.len(), 3);
}

#[test]
fn neither_symmetric_nor_antisymmetric() {
    let pool = ExprPool::new();
    let ps = particles_1d(&pool, 2);
    let psi = pool.add(vec![ps[0][0], pool.mul(vec![int(&pool, 2), ps[1][0]])]);
    let rep = check_exchange(psi, &ps, None, &pool).unwrap();
    assert_eq!(rep.symmetric.status, ClaimStatus::Refuted);
    assert_eq!(rep.antisymmetric.status, ClaimStatus::Refuted);
    assert_eq!(rep.swaps[0].sign, SwapSign::Neither);
}

#[test]
fn zero_function_is_both() {
    let pool = ExprPool::new();
    let ps = particles_1d(&pool, 2);
    let rep = check_exchange(int(&pool, 0), &ps, None, &pool).unwrap();
    assert_eq!(rep.symmetric.status, ClaimStatus::Proved);
    assert_eq!(rep.antisymmetric.status, ClaimStatus::Proved);
}

#[test]
fn malformed_input_codes() {
    let pool = ExprPool::new();
    let x = sym(&pool, "x");
    let ps = vec![vec![x], vec![x]];
    assert_eq!(
        check_exchange(x, &ps, None, &pool).unwrap_err().code(),
        "E-MB-100"
    );
    let ps = particles_1d(&pool, 2);
    let e = SlaterDeterminant::new(vec![x], vec![x], ps, &pool).unwrap_err();
    assert_eq!(e.code(), "E-MB-101");
}

// ---------------------------------------------------------------------------
// Symbolic N
// ---------------------------------------------------------------------------

fn idx(pool: &ExprPool, x: ExprId, i: ExprId) -> ExprId {
    pool.func("Indexed", vec![x, i])
}

fn binder(pool: &ExprPool, head: &str, body: ExprId, i: ExprId, lo: ExprId, hi: ExprId) -> ExprId {
    pool.func(head, vec![body, i, lo, hi])
}

#[test]
fn symbolic_n_vandermonde_gaussian_is_antisymmetric_for_all_n() {
    let pool = ExprPool::new();
    let x = sym(&pool, "x");
    let n = pool.symbol("N", Domain::Integer);
    let i = pool.symbol("i", Domain::Integer);
    let j = pool.symbol("j", Domain::Integer);
    let one = int(&pool, 1);
    let ip1 = pool.add(vec![i, one]);
    let vdm = binder(
        &pool,
        "Product",
        binder(
            &pool,
            "Product",
            sub(&pool, idx(&pool, x, i), idx(&pool, x, j)),
            j,
            ip1,
            n,
        ),
        i,
        one,
        n,
    );
    let gauss = exp(
        &pool,
        pool.mul(vec![
            pool.rational(-1, 2),
            binder(&pool, "Sum", pw(&pool, idx(&pool, x, i), 2), i, one, n),
        ]),
    );
    let psi = pool.mul(vec![vdm, gauss]);
    let rep = check_exchange_symbolic(psi, &[x], None, n, &pool).unwrap();
    assert_eq!(rep.antisymmetric.status, ClaimStatus::Proved);
    assert_eq!(rep.symmetric.status, ClaimStatus::Refuted);
    assert_eq!(rep.symmetric.witness.as_ref().unwrap().n_particles, 2);
    assert!(rep.lemmas.len() >= 2);
}

#[test]
fn symbolic_n_pair_sums_and_jastrow_products() {
    let pool = ExprPool::new();
    let x = sym(&pool, "x");
    let y = sym(&pool, "y");
    let lam = pool.symbol("lambda", Domain::Positive);
    let n = pool.symbol("N", Domain::Integer);
    let i = pool.symbol("i", Domain::Integer);
    let j = pool.symbol("j", Domain::Integer);
    let one = int(&pool, 1);
    let ip1 = pool.add(vec![i, one]);
    // 2D pair distance r_ij.
    let rij = radius(
        &pool,
        &[
            sub(&pool, idx(&pool, x, i), idx(&pool, x, j)),
            sub(&pool, idx(&pool, y, i), idx(&pool, y, j)),
        ],
    );
    let pair_sum = binder(
        &pool,
        "Sum",
        binder(&pool, "Sum", pool.pow(rij, int(&pool, -1)), j, ip1, n),
        i,
        one,
        n,
    );
    let rep = check_exchange_symbolic(exp(&pool, pair_sum), &[x, y], None, n, &pool).unwrap();
    assert_eq!(rep.symmetric.status, ClaimStatus::Proved);
    // |x_i − x_j|^λ product (Calogero Jastrow): symmetric.
    let cal = binder(
        &pool,
        "Product",
        binder(
            &pool,
            "Product",
            pool.pow(
                pool.func("abs", vec![sub(&pool, idx(&pool, x, i), idx(&pool, x, j))]),
                lam,
            ),
            j,
            ip1,
            n,
        ),
        i,
        one,
        n,
    );
    let rep = check_exchange_symbolic(cal, &[x], None, n, &pool).unwrap();
    assert_eq!(rep.symmetric.status, ClaimStatus::Proved);
    // Σ_i i·x_i depends on i itself: not symmetric, refuted at N = 2.
    let bad = binder(&pool, "Sum", pool.mul(vec![i, idx(&pool, x, i)]), i, one, n);
    let rep = check_exchange_symbolic(bad, &[x], None, n, &pool).unwrap();
    assert_eq!(rep.symmetric.status, ClaimStatus::Refuted);
    assert_eq!(rep.antisymmetric.status, ClaimStatus::Refuted);
    // A symmetric pair sum claimed antisymmetric: refuted with a concrete swap.
    let rep = check_exchange_symbolic(pair_sum, &[x, y], None, n, &pool).unwrap();
    assert_eq!(rep.antisymmetric.status, ClaimStatus::Refuted);
    assert!(rep.antisymmetric.witness.is_some());
}

#[test]
fn symbolic_n_slater_det_is_antisymmetric() {
    let pool = ExprPool::new();
    let x = sym(&pool, "x");
    let n = pool.symbol("N", Domain::Integer);
    let a = pool.symbol("a", Domain::Integer);
    let i = pool.symbol("i", Domain::Integer);
    let body = pool.pow(idx(&pool, x, i), pool.add(vec![a, int(&pool, -1)]));
    let det = slater_det_node(body, a, i, n, &pool).unwrap();
    let rep = check_exchange_symbolic(det, &[x], None, n, &pool).unwrap();
    assert_eq!(rep.antisymmetric.status, ClaimStatus::Proved);
    assert_eq!(rep.symmetric.status, ClaimStatus::Refuted);
}

#[test]
fn symbolic_n_three_argument_indexed() {
    // Particle i is (Indexed(r, i, 1), Indexed(r, i, 2)) — the pair-sum layer's form.
    let pool = ExprPool::new();
    let rb = sym(&pool, "r");
    let n = pool.symbol("N", Domain::Integer);
    let i = pool.symbol("i", Domain::Integer);
    let j = pool.symbol("j", Domain::Integer);
    let one = int(&pool, 1);
    let c = |k: ExprId, m: i64| pool.func("Indexed", vec![rb, k, pool.integer(m)]);
    let r2 = pool.add(vec![
        pw(&pool, sub(&pool, c(i, 1), c(j, 1)), 2),
        pw(&pool, sub(&pool, c(i, 2), c(j, 2)), 2),
    ]);
    let jas = binder(
        &pool,
        "Sum",
        binder(
            &pool,
            "Sum",
            pool.func("sqrt", vec![r2]),
            j,
            pool.add(vec![i, one]),
            n,
        ),
        i,
        one,
        n,
    );
    let rep = check_exchange_symbolic(exp(&pool, jas), &[rb], Some(2), n, &pool).unwrap();
    assert_eq!(rep.symmetric.status, ClaimStatus::Proved);
    // The x-component of particle 1 alone breaks the symmetry: refuted at N = 2.
    let bad = pool.mul(vec![c(one, 1), exp(&pool, jas)]);
    let rep = check_exchange_symbolic(bad, &[rb], Some(2), n, &pool).unwrap();
    assert_eq!(rep.symmetric.status, ClaimStatus::Refuted);
}

// ---------------------------------------------------------------------------
// Log-determinant identities and the local energy
// ---------------------------------------------------------------------------

fn f64_at(e: ExprId, env: &HashMap<ExprId, f64>, pool: &ExprPool) -> f64 {
    eval_interp(e, env, pool).expect("evaluable")
}

#[test]
fn log_det_identities_match_direct_differentiation() {
    let pool = ExprPool::new();
    let s = ho_slater_1d(&pool, 3);
    let psi = s.matrix(&pool).det(&pool).unwrap();
    let env: HashMap<ExprId, f64> = s
        .particles
        .iter()
        .zip([0.3, -0.7, 1.1])
        .map(|(p, v)| (p[0], v))
        .collect();
    let pv = f64_at(psi, &env, &pool);
    for b in 0..3 {
        let x = s.particles[b][0];
        let d1 = crate::diff::diff(psi, x, &pool).unwrap().value;
        let d2 = crate::diff::diff(d1, x, &pool).unwrap().value;
        let g = f64_at(s.grad_log(b, 0, &pool).unwrap(), &env, &pool);
        let l = f64_at(s.laplacian_ratio(b, &pool).unwrap(), &env, &pool);
        assert!((g - f64_at(d1, &env, &pool) / pv).abs() < 1e-9);
        assert!((l - f64_at(d2, &env, &pool) / pv).abs() < 1e-9);
    }
    // Local energy of the closed shell is N²/2 everywhere.
    let sj = SlaterJastrow {
        up: Some(s.clone()),
        down: None,
        jastrow_exponent: int(&pool, 0),
    };
    let el = sj
        .local_energy(ho_potential(&pool, &s.particles), &pool)
        .unwrap();
    assert!((f64_at(el, &env, &pool) - 4.5).abs() < 1e-9);
}

#[test]
fn log_det_identities_without_closed_form() {
    // Orbitals with different exponential factors take the Cramer route.
    let pool = ExprPool::new();
    let x = sym(&pool, "x");
    let orb = vec![
        exp(&pool, neg(&pool, pw(&pool, x, 2))),
        pool.mul(vec![
            x,
            exp(&pool, pool.mul(vec![pool.rational(-1, 3), pw(&pool, x, 2)])),
        ]),
    ];
    let s = SlaterDeterminant::new(orb, vec![x], particles_1d(&pool, 2), &pool).unwrap();
    let psi = s.expand(&pool).unwrap();
    let env: HashMap<ExprId, f64> = s
        .particles
        .iter()
        .zip([0.4, -0.9])
        .map(|(p, v)| (p[0], v))
        .collect();
    let pv = f64_at(psi, &env, &pool);
    let x1 = s.particles[0][0];
    let d1 = crate::diff::diff(psi, x1, &pool).unwrap().value;
    let d2 = crate::diff::diff(d1, x1, &pool).unwrap().value;
    let g = f64_at(s.grad_log(0, 0, &pool).unwrap(), &env, &pool);
    let l = f64_at(s.laplacian_ratio(0, &pool).unwrap(), &env, &pool);
    assert!((g - f64_at(d1, &env, &pool) / pv).abs() < 1e-9);
    assert!((l - f64_at(d2, &env, &pool) / pv).abs() < 1e-9);
}

// ---------------------------------------------------------------------------
// The float64 evaluator
// ---------------------------------------------------------------------------

struct Rng(u64);
impl Rng {
    fn unif(&mut self) -> f64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        let v = self.0.wrapping_mul(0x2545_F491_4F6C_DD1D);
        (v >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0
    }
}

#[test]
fn evaluator_free_fermions_local_energy_is_constant() {
    for n in [2usize, 4, 6] {
        let pool = ExprPool::new();
        let s = ho_slater_1d(&pool, n);
        let ev =
            SlaterJastrowEvaluator::new(&s.orbitals, &[], &s.orbital_vars, None, None, None, &pool)
                .unwrap();
        let mut rng = Rng(42 + n as u64);
        let b = 64;
        let pts: Vec<f64> = (0..b * n).map(|_| 2.0 * rng.unif()).collect();
        let out = ev.evaluate(&pts).unwrap();
        for k in 0..b {
            let v: f64 = pts[k * n..(k + 1) * n].iter().map(|x| x * x / 2.0).sum();
            let el = -0.5 * out.lap_over_psi[k] + v;
            assert!((el - (n * n) as f64 / 2.0).abs() < 1e-7, "N={n}: E_L={el}");
            // gradient: Σ_{j≠i} 1/(x_i − x_j) − x_i
            for i in 0..n {
                let xi = pts[k * n + i];
                let mut g = -xi;
                for j in 0..n {
                    if j != i {
                        g += 1.0 / (xi - pts[k * n + j]);
                    }
                }
                assert!((out.grad_log[k * n + i] - g).abs() < 1e-7 * (1.0 + g.abs()));
            }
        }
    }
}

#[test]
fn evaluator_slater_jastrow_matches_finite_differences() {
    // 3D, (N↑, N↓) = (2, 1), 1s/2p-like orbitals, Padé–Jastrow pairs.
    let pool = ExprPool::new();
    let o: Vec<ExprId> = ["x", "y", "z"].iter().map(|n| sym(&pool, n)).collect();
    let g = exp(&pool, gauss_exponent(&pool, &o));
    let up = vec![g, pool.mul(vec![o[0], g])];
    let down = vec![g];
    let r = pool.symbol("r", Domain::Positive);
    let pade = |a: i64, b: i64| {
        pool.mul(vec![
            pool.rational(1, a),
            r,
            pool.pow(
                pool.add(vec![int(&pool, 1), pool.mul(vec![pool.rational(1, b), r])]),
                int(&pool, -1),
            ),
        ])
    };
    let ev = SlaterJastrowEvaluator::new(
        &up,
        &down,
        &o,
        Some(pade(4, 2)),
        Some(pade(2, 3)),
        Some(r),
        &pool,
    )
    .unwrap();
    let mut rng = Rng(7);
    let nd = 9;
    let x0: Vec<f64> = (0..nd).map(|_| rng.unif()).collect();
    let base = ev.evaluate(&x0).unwrap();
    let h = 1e-4;
    let mut lap_fd = 0.0;
    for c in 0..nd {
        let mut xp = x0.clone();
        let mut xm = x0.clone();
        xp[c] += h;
        xm[c] -= h;
        let p = ev.evaluate(&xp).unwrap();
        let m = ev.evaluate(&xm).unwrap();
        let gp = p.sign[0] * p.log_abs[0].exp();
        let gm = m.sign[0] * m.log_abs[0].exp();
        let g0 = base.sign[0] * base.log_abs[0].exp();
        let grad = (gp - gm) / (2.0 * h) / g0;
        assert!((grad - base.grad_log[c]).abs() < 1e-5, "component {c}");
        lap_fd += (gp - 2.0 * g0 + gm) / (h * h) / g0;
    }
    assert!((lap_fd - base.lap_over_psi[0]).abs() < 1e-3 * (1.0 + lap_fd.abs()));
    // Exchanging the two up electrons flips the sign.
    let mut sw = x0.clone();
    for k in 0..3 {
        sw.swap(k, 3 + k);
    }
    let s = ev.evaluate(&sw).unwrap();
    assert_eq!(s.sign[0], -base.sign[0]);
    assert!((s.log_abs[0] - base.log_abs[0]).abs() < 1e-12);
    // Wrong batch length is refused.
    assert_eq!(ev.evaluate(&x0[..5]).unwrap_err().code(), "E-MB-104");
}

/// The structural tier reads the registry's parity: an even function of an
/// antisymmetric argument is symmetric (it was special-cased to `abs`), an odd
/// one keeps the sign (`bessel_j1`, `Si` were missing from its own list).
#[test]
fn structural_exchange_uses_registry_parity() {
    let pool = ExprPool::new();
    let ps = particles_1d(&pool, 2);
    let d = sub(&pool, ps[0][0], ps[1][0]);
    for name in ["cos", "cosh", "bessel_j0", "abs"] {
        let rep = check_exchange(pool.func(name, vec![d]), &ps, None, &pool).unwrap();
        assert_eq!(rep.swaps[0].sign, SwapSign::Plus, "{name}");
        assert_eq!(rep.swaps[0].method, "structural", "{name}");
    }
    for name in ["sin", "bessel_j1", "Si", "erfi"] {
        let rep = check_exchange(pool.func(name, vec![d]), &ps, None, &pool).unwrap();
        assert_eq!(rep.swaps[0].sign, SwapSign::Minus, "{name}");
        assert_eq!(rep.swaps[0].method, "structural", "{name}");
    }
}
