use super::*;
use crate::kernel::Domain;

struct S {
    pool: ExprPool,
    x: ExprId,
    n: ExprId,
    i: ExprId,
    j: ExprId,
}

fn setup() -> S {
    let pool = ExprPool::new();
    let x = pool.symbol("x", Domain::Real);
    let n = pool.symbol("N", Domain::Positive);
    let i = pool.symbol("i", Domain::Integer);
    let j = pool.symbol("j", Domain::Integer);
    S { pool, x, n, i, j }
}

impl S {
    fn sys(&self, dim: usize) -> ParticleSystem {
        ParticleSystem::new(self.x, self.n, dim, &self.pool).unwrap()
    }
    fn xi(&self, k: ExprId) -> ExprId {
        particle(self.x, k, None, &self.pool).unwrap()
    }
    fn one(&self) -> ExprId {
        self.pool.integer(1)
    }
    fn neg(&self, e: ExprId) -> ExprId {
        self.pool.mul(vec![self.pool.integer(-1), e])
    }
    fn sub(&self, a: ExprId, b: ExprId) -> ExprId {
        self.pool.add(vec![a, self.neg(b)])
    }
    fn half(&self) -> ExprId {
        self.pool.rational(1, 2)
    }
    /// Σ_{i<j} body(x_i, x_j)
    fn pairs(&self, body: ExprId) -> ExprId {
        pair_sum(body, self.i, self.j, self.one(), self.n, &self.pool).unwrap()
    }
    /// Σ_i body(x_i)
    fn ones(&self, body: ExprId) -> ExprId {
        super::super::sum::sum(body, self.i, self.one(), self.n, &self.pool).unwrap()
    }
}

/// Calogero–Moser: (ψ, V, E0) with g = λ(λ−1).
fn calogero(s: &S, lam: ExprId, om: ExprId) -> (ExprId, ExprId, ExprId) {
    let p = &s.pool;
    let (xi, xj) = (s.xi(s.i), s.xi(s.j));
    let r = s.sub(xi, xj);
    let jas = pair_product(
        p.pow(p.func("abs", vec![r]), lam),
        s.i,
        s.j,
        s.one(),
        s.n,
        p,
    )
    .unwrap();
    let gauss = p.func(
        "exp",
        vec![p.mul(vec![p.rational(-1, 2), om, s.ones(p.pow(xi, p.integer(2)))])],
    );
    let psi = p.mul(vec![jas, gauss]);
    let g = p.mul(vec![lam, p.add(vec![lam, p.integer(-1)])]);
    let v = p.add(vec![
        p.mul(vec![
            s.half(),
            p.pow(om, p.integer(2)),
            s.ones(p.pow(xi, p.integer(2))),
        ]),
        p.mul(vec![g, s.pairs(p.pow(r, p.integer(-2)))]),
    ]);
    let e0 = p.add(vec![
        p.mul(vec![s.half(), om, s.n]),
        p.mul(vec![
            s.half(),
            om,
            lam,
            s.n,
            p.add(vec![s.n, p.integer(-1)]),
        ]),
    ]);
    (psi, v, e0)
}

#[test]
fn constructors_and_errors() {
    let s = setup();
    let p = &s.pool;
    let ps = s.pairs(s.xi(s.i));
    let (inner, k, lo, hi) = sum_parts(ps, p).unwrap();
    assert_eq!((k, lo, hi), (s.i, s.one(), s.n));
    let (_, k2, lo2, hi2) = sum_parts(inner, p).unwrap();
    assert_eq!((k2, hi2), (s.j, s.n));
    assert!(same(lo2, p.add(vec![s.i, p.integer(1)]), p));
    assert_eq!(
        product(s.i, s.x, s.one(), s.x, p).unwrap_err().code(),
        "E-MB-002"
    );
    assert_eq!(
        product(s.i, s.i, s.one(), s.i, p).unwrap_err().code(),
        "E-MB-002"
    );
    assert_eq!(
        ParticleSystem::new(s.x, s.x, 1, p).unwrap_err().code(),
        "E-MB-001"
    );
    assert_eq!(
        ParticleSystem::new(s.x, s.n, 0, p).unwrap_err().code(),
        "E-MB-001"
    );
    // Product is a binder for subs.
    let pr = product(s.xi(s.i), s.i, s.one(), s.n, p).unwrap();
    let mut m = HashMap::new();
    m.insert(s.i, p.integer(3));
    assert_eq!(crate::kernel::subs::subs(pr, &m, p), pr);
    // Finite expansion with dependent bounds.
    let mut m = HashMap::new();
    m.insert(s.n, p.integer(3));
    let e = expand_finite(crate::kernel::subs::subs(s.pairs(p.integer(1)), &m, p), p).unwrap();
    assert_eq!(simplify(e, p).value, p.integer(3));
}

#[test]
fn parse_round_trip_of_new_heads() {
    let s = setup();
    let p = &s.pool;
    let mut syms: HashMap<String, ExprId> = HashMap::new();
    syms.insert("x".into(), s.x);
    syms.insert("N".into(), s.n);
    syms.insert("i".into(), s.i);
    syms.insert("j".into(), s.j);
    let pr = pair_product(s.xi(s.i), s.i, s.j, s.one(), s.n, p).unwrap();
    let back = crate::parse::parse(&p.display(pr).to_string(), p, &mut syms).unwrap();
    assert_eq!(back, pr);
    let x3 = particle(s.x, s.i, Some(p.integer(2)), p).unwrap();
    let back = crate::parse::parse(&p.display(x3).to_string(), p, &mut syms).unwrap();
    assert_eq!(back, x3);
}

#[test]
fn kronecker_collapse_of_a_pair_sum() {
    let s = setup();
    let p = &s.pool;
    let sys = s.sys(1);
    let m = p.symbol("m", Domain::Integer);
    let r = s.sub(s.xi(s.i), s.xi(s.j));
    let u = s.pairs(p.pow(r, p.integer(2)));
    let d = many_body_diff(u, &sys, m, 0, p).unwrap();
    let txt = p.display(d).to_string();
    assert!(txt.contains("Sum"), "{txt}");
    // ∂/∂x_m Σ_{i<j}(x_i−x_j)² = Σ_{j≠m} 2(x_m − x_j), written by hand with
    // the two regions j < m and j > m.
    let xm = s.xi(m);
    let body = p.mul(vec![p.integer(2), s.sub(xm, s.xi(s.j))]);
    let below =
        super::super::sum::sum(body, s.j, s.one(), p.add(vec![m, p.integer(-1)]), p).unwrap();
    let above = super::super::sum::sum(body, s.j, p.add(vec![m, p.integer(1)]), s.n, p).unwrap();
    let expect = p.add(vec![below, above]);
    let z = many_body_zero_test(s.sub(d, expect), &sys, p).unwrap();
    assert_eq!(z.status, ZeroStatus::ProvedZero);
    // and it is not something else
    let z = many_body_zero_test(s.sub(d, below), &sys, p);
    assert!(z.is_err() || z.unwrap().status != ZeroStatus::ProvedZero);
}

#[test]
fn laplacian_of_a_pair_sum() {
    let s = setup();
    let p = &s.pool;
    let sys = s.sys(1);
    let r = s.sub(s.xi(s.i), s.xi(s.j));
    let u = s.pairs(p.pow(r, p.integer(2)));
    let l = many_body_laplacian(u, &sys, p).unwrap();
    // 4 per pair: 2 N (N − 1)
    let want = p.mul(vec![p.integer(2), s.n, p.add(vec![s.n, p.integer(-1)])]);
    let z = zero_test(s.sub(l, want), p, None);
    assert_eq!(z.status, ZeroStatus::ProvedZero, "{}", p.display(l));
}

#[test]
fn three_body_term_of_calogero_vanishes() {
    // Σ_m (Σ_{j≠m} 1/(x_m − x_j))² = 2 Σ_{i<j} 1/(x_i − x_j)²: the cyclic
    // three-body sum Σ 1/((x_i−x_j)(x_i−x_k)) vanishes identically.
    let s = setup();
    let p = &s.pool;
    let sys = s.sys(1);
    let m = p.symbol("m", Domain::Integer);
    let f = p.pow(s.sub(s.xi(m), s.xi(s.j)), p.integer(-1));
    let inner = p.add(vec![
        super::super::sum::sum(f, s.j, s.one(), p.add(vec![m, p.integer(-1)]), p).unwrap(),
        super::super::sum::sum(f, s.j, p.add(vec![m, p.integer(1)]), s.n, p).unwrap(),
    ]);
    let lhs = super::super::sum::sum(p.pow(inner, p.integer(2)), m, s.one(), s.n, p).unwrap();
    let r = s.sub(s.xi(s.i), s.xi(s.j));
    let rhs = p.mul(vec![p.integer(2), s.pairs(p.pow(r, p.integer(-2)))]);
    let z = many_body_zero_test(s.sub(lhs, rhs), &sys, p).unwrap();
    assert_eq!(z.status, ZeroStatus::ProvedZero);
    // A wrong coefficient is not proved.
    let rhs3 = p.mul(vec![p.integer(3), s.pairs(p.pow(r, p.integer(-2)))]);
    let z = many_body_zero_test(s.sub(lhs, rhs3), &sys, p).unwrap();
    assert_eq!(z.status, ZeroStatus::Unknown);
}

#[test]
fn calogero_moser_for_every_n() {
    let s = setup();
    let p = &s.pool;
    let lam = p.symbol("lambda", Domain::Positive);
    let om = p.symbol("omega", Domain::Positive);
    let (psi, v, e0) = calogero(&s, lam, om);
    let opts = ManyBodyOptions::new().with_concrete(vec![2, 3]);
    let res = verify_many_body(psi, v, e0, &s.sys(1), &opts, p).unwrap();
    assert_eq!(
        res.status,
        VerificationStatus::ExactlyVerified,
        "{}",
        p.display(res.residual)
    );
    assert_eq!(res.residual, p.integer(0));
    for c in &res.concrete {
        assert_eq!(c.status, ZeroStatus::ProvedZero, "N = {}", c.n);
    }
}

#[test]
fn calogero_wrong_energy_and_coupling_are_not_verified() {
    let s = setup();
    let p = &s.pool;
    let lam = p.symbol("lambda", Domain::Positive);
    let om = p.symbol("omega", Domain::Positive);
    let (psi, v, e0) = calogero(&s, lam, om);
    let opts = ManyBodyOptions::new().with_concrete(vec![2]);
    // E0 + ω: refuted exactly at N = 2.
    let bad_e = p.add(vec![e0, om]);
    let res = verify_many_body(psi, v, bad_e, &s.sys(1), &opts, p).unwrap();
    assert_eq!(res.status, VerificationStatus::Refuted);
    // g = λ² instead of λ(λ − 1).
    let r = s.sub(s.xi(s.i), s.xi(s.j));
    let v_bad = p.add(vec![v, p.mul(vec![lam, s.pairs(p.pow(r, p.integer(-2)))])]);
    let res = verify_many_body(psi, v_bad, e0, &s.sys(1), &opts, p).unwrap();
    assert_eq!(res.status, VerificationStatus::Refuted);
    assert_ne!(res.residual, p.integer(0));
    // Without concrete checks: unverified, never refuted.
    let res = verify_many_body(
        psi,
        v_bad,
        e0,
        &s.sys(1),
        &ManyBodyOptions::new().with_concrete(vec![]),
        p,
    )
    .unwrap();
    assert_eq!(res.status, VerificationStatus::Unverified);
}

#[test]
fn calogero_sutherland_on_the_ring() {
    let s = setup();
    let p = &s.pool;
    let lam = p.symbol("lambda", Domain::Positive);
    let l = p.symbol("L", Domain::Positive);
    let kappa = p.mul(vec![p.symbol("pi", Domain::Real), p.pow(l, p.integer(-1))]);
    let kappa = simplify(kappa, p).value;
    let r = s.sub(s.xi(s.i), s.xi(s.j));
    let sn = p.func("sin", vec![p.mul(vec![kappa, r])]);
    let psi = pair_product(
        p.pow(p.func("abs", vec![sn]), lam),
        s.i,
        s.j,
        s.one(),
        s.n,
        p,
    )
    .unwrap();
    let g = p.mul(vec![lam, p.add(vec![lam, p.integer(-1)])]);
    let v = p.mul(vec![
        g,
        p.pow(kappa, p.integer(2)),
        s.pairs(p.pow(sn, p.integer(-2))),
    ]);
    // E0 = κ² λ² N (N² − 1) / 6
    let e0 = p.mul(vec![
        p.rational(1, 6),
        p.pow(kappa, p.integer(2)),
        p.pow(lam, p.integer(2)),
        s.n,
        p.add(vec![p.pow(s.n, p.integer(2)), p.integer(-1)]),
    ]);
    let opts = ManyBodyOptions::new().with_concrete(vec![2, 3]);
    let res = verify_many_body(psi, v, e0, &s.sys(1), &opts, p).unwrap();
    assert_eq!(
        res.status,
        VerificationStatus::ExactlyVerified,
        "{}",
        p.display(res.residual)
    );
    // a wrong energy is refuted
    let bad = p.mul(vec![p.integer(2), e0]);
    let res = verify_many_body(psi, v, bad, &s.sys(1), &opts, p).unwrap();
    assert_eq!(res.status, VerificationStatus::Refuted);
}

fn moshinsky(s: &S, dim: usize) -> (ExprId, ExprId, ExprId) {
    // H = −½ΣΔ + ω²/2 Σ|x_i|² + (k/2) Σ_{i<j}|x_i − x_j|², k = (Ω² − ω²)/N;
    // ψ = exp(−ω/2 Σ|x|² − (Ω − ω)/(2N) Σ_{i<j}|x_i − x_j|²),
    // E = D (ω/2 + (N − 1) Ω/2).
    let p = &s.pool;
    let om = p.symbol("omega", Domain::Positive);
    let big = p.symbol("Omega", Domain::Positive);
    let sq = |a: ExprId| p.pow(a, p.integer(2));
    let coord = |k: ExprId, c: usize| {
        if dim == 1 {
            s.xi(k)
        } else {
            particle(s.x, k, Some(p.integer(c as i64 + 1)), p).unwrap()
        }
    };
    let r2 = |a: ExprId, b: ExprId| {
        p.add(
            (0..dim)
                .map(|c| sq(s.sub(coord(a, c), coord(b, c))))
                .collect(),
        )
    };
    let n2 = |a: ExprId| p.add((0..dim).map(|c| sq(coord(a, c))).collect());
    let ninv = p.pow(s.n, p.integer(-1));
    let a = p.mul(vec![s.sub(big, om), ninv]);
    let k = p.mul(vec![s.sub(sq(big), sq(om)), ninv]);
    let psi = p.func(
        "exp",
        vec![p.add(vec![
            p.mul(vec![p.rational(-1, 2), om, s.ones(n2(s.i))]),
            p.mul(vec![p.rational(-1, 2), a, s.pairs(r2(s.i, s.j))]),
        ])],
    );
    let v = p.add(vec![
        p.mul(vec![s.half(), sq(om), s.ones(n2(s.i))]),
        p.mul(vec![s.half(), k, s.pairs(r2(s.i, s.j))]),
    ]);
    let e = p.mul(vec![
        p.integer(dim as i64),
        p.add(vec![
            p.mul(vec![s.half(), om]),
            p.mul(vec![s.half(), big, p.add(vec![s.n, p.integer(-1)])]),
        ]),
    ]);
    (psi, v, e)
}

#[test]
fn coupled_oscillators_in_one_and_three_dimensions() {
    for dim in [1usize, 3] {
        let s = setup();
        let p = &s.pool;
        let (psi, v, e) = moshinsky(&s, dim);
        let opts = ManyBodyOptions::new().with_concrete(vec![2, 3]);
        let res = verify_many_body(psi, v, e, &s.sys(dim), &opts, p).unwrap();
        assert_eq!(
            res.status,
            VerificationStatus::ExactlyVerified,
            "D = {dim}: {}",
            p.display(res.residual)
        );
        let bad = p.add(vec![e, p.integer(1)]);
        let res = verify_many_body(psi, v, bad, &s.sys(dim), &opts, p).unwrap();
        assert_eq!(res.status, VerificationStatus::Refuted, "D = {dim}");
    }
}

#[test]
fn refusals() {
    let s = setup();
    let p = &s.pool;
    let sys = s.sys(1);
    // an ordered pair sum of an antisymmetric summand
    let r = s.sub(s.xi(s.j), s.xi(s.i));
    let e = s.pairs(r);
    assert_eq!(
        many_body_simplify(e, &sys, p).unwrap_err().code(),
        "E-MB-004"
    );
    // a function of a sum
    let f = p.func("sin", vec![s.ones(s.xi(s.i))]);
    assert_eq!(
        many_body_simplify(f, &sys, p).unwrap_err().code(),
        "E-MB-003"
    );
    // a singular diagonal
    let inner = super::super::sum::sum(
        p.pow(s.sub(s.xi(s.i), s.xi(s.j)), p.integer(-1)),
        s.j,
        s.one(),
        s.n,
        p,
    )
    .unwrap();
    let dd = s.ones(inner);
    assert_eq!(
        many_body_simplify(dd, &sys, p).unwrap_err().code(),
        "E-MB-005"
    );
    // label dependence
    let bad = s.ones(p.mul(vec![s.i, s.xi(s.i)]));
    assert_eq!(
        many_body_simplify(bad, &sys, p).unwrap_err().code(),
        "E-MB-003"
    );
    // ψ not a product form
    let psi = p.add(vec![s.one(), s.ones(s.xi(s.i))]);
    assert_eq!(
        local_laplacian(psi, &sys, p).unwrap_err().code(),
        "E-MB-006"
    );
    // wrong coordinate shape for D = 2
    let sys2 = s.sys(2);
    assert_eq!(
        many_body_simplify(s.ones(s.xi(s.i)), &sys2, p)
            .unwrap_err()
            .code(),
        "E-MB-003"
    );
    // concrete N bounds
    let opts = ManyBodyOptions::new();
    assert_eq!(
        verify_many_body_concrete(s.one(), s.one(), s.one(), &sys, 0, &opts, p)
            .unwrap_err()
            .code(),
        "E-MB-009"
    );
}

#[test]
fn simplify_reduces_degenerate_pairs() {
    // Σ_{i<j} (x_i + x_j)² = (N − 2) Σ x² + (Σ x)² — check against the
    // canonical form: the two must agree for every N.
    let s = setup();
    let p = &s.pool;
    let sys = s.sys(1);
    let sq = |a: ExprId| p.pow(a, p.integer(2));
    let lhs = s.pairs(sq(p.add(vec![s.xi(s.i), s.xi(s.j)])));
    let rhs = p.add(vec![
        p.mul(vec![p.add(vec![s.n, p.integer(-2)]), s.ones(sq(s.xi(s.i)))]),
        sq(s.ones(s.xi(s.i))),
    ]);
    let z = many_body_zero_test(s.sub(lhs, rhs), &sys, p).unwrap();
    assert_eq!(z.status, ZeroStatus::ProvedZero);
    let simp = many_body_simplify(lhs, &sys, p).unwrap();
    let z = many_body_zero_test(s.sub(simp, rhs), &sys, p).unwrap();
    assert_eq!(z.status, ZeroStatus::ProvedZero, "{}", p.display(simp));
}

#[test]
fn every_code_is_registered() {
    let all = [
        PairSumError::InvalidSystem(String::new()),
        PairSumError::Malformed(String::new()),
        PairSumError::Unsupported(String::new()),
        PairSumError::NotSymmetric(String::new()),
        PairSumError::SingularDiagonal(String::new()),
        PairSumError::NotProductForm(String::new()),
        PairSumError::BodyOrderExceeded(String::new()),
        PairSumError::Differentiation(String::new()),
        PairSumError::ConcreteN(String::new()),
        PairSumError::NotRenderable(String::new()),
    ];
    for e in all {
        let code = e.code();
        let n: u32 = code.strip_prefix("E-MB-").unwrap().parse().unwrap();
        assert!((1..=49).contains(&n), "{code} outside workstream A's range");
        assert!(e.remediation().is_some(), "{code} not registered");
    }
}

#[test]
fn factored_denominator_decision() {
    let s = setup();
    let p = &s.pool;
    let (a, b, c) = (
        p.symbol("a", Domain::Real),
        p.symbol("b", Domain::Real),
        p.symbol("c", Domain::Real),
    );
    let inv = |u: ExprId, v: ExprId| p.pow(s.sub(u, v), p.integer(-1));
    // the cyclic three-body identity, written with mixed signs of the bases
    let cyc = p.add(vec![
        p.mul(vec![inv(a, b), inv(a, c)]),
        p.mul(vec![inv(b, a), inv(b, c)]),
        p.mul(vec![inv(c, a), inv(c, b)]),
    ]);
    assert_eq!(rational_zero(cyc, p), Some(true));
    assert_eq!(
        rational_zero(p.add(vec![cyc, p.rational(1, 3)]), p),
        Some(false)
    );
    // a non-rational atom: no verdict
    assert_eq!(rational_zero(p.func("sin", vec![a]), p), None);
}

#[test]
fn concrete_checks_at_four_and_five_particles_are_exact() {
    let s = setup();
    let p = &s.pool;
    let lam = p.symbol("lambda", Domain::Positive);
    let om = p.symbol("omega", Domain::Positive);
    let (psi, v, e0) = calogero(&s, lam, om);
    let opts = ManyBodyOptions::new();
    for n in [4u32, 5] {
        let c = verify_many_body_concrete(psi, v, e0, &s.sys(1), n, &opts, p).unwrap();
        assert_eq!(c.status, ZeroStatus::ProvedZero, "N = {n}: {}", c.method);
        let bad = p.add(vec![e0, p.integer(1)]);
        let c = verify_many_body_concrete(psi, v, bad, &s.sys(1), n, &opts, p).unwrap();
        assert_eq!(c.status, ZeroStatus::ProvedNonzero, "N = {n}");
    }
}

/// Regression: `|x_i − x_j|^k` was refused as not exchange-symmetric
/// (`E-MB-004`) while `(x_i − x_j)^k` was accepted.
#[test]
fn absolute_pair_distances_are_exchange_symmetric() {
    let s = setup();
    let p = &s.pool;
    let sys = s.sys(1);
    let r = s.sub(s.xi(s.i), s.xi(s.j));
    let ar = p.func("abs", vec![r]);
    for k in [-2i64, -1, 1, 3] {
        let e = s.pairs(p.pow(ar, p.integer(k)));
        many_body_simplify(e, &sys, p).unwrap_or_else(|err| panic!("|r|^{k}: {err}"));
    }
    // |r|^-2 and r^-2 are the same pair sum for every N
    let d = s.sub(
        s.pairs(p.pow(ar, p.integer(-2))),
        s.pairs(p.pow(r, p.integer(-2))),
    );
    assert_eq!(
        many_body_zero_test(d, &sys, p).unwrap().status,
        ZeroStatus::ProvedZero
    );
    // ... but |r| is not r
    let d = s.sub(s.pairs(ar), s.pairs(p.pow(r, p.integer(2))));
    assert_eq!(
        many_body_zero_test(d, &sys, p).unwrap().status,
        ZeroStatus::Unknown
    );
    // Calogero–Moser with the coupling written g/|x_i − x_j|²
    let lam = p.symbol("lambda", Domain::Positive);
    let om = p.symbol("omega", Domain::Positive);
    let (psi, _, e0) = calogero(&s, lam, om);
    let g = p.mul(vec![lam, p.add(vec![lam, p.integer(-1)])]);
    let xi = s.xi(s.i);
    let v = p.add(vec![
        p.mul(vec![
            s.half(),
            p.pow(om, p.integer(2)),
            s.ones(p.pow(xi, p.integer(2))),
        ]),
        p.mul(vec![g, s.pairs(p.pow(ar, p.integer(-2)))]),
    ]);
    let opts = ManyBodyOptions::new().with_concrete(vec![2, 3]);
    let res = verify_many_body(psi, v, e0, &sys, &opts, p).unwrap();
    assert_eq!(res.status, VerificationStatus::ExactlyVerified);
}

/// The D-dimensional distance `√(Σ_c (x_{i,c} − x_{j,c})²)`, in either order,
/// written with `sqrt` or as a power `^(1/2)`.
#[test]
fn radial_pair_distances_are_exchange_symmetric() {
    for as_power in [false, true] {
        let s = setup();
        let p = &s.pool;
        let sys = s.sys(3);
        let c = |k: ExprId, a: i64| particle(s.x, k, Some(p.integer(a)), p).unwrap();
        let rij = |a: ExprId, b: ExprId| {
            let r2 = p.add(
                (1..=3)
                    .map(|q| p.pow(s.sub(c(a, q), c(b, q)), p.integer(2)))
                    .collect(),
            );
            if as_power {
                p.pow(r2, p.rational(1, 2))
            } else {
                p.func("sqrt", vec![r2])
            }
        };
        for k in [-2i64, -1, 1] {
            let e = s.pairs(p.pow(rij(s.i, s.j), p.integer(k)));
            many_body_simplify(e, &sys, p).unwrap_or_else(|err| panic!("r^{k}: {err}"));
        }
        // written with j first: the same pair sum
        let d = s.sub(
            s.pairs(p.pow(rij(s.i, s.j), p.integer(-1))),
            s.pairs(p.pow(rij(s.j, s.i), p.integer(-1))),
        );
        assert_eq!(
            many_body_zero_test(d, &sys, p).unwrap().status,
            ZeroStatus::ProvedZero,
            "power form: {as_power}"
        );
        // Δ Σ_{i<j} r_ij = 4 Σ_{i<j} 1/r_ij in three dimensions
        let lap = many_body_laplacian(s.pairs(rij(s.i, s.j)), &sys, p).unwrap();
        let want = p.mul(vec![
            p.integer(4),
            s.pairs(p.pow(rij(s.j, s.i), p.integer(-1))),
        ]);
        assert_eq!(
            many_body_zero_test(s.sub(lap, want), &sys, p)
                .unwrap()
                .status,
            ZeroStatus::ProvedZero,
            "power form: {as_power}"
        );
        // and a wrong coefficient is not proved
        let bad = p.mul(vec![
            p.integer(3),
            s.pairs(p.pow(rij(s.i, s.j), p.integer(-1))),
        ]);
        assert_eq!(
            many_body_zero_test(s.sub(lap, bad), &sys, p)
                .unwrap()
                .status,
            ZeroStatus::Unknown
        );
    }
}

/// Review findings on #612 that were correctness issues.
#[test]
fn review_regressions() {
    let s = setup();
    let p = &s.pool;
    let sys = s.sys(1);
    let xi = s.xi(s.i);
    let m = p.symbol("m", Domain::Integer);
    // a user symbol named like an internal coordinate would alias it
    let fake = p.symbol("__mb_m0_0", Domain::Real);
    let e = p.add(vec![s.xi(m), s.neg(fake)]);
    assert_eq!(
        many_body_zero_test(e, &sys, p).unwrap_err().code(),
        "E-MB-003"
    );
    // |exp(I x_i)| = 1: the abs shortcut must not apply to a complex argument
    let iu = p.imaginary_unit();
    let psi = product(
        p.func("abs", vec![p.func("exp", vec![p.mul(vec![iu, xi])])]),
        s.i,
        s.one(),
        s.n,
        p,
    )
    .unwrap();
    assert_eq!(
        local_laplacian(psi, &sys, p).unwrap_err().code(),
        "E-MB-006"
    );
    // non-smooth heads and conditionals are refused, not differentiated
    let psi = p.func("exp", vec![s.ones(p.func("floor", vec![xi]))]);
    assert_eq!(
        local_laplacian(psi, &sys, p).unwrap_err().code(),
        "E-MB-003"
    );
    // an N-dependent kinetic coefficient is specialised in the concrete check:
    // ψ = exp(Σ x_i), V = 0, c = N gives Hψ/ψ = −c·N = −N²
    let psi = p.func("exp", vec![s.ones(xi)]);
    let e = s.neg(p.pow(s.n, p.integer(2)));
    let opts = ManyBodyOptions::new()
        .with_kinetic(s.n)
        .with_concrete(vec![2, 3]);
    let res = verify_many_body(psi, p.integer(0), e, &sys, &opts, p).unwrap();
    assert_eq!(res.status, VerificationStatus::ExactlyVerified);
    assert!(res
        .concrete
        .iter()
        .all(|c| c.status == ZeroStatus::ProvedZero));
    // distinct literal components never alias: d/dx_{1,2} of a sum whose
    // bound is x_{1,1} is 0, not a refusal
    let x11 = particle(s.x, s.one(), Some(p.integer(1)), p).unwrap();
    let x12 = particle(s.x, s.one(), Some(p.integer(2)), p).unwrap();
    let k = p.symbol("k", Domain::Integer);
    let sm = super::super::sum::sum(s.one(), k, s.one(), x11, p).unwrap();
    assert_eq!(crate::diff::diff(sm, x12, p).unwrap().value, p.integer(0));
}
