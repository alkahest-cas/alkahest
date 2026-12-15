//! Exact tier, Cartesian coordinates: polynomial × Gaussian trials on `Rⁿ`
//! (Isserlis moments) and polynomial trials on a Dirichlet box.

#![allow(clippy::needless_range_loop)]

use super::closed::{Basis, Closed};
use super::poly::{Parser, Poly, RatFn};
use super::{EnergyBoundError, ExactParts, Result};
use crate::kernel::{ExprId, ExprPool};
use rug::Rational;
use std::collections::HashMap;

fn nif(what: impl Into<String>) -> EnergyBoundError {
    EnergyBoundError::NotInFamily { what: what.into() }
}

/// One term `P(x) e^{L(x)}` of the trial.
pub(crate) struct Term {
    pub p: Poly,
    pub l: Poly,
}

/// Parse `ψ = Σ P_k e^{L_k}` with polynomial `P_k` and `deg L_k ≤ max_deg`.
pub(crate) fn parse_terms(
    pool: &ExprPool,
    psi: ExprId,
    vars: &[ExprId],
    max_deg: i32,
) -> Result<Vec<Term>> {
    let parser = Parser { pool, vars };
    let ep = parser.exppoly(psi).map_err(nif)?;
    let mut out = Vec::new();
    for (l, c) in ep.terms {
        let p = c.to_poly().ok_or_else(|| {
            nif("a prefactor of the trial is not a polynomial in the coordinates")
        })?;
        if l.total_degree() > max_deg {
            return Err(nif(format!(
                "an exponent of the trial has degree {} > {max_deg}",
                l.total_degree()
            )));
        }
        out.push(Term { p, l });
    }
    if out.is_empty() {
        return Err(EnergyBoundError::InvalidProblem {
            what: "the trial function is identically zero".into(),
        });
    }
    Ok(out)
}

// ── dense rational linear algebra ─────────────────────────────────────────

type Mat = Vec<Vec<Rational>>;

/// `L = −xᵀAx + bᵀx + c₀` → `(A, b, c₀)`.
fn quad_parts(l: &Poly) -> (Mat, Vec<Rational>, Rational) {
    let n = l.n;
    let mut a = vec![vec![Rational::new(); n]; n];
    let mut b = vec![Rational::new(); n];
    let mut c0 = Rational::new();
    for (m, c) in &l.terms {
        let deg: i32 = m.iter().sum();
        match deg {
            0 => c0 = c.clone(),
            1 => {
                let i = m.iter().position(|&e| e == 1).unwrap();
                b[i] = c.clone();
            }
            _ => {
                if let Some(i) = m.iter().position(|&e| e == 2) {
                    a[i][i] = -c.clone();
                } else {
                    let idx: Vec<usize> = (0..n).filter(|&i| m[i] == 1).collect();
                    let h = -c.clone() / 2u32;
                    a[idx[0]][idx[1]] = h.clone();
                    a[idx[1]][idx[0]] = h;
                }
            }
        }
    }
    (a, b, c0)
}

/// `det M` if `M` is positive definite (all pivots of elimination without
/// pivoting positive ⇔ all leading principal minors positive).
fn pd_det(m: &Mat) -> Option<Rational> {
    let n = m.len();
    let mut a = m.clone();
    let mut det = Rational::from(1);
    for k in 0..n {
        if a[k][k] <= 0 {
            return None;
        }
        det *= &a[k][k];
        for i in k + 1..n {
            let f = Rational::from(&a[i][k] / &a[k][k]);
            if f == 0 {
                continue;
            }
            for j in k..n {
                let t = Rational::from(&f * &a[k][j]);
                a[i][j] -= t;
            }
        }
    }
    Some(det)
}

fn inverse(m: &Mat) -> Mat {
    let n = m.len();
    let mut a: Mat = m.clone();
    let mut inv: Mat = (0..n)
        .map(|i| {
            (0..n)
                .map(|j| Rational::from(if i == j { 1 } else { 0 }))
                .collect()
        })
        .collect();
    for k in 0..n {
        let piv = (k..n).find(|&i| a[i][k] != 0).expect("nonsingular");
        a.swap(k, piv);
        inv.swap(k, piv);
        let p = a[k][k].clone();
        for j in 0..n {
            a[k][j] /= &p;
            inv[k][j] /= &p;
        }
        for i in 0..n {
            if i != k && a[i][k] != 0 {
                let f = a[i][k].clone();
                for j in 0..n {
                    let t = Rational::from(&f * &a[k][j]);
                    a[i][j] -= t;
                    let t2 = Rational::from(&f * &inv[k][j]);
                    inv[i][j] -= t2;
                }
            }
        }
    }
    inv
}

/// Moments of the Gaussian `N(μ, Σ)` by Isserlis' recursion
/// `E[x_i m] = μ_i E[m] + Σ_j Σ_ij E[∂_j m]`.
struct Gauss {
    mu: Vec<Rational>,
    sigma: Mat,
    memo: HashMap<Vec<u32>, Rational>,
}

impl Gauss {
    /// For the weight `exp(−xᵀMx + cᵀx)`: `Σ = (2M)⁻¹`, `μ = Σc`.
    fn new(m: &Mat, c: &[Rational]) -> Self {
        let n = m.len();
        let two_m: Mat = m
            .iter()
            .map(|r| r.iter().map(|v| Rational::from(v * 2)).collect())
            .collect();
        let sigma = inverse(&two_m);
        let mu = (0..n)
            .map(|i| {
                let mut s = Rational::new();
                for j in 0..n {
                    s += Rational::from(&sigma[i][j] * &c[j]);
                }
                s
            })
            .collect();
        Gauss {
            mu,
            sigma,
            memo: HashMap::new(),
        }
    }

    fn moment(&mut self, a: &[u32]) -> Rational {
        if let Some(v) = self.memo.get(a) {
            return v.clone();
        }
        let i = match a.iter().position(|&e| e > 0) {
            None => return Rational::from(1),
            Some(i) => i,
        };
        let mut b = a.to_vec();
        b[i] -= 1;
        let mut v = Rational::new();
        if self.mu[i] != 0 {
            let mi = self.mu[i].clone();
            v += mi * self.moment(&b);
        }
        for j in 0..b.len() {
            if b[j] > 0 && self.sigma[i][j] != 0 {
                let s = Rational::from(&self.sigma[i][j] * b[j]);
                let mut c = b.clone();
                c[j] -= 1;
                v += s * self.moment(&c);
            }
        }
        self.memo.insert(a.to_vec(), v.clone());
        v
    }

    fn expect(&mut self, p: &Poly) -> Rational {
        let mut s = Rational::new();
        for (m, c) in &p.terms {
            let a: Vec<u32> = m.iter().map(|&e| e as u32).collect();
            s += Rational::from(c * &self.moment(&a));
        }
        s
    }
}

// ── Coulomb terms: Gaussian × 1/|u| by Boys functions ─────────────────────
//
// A potential term `q / √Q(x)` with `Q(x) = xᵀSx + gᵀx + h` a sum of three
// squares of affine forms (`Q = |Lx − R|²`, `L` of rank 3) is a Coulomb
// interaction in R³ (nucleus–electron `1/|r_i − R|`, electron–electron
// `1/|r_i − r_j|`). Against a pair weight `e^{−xᵀMx + cᵀx + c₀}` write
// `1/√Q = (2/√π) ∫₀^∞ e^{−t² Q} dt`. With `K = M⁻¹S`, the weight's
// covariance `C = (2M)⁻¹` and mean `m`, the Gaussian of `u = Lx − R` is
// **isotropic** iff `K² = λK` with `λ = tr K / 3 > 0`; then `p = 1/λ`,
// `det(M + t²S) = det M · (1 + t²/p)³`, and the substitution
// `σ = s² = t²/(p + t²)` makes everything polynomial in `σ`:
//
// ```text
// (M + t²S)⁻¹ = (I − pσK) M⁻¹,   mean m_σ = (I − pσK) m + pσ K x*,
// κ(t) = κ₀ − T σ,  T = p · Q(m),   dt/√det(M + t²S) = √p ds / √det M,
// ```
//
// where `S x* = −g/2` (solvable, and `Q(x*) = 0`, exactly when `Q` is a
// pure Coulomb distance). So
//
// ```text
// ∫ P e^{−xᵀMx+cᵀx+c₀}/√Q dx = π^{n/2} e^{κ₀}/√det M · 2√(p/π) Σ_k e_k F_k(T),
// ```
//
// with `E_σ[P] = Σ_k e_k σ^k` the Gaussian moment of `P` at covariance
// `(I − pσK)C` and mean `m_σ` — a polynomial of degree ≤ deg P in `σ`,
// recovered exactly by Lagrange interpolation at deg P + 1 rational nodes.
// A non-isotropic pair, or a softened `1/√(|u|² + δ)`, is refused.

/// `q / √Q(x)`, `Q(x) = xᵀSx + gᵀx + h`.
pub(crate) struct Coulomb {
    q: Rational,
    s: Mat,
    g: Vec<Rational>,
    h: Rational,
    /// a solution of `S x* = −g/2`
    xstar: Vec<Rational>,
    text: String,
}

/// The base of `1/√base` when `e` is written that way (`base^(−1/2)`,
/// `sqrt(base)^(−1)` or `(base^(1/2))^(−1)`).
fn inv_sqrt_base(pool: &ExprPool, e: ExprId) -> Option<ExprId> {
    use super::poly::leaf_rational;
    use crate::kernel::ExprData;
    let half = Rational::from((1, 2));
    match pool.get(e) {
        ExprData::Pow { base, exp } => {
            let k = leaf_rational(&pool.get(exp))?;
            if k == -half.clone() {
                return Some(base);
            }
            if k == -1 {
                match pool.get(base) {
                    ExprData::Func { name, args } if name == "sqrt" && args.len() == 1 => {
                        return Some(args[0])
                    }
                    ExprData::Pow { base: b2, exp: e2 }
                        if leaf_rational(&pool.get(e2)).as_ref() == Some(&half) =>
                    {
                        return Some(b2);
                    }
                    _ => {}
                }
            }
            None
        }
        _ => None,
    }
}

/// A rational solution of the (possibly singular) system `S x = r`.
fn solve_singular(s: &Mat, r: &[Rational]) -> Option<Vec<Rational>> {
    let n = s.len();
    let mut a: Vec<Vec<Rational>> = s
        .iter()
        .zip(r)
        .map(|(row, ri)| {
            let mut v = row.clone();
            v.push(ri.clone());
            v
        })
        .collect();
    let mut pivots = Vec::new();
    let mut row = 0;
    for col in 0..n {
        let Some(piv) = (row..n).find(|&i| a[i][col] != 0) else {
            continue;
        };
        a.swap(row, piv);
        let d = a[row][col].clone();
        for j in 0..=n {
            a[row][j] /= &d;
        }
        for i in 0..n {
            if i != row && a[i][col] != 0 {
                let f = a[i][col].clone();
                for j in 0..=n {
                    let t = Rational::from(&f * &a[row][j]);
                    a[i][j] -= t;
                }
            }
        }
        pivots.push(col);
        row += 1;
    }
    if a[row..].iter().any(|r| r[n] != 0) {
        return None;
    }
    let mut x = vec![Rational::new(); n];
    for (i, &c) in pivots.iter().enumerate() {
        x[c] = a[i][n].clone();
    }
    Some(x)
}

fn matmul(a: &Mat, b: &Mat) -> Mat {
    let n = a.len();
    let mut out = vec![vec![Rational::new(); n]; n];
    for i in 0..n {
        for k in 0..n {
            if a[i][k] == 0 {
                continue;
            }
            for j in 0..n {
                let t = Rational::from(&a[i][k] * &b[k][j]);
                out[i][j] += t;
            }
        }
    }
    out
}

fn matvec(a: &Mat, v: &[Rational]) -> Vec<Rational> {
    a.iter()
        .map(|row| {
            let mut s = Rational::new();
            for (x, y) in row.iter().zip(v) {
                s += Rational::from(x * y);
            }
            s
        })
        .collect()
}

/// Split `V` into a rational function and Coulomb terms `q/√Q`.
pub(crate) fn split_potential(
    pool: &ExprPool,
    vars: &[ExprId],
    v: ExprId,
) -> Result<(RatFn, Vec<Coulomb>)> {
    use crate::kernel::ExprData;
    let parser = Parser { pool, vars };
    let n = vars.len();
    let summands = match pool.get(v) {
        ExprData::Add(args) => args,
        _ => vec![v],
    };
    let mut rest = RatFn::from_poly(Poly::zero(n));
    let mut coul = Vec::new();
    for t in summands {
        if let Ok(r) = parser.ratfn(t) {
            rest = rest.add(&r);
            continue;
        }
        let factors = match pool.get(t) {
            ExprData::Mul(args) => args,
            _ => vec![t],
        };
        let mut q = Rational::from(1);
        let mut base = None;
        for f in factors {
            if let Some(b) = inv_sqrt_base(pool, f) {
                if base.is_some() {
                    return Err(nif(format!(
                        "`{}` is a product of two inverse square roots; only single Coulomb terms q/sqrt(Q) are supported",
                        pool.display(t)
                    )));
                }
                base = Some(b);
                continue;
            }
            let c = parser
                .ratfn(f)
                .ok()
                .and_then(|r| r.to_poly())
                .and_then(|p| p.as_constant())
                .ok_or_else(|| {
                    nif(format!(
                        "`{}` is neither a rational function of the coordinates nor a Coulomb term q/sqrt(Q) with a numeric q",
                        pool.display(t)
                    ))
                })?;
            q *= c;
        }
        let base = base.ok_or_else(|| {
            nif(format!(
                "`{}` is not a rational function of the coordinates",
                pool.display(t)
            ))
        })?;
        let qp = parser
            .ratfn(base)
            .ok()
            .and_then(|r| r.to_poly())
            .filter(|p| p.is_polynomial() && p.total_degree() == 2)
            .ok_or_else(|| {
                nif(format!(
                    "the radicand `{}` of a Coulomb term is not a quadratic polynomial",
                    pool.display(base)
                ))
            })?;
        let mut s = vec![vec![Rational::new(); n]; n];
        let mut g = vec![Rational::new(); n];
        let mut h = Rational::new();
        for (m, c) in &qp.terms {
            let deg: i32 = m.iter().sum();
            match deg {
                0 => h = c.clone(),
                1 => g[m.iter().position(|&e| e == 1).unwrap()] = c.clone(),
                _ => {
                    if let Some(i) = m.iter().position(|&e| e == 2) {
                        s[i][i] = c.clone();
                    } else {
                        let idx: Vec<usize> = (0..n).filter(|&i| m[i] == 1).collect();
                        let hh = c.clone() / 2u32;
                        s[idx[0]][idx[1]] = hh.clone();
                        s[idx[1]][idx[0]] = hh;
                    }
                }
            }
        }
        // Q(x) = (x − x*)ᵀS(x − x*) + δ: require a solution of S x* = −g/2 and δ = 0
        let rhs: Vec<Rational> = g.iter().map(|x| -x.clone() / 2u32).collect();
        let xstar = solve_singular(&s, &rhs).ok_or_else(|| {
            nif(format!("`{}` is not a squared distance |Lx - R|^2 (the linear part is outside the range of the quadratic part)", pool.display(base)))
        })?;
        let mut delta = h.clone();
        for (gi, xi) in g.iter().zip(&xstar) {
            delta += Rational::from(gi * xi) / 2u32;
        }
        if delta != 0 {
            return Err(nif(format!(
                "`{}` is a squared distance plus the constant {delta}: a softened Coulomb term has no Boys-function closed form",
                pool.display(base)
            )));
        }
        coul.push(Coulomb {
            q,
            s,
            g,
            h,
            xstar,
            text: format!("{}", pool.display(t)),
        });
    }
    Ok((rest, coul))
}

/// `∫ P e^{−xᵀMx + cᵀx + c₀} q/√Q dx` (the `π^{n/2}` dropped) as a closed
/// form over Boys functions, or a refusal when the pair is not isotropic
/// for this Coulomb term.
#[allow(clippy::too_many_arguments)]
fn coulomb_integral(
    cl: &Coulomb,
    pp: &Poly,
    m: &Mat,
    c: &[Rational],
    c0: &Rational,
    det: &Rational,
    kappa: &Rational,
    gauss: &Gauss,
) -> Result<Closed> {
    let n = m.len();
    let minv = inverse(m);
    let k = matmul(&minv, &cl.s);
    let mut tr = Rational::new();
    for i in 0..n {
        tr += &k[i][i];
    }
    let lam = tr / 3u32;
    let k2 = matmul(&k, &k);
    let iso =
        lam > 0 && (0..n).all(|i| (0..n).all(|j| k2[i][j] == Rational::from(&lam * &k[i][j])));
    if !iso {
        return Err(nif(format!(
            "the Gaussian weight is not isotropic in the Coulomb distance of `{}` (or the radicand is not a rank-3 squared distance): no Boys-function reduction",
            cl.text
        )));
    }
    let p = lam.clone().recip();
    let mu0 = gauss.mu.clone();
    // T = p · Q(m)
    let mut qm = cl.h.clone();
    for i in 0..n {
        qm += Rational::from(&cl.g[i] * &mu0[i]);
        for j in 0..n {
            qm += Rational::from(&cl.s[i][j] * &mu0[i]) * &mu0[j];
        }
    }
    let t = Rational::from(&p * &qm);
    let kx = matvec(&k, &cl.xstar);
    let km = matvec(&k, &mu0);
    let sigma0 = gauss.sigma.clone();
    let ksig = matmul(&k, &sigma0);
    let at = |sg: &Rational| -> Gauss {
        let ps = Rational::from(&p * sg);
        let mu = (0..n)
            .map(|i| mu0[i].clone() - Rational::from(&ps * &km[i]) + Rational::from(&ps * &kx[i]))
            .collect();
        let sigma = (0..n)
            .map(|i| {
                (0..n)
                    .map(|j| sigma0[i][j].clone() - Rational::from(&ps * &ksig[i][j]))
                    .collect()
            })
            .collect();
        Gauss {
            mu,
            sigma,
            memo: HashMap::new(),
        }
    };
    // guard: at σ = 1/2 (t² = p) compare with direct elimination
    {
        let mut mt = m.clone();
        let mut ct = c.to_vec();
        for i in 0..n {
            ct[i] -= Rational::from(&p * &cl.g[i]);
            for j in 0..n {
                mt[i][j] += Rational::from(&p * &cl.s[i][j]);
            }
        }
        let c0t = c0.clone() - Rational::from(&p * &cl.h);
        let direct = Gauss::new(&mt, &ct);
        let formula = at(&Rational::from((1, 2)));
        let det_t = pd_det(&mt);
        let mut kap_t = c0t;
        for i in 0..n {
            kap_t += Rational::from(&ct[i] * &direct.mu[i]) / 2u32;
        }
        let ok = direct.mu == formula.mu
            && direct.sigma == formula.sigma
            && det_t == Some(Rational::from(det * 8u32))
            && kap_t == kappa.clone() - Rational::from(&t / 2u32);
        if !ok {
            return Err(nif(format!(
                "internal consistency check of the Boys reduction failed for `{}`; refusing",
                cl.text
            )));
        }
    }
    let d = pp.total_degree().max(0) as usize;
    let nodes: Vec<Rational> = (0..=d)
        .map(|j| Rational::from((j as i64, 2 * d as i64 + 2)))
        .collect();
    let vals: Vec<Rational> = nodes.iter().map(|s| at(s).expect(pp)).collect();
    // Lagrange interpolation → coefficients of E_σ[P] in σ
    let mut coef = vec![Rational::new(); d + 1];
    for (j, xj) in nodes.iter().enumerate() {
        let mut basis: Vec<Rational> = vec![Rational::from(1)];
        let mut den = Rational::from(1);
        for (i, xi) in nodes.iter().enumerate() {
            if i == j {
                continue;
            }
            let mut nb = vec![Rational::new(); basis.len() + 1];
            for (e, b) in basis.iter().enumerate() {
                nb[e + 1] += b;
                nb[e] -= Rational::from(b * xi);
            }
            basis = nb;
            den *= Rational::from(xj - xi);
        }
        let f = Rational::from(&vals[j] / &den);
        for (e, b) in basis.iter().enumerate() {
            coef[e] += Rational::from(b * &f);
        }
    }
    let mut out = Closed::zero();
    for (kk, e) in coef.into_iter().enumerate() {
        out.add_term(
            Basis::Boys {
                kappa: kappa.clone(),
                det: det.clone(),
                p: p.clone(),
                k: kk as u32,
                t: t.clone(),
            },
            e * &cl.q,
        );
    }
    Ok(out)
}

fn kinetic_grads(t: &Term) -> Vec<Poly> {
    (0..t.p.n)
        .map(|i| t.p.deriv(i).add(&t.p.mul(&t.l.deriv(i))))
        .collect()
}

/// Coefficient of `e^{L}` in `Hψ` for one term, as a rational function.
fn h_coeff(t: &Term, grads: &[Poly], v: &RatFn, kp: &Rational) -> RatFn {
    let mut lap = Poly::zero(t.p.n);
    for (i, g) in grads.iter().enumerate() {
        lap = lap.add(&g.deriv(i)).add(&g.mul(&t.l.deriv(i)));
    }
    let kin = lap.scale(&(-kp.clone()));
    RatFn {
        num: kin.mul(&v.den).add(&v.num.mul(&t.p)),
        den: v.den.clone(),
    }
}

/// `(h_k · h_l)` as a polynomial, or `None` if it is not one.
fn product_poly(a: &RatFn, b: &RatFn) -> Option<Poly> {
    if let (Some(pa), Some(pb)) = (a.to_poly(), b.to_poly()) {
        return Some(pa.mul(&pb));
    }
    RatFn {
        num: a.num.mul(&b.num),
        den: a.den.mul(&b.den),
    }
    .to_poly()
}

/// Exact moments for `ψ = Σ P_k e^{L_k}` on `Rⁿ`.
pub(crate) fn whole_space(
    pool: &ExprPool,
    psi: ExprId,
    vars: &[ExprId],
    potential: ExprId,
    kp: &Rational,
    want_h2: bool,
) -> Result<ExactParts> {
    let terms = parse_terms(pool, psi, vars, 2)?;
    let (v, coulomb) = split_potential(pool, vars, potential)?;
    if want_h2 && !coulomb.is_empty() {
        return Err(nif(
            "||H psi||^2 with Coulomb terms needs Gaussian integrals against 1/|u|^2 and 1/(|u||w|), which are not implemented; the Rayleigh upper bound (<H> alone) is exact",
        ));
    }
    let grads: Vec<Vec<Poly>> = terms.iter().map(kinetic_grads).collect();
    let hcoef: Vec<RatFn> = if want_h2 {
        terms
            .iter()
            .zip(&grads)
            .map(|(t, g)| h_coeff(t, g, &v, kp))
            .collect()
    } else {
        Vec::new()
    };
    let mut norm = Closed::zero();
    let mut kin = Closed::zero();
    let mut pot = Closed::zero();
    let mut h2 = Closed::zero();
    let mut log = vec![format!(
        "parsed psi as {} term(s) P_k(x) exp(L_k(x)) with deg L_k <= 2 in {} coordinate(s)",
        terms.len(),
        vars.len()
    )];
    for k in 0..terms.len() {
        for l in k..terms.len() {
            let w = Rational::from(if k == l { 1 } else { 2 });
            let lsum = terms[k].l.add(&terms[l].l);
            let (m, c, c0) = quad_parts(&lsum);
            let det = pd_det(&m).ok_or_else(|| EnergyBoundError::Divergent {
                what: format!(
                    "the Gaussian exponent of the product of terms {k} and {l} is not negative definite, so the integrals diverge"
                ),
            })?;
            let mut g = Gauss::new(&m, &c);
            let mut kappa = c0.clone();
            for i in 0..c.len() {
                kappa += Rational::from(&c[i] * &g.mu[i]) / 2;
            }
            let basis = Basis::Gauss {
                kappa: kappa.clone(),
                det: det.clone(),
            };
            let pp = terms[k].p.mul(&terms[l].p);
            norm.add_term(basis.clone(), Rational::from(&w * &g.expect(&pp)));
            let mut tk = Rational::new();
            for i in 0..vars.len() {
                tk += g.expect(&grads[k][i].mul(&grads[l][i]));
            }
            kin.add_term(basis.clone(), Rational::from(&w * kp) * tk);
            let vpp = v.num.mul(&pp).exact_div(&v.den).ok_or_else(|| {
                nif("V psi^2 is not a polynomial times a Gaussian (a singularity of V is not cancelled by the trial)")
            })?;
            pot.add_term(basis.clone(), Rational::from(&w * &g.expect(&vpp)));
            for cl in &coulomb {
                let ci = coulomb_integral(cl, &pp, &m, &c, &c0, &det, &kappa, &g)?;
                pot = pot.add(&ci.scale(&w));
            }
            if want_h2 {
                let prod = product_poly(&hcoef[k], &hcoef[l]).ok_or_else(|| {
                    nif("(H psi)^2 is not a polynomial times a Gaussian (a singularity of V is not cancelled by the trial)")
                })?;
                h2.add_term(basis, Rational::from(&w * &g.expect(&prod)));
            }
            log.push(format!(
                "pair ({k},{l}): weight exp(-x^T M x + c^T x + c0) with det M = {det}, kappa = {kappa}; moments by Isserlis recursion"
            ));
        }
    }
    log.push("kinetic term evaluated as (1/2m)||grad psi||^2 (integration by parts; boundary terms vanish for Gaussian decay)".into());
    let mut assumptions = vec![
        "psi in H^1(R^n) and V psi^2 integrable: every integrand is a polynomial times a decaying Gaussian (checked)".to_string(),
    ];
    if !coulomb.is_empty() {
        log.push(format!(
            "{} Coulomb term(s) q/sqrt(Q) with Q a squared distance in R^3: Gaussian x 1/|u| integrals reduced to Boys functions F_k(T) = gamma(k+1/2, T)/(2 T^(k+1/2)), enclosed by the confluent series with a geometric tail bound",
            coulomb.len()
        ));
        assumptions.push("Coulomb terms: 1/|u| is locally integrable in R^3, so V psi^2 is integrable; the Gaussian of each Coulomb distance is isotropic (checked exactly)".into());
    }
    if want_h2 {
        assumptions.push("psi in the operator domain: psi is smooth and H psi equals a polynomial times a Gaussian pointwise (any singularity of V is cancelled identically by psi), so H psi in L^2".into());
    }
    Ok(ExactParts {
        norm,
        kin,
        pot,
        h2: want_h2.then_some(h2),
        log,
        assumptions,
    })
}

fn f64_rational(v: f64) -> Result<Rational> {
    Rational::from_f64(v).ok_or_else(|| EnergyBoundError::InvalidProblem {
        what: "non-finite box bound".into(),
    })
}

/// `∫_box p dx` exactly.
fn box_integral(p: &Poly, b: &[(Rational, Rational)]) -> Rational {
    let mut s = Rational::new();
    for (m, c) in &p.terms {
        let mut t = c.clone();
        for (i, &e) in m.iter().enumerate() {
            let e1 = (e + 1) as u32;
            let (lo, hi) = &b[i];
            let f = (super::poly::rpow(hi, e1) - super::poly::rpow(lo, e1)) / Rational::from(e1);
            t *= f;
        }
        s += t;
    }
    s
}

/// Exact moments for a polynomial trial on a Dirichlet box.
pub(crate) fn dirichlet_box(
    pool: &ExprPool,
    psi: ExprId,
    vars: &[ExprId],
    potential: ExprId,
    kp: &Rational,
    bx: &[(f64, f64)],
    want_h2: bool,
) -> Result<ExactParts> {
    let terms = parse_terms(pool, psi, vars, 2)?;
    if terms.len() != 1 || !terms[0].l.is_zero() {
        return Err(nif(
            "on a box the exact tier needs a polynomial trial (no exponential factor)",
        ));
    }
    let p = &terms[0].p;
    let b: Vec<(Rational, Rational)> = bx
        .iter()
        .map(|(lo, hi)| Ok((f64_rational(*lo)?, f64_rational(*hi)?)))
        .collect::<Result<_>>()?;
    for (i, (lo, hi)) in b.iter().enumerate() {
        for end in [lo, hi] {
            let face = p.subst(i, end).expect("polynomial");
            if !face.is_zero() {
                return Err(EnergyBoundError::BoundaryCondition {
                    what: format!(
                        "psi does not vanish on the face {} = {end}",
                        pool.display(vars[i])
                    ),
                });
            }
        }
    }
    let parser = Parser { pool, vars };
    let v = parser.ratfn(potential).map_err(nif)?;
    let pp = p.mul(p);
    let mut norm = Closed::zero();
    norm.add_term(Basis::One, box_integral(&pp, &b));
    let mut t = Rational::new();
    for i in 0..vars.len() {
        let d = p.deriv(i);
        t += box_integral(&d.mul(&d), &b);
    }
    let mut kin = Closed::zero();
    kin.add_term(Basis::One, Rational::from(kp * &t));
    let vpp = v
        .num
        .mul(&pp)
        .exact_div(&v.den)
        .ok_or_else(|| nif("V psi^2 is not a polynomial"))?;
    let mut pot = Closed::zero();
    pot.add_term(Basis::One, box_integral(&vpp, &b));
    let h2 = if want_h2 {
        let term = Term {
            p: p.clone(),
            l: Poly::zero(vars.len()),
        };
        let g = kinetic_grads(&term);
        let hc = h_coeff(&term, &g, &v, kp);
        let prod = product_poly(&hc, &hc).ok_or_else(|| nif("(H psi)^2 is not a polynomial"))?;
        let mut h = Closed::zero();
        h.add_term(Basis::One, box_integral(&prod, &b));
        Some(h)
    } else {
        None
    };
    Ok(ExactParts {
        norm,
        kin,
        pot,
        h2,
        log: vec![
            "polynomial trial on a box; checked psi = 0 on every face exactly".into(),
            "kinetic term (1/2m)||grad psi||^2: the boundary term of the integration by parts vanishes because psi = 0 on the boundary".into(),
            "all integrals are polynomial integrals over a box with rational endpoints, exact".into(),
        ],
        assumptions: vec![
            "psi in H^1_0(box) (polynomial vanishing on the boundary); for <H^2>, psi in H^2 cap H^1_0, the Dirichlet operator domain".into(),
            "the box endpoints are the exact binary values of the given floats".into(),
        ],
    })
}
