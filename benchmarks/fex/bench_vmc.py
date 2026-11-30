"""Validation and benchmarks for variational Monte Carlo in ``alkahest.fex``.

Every energy printed by this script is a **statistical** VMC estimate (mean
local energy with a one-sigma, blocked error bar) unless it is labelled
``exact`` (a closed form, or a value proved by ``fex.finalize_many_body``).
Nothing here is a rigorous bound.

Modes:

* ``validate``: the validation ladder.

  - Calogero–Moser (1D, ``ω = 1``, ``g = λ(λ−1)``): ``E₀ = N/2 + λN(N−1)/2``
    (Calogero, J. Math. Phys. 12, 419 (1971)). VMC at the exact ``ψ`` (zero
    variance), and ``fex.solve_many_body`` with ``loss="vmc"`` followed by
    ``finalize_many_body`` (an exact proof at the fitted ``N``).
  - Coupled oscillators (Moshinsky, Nucl. Phys. A 107, 289 (1968),
    generalised to ``N``; ``D = 3``): ``V = Σ|x_m|²/2 + k/2 Σ r_ij²``,
    ``E₀ = D/2 (1 + (N−1)Ω)``, ``Ω = √(1 + kN)``; SR energy minimisation
    from a perturbed start.
  - Hooke's atom at spring constant ``k = ω² = 1/4``
    (Kais, Herschbach & Levine, J. Chem. Phys. 91, 7791 (1989); Taut,
    Phys. Rev. A 48, 3561 (1993)): ``ψ = (1 + r₁₂/2) e^{−(r₁² + r₂²)/4}``,
    ``E = 2``. Recovered by the VMC search, and approximated by a Gaussian ×
    cusp-fixed Padé–Jastrow optimised by SR.
  - Helium (``Z = 2``): reference ``E₀ = −2.903724377…`` (Nakashima &
    Nakatsuji, J. Chem. Phys. 127, 224104 (2007)); screened hydrogenic
    ``−(27/16)² = −2.84765625`` (exact for that trial); Slater–Jastrow
    trials with cusp-fixed Padé factors, and the variance of ``E_L`` with
    and without the Kato cusps.

* ``throughput``: Metropolis walker-moves per second and the wall time of
  one SR optimisation step (sampling + local energies + gradient + solve)
  against ``N`` for bosons (Calogero, 1D; coupled oscillators, 3D) up to
  ``N = 32``.

Usage::

    python benchmarks/fex/bench_vmc.py validate [--json out.json] [--quick]
    python benchmarks/fex/bench_vmc.py throughput [--json out.json] [--quick]
"""

from __future__ import annotations

import argparse
import json
import math
import time

import numpy as np
from alkahest import fex
from alkahest._fex_vmc import gauge_fix

HE_REF = -2.903724377034119  # Nakashima & Nakatsuji (2007)


def calogero(n, lam=2.0, loss="centered"):
    return fex.Problem.many_body(
        n, 1, one_body=lambda r: r**2 / 2, pair=lambda r: lam * (lam - 1) / r**2, loss=loss
    )


def oscillators(n, k):
    return fex.Problem.many_body(n, 3, one_body=lambda r: r**2 / 2, pair=lambda r: k * r**2 / 2)


def rec(est, **kw):
    return {
        "energy": est.energy,
        "error": est.error,
        "variance": est.variance,
        "tau": est.tau,
        "acceptance": est.acceptance,
        "max_abs_dev": est.max_abs_dev,
        "status": est.status,
        **kw,
    }


def validate(quick: bool) -> dict:
    out: dict = {}
    rng = np.random.default_rng(2026)
    W = 256 if quick else 2000
    S = 100 if quick else 500

    # Calogero-Moser
    for n in (4, 8) if not quick else (4,):
        lam = 2.0
        prob = calogero(n, lam)
        tpl = fex.Template.many_body("B(P,R2)", n)
        fa = fex.FexAnsatz(tpl, [4, 0, 1], [lam, 0.0, -0.5, 0.0], prob)
        e0 = n / 2 + lam * n * (n - 1) / 2
        est = fex.vmc_energy(fa, prob, walkers=W, steps=S, rng=rng)
        out[f"calogero_N{n}_exact_psi"] = rec(est, exact=e0)
        print(f"Calogero N={n} exact psi: {est}  exact E0 = {e0}")
    n = 4
    prob = calogero(n, 2.0, loss="vmc")
    tpl = fex.Template.many_body("B(P,R2)", n)
    t = time.perf_counter()
    res = fex.solve_many_body(tpl, prob, rounds=2, walkers=256, steps=50, rng=rng)
    ts = time.perf_counter() - t
    fin = fex.finalize_many_body(res, prob)
    out["calogero_N4_search"] = rec(
        res.vmc,
        exact=n / 2 + 2.0 * n * (n - 1) / 2,
        skeleton=tpl.describe(res.e),
        search_seconds=ts,
        finalize_status=fin["verification"]["status"],
        finalize_energy=str(fin["energy"]),
        closed_form=str(fin["expr"]),
    )
    print(
        f"Calogero N=4 VMC search: {tpl.describe(res.e)} {res.vmc} in {ts:.1f}s; finalize: "
        f"{fin['verification']['status']}, E = {fin['energy']}"
    )

    # Coupled oscillators
    for n, k in ((2, 4.0), (8, 1.0)) if not quick else ((2, 4.0),):
        prob = oscillators(n, k)
        om = math.sqrt(1 + k * n)
        e0 = 1.5 * (1 + (n - 1) * om)
        tpl = fex.Template.many_body("B(R2,P2)", n, 3)
        fa = fex.FexAnsatz(tpl, [1, 0, 1], [-0.3, 0.0, -0.1, 0.0], prob)
        t = time.perf_counter()
        fit = fex.vmc_optimize(
            fa, prob, iterations=60, walkers=512, steps=10, final_steps=S, rng=rng
        )
        th = fit.ansatz.full_theta
        exact_b = -(om - 1) / (2 * n)
        out[f"oscillators_N{n}_k{k:g}"] = rec(
            fit.estimate,
            exact=e0,
            params=[th[0], th[2]],
            exact_params=[-0.5, exact_b],
            seconds=time.perf_counter() - t,
        )
        print(
            f"Oscillators N={n} k={k:g}: {fit.estimate}  exact E0 = {e0:.6f}; params "
            f"{th[0]:.5f}, {th[2]:.5f} (exact -0.5, {exact_b:.5f})"
        )

    # Hooke's atom, k = 1/4
    prob = fex.Problem.many_body(
        2, 3, one_body=lambda r: r**2 / 8, pair=lambda r: 1 / r, loss="vmc"
    )
    tpl = fex.Template.many_body("B(U(P),R2)", 2, 3, unary=["id", "sq", "exp", "log"], binary=["+"])
    t = time.perf_counter()
    res = fex.solve_many_body(tpl, prob, rounds=3, walkers=256, steps=50, rng=rng)
    ts = time.perf_counter() - t
    fin = fex.finalize_many_body(res, prob)
    cusp = fex.cusp_conditions(fin["expr"], prob.x, (2, 3))[0]
    out["hooke_search"] = rec(
        res.vmc,
        exact=2.0,
        skeleton=tpl.describe(res.e),
        search_seconds=ts,
        closed_form=str(fin["expr"]),
        finalize_status=fin["verification"]["status"],
        cusp=cusp["status"],
    )
    print(
        f"Hooke VMC search: {tpl.describe(res.e)} {res.vmc} in {ts:.1f}s; closed form "
        f"{fin['expr']}; finalize: {fin['verification']['status']}; e-e cusp {cusp['status']}"
    )
    hk = fex.Problem.many_body(2, 3, one_body=lambda r: r**2 / 8, pair=lambda r: 1 / r)
    g2 = fex.FexAnsatz(fex.Template.many_body("R2", 2, 3), [1], [-0.2, 0.0], hk)
    fit = fex.vmc_optimize(
        g2 * fex.PadeJastrow(2, 3, b=0.5),
        hk,
        iterations=60,
        walkers=512,
        steps=10,
        final_steps=S,
        rng=rng,
    )
    out["hooke_gauss_pade"] = rec(
        fit.estimate,
        exact=2.0,
        params=[fit.ansatz.factors[0].full_theta[0], fit.ansatz.factors[1].b],
    )
    print(f"Hooke Gaussian x Pade (cusp): {fit.estimate}")

    # Helium
    he = fex.Problem.many_body(2, 3, one_body=lambda r: -2 / r, pair=lambda r: 1 / r)
    tr = fex.Template.many_body("R", 2, 3)

    def he_est(ans, label, **kw):
        est, xs, el = fex.vmc_energy(
            ans, he, walkers=W, burn_in=300, steps=S, thin=3, rng=rng, return_samples=True
        )
        x = xs.reshape(-1, 6)
        r12 = np.linalg.norm(x[:, :3] - x[:, 3:], axis=1)
        rn = np.minimum(np.linalg.norm(x[:, :3], axis=1), np.linalg.norm(x[:, 3:], axis=1))
        elf = el.ravel()
        near_ee, near_en = r12 < 0.1, rn < 0.05
        out[label] = rec(
            est,
            reference=HE_REF,
            var_near_ee=float(elf[near_ee].var()) if near_ee.sum() > 10 else None,
            var_near_en=float(elf[near_en].var()) if near_en.sum() > 10 else None,
            **kw,
        )
        print(f"He {label}: {est}  max|E_L - E| = {est.max_abs_dev:.3g}")

    he_est(
        fex.FexAnsatz(tr, [1], [-27 / 16, 0.0], he), "he_hydrogenic_27_16", exact=-((27 / 16) ** 2)
    )
    z2 = fex.FexAnsatz(tr, [1], [-2.0, 0.0], he, fixed={0: -2.0})
    he_est(z2, "he_Z2_no_jastrow", exact=-2.75, cusps="e-n only")
    fit = fex.vmc_optimize(
        z2 * fex.PadeJastrow(2, 3, b=1.0), he, iterations=60, walkers=1000, steps=10, rng=rng
    )
    b2 = fit.ansatz.factors[1].b
    he_est(z2 * fex.PadeJastrow(2, 3, b=b2), "he_Z2_pade", b=b2, cusps="both")
    he_est(
        z2 * fex.PadeJastrow(2, 3, b=b2, cusp=False, a=(0.25,)),
        "he_Z2_pade_wrong_ee_cusp",
        b=b2,
        cusps="e-n only (a = 1/4)",
    )
    he_est(
        fex.FexAnsatz(tr, [1], [-27 / 16, 0.0], he) * fex.PadeJastrow(2, 3, b=b2),
        "he_27_16_pade",
        b=b2,
        cusps="e-e only",
    )
    fit = fex.vmc_optimize(
        fex.FexAnsatz(tr, [1], [-1.9, 0.0], he) * fex.PadeJastrow(2, 3, b=0.5),
        he,
        iterations=80,
        walkers=1000,
        steps=10,
        rng=rng,
    )
    al, bb = fit.ansatz.factors[0].full_theta[0], fit.ansatz.factors[1].b
    he_est(
        fex.FexAnsatz(tr, [1], [al, 0.0], he) * fex.PadeJastrow(2, 3, b=bb),
        "he_free_alpha_pade",
        alpha=al,
        b=bb,
        cusps="e-e only",
    )
    # FEX template, Hylleraas-type pair factor: v = -alpha (r1 + r2) + log(1 + c r12)
    th = fex.Template.many_body("B(R,U(P))", 2, 3, unary=["id", "log"], binary=["+"])
    e = [0, 0, 0, 1]
    fit = fex.vmc_fit(
        th,
        he,
        e,
        [-1.8, 0.0, 0.3, 1.0, 1.0, 0.0],
        fixed={4: 1.0},
        iterations=80,
        walkers=1000,
        steps=10,
        rng=rng,
    )
    tt = gauge_fix(th, e, fit.theta)
    he_est(
        fex.FexAnsatz(th, e, tt, he),
        "he_fex_hylleraas",
        alpha=tt[0],
        c=tt[2],
        skeleton=th.describe(e),
    )
    return out


def throughput(quick: bool) -> list:
    rows = []
    rng = np.random.default_rng(0)
    ns = (2, 4, 8, 16, 32) if not quick else (2, 8)
    for kind in ("calogero_1d", "oscillators_3d"):
        for n in ns:
            if kind == "calogero_1d":
                prob = calogero(n)
                tpl = fex.Template.many_body("B(P,R2)", n)
                fa = fex.FexAnsatz(tpl, [4, 0, 1], [2.0, 0.0, -0.5, 0.0], prob)
            else:
                prob = oscillators(n, 1.0)
                tpl = fex.Template.many_body("B(R2,P2)", n, 3)
                fa = fex.FexAnsatz(tpl, [1, 0, 1], [-0.5, 0.0, -0.05, 0.0], prob)
            W = 1024
            smp = fex.Sampler(fa, W, rng=rng)
            smp.burn(20)
            steps = 20 if quick else 50
            t = time.perf_counter()
            for _ in range(steps):
                smp.step_once()
            dt = time.perf_counter() - t
            moves = W * steps / dt
            # one SR optimisation step: 512 walkers x 10 recorded configurations
            pert = fa.with_params(fa.params * 0.95)
            iters = 3 if quick else 5
            t = time.perf_counter()
            fex.vmc_optimize(
                pert,
                prob,
                iterations=iters,
                walkers=512,
                steps=10,
                burn_in=10,
                reburn=2,
                final_steps=2,
                rng=rng,
            )
            step_s = (time.perf_counter() - t) / iters
            row = {
                "kind": kind,
                "N": n,
                "dim": fa.dim,
                "walker_moves_per_s": moves,
                "sr_step_seconds": step_s,
            }
            rows.append(row)
            print(json.dumps(row))
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["validate", "throughput"])
    ap.add_argument("--json", default=None)
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    out = validate(a.quick) if a.what == "validate" else throughput(a.quick)
    if a.json:
        with open(a.json, "w") as f:
            json.dump(out, f, indent=1, default=float)


if __name__ == "__main__":
    main()
