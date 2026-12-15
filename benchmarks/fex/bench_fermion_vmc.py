"""Fermion VMC through the compiled Slater–Jastrow evaluator.

``alkahest.experimental.SlaterJastrowEvaluator`` (float64 ``ψ``, ``∇ψ/ψ``,
``Δψ/ψ`` of ``det↑ · det↓ · exp(U)``) is wrapped by
``fex.FixedFactor.from_slater_jastrow`` and multiplied by a cusp-fixed
``fex.PadeJastrow`` whose ``b`` is optimised by stochastic reconfiguration.
Every energy printed here is a **statistical** VMC estimate (mean local
energy, one-sigma blocked error bar). Nothing here is a bound.

Systems and references:

* spinless fermions in a 1-D harmonic trap, ``N = 2 … 8``: the Slater
  determinant of the ``N`` lowest oscillator orbitals is the exact ground
  state, ``E₀ = N²/2`` with zero variance of ``E_L``;
* He, Li, Be atoms (``H = −½ΣΔ − Z Σ 1/r_i + Σ 1/r_ij``) with
  single-zeta Slater orbitals (exponents of Clementi & Raimondi, J. Chem.
  Phys. 38, 2686 (1963); He uses ``ζ = 27/16``), ``N↑ = ⌈N/2⌉``. References:
  the exact non-relativistic energies (He −2.903724, Pekeris 1959 /
  Nakashima & Nakatsuji 2007; Li −7.478060 and Be −14.667356, Chakravorty,
  Gwaltney, Davidson & Parpia, Phys. Rev. A 47, 3649 (1993)) and the Hartree–Fock
  limits (−2.861680, −7.432727, −14.573023; Clementi & Roetti 1974). A
  single-zeta determinant times a Padé–Jastrow factor must land above the
  exact energy (variational, within the error bar), and the Jastrow factor
  must lower the energy of the determinant alone (also printed).

Usage::

    python benchmarks/fex/bench_fermion_vmc.py [--json out.json] [--quick]
"""

from __future__ import annotations

import argparse
import json
import time

import alkahest as ak
import numpy as np
from alkahest import fex
from alkahest.experimental import SlaterJastrowEvaluator

# (Z, [(n, zeta) for each spatial orbital, lowest first], exact, HF limit)
ATOMS = {
    "He": (2, [(1, 27 / 16)], -2.903724377, -2.861680),
    "Li": (3, [(1, 2.6906), (2, 0.6396)], -7.478060, -7.432727),
    "Be": (4, [(1, 3.6848), (2, 0.9560)], -14.667356, -14.573023),
}


def slater_orbitals(pool, o, shells):
    r = ak.sqrt(o[0] ** 2 + o[1] ** 2 + o[2] ** 2)
    out = []
    for n, zeta in shells:
        z = pool.rational(*float(zeta).as_integer_ratio())
        g = ak.exp(-z * r)
        out.append(g if n == 1 else r ** (n - 1) * g)
    return out


def atom(name, *, walkers, iters, steps, rng):
    z, shells, exact, hf = ATOMS[name]
    nelec = {"He": 2, "Li": 3, "Be": 4}[name]
    n_up = (nelec + 1) // 2
    n_dn = nelec - n_up
    pool = ak.ExprPool()
    o = [pool.symbol(s) for s in ("x", "y", "z")]
    orbs = slater_orbitals(pool, o, shells)
    t0 = time.perf_counter()
    ev = SlaterJastrowEvaluator(orbs[:n_up], orbs[:n_dn], o)
    t_compile = time.perf_counter() - t0
    prob = fex.Problem.many_body(nelec, 3, one_body=lambda r: -z / r, pair=lambda r: 1 / r)
    spins = [1] * n_up + [-1] * n_dn
    slater = fex.FixedFactor.from_slater_jastrow(ev)
    # cost of one evaluator call
    pts = rng.normal(size=(4096, nelec, 3))
    t0 = time.perf_counter()
    for _ in range(5):
        ev.evaluate(pts)
    us_point = (time.perf_counter() - t0) / (5 * 4096) * 1e6
    t0 = time.perf_counter()
    fit = fex.vmc_optimize(
        slater * fex.PadeJastrow(nelec, 3, b=1.0, spins=spins),
        prob,
        iterations=iters,
        walkers=walkers,
        steps=10,
        rng=rng,
    )
    t_opt = time.perf_counter() - t0
    b = fit.ansatz.factors[1].b
    t0 = time.perf_counter()
    est = fex.vmc_energy(
        slater * fex.PadeJastrow(nelec, 3, b=b, spins=spins),
        prob,
        walkers=walkers,
        burn_in=300,
        steps=steps,
        thin=3,
        rng=rng,
    )
    t_est = time.perf_counter() - t0
    plain = fex.vmc_energy(
        slater, prob, walkers=walkers, burn_in=300, steps=steps // 2, thin=3, rng=rng
    )
    corr = (est.energy - exact) / (hf - exact)  # 1 = no correlation energy recovered
    row = {
        "system": name,
        "electrons": nelec,
        "spins": [n_up, n_dn],
        "orbitals": [list(s) for s in shells],
        "pade_b": b,
        "energy": est.energy,
        "error": est.error,
        "variance": est.variance,
        "tau": est.tau,
        "energy_no_jastrow": plain.energy,
        "error_no_jastrow": plain.error,
        "exact": exact,
        "hf_limit": hf,
        "above_exact": est.energy + 3 * est.error >= exact,
        "fraction_of_hf_correlation_missing": corr,
        "compile_s": t_compile,
        "us_per_point_evaluator": us_point,
        "optimise_s": t_opt,
        "estimate_s": t_est,
        "samples": est.n_samples,
        "status": est.status,
    }
    print(
        f"{name}: E = {est.energy:.5f} ± {est.error:.5f} (Var {est.variance:.3f}, b = {b:.3f}); "
        f"determinant alone {plain.energy:.5f} ± {plain.error:.5f}; "
        f"HF limit {hf}, exact {exact}; evaluator {us_point:.2f} µs/point, "
        f"SR {t_opt:.1f} s, estimate {t_est:.1f} s ({est.n_samples} samples)"
    )
    return row


def trap(n, *, walkers, steps, rng):
    pool = ak.ExprPool()
    x = pool.symbol("x")
    g = ak.exp(-(x**2) / 2)
    herm = [pool.integer(1), 2 * x]
    while len(herm) < n:
        k = len(herm) - 1
        herm.append(2 * x * herm[-1] - 2 * k * herm[-2])
    orbs = [h * g for h in herm[:n]]
    t0 = time.perf_counter()
    ev = SlaterJastrowEvaluator(orbs, [], [x])
    t_compile = time.perf_counter() - t0
    prob = fex.Problem.many_body(n, 1, one_body=lambda r: r**2 / 2)
    t0 = time.perf_counter()
    est = fex.vmc_energy(
        fex.FixedFactor.from_slater_jastrow(ev),
        prob,
        walkers=walkers,
        burn_in=200,
        steps=steps,
        thin=2,
        rng=rng,
    )
    t_est = time.perf_counter() - t0
    exact = n * n / 2
    print(
        f"1-D trap N = {n}: E = {est.energy:.10f} ± {est.error:.2e}, Var E_L = {est.variance:.2e} "
        f"(exact {exact}); {t_est:.2f} s"
    )
    return {
        "system": f"trap1d_N{n}",
        "energy": est.energy,
        "error": est.error,
        "variance": est.variance,
        "exact": exact,
        "compile_s": t_compile,
        "estimate_s": t_est,
        "samples": est.n_samples,
        "status": est.status,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", default=None)
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    rng = np.random.default_rng(2026)
    walkers = 400 if a.quick else 2000
    rows = []
    for n in (2, 4) if a.quick else (2, 3, 4, 6, 8):
        rows.append(trap(n, walkers=walkers, steps=50 if a.quick else 200, rng=rng))
    for name in ("He", "Li", "Be"):
        rows.append(
            atom(
                name,
                walkers=walkers,
                iters=15 if a.quick else 40,
                steps=60 if a.quick else 400,
                rng=rng,
            )
        )
    if a.json:
        with open(a.json, "w") as f:
            json.dump(rows, f, indent=1, default=float)


if __name__ == "__main__":
    main()
