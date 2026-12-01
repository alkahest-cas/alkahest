"""Benchmarks and validation for ``alkahest.fex`` many-body leaves.

Modes:

* ``validate``: recover two exactly solvable ground states with
  :func:`alkahest.fex.solve_many_body` (search over a pair + one-body
  template, then the choice of the bound state among the exact solutions)
  and :func:`alkahest.fex.finalize_many_body` (exact constants, the exact
  energy, and the exact residual check at the fitted ``N``), for each ``N``:

  - Calogero–Moser (1D, harmonic confinement):
    ``H = −½Σ∂ᵢ² + ω²/2 Σxᵢ² + λ(λ−1) Σ_{i<j} (xᵢ−xⱼ)⁻²``,
    ``log ψ = λ Σ_{i<j} log|xᵢ−xⱼ| − ω Σxᵢ²/2``,
    ``E₀ = ωN/2 + ωλN(N−1)/2`` (Calogero, J. Math. Phys. 12, 419 (1971));
  - N coupled oscillators (the Moshinsky model generalised; ``D = 3``):
    ``H = Σ(−½Δ_m + ω²|x_m|²/2) + k/2 Σ_{i<j} r_ij²``,
    ``log ψ = −ω/2 Σ|x_m|² − (Ω−ω)/(2N) Σ r_ij²``, ``Ω = √(ω² + kN)``,
    ``E₀ = D/2 (ω + (N−1)Ω)`` (normal modes: the centre of mass at ``ω``,
    ``N − 1`` relative modes at ``Ω``).

  Reports time to solution (search + selection), finalize time, the exact
  constants and energy, and the verification status; then lifts each
  problem's results to symbolic ``N`` with :func:`alkahest.fex.lift_many_body`
  and reports whether the verifier proves it for every ``N``.

* ``throughput``: evaluator throughput for pair leaves against ``N``:
  tabulating the pooled pair invariant's jet (points/s), and scoring
  candidates on the tabulated points (points·candidates/s, loss and
  residual + Jacobian), on the CPU and, if available, with the torch
  evaluator on CUDA.

Usage::

    python benchmarks/fex/bench_many_body.py validate [--json out.json]
    python benchmarks/fex/bench_many_body.py throughput [--json out.json]
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time

import numpy as np
from alkahest import fex


def calogero(n: int, omega: float = 1.0, lam: float = 2.0) -> fex.Problem:
    g = lam * (lam - 1)
    return fex.Problem.many_body(
        n, 1, one_body=lambda r: omega**2 * r**2 / 2, pair=lambda r: g / r**2
    )


def oscillators(n: int, d: int = 3, omega: float = 1.0, k: float = 1.0) -> fex.Problem:
    return fex.Problem.many_body(
        n, d, one_body=lambda r: omega**2 * r**2 / 2, pair=lambda r: k * r**2 / 2
    )


def validate(args) -> list[dict]:
    rows = []
    cases = []
    by_problem: dict[str, list] = {}
    for n in range(3, 11):
        e0 = 1.0 * n / 2 + 2.0 * n * (n - 1) / 2
        cases.append(("calogero", n, 1, calogero(n), "B(P,R2)", e0))
    for n in range(2, 11):
        big = math.sqrt(1.0 + n)
        e0 = 1.5 * (1.0 + (n - 1) * big)
        cases.append(("oscillators", n, 3, oscillators(n), "B(P2,R2)", e0))
    for name, n, d, prob, shape, e0 in cases:
        rng = np.random.default_rng(1000 + n)
        tpl = fex.Template.many_body(shape, n, d)
        pts = fex.sample_particles(args.points, n, d, min_distance=0.05, rng=rng)
        t0 = time.perf_counter()
        res = fex.solve_many_body(tpl, prob, pts, epochs=args.epochs, batch=32, rng=rng)
        t_solve = time.perf_counter() - t0
        out = fex.finalize_many_body(res, prob, template=tpl, points=pts)
        t_total = time.perf_counter() - t0
        sel = (res.attempts or [{}])[0].get("selection", {})
        row = {
            "problem": name,
            "N": n,
            "D": d,
            "skeleton": tpl.describe(res.e),
            "loss": res.loss,
            "physical": bool(sel.get("physical", False)),
            "exact_solutions_found": len(sel.get("solutions", [])),
            "params": out["params"],
            "energy": str(out["energy"]),
            "energy_float": out["energy_float"],
            "energy_reference": e0,
            "energy_abs_err": abs(out["energy_float"] - e0),
            "verification": out["verification"]["status"],
            "verify_s": out["verification"].get("seconds"),
            "solve_s": t_solve,
            "total_s": t_total,
        }
        rows.append(row)
        by_problem.setdefault(name, []).append((prob, out))
        print(json.dumps(row), flush=True)
    if hasattr(fex, "lift_many_body"):
        for name, results in by_problem.items():
            t0 = time.perf_counter()
            try:
                lifted = fex.lift_many_body(results)
                status = lifted["status"]
                energy = str(lifted["energy"])
            except Exception as exc:  # report, do not hide
                status, energy = f"error: {exc}", None
            row = {
                "problem": name,
                "lift_from_N": [o["particles"][0] for _, o in results],
                "lift_status": status,
                "energy_symbolic_N": energy,
                "lift_s": time.perf_counter() - t0,
            }
            rows.append(row)
            print(json.dumps(row), flush=True)
    return rows


def throughput(args) -> list[dict]:
    rows = []
    rng = np.random.default_rng(0)
    for d in (1, 3):
        for n in (2, 4, 8, 16, 32, 64):
            npts = args.points
            tpl = fex.Template.many_body("U(B(P,R2))", n, d)
            prob = oscillators(n, d) if d == 3 else calogero(n)
            pts = fex.sample_particles(npts, n, d, min_distance=1e-3, rng=rng)
            t0 = time.perf_counter()
            ev = fex.Evaluator(tpl, prob, pts)
            t_tab = time.perf_counter() - t0
            u = fex.MANY_BODY_UNARY
            e = [u.index("exp"), 0, u.index("id"), u.index("id")]
            b = 64
            es = np.tile(e, (b, 1))
            th = tpl.init_params(b, rng, scale=0.05)
            ev.loss(es, th)
            t0 = time.perf_counter()
            reps = 3
            for _ in range(reps):
                ev.loss(es, th)
            t_loss = (time.perf_counter() - t0) / reps
            t0 = time.perf_counter()
            ev.residual_and_jacobian(es[:16], th[:16])
            t_jac = time.perf_counter() - t0
            row = {
                "N": n,
                "D": d,
                "pairs": n * (n - 1) // 2,
                "points": npts,
                # 12 tables (one per non-constant operator of the table and
                # leaf kind) are built at construction.
                "tabulate_points_per_s": npts / t_tab,
                "evaluator_build_s": t_tab,
                "loss_point_candidates_per_s": npts * b / t_loss,
                "jacobian_point_candidates_per_s": npts * 16 / t_jac,
            }
            if args.gpu:
                try:
                    import torch

                    if torch.cuda.is_available():
                        t0 = time.perf_counter()
                        tev = fex.TorchEvaluator(tpl, prob, pts, device="cuda")
                        tev.loss(es[:1], th[:1])
                        torch.cuda.synchronize()
                        row["torch_build_and_tabulate_s"] = time.perf_counter() - t0
                        tev.loss(es, th)
                        torch.cuda.synchronize()
                        t0 = time.perf_counter()
                        for _ in range(reps):
                            tev.loss(es, th)
                        torch.cuda.synchronize()
                        row["torch_loss_point_candidates_per_s"] = (
                            npts * b / ((time.perf_counter() - t0) / reps)
                        )
                except Exception as exc:  # pragma: no cover - environment
                    row["torch_error"] = str(exc)
            rows.append(row)
            print(json.dumps(row), flush=True)
    return rows


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["validate", "throughput"])
    ap.add_argument("--points", type=int, default=None)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--gpu", action="store_true")
    ap.add_argument("--json")
    args = ap.parse_args(argv)
    if args.points is None:
        args.points = 400 if args.mode == "validate" else 5000
    rows = {"validate": validate, "throughput": throughput}[args.mode](args)
    if args.json:
        with open(args.json, "w") as f:
            json.dump(rows, f, indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
