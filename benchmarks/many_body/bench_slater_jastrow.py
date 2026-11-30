"""Throughput of the float64 Slater–Jastrow evaluator against N.

3D harmonic-oscillator closed shells (monomials x^a y^b z^c · e^{-r²/2},
filled shell by shell) for each spin, N↑ = N↓ = N/2, with Padé pair
Jastrow factors u(r) = a r / (1 + b r) (a = 1/4 same spin, 1/2 opposite).
Reports points per second for sign, log|ψ|, ∇ψ/ψ and Δψ/ψ together.

    python benchmarks/many_body/bench_slater_jastrow.py [--batch 4096] [--reps 5]
"""

from __future__ import annotations

import argparse
import itertools
import time

import alkahest as ak
import numpy as np
from alkahest.experimental import SlaterJastrowEvaluator


def shell_orbitals(pool, o, n):
    x, y, z = o
    g = ak.exp(pool.rational(-1, 2) * (x**2 + y**2 + z**2))
    out = []
    for shell in itertools.count():
        for a in range(shell, -1, -1):
            for b in range(shell - a, -1, -1):
                c = shell - a - b
                m = pool.integer(1)
                for v, k in ((x, a), (y, b), (z, c)):
                    if k:
                        m = m * v**k
                out.append(m * g)
                if len(out) == n:
                    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", type=int, default=4096)
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--sizes", default="2,4,8,16,20,32,40,64,70")
    args = ap.parse_args()
    pool = ak.ExprPool()
    o = [pool.symbol(s) for s in ("x", "y", "z")]
    r = pool.symbol("r", "positive")
    u_same = r / (4 * (1 + r))
    u_opp = r / (2 * (1 + r))
    rng = np.random.default_rng(0)
    print(f"{'N':>4} {'compile s':>10} {'us/point':>10} {'points/s':>12}")
    for n in map(int, args.sizes.split(",")):
        half = n // 2
        t0 = time.perf_counter()
        orbs = shell_orbitals(pool, o, half)
        ev = SlaterJastrowEvaluator(orbs, orbs, o, pair_same=u_same, pair_opp=u_opp, r=r)
        tc = time.perf_counter() - t0
        pts = rng.normal(size=(args.batch, 2 * half, 3))
        ev.evaluate(pts[:16])
        best = float("inf")
        for _ in range(args.reps):
            t = time.perf_counter()
            vals = ev.evaluate(pts)
            best = min(best, time.perf_counter() - t)
        assert np.isfinite(vals.lap_over_psi).all()
        per = best / args.batch
        print(f"{2 * half:>4} {tc:>10.3f} {per * 1e6:>10.2f} {1 / per:>12.0f}")


if __name__ == "__main__":
    main()
