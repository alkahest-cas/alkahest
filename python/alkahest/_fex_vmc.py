"""Variational Monte Carlo for ``alkahest.fex`` many-body candidates.

**Experimental**, like the rest of :mod:`alkahest.fex`.

FEX fits a many-body candidate ``v = log ψ`` on collocation points with a
deterministic residual loss. This module adds the Monte Carlo side:

* **Trial wavefunctions** (:class:`FexAnsatz`, :class:`PadeJastrow`,
  :class:`FixedFactor`, :class:`ProductAnsatz`): ``log|ψ|``, ``∇ log|ψ|``,
  ``Δ log|ψ|`` and the parameter derivatives a sampler and an optimiser need.
  A FEX candidate is evaluated by the fused exact-jet evaluator
  (:meth:`alkahest.fex.Evaluator.jets`, ``value_jacobian``, ``jet_vjp``).
* **Sampling** |ψ|² (:class:`Sampler`): all-particle Metropolis–Hastings
  (Metropolis et al. 1953) or drift–diffusion Langevin moves with the
  quantum force ``∇ log|ψ|²`` and a Metropolis correction (Reynolds,
  Ceperley, Alder & Lester 1982), drift capped as in Umrigar, Nightingale &
  Runge (1993); a batch of walkers, burn-in with step-size adaptation to a
  target acceptance, then a fixed step (so detailed balance holds) and
  thinning.
* **Local energy** ``E_L = Hψ/ψ = −½(Δv + |∇v|²) + V``.
* **Losses and gradients**: the energy ``⟨E_L⟩`` with the low-variance
  estimator ``∂_θ⟨E⟩ = 2⟨(E_L − ⟨E_L⟩)(O − ⟨O⟩)⟩``, ``O = ∂_θ log|ψ|``, and
  the variance ``Var(E_L)`` (Umrigar, Wilson & Wilkins 1988) with its
  gradient ``2⟨(E_L − Ē) ∂_θE_L⟩ + 2⟨((E_L − Ē)² − σ²)(O − Ō)⟩``;
  stochastic reconfiguration (Sorella 1998, 2001) — the natural gradient of
  the wavefunction's Fubini–Study metric — or Adam / SGD as optimisers.
* **Statistics** (:func:`reblock`): the Flyvbjerg–Petersen (1989) blocking
  analysis with the automatic block choice of Lee, Booth, Thom & Alavi
  (2011), giving an autocorrelation-aware error bar and the integrated
  autocorrelation time.
* **Kato cusps** (:func:`cusp_coefficient`, :func:`cusp_conditions`,
  :class:`PadeJastrow`): exact symbolic checks of a closed-form candidate at
  each coalescence, cusp-fixed Jastrow factors, and a cusp penalty for
  free FEX candidates.

Every number this module returns from sampling is **statistical**: a mean
with a one-sigma error bar, labelled ``status = "statistical"``. Nothing here
certifies an energy or a solution. Exact proofs are :func:`alkahest.fex.
finalize_many_body`'s job (a symbolic zero test of ``Hψ − Eψ``), and
rigorous energy bounds come from the validated Rayleigh-quotient module. A
zero sample variance of ``E_L`` is evidence that ``ψ`` is an eigenfunction,
not a proof.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Any

import numpy as np

__all__ = [
    "Ansatz",
    "FexAnsatz",
    "FixedFactor",
    "PadeJastrow",
    "ProductAnsatz",
    "Sampler",
    "VMCEstimate",
    "VMCFit",
    "cusp_coefficient",
    "cusp_conditions",
    "local_energy",
    "reblock",
    "vmc_energy",
    "vmc_fit",
    "vmc_optimize",
    "vmc_search",
]

STATUS = "statistical"

# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------

_REMEDIATION = {
    "E-MB-150": (
        "give positive integers for walkers, burn_in, steps and thin, a positive step size, "
        "a target acceptance in (0, 1), a method of 'metropolis' or 'langevin', a loss of "
        "'energy', 'variance' or a variance weight in [0, 1], and an optimiser of 'sr', "
        "'adam' or 'sgd'"
    ),
    "E-MB-151": (
        "build the ansatz from a template with the problem's particle layout "
        "(Template.many_body(shape, N, D)) and a fex.Problem.many_body problem; pass "
        "Template.n_params parameters; fixed factors take (B, N, D) points"
    ),
    "E-MB-152": (
        "start the walkers where psi is finite and non-zero (pass x0= or a different "
        "init_scale), check that the trial wavefunction is normalisable (log psi must fall "
        "at infinity), or lower the step size"
    ),
    "E-MB-153": (
        "check the candidate: a local energy that is not finite away from coalescence "
        "points means psi has a node or singularity the Hamiltonian does not explain; at "
        "Coulomb coalescences enforce the Kato cusp (fex.cusp_coefficient)"
    ),
    "E-MB-154": (
        "give pairs as (i, j) with 0 <= i < j < N, spins as one +1 / -1 per particle, nuclei "
        "as (position, Z) with D coordinates, and a particle dimension D >= 2 (the cusp "
        "conditions are for D >= 2)"
    ),
    "E-MB-155": (
        "lower the learning rate, raise sr_shift, use more walkers, or pin the parameters "
        "the wavefunction does not depend on"
    ),
}


def _err(code: str, message: str) -> Exception:
    from .alkahest import FexError

    rem = _REMEDIATION[code]
    exc = FexError(f"[{code}] {message}\nRemediation: {rem}")
    exc.code = code
    exc.remediation = rem
    exc.span = None
    return exc


def _check(cond: bool, message: str, code: str = "E-MB-150") -> None:
    if not cond:
        raise _err(code, message)


def _f64(a: Any) -> np.ndarray:
    return np.ascontiguousarray(a, dtype=np.float64)


# ---------------------------------------------------------------------------
# Trial wavefunctions
# ---------------------------------------------------------------------------


class Ansatz:
    """A trial wavefunction for VMC, through ``v = log|ψ|``.

    Subclasses provide, at a batch of points ``x`` of shape ``(B, N·D)``
    (particle-major):

    * :meth:`jets` — ``(v, ∇v, Δv)`` with shapes ``(B,)``, ``(B, N·D)``,
      ``(B,)``;
    * :meth:`log_grad` — ``O = ∂v/∂θ``, shape ``(B, P)``;
    * :meth:`jet_vjp` — ``Σ_b [s_v ∂v + s_Δ ∂Δv + s_g · ∂∇v]_b``, shape
      ``(P,)``, for seeds ``s_v (B,)``, ``s_Δ (B,)``, ``s_g (B, N·D)``.

    ``params`` is the parameter vector and :meth:`with_params` a copy with
    new parameters. ``n_particles`` and ``particle_dim`` give the layout.
    """

    n_particles: int
    particle_dim: int

    @property
    def dim(self) -> int:
        return self.n_particles * self.particle_dim

    @property
    def n_params(self) -> int:
        return len(self.params)

    params: np.ndarray

    def with_params(self, theta: Any) -> Ansatz:  # pragma: no cover - abstract
        raise NotImplementedError

    def jets(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        raise NotImplementedError  # pragma: no cover

    def log_psi(self, x: np.ndarray) -> np.ndarray:
        return self.jets(x)[0]

    def log_grad(self, x: np.ndarray) -> np.ndarray:
        raise NotImplementedError  # pragma: no cover

    def jet_vjp(
        self, x: np.ndarray, s_v: np.ndarray, s_lap: np.ndarray, s_g: np.ndarray
    ) -> np.ndarray:
        raise NotImplementedError  # pragma: no cover

    def __mul__(self, other: Ansatz) -> ProductAnsatz:
        return ProductAnsatz([self, other])


class FexAnsatz(Ansatz):
    """A FEX candidate ``(template, e, theta)`` of a
    :meth:`~alkahest.fex.Problem.many_body` problem as a trial wavefunction.

    With the log form (``form="log"``, the default of ``Problem.many_body``)
    the template's output is ``v = log ψ``; with the Rayleigh form it is
    ``ψ`` itself and ``v = log|ψ|`` (the evaluator's jets of ``ψ`` are
    converted exactly: ``∇v = ∇ψ/ψ``, ``Δv = Δψ/ψ − |∇v|²``).

    ``fixed`` pins parameters: a mapping ``{index: value}`` or a boolean
    mask; pinned parameters are not part of :attr:`params` (an optimiser
    never moves them). By default the template's redundant parameters (see
    :meth:`~alkahest.fex.Template.redundant_params`) are pinned.
    """

    def __init__(
        self,
        template: Any,
        e: Any,
        theta: Any,
        problem: Any,
        *,
        fixed: Any = None,
        pin_redundant: bool = True,
        _evaluator: Any = None,
    ) -> None:
        from . import fex as _fex

        if template.particles is None:
            raise _err("E-MB-151", "the template has no particle layout (particles=(N, D))")
        mb = (getattr(problem, "spec", None) or {}).get("many_body")
        if mb is None:
            raise _err("E-MB-151", "the problem is not a fex.Problem.many_body problem")
        n, dd = template.particles
        if (n, dd) != (mb["n"], mb["D"]):
            raise _err(
                "E-MB-151",
                f"template particles {(n, dd)} differ from the problem's {(mb['n'], mb['D'])}",
            )
        self.template = template
        self.problem = problem
        self.e = [int(v) for v in e]
        full = _f64(theta).ravel()
        if full.shape[0] != template.n_params:
            raise _err(
                "E-MB-151",
                f"theta has {full.shape[0]} entries, the template needs {template.n_params}",
            )
        self.full_theta = full.copy()
        self.form = mb["form"]
        self.n_particles, self.particle_dim = int(n), int(dd)
        mask = np.ones(template.n_params, dtype=bool)
        if pin_redundant:
            for k, v in enumerate(template.redundant_params(self.e)):
                if v is not None:
                    mask[k] = False
                    self.full_theta[k] = v
        if fixed is not None:
            if isinstance(fixed, dict):
                for k, v in fixed.items():
                    mask[int(k)] = False
                    self.full_theta[int(k)] = float(v)
            else:
                fm = np.asarray(fixed, dtype=bool)
                if fm.shape != mask.shape:
                    raise _err("E-MB-151", "the fixed mask needs one entry per template parameter")
                mask &= ~fm
        self.free = mask
        if _evaluator is None:
            rng = np.random.default_rng(0)
            dummy = _fex.sample_particles(4, n, dd, min_distance=0.1, rng=rng)
            _evaluator = _fex.Evaluator(template, problem, dummy)
        self.evaluator = _evaluator

    @property
    def params(self) -> np.ndarray:  # type: ignore[override]
        return self.full_theta[self.free].copy()

    def with_params(self, theta: Any) -> FexAnsatz:
        out = object.__new__(FexAnsatz)
        out.__dict__.update(self.__dict__)
        full = self.full_theta.copy()
        full[self.free] = _f64(theta).ravel()
        out.full_theta = full
        return out

    def _raw(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        return self.evaluator.jets(self.e, self.full_theta, x)

    def jets(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        u, g, lap = self._raw(x)
        if self.form == "log":
            return u, g, lap
        with np.errstate(all="ignore"):
            gv = g / u[:, None]
            return np.log(np.abs(u)), gv, lap / u - (gv * gv).sum(axis=1)

    def log_grad(self, x: np.ndarray) -> np.ndarray:
        j = self.evaluator.value_jacobian(self.e, self.full_theta, x)
        if self.form != "log":
            u = self._raw(x)[0]
            with np.errstate(all="ignore"):
                j = j / u[:, None]
        return j[:, self.free]

    def jet_vjp(
        self, x: np.ndarray, s_v: np.ndarray, s_lap: np.ndarray, s_g: np.ndarray
    ) -> np.ndarray:
        b, d = x.shape
        seeds = np.zeros((b, d + 2))
        if self.form == "log":
            seeds[:, 0] = s_v
            seeds[:, 1] = s_lap
            seeds[:, 2:] = s_g
        else:
            # v = log|u|: chain rule through ∇v = ∇u/u, Δv = Δu/u − |∇u|²/u².
            u, g, lap = self._raw(x)
            with np.errstate(all="ignore"):
                g2 = (g * g).sum(axis=1)
                seeds[:, 0] = (
                    s_v / u - (s_g * g).sum(axis=1) / u**2 + s_lap * (-lap / u**2 + 2 * g2 / u**3)
                )
                seeds[:, 1] = s_lap / u
                seeds[:, 2:] = s_g / u[:, None] - 2 * (s_lap / u**2)[:, None] * g
        out = self.evaluator.jet_vjp(self.e, self.full_theta, x, seeds)
        return out[self.free]


def _pairs(n: int) -> tuple[np.ndarray, np.ndarray]:
    i, j = np.triu_indices(n, 1)
    return i, j


class PadeJastrow(Ansatz):
    """The Padé–Jastrow pair factor ``J = Σ_{i<j} a_ij r_ij / (1 + b r_ij)``
    (``ψ ∝ e^J``), the standard cusp-satisfying correlation factor of
    electronic-structure VMC.

    ``u(r) = a r/(1 + b r)`` has ``u′(0) = a``, so with ``cusp=True`` (the
    default) ``a_ij`` is fixed to the Kato coefficient of the pair
    (:func:`cusp_coefficient`): ``q/(D−1)`` for opposite spins (or spinless
    particles) and ``q/(D+1)`` for equal spins, for a pair interaction
    ``q/r``. Then ``E_L`` has no ``1/r_ij`` singularity, whatever ``b``. The
    only parameter is ``log b`` (so ``b > 0``). With ``cusp=False`` the
    amplitudes are free: one ``a`` for opposite-spin (and spinless) pairs
    and one for equal-spin pairs (if there are any), then ``log b``.

    ``spins`` is one ``+1`` / ``−1`` per particle, or ``None`` (every pair
    is treated as distinguishable: the ``l = 0`` cusp).
    """

    def __init__(
        self,
        n_particles: int,
        particle_dim: int = 3,
        *,
        b: float = 1.0,
        spins: Any = None,
        charge: float = 1.0,
        cusp: bool = True,
        a: Any = None,
    ) -> None:
        n, dd = int(n_particles), int(particle_dim)
        _check(n >= 2 and dd >= 1, "a Jastrow factor needs N >= 2 particles", "E-MB-154")
        _check(b > 0, "b must be positive", "E-MB-154")
        self.n_particles, self.particle_dim = n, dd
        self.pi, self.pj = _pairs(n)
        if spins is None:
            same = np.zeros(len(self.pi), dtype=bool)
        else:
            sp = np.asarray(spins)
            _check(sp.shape == (n,), "spins needs one entry per particle", "E-MB-154")
            same = sp[self.pi] == sp[self.pj]
        self.same = same
        self.cusp = bool(cusp)
        self.charge = float(charge)
        if cusp:
            if dd < 2:
                raise _err("E-MB-154", "the Kato cusp conditions are for D >= 2")
            a_opp = cusp_coefficient("pair", dd, same_spin=False, charge=charge)
            a_same = cusp_coefficient("pair", dd, same_spin=True, charge=charge)
            self.a = np.where(same, float(a_same), float(a_opp))
            self.params = np.array([math.log(b)])
        else:
            if a is None:
                a = (0.5, 0.25)
            a = np.atleast_1d(np.asarray(a, dtype=np.float64))
            a_opp = a[0]
            a_same = a[1] if a.shape[0] > 1 else a[0]
            self.a = np.where(same, a_same, a_opp)
            free = [a_opp]
            if same.any():
                free.append(a_same)
            self.params = np.array([*free, math.log(b)])

    def with_params(self, theta: Any) -> PadeJastrow:
        out = object.__new__(PadeJastrow)
        out.__dict__.update(self.__dict__)
        th = _f64(theta).ravel()
        out.params = th.copy()
        if not self.cusp:
            a_opp = th[0]
            a_same = th[1] if self.same.any() else th[0]
            out.a = np.where(self.same, a_same, a_opp)
        return out

    @property
    def b(self) -> float:
        return math.exp(float(self.params[-1]))

    def _geom(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        n, dd = self.n_particles, self.particle_dim
        xs = x.reshape(-1, n, dd)
        diff = xs[:, self.pi, :] - xs[:, self.pj, :]
        r = np.sqrt((diff * diff).sum(-1))
        return diff, r

    def _scatter(self, vec: np.ndarray) -> np.ndarray:
        """Per-pair vectors on particle i (+) and j (−), as ``(B, N·D)``."""
        b = vec.shape[0]
        out = np.zeros((b, self.n_particles, self.particle_dim))
        np.add.at(out, (slice(None), self.pi), vec)
        np.add.at(out, (slice(None), self.pj), -vec)
        return out.reshape(b, -1)

    def jets(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        diff, r = self._geom(x)
        a, b, dd = self.a, self.b, self.particle_dim
        q = 1.0 + b * r
        u = a * r / q
        up = a / q**2
        upp = -2.0 * a * b / q**3
        with np.errstate(all="ignore"):
            rhat = diff / r[..., None]
        g = self._scatter(up[..., None] * rhat)
        lap = 2.0 * (upp + (dd - 1) * up / r).sum(axis=1)
        return u.sum(axis=1), g, lap

    def _dparams(self, r: np.ndarray) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
        """Per parameter: ``(∂u, ∂u′, ∂u″)`` per pair."""
        a, b = self.a, self.b
        q = 1.0 + b * r
        out = []
        if not self.cusp:
            groups = [~self.same]
            if self.same.any():
                groups.append(self.same)
            for m in groups:
                w = m.astype(np.float64)
                out.append((w * r / q, w / q**2, w * (-2.0 * b / q**3)))
        # θ = log b, ∂/∂θ = b ∂/∂b
        du = -a * r * r / q**2 * b
        dup = -2.0 * a * r / q**3 * b
        dupp = (-2.0 * a / q**3 + 6.0 * a * b * r / q**4) * b
        out.append((du, dup, dupp))
        return out

    def log_grad(self, x: np.ndarray) -> np.ndarray:
        _, r = self._geom(x)
        return np.stack([d[0].sum(axis=1) for d in self._dparams(r)], axis=1)

    def jet_vjp(
        self, x: np.ndarray, s_v: np.ndarray, s_lap: np.ndarray, s_g: np.ndarray
    ) -> np.ndarray:
        diff, r = self._geom(x)
        dd = self.particle_dim
        with np.errstate(all="ignore"):
            rhat = diff / r[..., None]
        # s_g · ∂∇v = Σ_pairs ∂u′ (s_g,i − s_g,j)·r̂
        sg = s_g.reshape(-1, self.n_particles, dd)
        proj = ((sg[:, self.pi, :] - sg[:, self.pj, :]) * rhat).sum(-1)
        out = []
        for du, dup, dupp in self._dparams(r):
            dlap = 2.0 * (dupp + (dd - 1) * dup / r)
            val = s_v * du.sum(axis=1) + s_lap * dlap.sum(axis=1) + (dup * proj).sum(axis=1)
            out.append(val.sum())
        return np.asarray(out)


class FixedFactor(Ansatz):
    """A parameter-free factor of ``ψ`` (e.g. a Slater determinant).

    ``fn(points)`` takes ``(B, N, D)`` points and returns ``(log|f|,
    ∇ log|f|, Δ log|f|)`` with shapes ``(B,)``, ``(B, N, D)`` or
    ``(B, N·D)``, ``(B,)``. :meth:`from_slater_jastrow` wraps a compiled
    ``alkahest.experimental.SlaterJastrowEvaluator`` (anything whose
    ``evaluate`` returns ``log_abs``, ``grad_log`` = ∇ψ/ψ and
    ``lap_over_psi`` = Δψ/ψ)."""

    def __init__(self, fn: Any, n_particles: int, particle_dim: int) -> None:
        self.fn = fn
        self.n_particles, self.particle_dim = int(n_particles), int(particle_dim)
        self.params = np.zeros(0)

    @classmethod
    def from_slater_jastrow(cls, evaluator: Any) -> FixedFactor:
        n, dd = int(evaluator.n_particles), int(evaluator.dim)

        def fn(pts: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            vals = evaluator.evaluate(pts)
            g = np.asarray(vals.grad_log).reshape(pts.shape[0], -1)
            lap = np.asarray(vals.lap_over_psi) - (g * g).sum(axis=1)
            return np.asarray(vals.log_abs), g, lap

        return cls(fn, n, dd)

    def with_params(self, theta: Any) -> FixedFactor:
        return self

    def jets(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        b = x.shape[0]
        v, g, lap = self.fn(x.reshape(b, self.n_particles, self.particle_dim))
        return (
            np.asarray(v, dtype=np.float64).ravel(),
            np.asarray(g, dtype=np.float64).reshape(b, -1),
            np.asarray(lap, dtype=np.float64).ravel(),
        )

    def log_grad(self, x: np.ndarray) -> np.ndarray:
        return np.zeros((x.shape[0], 0))

    def jet_vjp(self, x: Any, s_v: Any, s_lap: Any, s_g: Any) -> np.ndarray:
        return np.zeros(0)


class ProductAnsatz(Ansatz):
    """``ψ = Π_k ψ_k``: ``v = Σ_k v_k``; the parameters are concatenated in
    factor order."""

    def __init__(self, factors: list[Ansatz]) -> None:
        flat: list[Ansatz] = []
        for f in factors:
            flat.extend(f.factors if isinstance(f, ProductAnsatz) else [f])
        _check(len(flat) > 0, "a product needs at least one factor", "E-MB-151")
        n, dd = flat[0].n_particles, flat[0].particle_dim
        for f in flat[1:]:
            if (f.n_particles, f.particle_dim) != (n, dd):
                raise _err("E-MB-151", "the factors have different particle layouts")
        self.factors = flat
        self.n_particles, self.particle_dim = n, dd

    @property
    def params(self) -> np.ndarray:  # type: ignore[override]
        return np.concatenate([f.params for f in self.factors]) if self.factors else np.zeros(0)

    def _split(self, theta: np.ndarray) -> list[np.ndarray]:
        out, k = [], 0
        for f in self.factors:
            m = f.n_params
            out.append(theta[k : k + m])
            k += m
        return out

    def with_params(self, theta: Any) -> ProductAnsatz:
        th = _f64(theta).ravel()
        return ProductAnsatz(
            [f.with_params(t) for f, t in zip(self.factors, self._split(th), strict=True)]
        )

    def jets(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        v, g, lap = self.factors[0].jets(x)
        v, g, lap = v.copy(), g.copy(), lap.copy()
        for f in self.factors[1:]:
            a, b, c = f.jets(x)
            v += a
            g += b
            lap += c
        return v, g, lap

    def log_grad(self, x: np.ndarray) -> np.ndarray:
        return np.concatenate([f.log_grad(x) for f in self.factors], axis=1)

    def jet_vjp(
        self, x: np.ndarray, s_v: np.ndarray, s_lap: np.ndarray, s_g: np.ndarray
    ) -> np.ndarray:
        return np.concatenate([f.jet_vjp(x, s_v, s_lap, s_g) for f in self.factors])


def _as_ansatz(obj: Any) -> Ansatz:
    if isinstance(obj, Ansatz):
        return obj
    if isinstance(obj, list | tuple):
        return ProductAnsatz([_as_ansatz(o) for o in obj])
    raise _err("E-MB-151", f"not a trial wavefunction: {type(obj).__name__}")


# ---------------------------------------------------------------------------
# Potential and local energy
# ---------------------------------------------------------------------------


class _Potential:
    """``V(x)`` of a many-body problem, compiled once."""

    def __init__(self, problem: Any) -> None:
        import alkahest as _ak

        mb = (getattr(problem, "spec", None) or {}).get("many_body")
        if mb is None:
            raise _err("E-MB-151", "the problem is not a fex.Problem.many_body problem")
        self.n, self.D = mb["n"], mb["D"]
        V = mb["potential"]
        if type(V).__name__ != "Expr":
            self.const = float(V)
            self.fn = None
        else:
            self.const = None
            self.fn = _ak.compile_expr(V, list(problem.x))
            self._ak = _ak

    def __call__(self, x: np.ndarray) -> np.ndarray:
        if self.fn is None:
            return np.full(x.shape[0], self.const)
        cols = [np.ascontiguousarray(x[:, i]) for i in range(x.shape[1])]
        return np.asarray(self._ak.numpy_eval(self.fn, *cols), dtype=np.float64).ravel()


def _potential_fn(potential: Any) -> Any:
    if potential is None:
        return lambda x: np.zeros(x.shape[0])
    if hasattr(potential, "spec"):
        return _Potential(potential)
    if callable(potential):
        return lambda x: np.asarray(potential(x), dtype=np.float64).ravel()
    c = float(potential)
    return lambda x: np.full(x.shape[0], c)


def local_energy(ansatz: Any, potential: Any, x: Any) -> np.ndarray:
    """``E_L = Hψ/ψ = −½(Δv + |∇v|²) + V`` at the points ``x`` (shape
    ``(B, N·D)``), for ``H = −½ΣΔ + V`` (unit masses, ``ħ = 1``).
    ``potential`` is a ``fex.Problem.many_body`` problem, a callable of the
    points, or a number."""
    ans = _as_ansatz(ansatz)
    x = _f64(x).reshape(-1, ans.dim)
    _, g, lap = ans.jets(x)
    return -0.5 * (lap + (g * g).sum(axis=1)) + _potential_fn(potential)(x)


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------


def reblock(series: Any) -> dict:
    """Blocking analysis of a correlated time series (Flyvbjerg & Petersen,
    J. Chem. Phys. 91, 461 (1989)).

    The series is halved repeatedly by averaging neighbouring pairs; at
    each level the naive standard error of the mean and its own error are
    recorded. Once the blocks are longer than the correlation time the
    error estimate plateaus; the level is chosen by the criterion of Lee,
    Booth, Thom & Alavi (Phys. Rev. E 83, 066706 (2011)): the smallest
    block size ``B`` with ``B³ > 2 n (σ_B/σ_0)⁴``. Returns ``{"mean",
    "error", "tau", "block_size", "n", "levels", "converged"}``, with
    ``tau = ½ (σ_B/σ_0)²`` the integrated autocorrelation time (in steps)
    — ``converged`` is ``False`` when no level met the criterion (too
    short a series), and ``error`` is then the largest estimate seen.
    Statistical; a one-sigma error bar."""
    y = _f64(series).ravel()
    n0 = y.shape[0]
    if n0 < 2:
        raise _err("E-MB-150", "a blocking analysis needs at least two samples")
    levels = []
    cur = y
    while cur.shape[0] >= 2:
        m = cur.shape[0]
        var = cur.var(ddof=1)
        se = math.sqrt(var / m)
        levels.append(
            {
                "block_size": n0 // m if m else n0,
                "n_blocks": m,
                "error": se,
                "error_error": se / math.sqrt(2 * (m - 1)),
            }
        )
        if m % 2:
            cur = cur[:-1]
        cur = 0.5 * (cur[0::2] + cur[1::2])
    se0 = levels[0]["error"]
    chosen = None
    for lv in levels:
        ratio = lv["error"] / se0 if se0 > 0 else 1.0
        if lv["block_size"] ** 3 > 2 * n0 * ratio**4:
            chosen = lv
            break
    converged = chosen is not None and chosen["n_blocks"] >= 4
    if chosen is None or not converged:
        cand = [lv for lv in levels if lv["n_blocks"] >= 4] or levels
        chosen = max(cand, key=lambda lv: lv["error"])
    ratio = chosen["error"] / se0 if se0 > 0 else 1.0
    return {
        "mean": float(y.mean()),
        "error": float(chosen["error"]),
        "tau": float(0.5 * ratio**2),
        "block_size": int(chosen["block_size"]),
        "n": int(n0),
        "levels": levels,
        "converged": bool(converged),
    }


@dataclass
class VMCEstimate:
    """A VMC energy estimate: **statistical**, not a bound or a proof.

    ``energy ± error`` is the mean local energy with a one-sigma,
    autocorrelation-aware error bar (:func:`reblock` over the walker-averaged
    series); ``variance`` is the sample variance of ``E_L`` (``0`` up to
    rounding when ``ψ`` is an eigenfunction — evidence, not proof).
    ``max_abs_dev`` is the largest ``|E_L − energy|`` seen (spikes at
    coalescence points show up here)."""

    energy: float
    error: float
    variance: float
    variance_error: float
    tau: float
    acceptance: float
    n_samples: int
    walkers: int
    step: float
    method: str
    max_abs_dev: float
    reblock_converged: bool
    seconds: float = 0.0
    status: str = STATUS

    def __str__(self) -> str:
        return (
            f"E = {self.energy:.6f} ± {self.error:.6f} (statistical, 1σ; Var E_L = "
            f"{self.variance:.3g}, τ = {self.tau:.2f}, acceptance {self.acceptance:.2f})"
        )

    def as_dict(self) -> dict:
        return dict(self.__dict__)


# ---------------------------------------------------------------------------
# Sampling
# ---------------------------------------------------------------------------


class Sampler:
    """Walkers sampling ``|ψ|²`` of an :class:`Ansatz`.

    ``method="metropolis"``: all-particle moves ``x′ = x + δ·η`` with
    ``η ~ N(0, I)`` and the Metropolis acceptance ``min(1, |ψ(x′)|²/|ψ(x)|²)``.
    ``method="langevin"``: ``x′ = x + τ V̄(x) + √τ η`` with the drift
    velocity ``V = ∇ log|ψ| = F/2`` (``F`` the quantum force ``∇ log|ψ|²``),
    capped per particle as ``V̄ = V (−1 + √(1 + 2|V|²τ))/(|V|²τ)``
    (Umrigar, Nightingale & Runge, J. Chem. Phys. 99, 2865 (1993)) so the
    drift stays bounded near nodes and coalescences, and the Metropolis–
    Hastings acceptance with the Gaussian proposal densities, so ``|ψ|²`` is
    sampled exactly in the limit of a long chain.

    The step (``δ``, or ``τ``) adapts during :meth:`burn` towards
    ``target_acceptance`` and stays fixed afterwards. A proposal where
    ``log|ψ|²`` is not finite (a node, a singular point) is rejected; the
    non-smooth points of ``|r_ij|`` leaves have measure zero and are never
    hit in floating point.
    """

    def __init__(
        self,
        ansatz: Any,
        walkers: int = 512,
        *,
        method: str = "metropolis",
        step: float | None = None,
        target_acceptance: float | None = None,
        x0: Any = None,
        init_scale: float = 1.0,
        rng: Any = None,
    ) -> None:
        self.ansatz = _as_ansatz(ansatz)
        _check(int(walkers) >= 1, "walkers must be a positive integer")
        _check(method in ("metropolis", "langevin"), f"unknown method {method!r}")
        self.method = method
        self.rng = rng if rng is not None else np.random.default_rng()
        self.target = (
            target_acceptance
            if target_acceptance is not None
            else (0.5 if method == "metropolis" else 0.7)
        )
        _check(0.0 < self.target < 1.0, "target_acceptance must lie in (0, 1)")
        d = self.ansatz.dim
        default = (
            0.5 / math.sqrt(max(1, self.ansatz.n_particles)) if method == "metropolis" else 0.05
        )
        self.step = float(step if step is not None else default)
        _check(self.step > 0, "step must be positive")
        if x0 is None:
            x0 = self.rng.normal(0.0, init_scale, size=(int(walkers), d))
        self.x = _f64(x0).reshape(-1, d).copy()
        self.n_walkers = self.x.shape[0]
        self._refresh()
        bad = ~np.isfinite(self.logp)
        tries = 0
        while bad.any() and tries < 50:
            self.x[bad] = self.rng.normal(0.0, init_scale, size=(int(bad.sum()), d))
            self._refresh()
            bad = ~np.isfinite(self.logp)
            tries += 1
        if bad.any():
            raise _err(
                "E-MB-152", "log|psi|^2 is not finite at the initial walkers (after 50 redraws)"
            )
        self.accepted = 0
        self.proposed = 0

    def _eval(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        v, g, lap = self.ansatz.jets(x)
        return 2.0 * v, g, lap, v

    def _refresh(self) -> None:
        self.logp, self.grad, self.lap, _ = self._eval(self.x)

    def set_ansatz(self, ansatz: Any) -> None:
        """Continue the chain with a new trial wavefunction (after a
        parameter update): the walkers are kept, their weights recomputed."""
        self.ansatz = _as_ansatz(ansatz)
        self._refresh()
        bad = ~np.isfinite(self.logp)
        if bad.any():
            good = np.flatnonzero(~bad)
            if good.size == 0:
                raise _err("E-MB-152", "log|psi|^2 is not finite at any walker")
            src = self.rng.choice(good, size=int(bad.sum()))
            self.x[bad] = self.x[src]
            self._refresh()

    def _capped_drift(self, g: np.ndarray, tau: float) -> np.ndarray:
        n, dd = self.ansatz.n_particles, self.ansatz.particle_dim
        gv = g.reshape(-1, n, dd)
        v2 = (gv * gv).sum(-1, keepdims=True)
        with np.errstate(all="ignore"):
            s = np.where(v2 * tau > 1e-12, (-1.0 + np.sqrt(1.0 + 2.0 * v2 * tau)) / (v2 * tau), 1.0)
        return (gv * s).reshape(g.shape)

    def step_once(self) -> float:
        """One move of every walker; returns the acceptance fraction."""
        x, rng, st = self.x, self.rng, self.step
        if self.method == "metropolis":
            xn = x + st * rng.normal(size=x.shape)
            lpn, gn, lapn, _ = self._eval(xn)
            with np.errstate(all="ignore"):
                log_a = lpn - self.logp
        else:
            dr = self._capped_drift(self.grad, st)
            xn = x + st * dr + math.sqrt(st) * rng.normal(size=x.shape)
            lpn, gn, lapn, _ = self._eval(xn)
            with np.errstate(all="ignore"):
                drn = self._capped_drift(gn, st)
                fwd = ((xn - x - st * dr) ** 2).sum(axis=1)
                bwd = ((x - xn - st * drn) ** 2).sum(axis=1)
                log_a = lpn - self.logp + (fwd - bwd) / (2.0 * st)
        ok = np.isfinite(lpn) & np.isfinite(log_a)
        if self.method == "langevin":
            ok &= np.isfinite(gn).all(axis=1)
        acc = ok & (np.log(rng.uniform(size=x.shape[0])) < np.where(ok, log_a, -np.inf))
        self.x[acc] = xn[acc]
        self.logp[acc] = lpn[acc]
        self.grad[acc] = gn[acc]
        self.lap[acc] = lapn[acc]
        k = int(acc.sum())
        self.accepted += k
        self.proposed += x.shape[0]
        return k / x.shape[0]

    def burn(self, n_steps: int, adapt: bool = True) -> float:
        """``n_steps`` moves; with ``adapt`` the step is tuned every 10 moves
        (``log step += (acceptance − target)``). Returns the last window's
        acceptance."""
        _check(int(n_steps) >= 0, "burn_in must be a non-negative integer")
        window = []
        last = float("nan")
        for _ in range(int(n_steps)):
            window.append(self.step_once())
            if adapt and len(window) == 10:
                a = float(np.mean(window))
                self.step *= math.exp(a - self.target)
                last, window = a, []
        if window:
            last = float(np.mean(window))
        if adapt and int(n_steps) >= 10 and last == 0.0:
            raise _err("E-MB-152", "no proposal was accepted during burn-in")
        return last

    def run(self, n_samples: int, thin: int = 1) -> tuple[np.ndarray, float]:
        """``n_samples`` recorded configurations per walker, ``thin`` moves
        apart, as an array ``(n_samples, walkers, N·D)``, and the acceptance
        over the run. The step is fixed."""
        _check(int(n_samples) >= 1 and int(thin) >= 1, "steps and thin must be positive integers")
        a0, p0 = self.accepted, self.proposed
        out = np.empty((int(n_samples), self.n_walkers, self.ansatz.dim))
        for s in range(int(n_samples)):
            for _ in range(int(thin)):
                self.step_once()
            out[s] = self.x
        acc = (self.accepted - a0) / max(1, self.proposed - p0)
        return out, acc


# ---------------------------------------------------------------------------
# Energy estimates
# ---------------------------------------------------------------------------


def _estimate_from(el: np.ndarray, acc: float, sampler: Sampler, seconds: float) -> VMCEstimate:
    """``el`` has shape ``(steps, walkers)``."""
    if not np.isfinite(el).all():
        raise _err(
            "E-MB-153",
            f"{int((~np.isfinite(el)).sum())} of {el.size} sampled local energies are not finite",
        )
    series = el.mean(axis=1)
    rb = reblock(series) if series.shape[0] >= 2 else None
    mean = float(el.mean())
    if rb is not None:
        err, tau, conv = rb["error"], rb["tau"], rb["converged"]
    else:
        err = float(el.std(ddof=1) / math.sqrt(el.size)) if el.size > 1 else math.inf
        tau, conv = 0.5, False
    dev2 = (el - mean) ** 2
    var = float(dev2.mean())
    # Error of the variance from the blocked series of squared deviations.
    if dev2.shape[0] >= 2:
        verr = reblock(dev2.mean(axis=1))["error"]
    else:
        verr = float(dev2.std() / math.sqrt(max(1, dev2.size)))
    return VMCEstimate(
        energy=mean,
        error=float(err),
        variance=var,
        variance_error=float(verr),
        tau=float(tau),
        acceptance=float(acc),
        n_samples=int(el.size),
        walkers=int(el.shape[1]),
        step=float(sampler.step),
        method=sampler.method,
        max_abs_dev=float(np.sqrt(dev2.max())),
        reblock_converged=bool(conv),
        seconds=seconds,
    )


def vmc_energy(
    ansatz: Any,
    potential: Any,
    *,
    walkers: int = 512,
    burn_in: int = 200,
    steps: int = 200,
    thin: int = 2,
    method: str = "metropolis",
    step: float | None = None,
    target_acceptance: float | None = None,
    sampler: Sampler | None = None,
    rng: Any = None,
    return_samples: bool = False,
) -> Any:
    """The VMC energy ``⟨E_L⟩_{|ψ|²}`` of a trial wavefunction, with a
    blocked one-sigma error bar: a :class:`VMCEstimate` (**statistical**).

    ``ansatz`` is an :class:`Ansatz` (or a list of factors);
    ``potential`` is the ``fex.Problem.many_body`` problem (or a callable of
    ``(B, N·D)`` points, or a number). ``walkers`` chains are burnt in for
    ``burn_in`` moves (adapting the step), then ``steps`` configurations
    per walker are recorded ``thin`` moves apart. Pass ``sampler`` to
    continue an existing chain. With ``return_samples`` returns
    ``(estimate, samples, local_energies)``."""
    t0 = time.perf_counter()
    ans = _as_ansatz(ansatz)
    vfn = _potential_fn(potential)
    if sampler is None:
        sampler = Sampler(
            ans, walkers, method=method, step=step, target_acceptance=target_acceptance, rng=rng
        )
    else:
        sampler.set_ansatz(ans)
    sampler.burn(burn_in)
    xs, acc = sampler.run(steps, thin)
    flat = xs.reshape(-1, ans.dim)
    el = local_energy(ans, vfn, flat).reshape(xs.shape[0], xs.shape[1])
    est = _estimate_from(el, acc, sampler, time.perf_counter() - t0)
    if return_samples:
        return est, xs, el
    return est


# ---------------------------------------------------------------------------
# Kato cusp conditions
# ---------------------------------------------------------------------------


def cusp_coefficient(
    kind: str,
    particle_dim: int = 3,
    *,
    same_spin: bool = False,
    charge: float = 1.0,
    Z: float = 1.0,
    mass: float = 1.0,
) -> Any:
    """The Kato cusp coefficient ``c`` in ``∂_r ⟨ψ⟩ = c ψ`` at a coalescence,
    i.e. ``ψ ≈ ψ(r=0)(1 + c r)`` after the spherical average (``D ≥ 2``).

    For ``H = −Σ ∇²/(2m) + Σ q_i q_j / r_ij`` the general form is
    ``c = 2 μ q₁q₂ / (2l + D − 1)`` with the reduced mass ``μ`` of the pair
    and ``l = 0`` for a non-vanishing ``ψ`` at the coalescence, ``l = 1`` at
    a node (equal spins):

    * ``kind="nucleus"`` (an electron, mass ``mass``, at a fixed nucleus of
      charge ``Z``): ``c = −2 Z m /(D − 1)``, i.e. ``−Z`` in 3D (Kato 1957);
    * ``kind="pair"`` (two electrons, ``μ = m/2``, interaction
      ``charge/r``): ``c = charge/(D − 1)`` for opposite spins (``½`` in
      3D, ``1`` in 2D) and ``charge/(D + 1)`` for equal spins (``¼`` in 3D,
      Pack & Byers Brown 1966; ``⅓`` in 2D).

    Sources: T. Kato, Commun. Pure Appl. Math. 10, 151 (1957); R. T. Pack
    and W. Byers Brown, J. Chem. Phys. 45, 556 (1966); X.-Y. Pan and V.
    Sahni, J. Chem. Phys. 119, 7083 (2003) (``D ≥ 2``, eq. 11). The
    coefficient is also the condition that the ``1/r`` term of the radial
    equation ``−(1/2μ)(R″ + (2l + D − 1)R′/r) + q₁q₂R/r = …`` cancel, which
    the test-suite checks symbolically. Exact rationals are returned for
    rational inputs."""
    from fractions import Fraction

    dd = int(particle_dim)
    if dd < 2:
        raise _err("E-MB-154", "the cusp conditions are for D >= 2")

    def q(v: float) -> Any:
        f = Fraction(v).limit_denominator(10**6)
        return f if float(f) == float(v) else float(v)

    if kind == "nucleus":
        return -2 * q(Z) * q(mass) / (dd - 1)
    if kind == "pair":
        mu = q(mass) / 2
        return 2 * mu * q(charge) / (dd + 1 if same_spin else dd - 1)
    raise _err("E-MB-154", f"unknown cusp kind {kind!r}; use 'pair' or 'nucleus'")


def _cusp_limit(v: Any, r: Any, pool: Any) -> Any:
    import alkahest as _ak

    dv = _ak.diff(v, r)
    dv = getattr(dv, "value", dv)
    try:
        lim = _ak.limit(dv, r, pool.integer(0), dir="+")
        return getattr(lim, "value", lim)
    except Exception:
        return None


def cusp_conditions(
    v: Any,
    coords: Any,
    particles: tuple[int, int],
    *,
    pairs: Any = "all",
    nuclei: Any = (),
    spins: Any = None,
    charge: float = 1.0,
) -> list[dict]:
    """Check the Kato cusp conditions of ``v = log ψ`` **exactly**.

    ``v`` is an expression in ``coords`` (``N·D`` symbols, particle-major),
    e.g. a :func:`~alkahest.fex.finalize_many_body` closed form. For each
    pair ``(i, j)`` the particles are placed at ``c ± (r/2) n`` (the centre
    ``c`` and every other coordinate stay symbolic, ``r > 0``), and the one-
    sided limit ``lim_{r→0⁺} ∂_r v`` is computed symbolically along two
    coordinate axes ``n`` and their opposites; the average over ``±n`` is the
    spherical average of the smooth part (whose first-order term is linear
    in ``n``). For each nucleus ``(position, Z)`` particle ``m`` is placed at
    ``position + r n``. The required value is :func:`cusp_coefficient`.

    Returns one record per condition: ``{"kind", "particles", "required",
    "actual", "status"}`` with ``status`` ``"satisfied"`` (the limit equals
    the coefficient: a symbolic identity for every position of the other
    particles), ``"violated"`` (a different exact limit, or a limit that
    depends on the direction) or ``"undecided"`` (the limit could not be
    computed). Float coefficients in ``v`` give float limits: then
    ``satisfied`` means agreement to 1e-12, and ``exact`` is ``False``.
    """
    import alkahest as _ak

    n, dd = (int(t) for t in particles)
    coords = list(coords)
    if dd < 2:
        raise _err("E-MB-154", "the cusp conditions are for D >= 2")
    if len(coords) != n * dd:
        raise _err("E-MB-154", f"coords must have N*D = {n * dd} symbols")
    if spins is not None and len(spins) != n:
        raise _err("E-MB-154", "spins needs one entry per particle")
    if pairs == "all":
        pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]
    pairs = [(int(i), int(j)) for i, j in pairs]
    for i, j in pairs:
        if not (0 <= i < j < n):
            raise _err("E-MB-154", f"bad pair {(i, j)}")
    pool = _ak._pool_of(*coords)
    r = pool.symbol("r_cusp", _ak.Domain.Positive)
    half = pool.integer(1) / pool.integer(2)
    # Two coordinate axes: each substituted distance stays a polynomial in
    # r under the square root, which simplifies to r for r > 0.
    dirs = [[1] + [0] * (dd - 1), [0] * (dd - 1) + [1]]

    def unit(dvec: list[int]) -> list[Any]:
        return [pool.integer(t) for t in dvec]

    def decide(vals: list[Any], req: Any) -> tuple[Any, str, bool]:
        if any(vv is None for vv in vals):
            return None, "undecided", False
        avgs = [_ak.simplify((vals[k] + vals[k + 1]) * half).value for k in range(0, len(vals), 2)]
        nums = [_number_or_none(a) for a in avgs]
        if any(x is None for x in nums):
            # Depends on the other coordinates: an exact zero test or nothing.
            diffs = [_number_or_none(_ak.simplify(a - _const(req, pool)).value) for a in avgs]
            if all(d is not None and d == 0 for d in diffs):
                return avgs[0], "satisfied", True
            return avgs[0], "undecided", False
        exact = all(isinstance(x, Fraction) for x in nums)
        if exact:
            if len(set(nums)) > 1:
                return avgs[0], "violated", True  # direction-dependent
            return avgs[0], ("satisfied" if nums[0] == Fraction(req) else "violated"), True
        f = [float(x) for x in nums]
        tol = 1e-12 * max(1.0, abs(float(req)))
        if max(f) - min(f) > tol:
            return avgs[0], "violated", False
        return avgs[0], ("satisfied" if abs(f[0] - float(req)) <= tol else "violated"), False

    out = []
    for i, j in pairs:
        same = spins is not None and spins[i] == spins[j]
        req = cusp_coefficient("pair", dd, same_spin=same, charge=charge)
        vals = []
        for dvec in dirs:
            u = unit(dvec)
            for sgn in (1, -1):
                sub = {}
                for a in range(dd):
                    xi, xj = coords[i * dd + a], coords[j * dd + a]
                    c = (xi + xj) * half
                    sub[xi] = c + sgn * r * u[a] * half
                    sub[xj] = c - sgn * r * u[a] * half
                w = _ak.simplify(_ak.subs(v, sub)).value
                vals.append(_cusp_limit(w, r, pool))
        actual, status, exact = decide(vals, req)
        out.append(
            {
                "kind": "pair",
                "particles": (i, j),
                "same_spin": bool(same),
                "required": req,
                "actual": actual,
                "status": status,
                "exact": exact,
            }
        )
    for pos, Z in nuclei:
        pos = list(pos)
        if len(pos) != dd:
            raise _err("E-MB-154", f"a nucleus position needs {dd} coordinates")
        req = cusp_coefficient("nucleus", dd, Z=Z)
        for m in range(n):
            vals = []
            for dvec in dirs:
                u = unit(dvec)
                for sgn in (1, -1):
                    sub = {
                        coords[m * dd + a]: _const(pos[a], pool) + sgn * r * u[a] for a in range(dd)
                    }
                    w = _ak.simplify(_ak.subs(v, sub)).value
                    vals.append(_cusp_limit(w, r, pool))
            actual, status, exact = decide(vals, req)
            out.append(
                {
                    "kind": "nucleus",
                    "particles": (m,),
                    "Z": Z,
                    "required": req,
                    "actual": actual,
                    "status": status,
                    "exact": exact,
                }
            )
    return out


def _const(c: Any, pool: Any) -> Any:
    from fractions import Fraction

    if type(c).__name__ == "Expr":
        return c
    if isinstance(c, Fraction):
        return pool.integer(c.numerator) / pool.integer(c.denominator)
    if isinstance(c, int):
        return pool.integer(c)
    f = Fraction(c).limit_denominator(10**6)
    if float(f) == float(c):
        return pool.integer(f.numerator) / pool.integer(f.denominator)
    return pool.float(float(c)) if hasattr(pool, "float") else pool.integer(0) + float(c)


def _number_or_none(e: Any) -> Any:
    """An exact ``Fraction`` for a rational constant, a ``float`` for another
    numeric constant, ``None`` for an expression with free symbols."""
    import alkahest as _ak

    txt = str(e).replace(" ", "")
    while txt.startswith("(") and txt.endswith(")"):
        txt = txt[1:-1]
    try:
        return Fraction(txt)
    except (ValueError, ZeroDivisionError):
        pass
    try:
        val = _ak.numpy_eval(_ak.compile_expr(e, []))
        val = float(np.asarray(val).ravel()[0])
        return val if math.isfinite(val) else None
    except Exception:
        return None


def _cusp_penalty_terms(
    ansatz: Ansatz,
    x: np.ndarray,
    cusps: list[tuple],
    h: float,
    rng: Any,
) -> tuple[np.ndarray, list[np.ndarray]]:
    """Per cusp: the mean directional derivative ``∂_r v`` at distance ``h``
    from coalescence (averaged over ``±n`` and the walkers) minus the
    required coefficient, and its parameter gradient."""
    n, dd = ansatz.n_particles, ansatz.particle_dim
    resid, grads = [], []
    for spec in cusps:
        kind = spec[0]
        b = x.shape[0]
        nvec = rng.normal(size=(b, dd))
        nvec /= np.linalg.norm(nvec, axis=1, keepdims=True)
        pts, seeds = [], []
        for sgn in (1.0, -1.0):
            y = x.reshape(b, n, dd).copy()
            s_g = np.zeros((b, n, dd))
            if kind == "pair":
                _, i, j, _req = spec
                c = 0.5 * (y[:, i] + y[:, j])
                y[:, i] = c + sgn * 0.5 * h * nvec
                y[:, j] = c - sgn * 0.5 * h * nvec
                s_g[:, i] = sgn * 0.5 * nvec
                s_g[:, j] = -sgn * 0.5 * nvec
            else:
                _, m, pos, _req = spec
                y[:, m] = np.asarray(pos)[None, :] + sgn * h * nvec
                s_g[:, m] = sgn * nvec
            pts.append(y.reshape(b, -1))
            seeds.append(s_g.reshape(b, -1))
        P = np.concatenate(pts)
        S = np.concatenate(seeds)
        _, g, _ = ansatz.jets(P)
        d = (g * S).sum(axis=1)
        w = 1.0 / P.shape[0]
        resid.append(float(d.mean()) - float(spec[-1]))
        grads.append(ansatz.jet_vjp(P, np.zeros(P.shape[0]), np.zeros(P.shape[0]), S * w))
    return np.asarray(resid), grads


# ---------------------------------------------------------------------------
# Optimisation
# ---------------------------------------------------------------------------


@dataclass
class VMCFit:
    """Outcome of :func:`vmc_optimize` / :func:`vmc_fit`.

    ``ansatz`` holds the optimised parameters; ``estimate`` is a final,
    independent VMC run (**statistical**, see :class:`VMCEstimate`);
    ``history`` has one record per iteration (energy, error, variance,
    gradient norm, cusp residuals). For :func:`vmc_fit`, ``e`` and ``theta``
    are the FEX candidate's opcodes and full parameter vector."""

    ansatz: Any
    estimate: VMCEstimate
    history: list[dict] = field(default_factory=list)
    e: list[int] | None = None
    theta: np.ndarray | None = None
    seconds: float = 0.0
    status: str = STATUS

    @property
    def energy(self) -> float:
        return self.estimate.energy

    @property
    def error(self) -> float:
        return self.estimate.error


def _parse_loss(loss: Any) -> float:
    """Weight of the variance in ``(1 − w)·E + w·Var``."""
    if loss == "energy":
        return 0.0
    if loss == "variance":
        return 1.0
    try:
        w = float(loss)
    except (TypeError, ValueError):
        raise _err("E-MB-150", f"unknown loss {loss!r}") from None
    _check(0.0 <= w <= 1.0, "a loss weight must lie in [0, 1]")
    return w


def vmc_gradient(
    ansatz: Ansatz, xs: np.ndarray, el: np.ndarray, weight: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The gradient of ``(1 − w)⟨E_L⟩ + w Var(E_L)`` on samples ``xs``
    ``(M, N·D)`` from ``|ψ|²`` with local energies ``el``, and ``O − Ō``
    (for stochastic reconfiguration) and ``Ō``.

    Energy: ``2⟨(E_L − Ē)(O − Ō)⟩``. Variance: ``2⟨(E_L − Ē) ∂E_L⟩ +
    2⟨((E_L − Ē)² − σ²)(O − Ō)⟩`` (the first term through the evaluator's
    vector–Jacobian product with seeds ``(0, −½, −∇v)`` weighted by
    ``2(E_L − Ē)/M``)."""
    m = xs.shape[0]
    jac = ansatz.log_grad(xs)
    Ob = jac.mean(axis=0)
    dO = jac - Ob
    de = el - el.mean()
    g = np.zeros(jac.shape[1])
    if weight < 1.0:
        g += (1.0 - weight) * 2.0 * (de @ dO) / m
    if weight > 0.0:
        _, gv, _ = ansatz.jets(xs)
        w = 2.0 * de / m
        g += weight * ansatz.jet_vjp(xs, np.zeros(m), -0.5 * w, -w[:, None] * gv)
        dev2 = de * de
        g += weight * 2.0 * ((dev2 - dev2.mean()) @ dO) / m
    return g, dO, Ob


def vmc_optimize(
    ansatz: Any,
    potential: Any,
    *,
    loss: Any = "energy",
    optimizer: str = "sr",
    iterations: int = 100,
    lr: float | None = None,
    sr_shift: float = 1e-3,
    max_step: float = 0.5,
    walkers: int = 512,
    burn_in: int = 100,
    steps: int = 20,
    thin: int = 2,
    reburn: int = 10,
    method: str = "metropolis",
    cusps: Any = None,
    cusp_weight: float = 10.0,
    cusp_h: float = 1e-3,
    final_steps: int = 200,
    rng: Any = None,
    callback: Any = None,
) -> VMCFit:
    """Optimise the parameters of a trial wavefunction by VMC.

    Each iteration samples ``|ψ_θ|²`` (``walkers`` chains, continued from
    the previous iteration and re-equilibrated for ``reburn`` moves; ``steps``
    recorded configurations ``thin`` moves apart), forms the gradient of
    ``loss`` (:func:`vmc_gradient`; ``"energy"``, ``"variance"`` or a
    variance weight ``w`` in ``(1 − w)E + w Var``) and takes a step:

    * ``optimizer="sr"`` — stochastic reconfiguration (Sorella, Phys. Rev.
      Lett. 80, 4558 (1998); Phys. Rev. B 64, 024512 (2001)):
      ``δθ = −lr (S + ε diag S + ε I)⁻¹ g`` with ``S = ⟨(O − Ō)(O − Ō)ᵀ⟩``,
      the natural gradient in the wavefunction metric (``lr`` default
      ``0.1``, ``ε = sr_shift``); the step is capped at ``max_step`` in norm;
    * ``"adam"`` (``lr`` default ``0.02``) or ``"sgd"`` (``0.01``).

    ``cusps`` adds a penalty ``cusp_weight · Σ (∂_r v − c)²`` on the
    directional derivative at distance ``cusp_h`` from each listed
    coalescence: entries ``("pair", i, j, c)`` or ``("nucleus", m,
    position, c)``, with ``c`` from :func:`cusp_coefficient` (useful for
    free FEX candidates; a :class:`PadeJastrow` with ``cusp=True``
    satisfies its pair cusps exactly). The penalty is evaluated on the
    walkers' other coordinates.

    A final run of ``final_steps`` gives :attr:`VMCFit.estimate`.
    Everything returned is **statistical**."""
    t0 = time.perf_counter()
    ans = _as_ansatz(ansatz)
    weight = _parse_loss(loss)
    _check(optimizer in ("sr", "adam", "sgd"), f"unknown optimiser {optimizer!r}")
    _check(int(iterations) >= 0, "iterations must be a non-negative integer")
    if lr is None:
        lr = {"sr": 0.1, "adam": 0.02, "sgd": 0.01}[optimizer]
    rng = rng if rng is not None else np.random.default_rng()
    vfn = _potential_fn(potential)
    sampler = Sampler(ans, walkers, method=method, rng=rng)
    sampler.burn(burn_in)
    theta = ans.params.copy()
    m1 = np.zeros_like(theta)
    m2 = np.zeros_like(theta)
    history: list[dict] = []
    cusps = list(cusps or [])
    for it in range(int(iterations)):
        if theta.size == 0:
            break
        if it:
            sampler.set_ansatz(ans)
            sampler.burn(reburn, adapt=True)
        xs, acc = sampler.run(steps, thin)
        flat = xs.reshape(-1, ans.dim)
        el = local_energy(ans, vfn, flat)
        if not np.isfinite(el).all():
            raise _err(
                "E-MB-153",
                f"{int((~np.isfinite(el)).sum())} of {el.size} local energies are not finite "
                f"at iteration {it}",
            )
        g, dO, _ = vmc_gradient(ans, flat, el, weight)
        cres = None
        if cusps:
            cres, cgr = _cusp_penalty_terms(ans, sampler.x, cusps, cusp_h, rng)
            for rk, gk in zip(cres, cgr, strict=True):
                g = g + cusp_weight * 2.0 * rk * gk
        if not np.isfinite(g).all():
            raise _err("E-MB-155", f"non-finite gradient at iteration {it}")
        if optimizer == "sr":
            S = dO.T @ dO / dO.shape[0]
            A = S + sr_shift * np.diag(np.diag(S)) + sr_shift * np.eye(S.shape[0])
            try:
                step = -lr * np.linalg.solve(A, g)
            except np.linalg.LinAlgError:
                raise _err("E-MB-155", "the SR system is singular") from None
        elif optimizer == "adam":
            m1 = 0.9 * m1 + 0.1 * g
            m2 = 0.999 * m2 + 0.001 * g * g
            mh = m1 / (1 - 0.9 ** (it + 1))
            vh = m2 / (1 - 0.999 ** (it + 1))
            step = -lr * mh / (np.sqrt(vh) + 1e-8)
        else:
            step = -lr * g
        nrm = float(np.linalg.norm(step))
        if nrm > max_step:
            step *= max_step / nrm
        if not np.isfinite(step).all():
            raise _err("E-MB-155", f"non-finite step at iteration {it}")
        rec = {
            "iteration": it,
            "energy": float(el.mean()),
            "error": float(el.reshape(xs.shape[0], -1).mean(axis=1).std(ddof=1))
            / math.sqrt(max(1, xs.shape[0] - 1)),
            "variance": float(el.var()),
            "grad_norm": float(np.linalg.norm(g)),
            "acceptance": float(acc),
            "theta": theta.copy(),
        }
        if cres is not None:
            rec["cusp_residuals"] = cres.tolist()
        history.append(rec)
        if callback is not None:
            callback(rec)
        theta = theta + step
        ans = ans.with_params(theta)
    sampler.set_ansatz(ans)
    est = vmc_energy(
        ans, vfn, sampler=sampler, burn_in=max(reburn, 20), steps=final_steps, thin=thin
    )
    return VMCFit(ans, est, history, seconds=time.perf_counter() - t0)


def vmc_fit(
    template: Any,
    problem: Any,
    e: Any,
    theta: Any = None,
    *,
    factors: Any = (),
    fixed: Any = None,
    rng: Any = None,
    **kw: Any,
) -> VMCFit:
    """VMC optimisation of one FEX skeleton: the candidate ``(template, e,
    theta)`` (``v = log ψ`` for the default log form) times optional extra
    ``factors`` (e.g. a cusp-fixed :class:`PadeJastrow` or a Slater
    :class:`FixedFactor`), against the Hamiltonian of ``problem`` (a
    ``fex.Problem.many_body``). Keyword arguments go to
    :func:`vmc_optimize`. ``fixed`` pins template parameters (see
    :class:`FexAnsatz`). The result's ``e`` / ``theta`` are the candidate's
    opcodes and full parameter vector (pass them to
    ``fex.finalize_many_body`` to snap and prove — VMC itself proves
    nothing)."""
    rng = rng if rng is not None else np.random.default_rng()
    if theta is None:
        theta = template.init_params(1, rng)[0]
    fa = FexAnsatz(template, e, theta, problem, fixed=fixed)
    ans = ProductAnsatz([fa, *factors]) if factors else fa
    out = vmc_optimize(ans, problem, rng=rng, **kw)
    best = out.ansatz.factors[0] if isinstance(out.ansatz, ProductAnsatz) else out.ansatz
    out.e = list(best.e)
    out.theta = best.full_theta.copy()
    return out


# ---------------------------------------------------------------------------
# Search
# ---------------------------------------------------------------------------


def _unary_children(shape: str) -> dict[int, int]:
    """``{unary slot: child slot}`` for the children that are leaves, from a
    canonical shape string (slots numbered in order: left subtree, node,
    right subtree; a unary node's child is its left subtree)."""
    pos = 0
    counter = 0
    out: dict[int, int] = {}

    def node() -> tuple[int, bool]:
        nonlocal pos, counter
        if shape.startswith("U(", pos):
            pos += 2
            child, leaf = node()
            pos += 1  # ')'
            me = counter
            counter += 1
            if leaf:
                out[me] = child
            return me, False
        if shape.startswith("B(", pos):
            pos += 2
            node()
            pos += 1  # ','
            me = counter
            counter += 1
            node()
            pos += 1  # ')'
            return me, False
        end = pos
        while end < len(shape) and shape[end] not in ",)":
            end += 1
        pos = end
        me = counter
        counter += 1
        return me, True

    node()
    return out


def gauge_fix(template: Any, e: Any, theta: Any) -> np.ndarray:
    """Remove the scale redundancy ``log(α s + β) = log|β| + log(1 + (α/β) s)``
    of ``log`` slots over a leaf ``s``: the leaf's ``(α, β)`` are divided by
    ``β`` and ``μ log|β|`` moves into the outer shift (``μ`` the log slot's
    weight). The function is unchanged; its parameters become the ones a
    rational snap can recognise (e.g. Hooke's ``log(1 + r/2)``)."""
    th = _f64(theta).ravel().copy()
    e = [int(v) for v in e]
    offs = template.param_offsets
    kinds = template.slot_kinds
    for u, c in _unary_children(template.shape).items():
        if template.unary[e[u]] != "log" or kinds[c] != "leaf":
            continue
        if template.leaf_kinds[c] == "L":
            continue
        a0 = offs[c]
        alpha, beta = th[a0], th[a0 + 1]
        if beta == 0.0 or not math.isfinite(beta):
            continue
        mu = th[offs[u]]
        th[a0], th[a0 + 1] = alpha / beta, 1.0
        th[offs[u] + 1] += mu * math.log(abs(beta))
    return th


def _choose(cands: list[dict]) -> dict:
    """The lowest VMC energy; among the candidates within two combined
    standard errors of it, the one with the smallest variance of ``E_L``
    (the zero-variance principle: an eigenfunction has a constant local
    energy)."""
    top = min(cands, key=lambda c: c["vmc"].energy)
    tied = [
        c
        for c in cands
        if c["vmc"].energy - top["vmc"].energy <= 2.0 * math.hypot(c["vmc"].error, top["vmc"].error)
    ]
    return min(tied, key=lambda c: c["vmc"].variance)


def vmc_search(
    template: Any,
    problem: Any,
    points: Any = None,
    *,
    skeletons: Any = None,
    rounds: int = 3,
    restarts: int = 8,
    top_k: int = 4,
    walkers: int = 256,
    burn_in: int = 100,
    steps: int = 100,
    thin: int = 2,
    method: str = "metropolis",
    refine: int = 0,
    refine_loss: Any = "energy",
    max_skeletons: int = 5000,
    max_param: float = 1e4,
    exact_loss: float = 1e-20,
    rng: Any = None,
) -> Any:
    """FEX search scored by VMC.

    Round 0 fits every candidate skeleton (``skeletons``, default: the
    template's canonical skeletons, at most ``max_skeletons``) to the
    centred log-form loss — the variance of ``E_L`` — on ``points``
    (default: Gaussian configurations) with Levenberg–Marquardt, from
    ``restarts`` random starts each. The ``top_k`` by loss are then scored
    by a VMC energy run (``walkers`` × ``steps``). Every following round
    redraws the collocation points from ``|ψ|²`` of the best candidate so
    far (the fixed-sample variance minimisation of Umrigar, Wilson &
    Wilkins, Phys. Rev. Lett. 60, 1719 (1988), resampled each round),
    refits, and rescores. Candidates for which ``e^v`` does not look like a
    bound state (``fex._fex_many_body.physical_check``: growing at infinity
    or singular at a coalescence — exact solutions of the log-form equation
    that are not normalisable) are never scored. Candidates are ranked by VMC energy (lower is
    better: the variational principle) with ties inside the error bars
    broken by the variance of ``E_L``. ``refine > 0`` runs
    :func:`vmc_fit` for that many SR iterations on the winner.

    Returns a :class:`~alkahest.fex.SearchResult` (``e``, ``theta``,
    ``loss`` on the last points, ``points`` = the last ``|ψ|²`` samples)
    with ``vmc`` = the winner's :class:`VMCEstimate` and ``ranking`` = the
    scored candidates. The estimates are **statistical**; pass the result to
    ``fex.finalize_many_body`` to snap and prove a closed form exactly."""
    from . import fex as _fex
    from ._fex_many_body import physical_check, select_physical

    t0 = time.perf_counter()
    rng = rng if rng is not None else np.random.default_rng()
    mb = (getattr(problem, "spec", None) or {}).get("many_body")
    if mb is None:
        raise _err("E-MB-151", "the problem is not a fex.Problem.many_body problem")
    _check(
        int(rounds) >= 1 and int(restarts) >= 1 and int(top_k) >= 1,
        "rounds, restarts and top_k must be positive",
    )
    n, dd = mb["n"], mb["D"]
    if skeletons is None:
        skeletons = [sk for _k, sk in template.canonical_skeletons(max_skeletons)]
    sks = np.asarray(skeletons, dtype=np.int64).reshape(-1, template.n_slots)
    if points is None:
        points = _fex.sample_particles(400, n, dd, min_distance=0.05, rng=rng)
    pts = _f64(points)
    vfn = _Potential(problem)
    ranking: list[dict] = []
    best: dict | None = None
    starts: dict[int, np.ndarray] = {}
    for rnd in range(int(rounds)):
        ev = _fex.Evaluator(template, problem, pts)
        es = np.repeat(sks, restarts, axis=0)
        # Mixed start scales: LM from N(0, 0.1²) misses some exact fits
        # (e.g. Hooke's log(1 + r/2)) that wider starts reach.
        scales = np.resize([0.1, 0.5, 0.1, 1.0], len(es))
        th0 = template.init_params(len(es), rng) * (scales / 0.1)[:, None]
        for k in range(len(sks)):
            if k in starts:
                th0[k * restarts] = starts[k]
        fits = ev.fit(es, th0, method="lm", max_iter=100)
        per: dict[int, Any] = {}
        for idx, f in enumerate(fits):
            k = idx // restarts
            if not math.isfinite(f.loss) or np.max(np.abs(f.theta)) > max_param:
                continue
            if k not in per or f.loss < per[k].loss:
                per[k] = f
        order = sorted(per, key=lambda k: per[k].loss)
        scored = []
        for k in order:
            if len(scored) >= int(top_k):
                break
            f = per[k]
            # The log-form equation is also solved by growing and singular
            # e^v (Calogero-Moser with lambda -> 1 - lambda, sign-flipped
            # oscillator modes); |psi|^2 is then not a density and a VMC
            # "energy" means nothing. An exact but unphysical fit is refitted
            # from sign-flipped starts; anything still unphysical is dropped.
            if not physical_check(ev, f.e, f.theta, pts)["physical"]:
                if not f.loss <= exact_loss:
                    continue
                sel = select_physical(ev, f.e, f.theta, target_loss=exact_loss, rng=rng)
                if not sel["physical"]:
                    continue
                f = _fex.FitResult(list(f.e), np.asarray(sel["theta"]), float(sel["loss"]))
            try:
                fa = FexAnsatz(template, f.e, f.theta, problem, pin_redundant=False, _evaluator=ev)
                est = vmc_energy(
                    fa,
                    vfn,
                    walkers=walkers,
                    burn_in=burn_in,
                    steps=steps,
                    thin=thin,
                    method=method,
                    rng=rng,
                )
            except Exception as exc:  # unnormalisable / singular candidate: drop it
                if getattr(exc, "code", "").startswith("E-MB-15"):
                    continue
                raise
            if not (math.isfinite(est.energy) and math.isfinite(est.error)):
                continue
            scored.append(
                {
                    "round": rnd,
                    "e": list(f.e),
                    "theta": np.asarray(f.theta),
                    "loss": float(f.loss),
                    "key": template.canonical_key(f.e),
                    "vmc": est,
                }
            )
            starts[k] = np.asarray(f.theta)
        ranking.extend(scored)
        if ranking:
            best = _choose(ranking)
        if best is None:
            break
        # Redraw collocation points from |ψ|² of the best candidate.
        fa = FexAnsatz(template, best["e"], best["theta"], problem, pin_redundant=False)
        smp = Sampler(fa, max(64, len(pts) // 4), method=method, rng=rng)
        smp.burn(burn_in)
        xs, _ = smp.run(max(1, len(pts) // smp.n_walkers), thin=5)
        pts = xs.reshape(-1, fa.dim)[: len(pts)]
    res = _fex.SearchResult.__new__(_fex.SearchResult)
    if best is None:
        res.e, res.theta, res.loss = None, None, math.inf
        res.vmc = None
    else:
        if refine:
            fit = vmc_fit(
                template,
                problem,
                best["e"],
                best["theta"],
                iterations=int(refine),
                loss=refine_loss,
                walkers=walkers,
                steps=max(10, steps // 5),
                method=method,
                rng=rng,
                fixed=None,
            )
            if fit.estimate.energy <= best["vmc"].energy + 2 * math.hypot(
                fit.estimate.error, best["vmc"].error
            ):
                best = {**best, "theta": fit.theta, "vmc": fit.estimate, "refined": True}
        ev = _fex.Evaluator(template, problem, pts)
        res.e = [int(v) for v in best["e"]]
        res.theta = gauge_fix(template, res.e, best["theta"])
        res.loss = float(ev.loss(res.e, res.theta))
        res.vmc = best["vmc"]
    res.ranking = ranking
    res.template = template
    res.points = pts
    res.seconds = time.perf_counter() - t0
    res.status = STATUS
    return res
