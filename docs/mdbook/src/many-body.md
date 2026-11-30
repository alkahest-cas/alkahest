# Many-body systems: proofs for every particle number N

> **Experimental.** Everything on this page lives in `alkahest.experimental`
> and may change between minor releases.

[FEX](./fex.md) proves a closed form for every dimension `d` by writing it with
`Sum(φ(Indexed(x, i)), i, 1, d)`. This page carries that idea to many-body
quantum mechanics. The structure here is pair sums
`Σ_{1≤i<j≤N} φ(x_i, x_j)` and Jastrow products `∏_{i<j} J(x_i, x_j)`, and
an eigenvalue equation `Hψ = Eψ` is **proved for every particle number `N`**,
not checked at a few.

## Representation

A particle coordinate is an indexed symbol. `Indexed(x, i)` is used for one
coordinate per particle, and `Indexed(x, i, c)` with `c = 1 … D` for
`D`-dimensional particles; `particle(x, i, c)` builds either. Sums use the
existing `Sum` head. Products use the reserved head `Product(body, k, lo,
hi)`, which `Prod` builds; it is a binder like `Sum`, so `subs` never reaches
the bound index. An unordered pair sum is a nested sum with a dependent bound:

```python
import alkahest as ak
import alkahest.experimental as akx

p = ak.ExprPool()
x, N = p.symbol("x"), p.symbol("N")
i, j, m = p.symbol("i"), p.symbol("j"), p.symbol("m")
lam, om = p.symbol("lambda"), p.symbol("omega")
xi, xj = akx.particle(x, i), akx.particle(x, j)

print(akx.pair_sum((xi - xj) ** -2, i, j, N))
# → Sum(Sum((Indexed(x, i) + (Indexed(x, j) * -1))^-2, j, (i + 1), N), i, 1, N)
jastrow = akx.pair_product(ak.abs(xi - xj) ** lam, i, j, N)

# With N fixed, expand_finite writes the sum out (dependent bounds included).
print(akx.expand_finite(ak.subs(akx.pair_sum(p.integer(1), i, j, N), {N: p.integer(4)})))  # → 6
```

## Calculus with a symbolic particle label

`many_body_diff` differentiates by `x_m` for a **symbolic** `m`. Every
`Σ_j` meets `x_m` once, which is the Kronecker-delta collapse:

```text
∂/∂x_m Σ_{i<j} φ(x_i − x_j) = Σ_{j≠m} φ'(x_m − x_j)
```

The result is written as `Σ_{j=1}^{m−1} + Σ_{j=m+1}^{N}`. Both halves are
read back as one sum over `j ≠ m`, so results can be fed into the other
functions.

```python
u = akx.pair_sum((xi - xj) ** 2, i, j, N)
d = akx.many_body_diff(u, x, N, m)
body = 2 * (akx.particle(x, m) - xj)
expect = akx.Sum(body, j, 1, m - 1) + akx.Sum(body, j, m + 1, N)
print(akx.many_body_is_zero(d - expect, x, N)["proved"])      # → True

# The many-body Laplacian Σ_m Δ_m: four per pair.
print(ak.simplify(akx.many_body_laplacian(u, x, N) - 2 * N * (N - 1)).value)  # → 0
```

`local_laplacian(ψ, x, N)` returns `Σ_m Δ_m ψ / ψ` for a wavefunction in
product form. That covers Jastrow products, exponentials of pair sums and
products of one-body orbitals. It is computed as `Σ_m (Δ_m U + |∇_m U|²)`,
with `U = log ψ`.

## How identities are decided

Every expression is converted to a *body form*. That is a combination of
sums over ordered tuples of pairwise distinct particle labels, each of which
may avoid some *marked* labels such as the `m` above:

```text
Σ_{(i₁,…,i_k) distinct, all ≠ m}  f(x_m; x_{i₁}, …, x_{i_k})
```

On body forms the operations of symbolic-`N` calculus are exact:

* **Differentiation** by `x_m` splits each slot into "equal to `m`" and
  "not equal to `m`".
* **A product** of two sums is a sum over the partial matchings of their
  slots. For example, `(Σ_{j≠m} f)² = Σ_{j≠m} f² + Σ_{j≠l≠m} f f`; the second
  sum is where the three-body terms of a Jastrow Laplacian come from.
* **A slot the summand ignores** becomes a factor `N − (number of labels it
  must avoid)`.
* **Each summand** is symmetrised over its dummy indices, which relabels
  them, and put in a rational normal form.

An identity is **proved for all `N`** when every symmetrised summand is
proved identically zero. Trigonometric summands are first rewritten with the
exact substitution `t = tan(κy/2)`, which makes `sin`, `cot` and `csc²` of
coordinate differences rational. An example is the `1/sin²` interaction of
a particle ring.

That condition is sufficient, but it is not claimed to be necessary. So a
normal form that is not zero is reported as `"unknown"`, never as a
refutation.

The three-body identity behind Calogero's solution is decided this way. The
cyclic sum `Σ 1/((x_i−x_j)(x_i−x_k))` vanishes, so

```python
f = (akx.particle(x, m) - xj) ** -1
inner = akx.Sum(f, j, 1, m - 1) + akx.Sum(f, j, m + 1, N)       # Σ_{j≠m}
lhs = akx.Sum(inner ** 2, m, 1, N)
rhs = 2 * akx.pair_sum((xi - xj) ** -2, i, j, N)
print(akx.many_body_is_zero(lhs - rhs, x, N))
# → {'status': 'proved_zero', 'method': 'body_normal_form', 'proved': True}
```

## Verifying `Hψ = Eψ` for every N

`verify_many_body(ψ, V, E, x, N)` checks `H = −½ Σ_m Δ_m + V`, where `V` is
any closed symbolic-`N` expression (one-body sums, pair sums) and `E` may
depend on `N` and on parameters. Pass `kinetic=` for another coefficient,
`dim=` for `D`-dimensional particles and `concrete=` to choose the
cross-check particle numbers.

The status values are:

* `"exactly_verified"`: the residual `Hψ/ψ − E` is a symbolic identity for
  every `N`.
* `"refuted"`: the independent exact check at a concrete `N` proved the
  residual non-zero. This is the only way a refutation is reported.
* `"unverified"`: neither of the above.

**Calogero–Moser** (harmonic confinement, `g = λ(λ − 1)`):

```python
psi = jastrow * ak.exp(-om * akx.Sum(xi ** 2, i, 1, N) / 2)
V = om ** 2 / 2 * akx.Sum(xi ** 2, i, 1, N) + lam * (lam - 1) * akx.pair_sum(
    (xi - xj) ** -2, i, j, N
)
E0 = om * N / 2 + om * lam * N * (N - 1) / 2
r = akx.verify_many_body(psi, V, E0, x, N, concrete=(2, 3, 4))
print(r["status"], [(c["n"], c["status"]) for c in r["concrete"]])
# → exactly_verified [(2, 'proved_zero'), (3, 'proved_zero'), (4, 'proved_zero')]

# Negative controls: a wrong energy, and a wrong Jastrow exponent.
print(akx.verify_many_body(psi, V, E0 + om, x, N, concrete=(2,))["status"])  # → refuted
bad = akx.pair_product(ak.abs(xi - xj) ** (lam + 1), i, j, N) * ak.exp(
    -om * akx.Sum(xi ** 2, i, 1, N) / 2
)
print(akx.verify_many_body(bad, V, E0, x, N, concrete=(2,))["status"])     # → refuted
```

**Calogero–Sutherland** (`N` particles on a ring of length `L`):

```python
L = p.symbol("L")
kappa = p.pi() / L
sn = ak.sin(kappa * (xi - xj))
psi_ring = akx.pair_product(ak.abs(sn) ** lam, i, j, N)
V_ring = lam * (lam - 1) * kappa ** 2 * akx.pair_sum(sn ** -2, i, j, N)
E_ring = kappa ** 2 * lam ** 2 * N * (N ** 2 - 1) / 6
print(akx.verify_many_body(psi_ring, V_ring, E_ring, x, N, concrete=(2, 3))["status"])
# → exactly_verified
```

Here the three-body term is not zero. It is the constant
`Σ_cyc cot(a−b) cot(a−c) = −1`, which contributes `−λ²κ² N(N−1)(N−2)/6` to
`ΣΔψ/ψ`, and the half-angle normal form finds it.

**N coupled oscillators** (Moshinsky's model, in `D = 3`). The confinement
is `ω` and the harmonic pair coupling is `k = (Ω² − ω²)/N`. The normal
modes are the centre of mass at `ω` and `N − 1` relative modes at `Ω`:

```python
Om = p.symbol("Omega")
P = akx.ParticleSystem(x, N, dim=3)
n2 = lambda a: sum(P.coord(a, c) ** 2 for c in (1, 2, 3))
r2 = lambda a, b: sum((P.coord(a, c) - P.coord(b, c)) ** 2 for c in (1, 2, 3))
psi3 = ak.exp(-om / 2 * akx.Sum(n2(i), i, 1, N)
              - (Om - om) / (2 * N) * akx.pair_sum(r2(i, j), i, j, N))
V3 = om ** 2 / 2 * akx.Sum(n2(i), i, 1, N) + (Om ** 2 - om ** 2) / (2 * N) * akx.pair_sum(
    r2(i, j), i, j, N
)
E3 = 3 * (om / 2 + (N - 1) * Om / 2)
print(P.verify(psi3, V3, E3, concrete=(2,))["status"])     # → exactly_verified
```

## Domain and soundness

* `ψ` enters only through `U = log ψ`. For a **real** `u`, the functions
  `log |u|` and `log u` differ by a locally constant `iπ`, so they have the
  same derivatives wherever `u ≠ 0`. A `|·|` whose argument may be complex is
  refused (`E-MB-006`), and coordinates are real. Every result therefore
  holds **away from coincident points and from the zeros and singularities
  of `ψ`**, where `Hψ/ψ` is defined. In one dimension, for a Jastrow product
  `∏|x_i − x_j|^λ`, that means each ordered sector
  `x_{σ(1)} < … < x_{σ(N)}`. The verification dict states this under
  `domain`. Non-smooth heads (`floor`, `sign`, `Piecewise`, …) are refused
  (`E-MB-003`), since their derivatives would hold only off a set that is not
  reported. Behaviour at the
  coincidence hyperplanes (boundary conditions, self-adjointness for small
  `λ`) is not checked.
* The concrete check `verify_many_body_concrete(ψ, V, E, x, N, n)` is
  independent of the body-form algebra. It expands every sum and product at
  `N = n`, forms `Hψ/ψ − E` explicitly in the `n·D` coordinates and
  zero-tests it. `proved_nonzero` there is an exact counterexample. The test
  suite also evaluates `Hψ − Eψ` in floating point from `ψ` itself, with
  `|·|` kept and finite differences, at `N = 2 … 5`.
* **Scope.** These restrictions apply:
  * Particle sums run from `1` to `N`, or form an ordered chain `i < j`
    (`< l`).
  * A chain summand must be exchange-symmetric. For a Jastrow factor, only
    the gradient of its logarithm needs to be symmetric.
  * Free particle labels are taken to be pairwise distinct.
  * Functions other than `+`, `·` and positive integer powers may not be
    applied to a symbolic-`N` sum.
  * At most six distinct slots are allowed per term.

  Anything outside this raises `PairSumError` (`E-MB-001 … E-MB-010`)
  instead of being approximated.

```python
try:
    akx.many_body_simplify(akx.pair_sum(xj - xi, i, j, N), x, N)
except akx.PairSumError as e:
    print(e.code)          # → E-MB-004   (not a sum over unordered pairs)
```

## References

* F. Calogero, *Solution of the one-dimensional N-body problems with
  quadratic and/or inversely quadratic pair potentials*, J. Math. Phys. 12,
  419 (1971). This is the harmonic Calogero–Moser model and its ground state.
* B. Sutherland, *Exact results for a quantum many-body problem in one
  dimension*, Phys. Rev. A 4, 2019 (1971). This is the `1/sin²` ring.
* J. Moser, *Three integrable Hamiltonian systems connected with isospectral
  deformations*, Adv. Math. 16, 197 (1975).
* M. Moshinsky, *How good is the Hartree–Fock approximation*, Am. J. Phys.
  36, 52 (1968). This is the harmonically interacting model, solved by normal
  modes.

The ground-state energies above were re-derived independently: by hand
through the local energy, by the symbolic-`N` proof on this page, and by the
exact concrete-`N` check.
