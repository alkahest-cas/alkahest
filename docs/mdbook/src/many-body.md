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

The concrete check (`verify_many_body_concrete`) expands the residual at the
given `N`. When that is too large to decide with a parameter left symbolic
(Calogero–Sutherland at `N = 5` with symbolic `λ`), a parameter that enters
the residual polynomially, with degree at most `d` read from its structure,
is replaced by `0, 1, …, d` and each value decided exactly: a polynomial of
degree `≤ d` that vanishes at `d + 1` points is zero, and one non-zero value
refutes it (`method == "parameter_interpolation"`).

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

**Every dimension `D` at once.** Pass a symbol as `dim=`. Coordinates are
then `Indexed(x, i, c)` inside component sums `Sum(q, c, 1, D)` whose summand
`q` is a homogeneous quadratic in the components, so that `ψ` and `V` see the
particles only through `|x_i|²`, `x_i·x_j` and `|x_i − x_j|²` (anything else
is refused with `E-MB-003`). The result is proved for every `N` **and every
`D`** from exact symbolic-`N` proofs at a few concrete dimensions:

1. by the chain rule in the Gram invariants, `Hψ/ψ − E` is a polynomial in
   `D` of degree at most `p = max(1 + deg_D c, deg_D V, deg_D E)` (only
   `Δ_m|x_m|² = Δ_m|x_m − x_j|² = 2D` brings in `D`; `V`, `E` and the kinetic
   coefficient must be polynomials in `D`, which is checked);
2. the body-form proof shows every group summand — a function of at most
   `k = max(2b_ψ − 1, b_V)` particles, `b` the body orders — is zero;
3. in `D ≥ k` those particles' Gram matrix takes every positive-definite
   value, so a group that vanishes there vanishes on the whole invariant
   domain;
4. proofs at the `p + 1` dimensions `D = k, …, k + p` make each group's
   polynomial in `D` vanish identically.

```python
D, c = p.symbol("D"), p.symbol("c")
co = lambda a: akx.particle(x, a, c)
n2D = lambda a: akx.Sum(co(a) ** 2, c, 1, D)
r2D = lambda a, b: akx.Sum((co(a) - co(b)) ** 2, c, 1, D)
psiD = ak.exp(-om / 2 * akx.Sum(n2D(i), i, 1, N)
              - (Om - om) / (2 * N) * akx.pair_sum(r2D(i, j), i, j, N))
VD = om ** 2 / 2 * akx.Sum(n2D(i), i, 1, N) + (Om ** 2 - om ** 2) / (2 * N) * akx.pair_sum(
    r2D(i, j), i, j, N
)
rD = akx.verify_many_body(psiD, VD, D * (om / 2 + (N - 1) * Om / 2), x, N, dim=D, concrete=(2,))
print(rD["status"], rD["dims"])                # → exactly_verified [3, 4]
```

The test suite also proves the `D`-dimensional Calogero-type model
`ψ = ∏ r_ij^λ e^{−ωΣ|x|²/2}` with
`V = ω²/2 Σ|x|² + λ(λ + D − 2) Σ r_ij⁻² + (λ²/2) Σ_{m≠j≠k} (x_m−x_j)·(x_m−x_k)/(r_mj² r_mk²)`,
`E = ωDN/2 + λωN(N−1)/2` (the three-body term vanishes in `D = 1`, giving
Calogero–Moser), for every `N` and `D`.

**Conditions at coincidences and at the boundary.** The result's
`conditions` (for a concrete `dim`) lists them as items instead of assuming
them:

* `coincidence` (one dimension): for each Jastrow factor `|g(x_i − x_j)|^λ`
  with `g = 0` at coincidence, the order `m` to which `g` vanishes (first
  derivative proved non-zero) and the exponent `mλ`. `proved` only for a
  rational `mλ > 1` when this is the only pair factor and the other factors
  of `ψ` are exponentials of polynomials (`ψ` is `C¹` there and `ψ''`
  integrable, so `Hψ = Eψ` holds as a distributional identity on all of
  `R^N`); `assumed` with the condition stated for a symbolic `λ` or other
  factors; `sectors_only` for `0 < mλ ≤ 1`, a negative exponent, or a base
  without `|·|` under a non-integer power (not real across the
  coincidence); `not_analysed` when `m` is not determined, and in `D ≥ 2`.
* `boundary`: for trigonometric `ψ`/`V`, a period `π/κ` read off the
  arguments; `proved` only when no coordinate occurs outside a particle sum
  or product in `ψ` and `V` and every innermost summand (for `|g|^λ`: `g²`)
  is invariant under `x_i → x_i + π/κ` (Calogero–Sutherland: period `L`; an
  extra `exp(Σx_i)` is not periodic and is not proved). Otherwise decay:
  `proved` only when `log ψ` is a one-body Gaussian `−a Σ|x_m|²` with a
  positive rational `a` plus logarithms of Jastrow products with polynomial
  bases and non-negative rational exponents; any other coordinate-dependent
  term (a pair Gaussian, `Σ x_i x_j`, …) or a symbolic `a` makes it
  `assumed` (the condition — a negative-definite quadratic form for every
  `N` — is stated).

In symbolic-`D` mode, `V`, `E` and the kinetic coefficient must be
polynomials in `D` **structurally** (only `+`, `·`, non-negative integer
powers and particle sums above `D`): `|D − 5|` or `√((D − 5)²)` are refused,
since a degree read off from derivatives would let them through.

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
  coincidence hyperplanes and the boundary condition are reported as
  explicit `conditions` (above); self-adjointness questions beyond them
  (for example which extension for `1/2 < λ < 1`) are not decided.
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

## Antisymmetry and Slater determinants

Fermionic wavefunctions are antisymmetric under the exchange of two
particles; bosonic ones (and Jastrow factors) are symmetric. Alkahest decides
these claims **exactly**. Each claim comes back as

* `"proved"` — an exact identity;
* `"refuted"` — with a *witness*: an exact rational point and particle swap at
  which a rigorous ball enclosure of `ψ(τx) ∓ ψ(x)` excludes zero;
* `"undecided"` — neither could be established. Nothing is guessed, and a
  floating-point evaluation is never used as a proof.

### Exchange symmetry at concrete `N`

`exchange_symmetry(psi, particles, blocks=None)` takes one coordinate symbol
per particle (1D) or a list of `D` symbols per particle. It checks the
adjacent transpositions `(i, i+1)`, which generate the symmetric group, by
structural sign rules (a pair product's factors are matched up to sign in any
order, `|u| = |v|` when `u = ±v`, any function of invariant arguments is
invariant), then exact polynomial identities over ℚ, then the sound zero
test.

```python
import alkahest as ak
from alkahest.experimental import exchange_symmetry

pool = ak.ExprPool()
x1, x2, x3 = (pool.symbol(f"x{i}") for i in (1, 2, 3))
gauss = ak.exp(pool.rational(-1, 2) * (x1**2 + x2**2 + x3**2))

# The free-fermion ground state in a 1D trap: Vandermonde × Gaussian.
psi = (x1 - x2) * (x1 - x3) * (x2 - x3) * gauss
rep = exchange_symmetry(psi, [x1, x2, x3])
print(rep.kind)                       # antisymmetric
print(rep.symmetric.status)           # refuted (with a witness)

# A symmetric function wrongly claimed antisymmetric is refuted by a swap.
e2 = (x1 * x2 + x1 * x3 + x2 * x3) * gauss
bad = exchange_symmetry(e2, [x1, x2, x3])
w = bad.antisymmetric.witness
print(bad.antisymmetric.status, w["swap"])   # refuted (0, 1)
print(w["point"][0][1])                      # an exact Fraction coordinate
```

**Spin sectors.** A spin-resolved wavefunction need only be antisymmetric
within each spin block. Pass the blocks as a partition of the particle
indices, e.g. `(N↑, N↓) = (2, 1)`:

```python
psi_spin = (x2 - x1) * gauss          # det↑(x1, x2) · det↓(x3)
print(exchange_symmetry(psi_spin, [x1, x2, x3], blocks=[[0, 1], [2]]).kind)  # antisymmetric
print(exchange_symmetry(psi_spin, [x1, x2, x3]).antisymmetric.status)        # refuted
```

### For every `N`: structural proofs

`exchange_symmetry_symbolic(psi, bases, N)` decides the claims for **all**
particle numbers at once. Particle `i` is `(Indexed(b, i) for b in bases)`.
It recognises:

| form | verdict | why |
|---|---|---|
| `Sum(f(r_i), i, 1, N)`, `IndexedProduct(f(r_i), i, 1, N)` | symmetric | reindexing; the body may depend on `i` only through `r_i` (checked) |
| `Sum(Sum(g(r_i, r_j), j, i+1, N), i, 1, N)` with `g(a,b) = g(b,a)` | symmetric | a permutation only permutes unordered pairs |
| the same with `IndexedProduct` | symmetric for symmetric `g`, antisymmetric for `g(a,b) = −g(b,a)` | `σ` flips `inv(σ)` pairs, so the product picks up `sgn σ` (the Vandermonde) |
| `SlaterDet(φ, a, i, N) = det[φ_a(r_i)]` | antisymmetric | exchanging particles exchanges columns |
| products, powers, `abs` and functions of these | combined by sign rules | |

The side condition on `g` is checked exactly, in two fresh variables. A claim
that is not proved this way is tried at `N = 2, 3, 4`; a counterexample there
refutes "for every `N`". Otherwise it stays undecided: a pattern seen at a few
`N` is never reported as a proof.

```python
from alkahest.experimental import (
    IndexedProduct, Indexed, SlaterDet, Sum, exchange_symmetry_symbolic,
)

x = pool.symbol("x")
N, i, j, a = (pool.symbol(s, "integer") for s in ("N", "i", "j", "a"))

vandermonde = IndexedProduct(IndexedProduct(Indexed(x, i) - Indexed(x, j), j, i + 1, N), i, 1, N)
trap = ak.exp(pool.rational(-1, 2) * Sum(Indexed(x, i) ** 2, i, 1, N))
rep = exchange_symmetry_symbolic(vandermonde * trap, [x], N)
print(rep.antisymmetric.status)       # proved
for lemma in rep.lemmas:
    print("-", lemma[:60], "...")

# A Calogero Jastrow factor ∏_{i<j} |x_i − x_j|^λ is symmetric for every N.
lam = pool.symbol("lambda", "positive")
cal = IndexedProduct(IndexedProduct(ak.abs(Indexed(x, i) - Indexed(x, j)) ** lam, j, i + 1, N), i, 1, N)
print(exchange_symmetry_symbolic(cal, [x], N).kind)          # symmetric

# Σ_i i·x_i depends on the label i itself: refuted at N = 2.
print(exchange_symmetry_symbolic(Sum(i * Indexed(x, i), i, 1, N), [x], N).kind)  # neither

# det[x_i^(a-1)] for symbolic N
print(exchange_symmetry_symbolic(SlaterDet(Indexed(x, i) ** (a - 1), a, i, N), [x], N).kind)
```

### Slater determinants

`SlaterDeterminant(orbitals, orbital_vars, particles)` is `det[φ_a(r_b)]`
with `A_{ab} = φ_a(r_b)` (rows orbitals, columns particles).

**Closed forms.** When every orbital is `p_a(r)·g(r)` with polynomial `p_a`
and one common factor `g`, `det A = det[p_a(r_b)] · ∏_b g(r_b)`. In 1D with
`deg p_a` running over `0 … N−1` this is the Vandermonde identity
`det[p_a(x_b)] = sgn(π) ∏_a lc(p_a) ∏_{i<j}(x_j − x_i)` (sort the rows by
degree; the rest is a triangular change of basis). That covers the
harmonic-oscillator orbitals (Hermite polynomials × `e^{−x²/2}`). In more
dimensions (the 2D oscillator closed shells) the polynomial determinant is
expanded exactly.

**Derivatives.** Particle `b` appears only in column `b`, so Jacobi's formula
gives exact local-energy ingredients:

```text
∂_{b,k} log det A = tr(A⁻¹ ∂_{b,k} A) = Σ_a (A⁻¹)_{ba} ∂_k φ_a(r_b)
Δ_b det A / det A = Σ_a (A⁻¹)_{ba} Δφ_a(r_b),    Δ_b log det = Δ_b det/det − |∇_b log det|²
```

`grad_log(b, k)` and `laplacian_ratio(b)` return these as exact expressions
(for polynomial × common-factor orbitals, `∂ det P / det P + ∂g/g`;
otherwise the Cramer quotient of two determinants).

**Exact eigenstates.** `verify_eigenstate(psi, coords, V, E)` decides
`−½Δψ + Vψ = Eψ` for `ψ = P·exp(Q)` (`P`, `Q`, `V`, `E` polynomials) as a
polynomial identity: dividing by `e^Q > 0`,
`−½(ΔP + 2∇P·∇Q + P(ΔQ + |∇Q|²)) + (V − E)P = 0`. Any other symbol is a
parameter, so a proof holds for all of its values. A false claim is refuted
at an exact rational point.

```python
from alkahest.experimental import SlaterDeterminant, verify_eigenstate

X = pool.symbol("x")
g = ak.exp(pool.rational(-1, 2) * X**2)
hermite = [pool.integer(1), X, X**2 - 1, X**3 - 3 * X]           # He_0..He_3
xs = [pool.symbol(f"x{k}") for k in range(1, 5)]
det = SlaterDeterminant([h * g for h in hermite], [X], xs)
cf = det.closed_form()
print(cf["kind"], cf["coefficient"])                             # vandermonde 1

V = pool.rational(1, 2) * sum(v**2 for v in xs)
print(det.verify_eigenstate(V, pool.integer(8)).status)          # proved: E = N²/2 = 8
print(det.verify_eigenstate(V, pool.integer(7)).status)          # refuted

# Same for every trap frequency ω (a parameter):
w = pool.symbol("omega", "positive")
vdm = 1
for p in range(4):
    for q in range(p + 1, 4):
        vdm = vdm * (xs[p] - xs[q])
psi_w = vdm * ak.exp(-w / 2 * sum(v**2 for v in xs))
print(verify_eigenstate(psi_w, xs, w**2 * V, 8 * w).status)      # proved for all ω
```

Validation results (exact, in the test suite):

| system | claim | result |
|---|---|---|
| free fermions, 1D trap, `N = 2…6` | `ψ = ∏_{i<j}(x_i−x_j)·e^{−Σx²/2}`, `E = N²/2` | proved; antisymmetric proved; `E ± ½` refuted |
| same, symbolic `ω` | `E = ωN²/2` for `V = ω²Σx²/2` | proved for every `ω` |
| Calogero–Moser at `λ = 1` | `g = λ(λ−1) = 0`, `E₀ = ωN/2 + ωλN(N−1)/2 = N²/2`, `ψ_Cal = |ψ_F|` | matches; `ψ_Cal` symmetric, `ψ_F` antisymmetric |
| 2D oscillator closed shells | `N = 3`: `E = 5`; `N = 6`: `E = 14` | proved; `E − 1` refuted |
| helium-like singlet `φ(r₁)φ(r₂)e^{r₁₂/2}` | spatial part symmetric, spin blocks of size one | proved |
| helium-like triplet `det[1s, 2s]` | antisymmetric | proved |
| Vandermonde × Gaussian, symbolic `N` | antisymmetric, and `Hψ = (N²/2)ψ`, for every `N` | proved (pair-product lemma; `verify_many_body`) |

(`E₀` for Calogero–Moser is from Calogero, *J. Math. Phys.* 12, 419 (1971);
at `λ = 1` the interaction vanishes and the ground state is the free-fermion
Slater determinant up to sign.)

For **every `N` at once**, the two layers on this page combine: the pair
product `∏_{i<j}(x_i − x_j)` is antisymmetric by the exchange lemma, and
`verify_many_body` proves the energy with the pair-sum algebra above (the
three-body term `Σ 1/((a−b)(a−c))` over cyclic orders vanishes):

```python
p2 = ak.ExprPool()
xf = p2.symbol("x")
Nf = p2.symbol("N", "integer")
fi, fj = p2.symbol("i", "integer"), p2.symbol("j", "integer")
ui, uj = akx.particle(xf, fi), akx.particle(xf, fj)
psi_f = akx.pair_product(ui - uj, fi, fj, Nf) * ak.exp(-akx.Sum(ui**2, fi, 1, Nf) / 2)
V_f = akx.Sum(ui**2, fi, 1, Nf) / 2
print(akx.verify_many_body(psi_f, V_f, Nf**2 / 2, xf, Nf, concrete=(2, 3, 4))["status"])
# → exactly_verified
print(akx.verify_many_body(psi_f, V_f, Nf**2 / 2 + 1, xf, Nf, concrete=(2,))["status"])
# → refuted
print(exchange_symmetry_symbolic(psi_f, [xf], Nf).kind)
# → antisymmetric
```

### Slater–Jastrow

`SlaterJastrow(up, down, U)` is `ψ = det↑ · det↓ · exp(U)` (particles up
first). `.exchange()` is the spin-resolved check; `.local_energy(V)` is the
exact `Hψ/ψ` from
`Δ_iψ/ψ = Δ_i D/D + 2∇_i log D · ∇_i U + Δ_i U + |∇_i U|²`.

```python
from alkahest.experimental import SlaterJastrow

o = [pool.symbol(s) for s in ("x", "y", "z")]
r1 = [pool.symbol(s) for s in ("x1", "y1", "z1")]
r2 = [pool.symbol(s) for s in ("x2", "y2", "z2")]
phi = ak.exp(-2 * ak.sqrt(sum(c**2 for c in o)))                 # 1s, Z = 2
r12 = ak.sqrt(sum((p - q) ** 2 for p, q in zip(r1, r2)))
up = SlaterDeterminant([phi], o, [r1])
down = SlaterDeterminant([phi], o, [r2])
sj = SlaterJastrow(up, down, r12 / 2)
print(sj.exchange().kind)                                        # trivial: one electron per spin
print(exchange_symmetry(sj.value, [r1, r2]).kind)                # symmetric: the singlet's spatial part
```

### Float64 evaluation for VMC

`SlaterJastrowEvaluator(orbitals_up, orbitals_down, orbital_vars, pair_same=u,
pair_opp=u, r=r)` compiles `ψ = det↑ · det↓ · exp(Σ_{i<j} u_{σσ'}(r_ij))`
once (orbital gradients and Laplacians and `u′, u″` are derived exactly) and
evaluates `sign(ψ)`, `log|ψ|`, `∇ψ/ψ` and `Δψ/ψ` at a batch of points: one
LU factorisation and inverse per spin block and point (`O(N³)`), `O(N²)` for
the Jastrow part, parallel over points. These are floating-point numbers for
Monte Carlo — statistical inputs, not certificates.

<!-- doc-check: needs numpy -->
```python
import numpy as np
from alkahest.experimental import SlaterJastrowEvaluator

ev = SlaterJastrowEvaluator([h * g for h in hermite], [], [X])
pts = np.random.default_rng(0).normal(size=(1000, 4, 1))
vals = ev.evaluate(pts)
e_loc = vals.local_energy(0.5 * (pts**2).sum(axis=(1, 2)))
print(np.allclose(e_loc, 8.0))                                   # True: an exact eigenstate
```

Throughput of the evaluator (all four outputs) on 3D harmonic-oscillator
closed shells with Padé pair Jastrow factors, `N↑ = N↓ = N/2`
(`benchmarks/many_body/bench_slater_jastrow.py`, one shared 32-core machine):

| `N` | 2 | 4 | 8 | 16 | 20 | 32 | 40 | 64 | 70 |
|---|---|---|---|---|---|---|---|---|---|
| µs / point, 1 thread | 0.35 | 0.95 | 3.3 | 11.9 | 17.7 | 47 | 73 | 206 | 246 |
| points / s, 32 threads | 6.5 M | 3.9 M | 2.0 M | 855 k | 548 k | 256 k | 173 k | 69 k | 57 k |

The single-thread cost grows like `N³` for large `N` (LU and the inverse) on
top of the `O(N²)` orbital and pair evaluations. Compiling the orbitals (with
their exact derivatives) takes 4–40 ms.

## Rigorous energy bounds for trial wavefunctions

For `H = −(1/2m) Δ + V` and a trial function `ψ`, the **Rayleigh–Ritz
principle** says

```text
E₀ ≤ R[ψ] = ⟨ψ, Hψ⟩ / ⟨ψ, ψ⟩ = ( (1/2m)‖∇ψ‖² + ⟨ψ, Vψ⟩ ) / ‖ψ‖² .
```

Any trial gives an upper bound. Here the bound is *certified*: `R[ψ]` is
computed with a rigorous enclosure, and the result records how.

```python
import alkahest as ak
from fractions import Fraction
from alkahest.experimental import rayleigh_bound, temple_bound, weinstein_bound

pool = ak.ExprPool()
x = pool.symbol("x")
half = pool.rational(1, 2)

# Harmonic oscillator with a too-narrow Gaussian: R = a/2 + 1/(8a) at a = 2/5
psi = ak.exp(-pool.rational(2, 5) * x**2)
b = rayleigh_bound(psi, [x], half * x**2)
print(b.kind, b.tier, b.exact_upper)   # rayleigh_upper exact 41/80
print(b.upper)                          # 0.5125 — E0 = 1/2 lies below
```

The kinetic term is always evaluated as `(1/2m)‖∇ψ‖²`, the quadratic form of
`H`. That form is valid for any trial in the form domain, including trials
with cusps such as `e^{−r}`, and needs only first derivatives.

The bound holds for the lowest eigenvalue of **every** `H`-invariant sector
that contains `ψ`. An antisymmetric `ψ` therefore bounds the fermionic ground
state, and a radial `ψ` the lowest `l = 0` level. For the coordinate systems
below and a symmetric `V`, the unrestricted ground state is positive and lies
in the sector of a symmetric trial.

### Three tiers, always reported

| Tier | When | What you get |
|---|---|---|
| `exact` | the integrals have closed forms | exact rationals, or closed forms over `Q(√π, ln q, Li₂(z), π², e^κ, F_k(T))` enclosed in Arb |
| `validated_quadrature` | Cartesian `n ≤ 3`, or radial | Taylor-model quadrature with proved error bounds |
| `monte_carlo` | any Cartesian dimension, **only on request** | a confidence interval — **not a bound** |

`tier="auto"` (the default) tries `exact`, then `validated_quadrature`, and
otherwise refuses with `E-MB-207`. It never falls back to Monte Carlo.

**Exact families.** Moments are computed in closed form when the trial is in
one of these families:

- **Cartesian, whole space:** `ψ = Σ P_k(x) e^{L_k(x)}` with polynomial `P_k`
  and quadratic `L_k`. `V` may be any rational function for which `Vψ²` and
  `(Hψ)²` are polynomials times Gaussians. That covers polynomial potentials,
  and Calogero–Moser `1/(x_i − x_j)²` terms against a Jastrow factor that
  cancels them. The moments come from Isserlis' recursion and are exact
  rationals when all terms share one Gaussian.
  **Coulomb terms** `q/√Q(x)`, where `Q` is a squared distance in `R³`
  (`1/|r_i − R|` or `1/|r_i − r_j|`, written with `ak.sqrt`), are integrated
  against the Gaussians by **Boys functions**
  `F_k(T) = ∫₀¹ s^{2k} e^{−Ts²} ds = γ(k + ½, T)/(2T^{k+½})`, enclosed
  rigorously from the confluent series of the incomplete gamma function with a
  geometric tail bound. This needs the Gaussian of the Coulomb distance to be
  isotropic (checked exactly; true for any `e^{−Σ a_ij r_i·r_j}`-type
  exponent), and gives `⟨H⟩` and the Rayleigh bound. `⟨H²⟩` with Coulomb
  terms needs `1/|u|²` and `1/(|u||w|)` integrals, which are not implemented:
  Temple and Weinstein refuse with `E-MB-200`.
- **Cartesian, Dirichlet box:** a polynomial `ψ` that vanishes on the
  boundary, which is checked exactly.
- **Radial** (`coords="radial", dim=d`): `ψ = Σ P_k(r) e^{−a_k r − c_k r²}`,
  with a Slater or a Gaussian exponent in each product, and `V` a Laurent
  polynomial in `r` (Coulomb, harmonic, centrifugal).
- **Hylleraas** (`coords="hylleraas"`, variables `[r1, r2, r12]`): two
  particles in 3-D, `ψ = Σ P_k(r1, r2, r12) e^{−a_k r1 − b_k r2}`, with `V` a
  Laurent polynomial. `⟨H⟩` and `⟨H²⟩` are exact for any exponents. The
  singular terms of `⟨H²⟩` produce `ln 2` and `π²` when a product has equal
  exponents in `r1` and `r2`, and logarithms and dilogarithms `Li₂(z)` of
  rationals otherwise (Eckart's open-shell trial
  `e^{−a r1 − b r2} + e^{−b r1 − a r2}`).

```python
r1, r2, r12 = pool.symbol("r1"), pool.symbol("r2"), pool.symbol("r12")
v_he = -2 * r1**-1 - 2 * r2**-1 + r12**-1

# Helium, screened hydrogenic trial at the variational optimum alpha = 27/16
psi_he = ak.exp(-pool.rational(27, 16) * (r1 + r2))
he = temple_bound(psi_he, [r1, r2, r12], v_he, coords="hylleraas")
print(he.exact_upper)          # -729/256 = -(27/16)^2 = -2.84765625
print(he.lower, he.upper)      # contains the true -2.9037243770...
print(he.e1_source)            # derived by Bazley's intermediate problem ...
```

```python
# Helium in Cartesian coordinates: a Gaussian trial against three Coulomb terms
x1, y1, z1, x2, y2, z2 = (pool.symbol(n) for n in ("x1", "y1", "z1", "x2", "y2", "z2"))
v_cart = (
    -2 / ak.sqrt(x1**2 + y1**2 + z1**2)
    - 2 / ak.sqrt(x2**2 + y2**2 + z2**2)
    + 1 / ak.sqrt((x1 - x2) ** 2 + (y1 - y2) ** 2 + (z1 - z2) ** 2)
)
g = rayleigh_bound(
    ak.exp(-pool.rational(3, 5) * (x1**2 + y1**2 + z1**2 + x2**2 + y2**2 + z2**2)),
    [x1, y1, z1, x2, y2, z2],
    v_cart,
)
print(g.tier, g.upper)         # exact -2.27027...: 3a - 8 sqrt(2a/pi) + 2 sqrt(a/pi)
```

**Validated quadrature.** On the whole space the integrand is not truncated:
the trial is replaced by `ψ·χ_L` with the polynomial cutoff
`χ_L(x) = Π_i (1 − (x_i/L)^{2p})²`. `χ_L` and its gradient vanish on
`|x_i| = L`, so the cut-off trial is a legitimate trial in the operator
domain, and its integrals over `[−L, L]ⁿ` *are* its whole-space integrals. No
tail estimate is needed and the bound is rigorous. The cost is that it is the
bound for a slightly different trial, which `assumptions` says (`L` is chosen
automatically, or set it with `cutoff_radius=`).

Two exact symmetry reductions make the quadrature cheaper. When `ψ` and `V`
are rotation invariant on `R²` or `R³` (every angular derivative
`(x_i∂_j − x_j∂_i)f` simplifies to `0`), the problem is rewritten as the radial
problem `ψ(r, 0, 0)` and integrated in one dimension: the 3-D oscillator with
`e^{−2r²/5}` now takes well under a second and certifies `E₀ ≤ 1.537485`
(the cut-off trial's quotient; the uncut trial's is `1.5375`), where the
three-dimensional box quadrature used to exhaust its budget after six minutes
at `E₀ ≤ 1.5742`. Otherwise, when `ψ` has a proved parity in a coordinate and
`V` is even in it, the box is halved in that coordinate, which the log
reports.

```python
r = pool.symbol("r")
psi = (1 + x**2) ** -1 * ak.exp(-(x**2))     # no closed form
q = rayleigh_bound(psi, [x], x**4)
print(q.tier)                                # validated_quadrature
hq = rayleigh_bound(ak.exp(-r), [r], -(r**-1), coords="radial", tier="quadrature")
print(hq.upper)                              # -0.4999999...  (E0 = -1/2)
```

**Monte Carlo** samples `|ψ|²` with Metropolis and averages the local energy
`Hψ/ψ`. It reports a batch-means confidence interval, and every result it
produces has `rigorous == False` and a statement beginning
`STATISTICAL, NOT A BOUND`. Use it for high dimension, where rigorous
integration is out of reach.

### Lower bounds: Temple and Weinstein

Both need the second moment `⟨H²⟩ = ‖Hψ‖²/‖ψ‖²`, computed in the same tiers,
which requires `ψ` to be in the operator domain. That is checked: a 1-D radial
trial with `ψ'(0) ≠ 0` has a kink, its Laplacian contains a delta function,
and the call refuses with `E-MB-204`.

- **Temple:** if `⟨H⟩ < ε₁ ≤ E₁`, the next spectral point above `E₀` in the
  sector, then `E₀ ≥ ⟨H⟩ − (⟨H²⟩ − ⟨H⟩²)/(ε₁ − ⟨H⟩)`. Pass a proved `ε₁` as
  `e1_lower=`. If you leave it out, alkahest derives one by **comparison**
  where it can: `V ≥ W` implies `λ_k(H) ≥ λ_k(H_W)` by min–max. The comparison
  operators are an exactly harmonic `V`, a radial `V ≥ k r² + c` or
  `V ≥ c − Z/r`, and `V ≥ −Z₁/r₁ − Z₂/r₂` in Hylleraas coordinates. Otherwise
  the call refuses with `E-MB-205`.
  For a helium-like `V = c₀ − Z/r₁ − Z/r₂ + c/r₁₂` and an exchange-symmetric
  trial (checked exactly on its parsed form), `ε₁` comes instead from
  **Bazley's intermediate problem** (N. W. Bazley, *Phys. Rev.* 120, 144
  (1960); A. Weinstein and W. Stenger, *Methods of Intermediate Problems for
  Eigenvalues*, 1972): with `B = c/r₁₂` and the `B`-orthogonal projection `Q`
  onto `r₁₂ u_i` for the four lowest symmetrised hydrogenic `1s·ns` products
  `u_i`, `B ≥ BQ`, so `H ≥ H₀ + BQ`, whose second min–max level on
  exchange-symmetric `L = 0` functions is the second eigenvalue of a 4×4
  rational pencil (or the next `H₀` level, whichever is lower). alkahest
  certifies it by an exact rational inertia count (no floating point):
  for helium `ε₁ = −2.16539`, against the true `2¹S` level `−2.14597` and the
  comparison value `−5/2`. `derive_e1_lower(V, vars, psi=...)` takes the trial
  so it can check the symmetry; without `psi=` it returns the comparison
  bound.
- **Weinstein:** with `σ² = ⟨H²⟩ − ⟨H⟩²`, the interval `[⟨H⟩ − σ, ⟨H⟩ + σ]`
  contains **some point of the spectrum**. It need not be `E₀`, nor an
  eigenvalue: for hydrogen it may be a point of the continuum `[0, ∞)`. It
  says something about `E₀` only together with a gap estimate.

```python
w = weinstein_bound(ak.exp(-pool.rational(9, 10) * r), [r], -(r**-1), coords="radial", dim=3)
print(w.lower, w.upper)        # contains -1/2, the 1s level
t = temple_bound(ak.exp(-(x**2)), [x], half * x**2, e1_lower=Fraction(3, 2))
print(t.lower, t.upper)        # [0.5 - ..., 0.625]
```

### Certificates

Every result carries `tier`, `rigorous`, `statement`, `assumptions` (domain,
boundary conditions, the excited-state bound and where it came from) and a
derivation `log`. `to_dict()` returns all of it as one record. The exact tier
also gives `exact_lower` / `exact_upper` as `"p/q"` strings and the closed
forms of the integrals in `moments.closed_form`.

```python
d = he.to_dict()
print(d["tier"], d["rigorous"], len(d["assumptions"]))
```

Exact-tier results are not yet exported as Lean statements; that is future
work for the reflective kernel.

### Validation ladder

Each row is computed by the code on this page. `E` is the true ground-state
energy; the interval is `[Temple, Rayleigh]` unless marked.

| System | Trial | `E` | Interval | Tier |
|---|---|---|---|---|
| Harmonic oscillator, 1-D | `e^{−x²/2}` (exact) | `1/2` | `[1/2, 1/2]` | exact |
| Harmonic oscillator, 1-D | `e^{−9x²/20}` | `1/2` | `[0.49719, 0.50278]` | exact |
| Harmonic oscillator, 1-D | `e^{−2x²/5}` | `1/2` | `[0.48687, 0.5125]` | exact |
| Harmonic oscillator, 1-D | `e^{−2x²/5}` | `1/2` | `[0.48687, 0.51250]` | validated quadrature |
| Hydrogen | `e^{−r}` (exact) | `−1/2` | `[−1/2, −1/2]` | exact |
| Hydrogen | `e^{−9r/10}` | `−1/2` | `[−0.51689, −0.495]` | exact (and quadrature) |
| Hydrogen | `e^{−4r/5}` | `−1/2` | `[−0.55211, −0.48]` | exact |
| Helium | `e^{−2(r₁+r₂)}` | `−2.903724…` | `[−7.1667, −2.75]` | exact, `ε₁ = −5/2` derived |
| Helium | `e^{−27/16 (r₁+r₂)}` | `−2.903724…` | `[−4.1628, −2.84765625]` | exact, `ε₁ = −2.16539` (Bazley) |
| Helium, Eckart `(109/50, 119/100)` | `e^{−a r₁ − b r₂} + e^{−b r₁ − a r₂}` | `−2.903724…` | `[−3.5819, −2.87566]` | exact (logs, `Li₂`), `ε₁` Bazley |
| Helium, Cartesian | `e^{−3/5 (r₁² + r₂²)}`, Rayleigh only | `−2.903724…` | `≤ −2.27027` | exact (Boys functions) |
| Helium | `(1 + 3r₁₂/10) e^{−37/20 (r₁+r₂)}` | `−2.903724…` | `[−3.2809, −2.88990]` | exact, `ε₁ = −5/2` derived |
| Hooke's atom, `ω = 1/2` | `(1 + r₁₂/2) e^{−(r₁²+r₂²)/4}` (exact) | `2` | `[2, 2]` | exact (c.m. + relative) |
| Calogero–Moser, `N = 3`, `λ = 2` | Jastrow × `e^{−Σx²/2}` (exact) | `15/2` | `[15/2, 15/2]` | exact, `ε₁ = E₀ + ω` supplied |
| Calogero–Moser, `N = 3`, `λ = 2` | Jastrow × `e^{−11Σx²/20}` | `15/2` | `[7.4633, 7.5341]` | exact, `ε₁ = E₀ + ω` supplied |
| Calogero–Moser, `N = 4`, `λ = 2` | Jastrow × `e^{−Σx²/2}` (exact) | `14` | `[14, 14]` | exact, `ε₁ = E₀ + ω` supplied |

The intervals tighten as the trial improves, and every one contains the true
energy. The exact-tier rows take well under a second each (`N = 4`
Calogero–Moser takes about 3 s); the one-dimensional quadrature rows take
about half a second.

Hooke's atom is solved by separating the centre of mass, which is an exact
identity for that Hamiltonian: `H = H_cm + H_rel` with `H_cm` an oscillator of
mass 2 and `H_rel = −Δ + ω²r²/4 + 1/r` of reduced mass ½. At `ω = 1/2`
(spring constant `k = ω² = 1/4`) the exact ground state is
`(1 + r₁₂/2) e^{−(r₁² + r₂²)/4}` with `E = 2` hartree (Kais, Herschbach &
Levine, *J. Chem. Phys.* 91, 7791 (1989); Taut, *Phys. Rev. A* 48, 3561
(1993)). The certificate confirms it independently: the variance of the
trial is exactly zero. The helium reference value is Pekeris's
`−2.903724377…` (*Phys. Rev.* 115, 1216 (1959)).

### Limits

- Rigorous integration in high dimension is infeasible in general. The
  rigorous tiers cover closed-form families in any dimension, and quadrature
  in at most three Cartesian dimensions or one radial dimension. Anything else
  is Monte Carlo, labelled as statistical.
- Three-dimensional quadrature of a problem that is neither rotation
  invariant nor reflection symmetric still runs the full 3-D box subdivision,
  which is slow and can end with `budget_exhausted` (the enclosure is still
  sound). Rotation-invariant problems are reduced to one radial integral.
- Boys-function integrals cover `⟨H⟩` (the Rayleigh bound) only, and only
  when the Gaussian of each Coulomb distance is isotropic. `⟨H²⟩` with Coulomb
  terms in Cartesian coordinates is refused.
- Derived `ε₁` values for other potentials still come from comparison
  operators and can be far below the true `E₁`, so Temple bounds can be
  loose; pass a better proved `ε₁` as `e1_lower=` when you have one.

### Refusals

| Code | Meaning |
|---|---|
| `E-MB-200` | exact tier requested, but an integral has no closed form in the supported families |
| `E-MB-201` | malformed problem (coordinates, domain, mass) |
| `E-MB-202` | a defining integral diverges (trial not normalisable or not in the form domain) |
| `E-MB-203` | the trial violates the Dirichlet boundary condition |
| `E-MB-204` | the trial is not in the operator domain, so `⟨H²⟩` is undefined |
| `E-MB-205` | Temple: no `ε₁` available, or `⟨H⟩ < ε₁` fails |
| `E-MB-206` | Monte Carlo sampling failed |
| `E-MB-207` | `tier="auto"` found no rigorous tier |

## Monte Carlo fitting and cusps

The proofs on this page are exact. For fitting trial wavefunctions by
variational Monte Carlo (sampling `|ψ|²`, energy and variance losses,
stochastic reconfiguration, blocked error bars) and for the Kato cusp
conditions (exact symbolic checks at every coalescence, cusp-fixed Jastrow
factors, penalties), see [Variational Monte Carlo](./vmc.md). Its numbers are
statistical and labelled as such; a closed form it finds is proved by
`fex.finalize_many_body` and by the symbolic-`N` checks here.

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
