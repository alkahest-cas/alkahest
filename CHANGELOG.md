# Changelog

## Unreleased

### Added

- **The reflective Lean kernel certifies special-function and rational-power integrals.** `Alkahest.Kernel` gains `erf`, `erfc`, `erfi`, `Si`, `Ci`, `Shi`, `Chi`, `Ei`, `li`, the dilogarithm `Li₂` and the normalised Fresnel integrals `S` and `C`, plus roots `x^(1/q)` through Mathlib's `Real.rpow`. Mathlib v4.36 defines none of these functions, so the new module `Alkahest.Kernel.Special` defines each by its textbook integral (`erf x = 2/√π ∫₀ˣ e^(-t²) dt`, `Ci x = γ + log x + ∫₀ˣ (cos t − 1)/t dt`, `li x = Ei (log x)`, `Li₂ x = −∫₀ˣ log(1 − t)/t dt`, …) and proves its derivative from Mathlib's FTC. Certificates that mention them are statements about those definitions, which `lean-kernel.md` lists, marked Mathlib or Alkahest-defined, with their DLMF references and the real domain each is used on. A certificate states that domain as hypotheses: `Ci`, `Chi` and `Ei` on `x > 0`, `li` on `x > 0, x ≠ 1`, `Li₂` on `x < 1`. A root `x^(1/q)` appears in a statement only under `0 < x`, for every root in the statement, the integrand's included: for `x < 0` neither `Real.rpow` nor alkahest's principal power is the real root. The new test `tests/test_lean_kernel_special_defs.py` evaluates each Alkahest-defined function from its Lean definition (integrand, limits, `γ`, the Fresnel `π/2`) and compares it with mpmath reference values and with alkahest's own evaluator. New relations: `(x^(1/q))^q = x`, `x^(1/q) = (x^(1/(qk)))^k`, `√x = (x^(1/(2k)))^k` and `erfc = 1 − erf`, each proved in `Rel.lean`. The Rust mirror (`kernel.rs`) has the same derivative rules, domain conditions and sign rules. In the default `"auto"` mode, every indefinite-integral certificate on the three measured corpora (272 integrands) now takes the kernel path: 240 certificates, up from 230 of which 218 (95%) were kernel. The 12 former tactic fallbacks (`erf`, `erfi`, `Si` and cube-root answers) move to the kernel, and 10 answers no checker certified before (`Ei`, `li`, `Ei(eˣ)` and the mixed-root `∫ 1/(x^(1/3) + √x)`) are now certified. Kernel check time on the moved certificates is below the tactic proofs they replace, and `integrate`'s runtime is unchanged because certificates are still built only when read. The tactic emitter keeps its own in-file `erf`/`erfi`/`Si` definitions, so `"tactic"` mode still needs only Mathlib.
- **`alkahest.fex`: many-body leaves for `N` particles in `D` dimensions.** A template built with `particles=(N, D)` (`fex.Template.many_body(shape, N, D)`, Rust `Template::many_body`) may use four pooled leaves: `R` = `α Σ_m φ(|x_m|) + β`, `R2` = `α Σ_m φ(|x_m|²) + β`, `P` = `α Σ_{i<j} φ(r_ij) + β` and `P2` = `α Σ_{i<j} φ(r_ij²) + β`. Each shares one weight over all particles or pairs, so it is invariant under permutations and rotations; trees compose them into Jastrow forms `exp(Σ u(r_ij) + Σ w(|x_m|))` and their products. The fused evaluator computes `u`, `∇u`, `Δu` and the full parameter Jacobian for them in the same float64 pass, with `ΔΣ_{i<j} φ(r_ij) = Σ 2(φ″ + (D−1)φ′/r)`. The jet of each pooled invariant is tabulated once per operator and point set, so the O(N²·D) pair sum is paid once and a candidate costs O(N·D) per point. A coincidence `r_ij = 0` makes a `P` or `R` jet non-finite, and the candidate scores `+inf`. `fex.TorchEvaluator` supports the new leaves. It also no longer turns an overflowing operator of one candidate into NaN gradients for the other candidates in its batch. New: `Problem::with_particles`, `LeafKind`, `Template::{particles, leaf_kind, invariant_args}`, and `Evaluator::{jet_vjp_at, value_jacobian_at}`: per-point hooks for a sampler, such as the gradient of a mean local energy or `∂ log ψ/∂θ`.
- **`fex.Problem.many_body(N, D, one_body=, pair=)`** builds `H = −½ΣΔ_m + Σ V₁(|x_m|) + Σ_{i<j} V₂(r_ij)` in one of two forms. The log form `−½(Δv + |∇v|²) + V = E` for `v = log ψ` uses the centred least-squares loss, so Levenberg–Marquardt applies. `form="rayleigh"` is the Rayleigh quotient of `2H`. `fex.solve_many_body` searches, then refits the best skeleton from sign-flipped starts. This step is needed because the log form is also solved by growing and singular functions. It keeps the lowest-energy solution that decays and is not singular at coincidences. The choice is a heuristic on sample points, not a proof. `fex.finalize_many_body` snaps the parameters to exact constants, including quadratic surds found by LLL. It then derives the energy exactly by proving, at the fitted `N`, that `−½(Δv + |∇v|²) + V` is a constant. The residual is assembled summand by summand and simplified in groups by particle support. At `N = 10` this takes 0.26 s. The whole-expression zero test took 100 s at `N = 6` and did not finish in 15 minutes at `N = 8`. `fex.many_body_energy` gives the sample-mean energy, and `fex.sample_particles` samples configurations.
- **Validation (`benchmarks/fex/bench_many_body.py validate`).**
  - The Calogero–Moser ground state `log ψ = 2Σ_{i<j} log|xᵢ−xⱼ| − ½Σxᵢ²` (λ = 2, ω = 1) is recovered from a search over `B(P,R2)` at every `N` from 3 to 10. Its energy `E₀ = N/2 + N(N−1)` is proved exactly at each `N`, in 0.2–0.8 s per `N` end to end.
  - For `N` coupled oscillators in `D = 3` (`V₂ = r²/2`), `log ψ = −½Σ|x_m|² − (√(1+N) − 1)/(2N) Σ r_ij²` and `E₀ = 3/2 (1 + (N−1)√(1+N))` are recovered and proved at every `N` from 2 to 10, in 0.1–1.0 s per `N`.
- **`fex.lift_many_body`: many-body FEX solutions proved for every particle number `N`.**
  - **Input:** results of one skeleton at several `N`, each from `finalize_many_body`.
  - **Families:** leaf weights and energies become exact families `(P(N) + σ√S(N))/N^k`. Each family is found by exact interpolation and checked on more `N` than it has unknowns. Square factors are pulled out of the radical: `√(9/4 (N−1)²(N+1)) = 3/2 (N−1)√(N+1)`.
  - **Wave function:** a `P[log]` leaf with weight `λ` lifts to the Jastrow product `∏_{i<j} r_ij^λ`. Every other pooled leaf lifts to `exp(α Σ φ)` over `Σ_{i<j}` or `Σ_m`.
  - **Potential:** lifted from the problem's `one_body` and `pair` functions.
  - **Proof:** `alkahest.experimental.verify_many_body` (#612) proves the result for every `N`. When its canonical form leaves `√a^{2k}` from a family's radical, those powers are folded to `a^k`, an exact rewrite, and the symbolic-`N` zero test runs again.
  - **Validated:** Calogero–Moser (`ψ = ∏|xᵢ−xⱼ|² e^{−Σx²/2}`, `E₀ = N² − N/2`) and `N` coupled oscillators in `D = 3` (`log ψ = −½Σ|x_m|² + (1 − √(N+1))/(2N) Σ r_ij²`, `E₀ = 3/2 + 3/2 (N−1)√(N+1)`), each from fits at `N = 3…10` (oscillators `2…10`), are `exactly_verified` for every `N`.

### Fixed

- **Many-body sums: `|x_i − x_j|` is exchange-symmetric.** A pair sum of `|x_i − x_j|^k` was refused with `E-MB-004` while `(x_i − x_j)^k` was accepted, because `|x_i − x_j|` and `|x_j − x_i|` were compared as different atoms. The normal form now writes `|u|` with a canonical sign, `|u|^(2k)` as `u^(2k)` for real coordinates, and every half-integer power `B^(k/2)` as `sqrt(B)^k`. So `√(Σ_k (x_ik − x_jk)²)` is accepted for `D`-dimensional particles in either index order, and the radial Laplacian `Δ Σ_{i<j} r_ij = 4 Σ_{i<j} 1/r_ij` is proved whether `r_ij` is written with `sqrt` or `^(1/2)`. Every rewrite is an identity on real coordinates.
- **Many-body sums: review fixes.**
  - `log |u|` is replaced by `log u` only for a real `u`. Before this fix, `ψ = ∏ |exp(i x_j)|`, which is identically 1, got a non-zero local Laplacian; such a `ψ` is now refused with `E-MB-006`.
  - Non-smooth heads (`floor`, `sign`, `Piecewise`, …) and symbols named with the internal `__mb_` prefix are refused with `E-MB-003`. Before this fix, such symbols could alias internal coordinates, and the derivatives of non-smooth heads held only off a set that was not reported.
  - The exact concrete-`N` check now substitutes `N` into an `N`-dependent kinetic coefficient. Before this fix, a true identity could be reported as refuted.
  - The term cap of `expand_finite` is exact, with no off-by-one and no overflow.
  - A large trigonometric multiple no longer overflows.
  - `diff` by `Indexed(x, i, 2)` of a sum whose bound mentions `Indexed(x, i, 1)` is `0`, not a refusal.
  - The docs and CHANGELOG now give the cyclic identity as `Σ_cyc cot(a−b) cot(a−c) = −1` (it read `+1`), say exactly which particle numbers were cross-checked, and add the zeros and singularities of `ψ` to the stated domain.

### Many-body systems: proofs for every particle number N (experimental)

- **Pair sums and Jastrow products over a symbolic `N`.** `pair_sum(φ, i, j, N)` builds `Σ_{i<j} φ` as `Sum(Sum(φ, j, i+1, N), i, 1, N)`. `pair_product` and the new reserved head `Product(body, k, lo, hi)` build `∏_{i<j} J`; in Python the head is `Prod`, and like `Sum` it is a binder for `subs`. `particle(x, i, c)` builds `Indexed(x, i, c)`, the coordinates of `D`-dimensional particles. `diff`, `subs` and both parsers understand the two-index form, and `expand_finite` expands sums and products with dependent bounds once `N` is a number.
- **Calculus with a symbolic particle label.** `many_body_diff` differentiates by `x_m` for a symbolic `m`, with the Kronecker-delta collapse `∂/∂x_m Σ_{i<j} φ(x_i − x_j) = Σ_{j≠m} φ'(x_m − x_j)`. `many_body_laplacian` computes `Σ_m Δ_m` and `local_laplacian` computes `ΣΔψ/ψ` of a Jastrow wavefunction. `many_body_simplify` and `many_body_is_zero` put 1-, 2- and 3-body sums in a normal form by symmetrising and relabelling dummy indices and by folding indices that a summand ignores into factors of `N`. They decide identities such as the vanishing of Calogero's cyclic three-body sum. Trigonometric summands go through an exact half-angle substitution, so the ring's `Σ_cyc cot(a−b) cot(a−c) = −1` is decided as well.
- **`verify_many_body` proves `Hψ = Eψ` for all `N`**, for `H = −c Σ_m Δ_m + V`. It returns `exactly_verified` only for a symbolic identity, and every claim is cross-checked by `verify_many_body_concrete`, an exact check at concrete `N` that does not use the body-form algebra. A non-zero symbolic normal form is reported as `unverified`; only a proved non-zero concrete residual is `refuted`. Results hold away from coincident points, for example on each ordered sector in one dimension, and the result says so.
- Proved for symbolic `N` and symbolic parameters: Calogero–Moser (`∏|x_i − x_j|^λ e^{−ωΣx²/2}`, `E₀ = ωN/2 + ωλN(N−1)/2`), Calogero–Sutherland (`∏|sin(π(x_i − x_j)/L)|^λ`, `E₀ = (π/L)²λ²N(N²−1)/6`), and `N` harmonically coupled oscillators (Moshinsky) in `D = 1` and `D = 3`. The exact concrete-`N` check proves Calogero–Moser and the oscillators at `N = 2…5` and Calogero–Sutherland at `N = 2…4` (at `N = 5` it is inconclusive). Floating-point checks from `ψ` itself pass at `N = 2…5` for both Calogero models and at `N = 2, 3` for the oscillators. Wrong exponents and wrong energies are refuted. Refusals are `PairSumError`, `E-MB-001…010`. A new docs page, *Many-body systems*, covers the layer.
- Proved for symbolic `N` and symbolic parameters: Calogero–Moser (`∏|x_i − x_j|^λ e^{−ωΣx²/2}`, `E₀ = ωN/2 + ωλN(N−1)/2`), Calogero–Sutherland (`∏|sin(π(x_i − x_j)/L)|^λ`, `E₀ = (π/L)²λ²N(N²−1)/6`), and `N` harmonically coupled oscillators (Moshinsky) in `D = 1` and `D = 3`. Each is cross-checked exactly at `N = 2…5` and in floating point from `ψ` itself, and wrong exponents or energies are refuted. Refusals are `PairSumError`, `E-MB-001…010`. A new docs page, *Many-body systems*, covers the layer.

### Added

- **`alkahest.fex`: many-body leaves for `N` particles in `D` dimensions.** A template built with `particles=(N, D)` (`fex.Template.many_body(shape, N, D)`, Rust `Template::many_body`) may use four pooled leaves: `R` = `α Σ_m φ(|x_m|) + β`, `R2` = `α Σ_m φ(|x_m|²) + β`, `P` = `α Σ_{i<j} φ(r_ij) + β` and `P2` = `α Σ_{i<j} φ(r_ij²) + β`. Each shares one weight over all particles or pairs, so it is invariant under permutations and rotations; trees compose them into Jastrow forms `exp(Σ u(r_ij) + Σ w(|x_m|))` and their products. The fused evaluator computes `u`, `∇u`, `Δu` and the full parameter Jacobian for them in the same float64 pass, with `ΔΣ_{i<j} φ(r_ij) = Σ 2(φ″ + (D−1)φ′/r)`. The jet of each pooled invariant is tabulated once per operator and point set, so the O(N²·D) pair sum is paid once and a candidate costs O(N·D) per point. A coincidence `r_ij = 0` makes a `P` or `R` jet non-finite, and the candidate scores `+inf`. `fex.TorchEvaluator` supports the new leaves. It also no longer turns an overflowing operator of one candidate into NaN gradients for the other candidates in its batch. New: `Problem::with_particles`, `LeafKind`, `Template::{particles, leaf_kind, invariant_args}`, and `Evaluator::{jet_vjp_at, value_jacobian_at}`: per-point hooks for a sampler, such as the gradient of a mean local energy or `∂ log ψ/∂θ`.
- **`fex.Problem.many_body(N, D, one_body=, pair=)`** builds `H = −½ΣΔ_m + Σ V₁(|x_m|) + Σ_{i<j} V₂(r_ij)` in one of two forms. The log form `−½(Δv + |∇v|²) + V = E` for `v = log ψ` uses the centred least-squares loss, so Levenberg–Marquardt applies. `form="rayleigh"` is the Rayleigh quotient of `2H`. `fex.solve_many_body` searches, then refits the best skeleton from sign-flipped starts. This step is needed because the log form is also solved by growing and singular functions. It keeps the lowest-energy solution that decays and is not singular at coincidences. The choice is a heuristic on sample points, not a proof. `fex.finalize_many_body` snaps the parameters to exact constants, including quadratic surds found by LLL. It then derives the energy exactly by proving, at the fitted `N`, that `−½(Δv + |∇v|²) + V` is a constant. The residual is assembled summand by summand and simplified in groups by particle support. At `N = 10` this takes 0.26 s. The whole-expression zero test took 100 s at `N = 6` and did not finish in 15 minutes at `N = 8`. `fex.many_body_energy` gives the sample-mean energy, and `fex.sample_particles` samples configurations.
- **Validation (`benchmarks/fex/bench_many_body.py validate`).**
  - The Calogero–Moser ground state `log ψ = 2Σ_{i<j} log|xᵢ−xⱼ| − ½Σxᵢ²` (λ = 2, ω = 1) is recovered from a search over `B(P,R2)` at every `N` from 3 to 10. Its energy `E₀ = N/2 + N(N−1)` is proved exactly at each `N`, in 0.2–0.8 s per `N` end to end.
  - For `N` coupled oscillators in `D = 3` (`V₂ = r²/2`), `log ψ = −½Σ|x_m|² − (√(1+N) − 1)/(2N) Σ r_ij²` and `E₀ = 3/2 (1 + (N−1)√(1+N))` are recovered and proved at every `N` from 2 to 10, in 0.1–1.0 s per `N`.
  - Proofs for every `N` (symbolic-`N` pair sums) are not part of this change.
- **Definite integrals are certified by the reflective Lean kernel.** `integrate(f, x, a, b).certificate` now states `∫ x in a..b, f = F b - F a` and proves it by `defint_sound _ (by decide +kernel)`, a new soundness theorem in `Alkahest.Kernel.DefInt` derived from Mathlib's `intervalIntegral.integral_eq_sub_of_hasDerivAt`. The checker `checkDefInt` reuses `checkIntegral` for `F' = f` and checks that `f` is differentiable, so continuous, on the interval. It also proves every side condition that mentions `x` (denominators `≠ 0`, `log` arguments `≠ 0`, `√` radicands `> 0`, `arcsin` arguments in `(-1, 1)`, `cos ≠ 0` under `tan`) at **every** point of `[a, b]`. That proof is an interval decider: a subdivision supplied by the witness, and on each piece rational interval enclosures. These are interval arithmetic plus proved bounds for `exp`, `log`, `√`, `sin`, `cos`, `tan` and `π` (Jordan's inequality, `1 - t²/2 ≤ cos t`, `(1 + t/n)ⁿ ≤ eᵗ ≤ (1 - t/n)⁻ⁿ`, Newton steps for `√`), all `ℚ` arithmetic that the Lean kernel evaluates. Endpoints may be rationals, `π`-multiples or other constants the enclosures bound. When no condition depends on `x`, symbolic endpoints work too (`∫₀ʸ cos x`). The Rust emitter (`emit_definite_kernel_cert`) mirrors the enclosures exactly, bisects the interval until every condition is decided, and takes the antiderivative from `integrate` only when the certificate is read, so `integrate` itself does no extra work. The default `"auto"` mode tries the kernel first and falls back to the tactic interval-FTC certificate. `certificate_status["path"]` and `["kernel_detail"]` now report definite integrals as well. Improper integrals, interior or endpoint singularities and conditions mixing `x` with a parameter are refused, with the reasons `withheld_improper_integral`, `withheld_interval_singularity` and `withheld_interval_parametric`; a condition the enclosures cannot prove is reported as `withheld_interval_undecided`. On `tests/lean_definite_corpus.py` (45 integrals), 43 now get a kernel certificate where the tactic emitter alone certified 12. Over the 240 distinct definite integrals the test suites compute, the kernel certifies 69 where the tactic emitter certified 11, and it covers all 11. On the integrals both paths certify, the kernel's check time (Lean profiler, excluding `import`) is lower on every one: median 0.28 s against 0.67 s, worst-case ratio 0.84. `#print axioms` lists only `propext`, `Classical.choice` and `Quot.sound`. A new Lean CI corpus, `tests/lean_definite_corpus.py`, compiles both paths. `certifiable()` gives an improper definite integral its own ledger class (`bounds=improper`), so `∫₁² x⁻²` (certified) and `∫₁^∞ x⁻²` (withheld) no longer share one.
- **Definite integrals are certified by the reflective Lean kernel.** `integrate(f, x, a, b).certificate` now states `∫ x in a..b, f = F b - F a` and proves it by `defint_sound _ (by decide +kernel)`, a new soundness theorem in `Alkahest.Kernel.DefInt` derived from Mathlib's `intervalIntegral.integral_eq_sub_of_hasDerivAt`. The checker `checkDefInt` reuses `checkIntegral` for `F' = f` and checks that `f` is differentiable, so continuous, on the interval. It also proves every side condition that mentions `x` (denominators `≠ 0`, `log` arguments `≠ 0`, `√` radicands `> 0`, `arcsin` arguments in `(-1, 1)`, `cos ≠ 0` under `tan`) at **every** point of `[a, b]`. That proof is an interval decider: a subdivision supplied by the witness, and on each piece rational interval enclosures. These are interval arithmetic plus proved bounds for `exp`, `log`, `√`, `sin`, `cos`, `tan` and `π` (Jordan's inequality, `1 - t²/2 ≤ cos t`, `(1 + t/n)ⁿ ≤ eᵗ ≤ (1 - t/n)⁻ⁿ`, Newton steps for `√`; on `[0, ∞)` also `erf`, `erfc`, `erfi` from their defining integrals and the rational-power atom `t^(1/q)`), all `ℚ` arithmetic that the Lean kernel evaluates. Endpoints may be rationals, `π`-multiples or other constants the enclosures bound. When no condition depends on `x`, symbolic endpoints work too (`∫₀ʸ cos x`). The Rust emitter (`emit_definite_kernel_cert`) mirrors the enclosures exactly, bisects the interval until every condition is decided, and takes the antiderivative from `integrate` only when the certificate is read, so `integrate` itself does no extra work. The default `"auto"` mode tries the kernel first and falls back to the tactic interval-FTC certificate. `certificate_status["path"]` and `["kernel_detail"]` now report definite integrals as well. Improper integrals, interior or endpoint singularities and conditions mixing `x` with a parameter are refused, with the reasons `withheld_improper_integral`, `withheld_interval_singularity` and `withheld_interval_parametric`; a condition the enclosures cannot prove is reported as `withheld_interval_undecided`. On `tests/lean_definite_corpus.py` (45 integrals), 43 now get a kernel certificate where the tactic emitter alone certified 12. Over the 240 distinct definite integrals the test suites compute, the kernel certifies 69 where the tactic emitter certified 11, and it covers all 11. On the integrals both paths certify, the kernel's check time (Lean profiler, excluding `import`) is lower on every one: median 0.28 s against 0.67 s, worst-case ratio 0.84. `#print axioms` lists only `propext`, `Classical.choice` and `Quot.sound`. A new Lean CI corpus, `tests/lean_definite_corpus.py`, compiles both paths. `certifiable()` gives an improper definite integral its own ledger class (`bounds=improper`), so `∫₁² x⁻²` (certified) and `∫₁^∞ x⁻²` (withheld) no longer share one.
- **Definite integrals are certified by the reflective Lean kernel.** `integrate(f, x, a, b).certificate` now states `∫ x in a..b, f = F b - F a` and proves it by `defint_sound _ (by decide +kernel)`, a new soundness theorem in `Alkahest.Kernel.DefInt` derived from Mathlib's `intervalIntegral.integral_eq_sub_of_hasDerivAt`. The checker `checkDefInt` reuses `checkIntegral` for `F' = f` and checks that `f` is differentiable, so continuous, on the interval. It also proves every side condition that mentions `x` (denominators `≠ 0`, `log` arguments `≠ 0`, `√` radicands `> 0`, `arcsin` arguments in `(-1, 1)`, `cos ≠ 0` under `tan`) at **every** point of `[a, b]`. That proof is an interval decider: a subdivision supplied by the witness, and on each piece rational interval enclosures. These are interval arithmetic plus proved bounds for `exp`, `log`, `√`, `sin`, `cos`, `tan` and `π` (Jordan's inequality, `1 - t²/2 ≤ cos t`, `(1 + t/n)ⁿ ≤ eᵗ ≤ (1 - t/n)⁻ⁿ`, Newton steps for `√`; on `[0, ∞)` also `erf`, `erfc`, `erfi` from their defining integrals and the rational-power atom `t^(1/q)`), all `ℚ` arithmetic that the Lean kernel evaluates. Endpoints may be rationals, `π`-multiples or other constants the enclosures bound. When no condition depends on `x`, symbolic endpoints work too (`∫₀ʸ cos x`). The Rust emitter (`emit_definite_kernel_cert`) mirrors the enclosures exactly, bisects the interval until every condition is decided, and takes the antiderivative from `integrate` only when the certificate is read, so `integrate` itself does no extra work. The default `"auto"` mode tries the kernel first and falls back to the tactic interval-FTC certificate. `certificate_status["path"]` and `["kernel_detail"]` now report definite integrals as well. Improper integrals, interior or endpoint singularities and conditions mixing `x` with a parameter are refused, with the reasons `withheld_improper_integral`, `withheld_interval_singularity` and `withheld_interval_parametric`; a condition the enclosures cannot prove is reported as `withheld_interval_undecided`. On `tests/lean_definite_corpus.py` (51 integrals, six of them with `erf`, `Si`, `Ei` or rational-power answers), 49 now get a kernel certificate where the tactic emitter alone certified 12. Over the 240 distinct definite integrals the test suites compute, the kernel certifies 70 where the tactic emitter certified 11, and it covers all 11. On the integrals both paths certify, the kernel's check time (Lean profiler, excluding `import`) is lower on every one: median 0.28 s against 0.67 s, worst-case ratio 0.84. `#print axioms` lists only `propext`, `Classical.choice` and `Quot.sound`. A new Lean CI corpus, `tests/lean_definite_corpus.py`, compiles both paths. `certifiable()` gives an improper definite integral its own ledger class (`bounds=improper`), so `∫₁² x⁻²` (certified) and `∫₁^∞ x⁻²` (withheld) no longer share one.

### Fixed

- **Tactic certificates spell `π` as `Real.pi`.** They used to write `(pi : ℝ)`, which does not resolve because Mathlib's `Real.pi` is `protected`, even under `open Real`. So a definite-integral certificate with a `π` endpoint, such as `∫₀^π sin x`, did not compile.
- **Fermionic antisymmetry and permutation symmetry as exact, checkable structure (`alkahest.experimental`, Rust `alkahest_cas::many_body`).** Each claim is `proved`, `refuted` with an exact witness (a rational point and a particle swap at which a rigorous ball enclosure of `ψ(τx) ∓ ψ(x)` excludes zero), or `undecided`. Nothing is guessed, and a float is never used as a proof. Refusals are `ManyBodyError` (`E-MB-100` … `E-MB-106`).
  - **`exchange_symmetry(psi, particles, blocks=None)`** checks the adjacent transpositions for a concrete `N` with `D`-vector particles. Pair-product factors are matched up to sign in any order, then exact ℚ-polynomial identities are tried, then the sound zero test. With `blocks`, only exchanges within each spin sector are checked (e.g. `(N↑, N↓)`).
  - **`exchange_symmetry_symbolic(psi, bases, N)`** decides the claims for every `N` at once. It covers one-body sums and products, pair sums `Sum(Sum(g, j, i+1, N), i, 1, N)` and pair products (`IndexedProduct`) of symmetric or antisymmetric `g`, where the side condition is checked exactly. It also covers the Vandermonde product and `SlaterDet(φ, a, i, N)`. Each proof comes with its lemmas. A claim that is not proved is tried at `N = 2, 3, 4`, where a counterexample refutes it.
  - **`SlaterDeterminant(orbitals, orbital_vars, particles)`** has these exact closed forms:
    - the Vandermonde identity for 1D polynomial orbitals of degrees `0…N−1`;
    - `det[p_a(r_b)] · ∏ g(r_b)` for polynomial orbitals times one common factor.
  - **Log-determinant derivatives.** `SlaterDeterminant` also gives `tr(A⁻¹∂A)` and `Δ det/det` (Jacobi's formula) as exact expressions.
  - **`SlaterJastrow(up, down, U)`** builds `det↑·det↓·e^U`. It gives the spin-resolved exchange check and the exact local energy.
  - **`verify_eigenstate(psi, coords, V, E)`** decides `Hψ = Eψ` for `ψ = P·e^Q` as a polynomial identity. A parameter such as `ω` is carried as a variable, so a proof holds for every value of it.
  - **`SlaterJastrowEvaluator`** is a float64 batch evaluator of `sign ψ`, `log|ψ|`, `∇ψ/ψ` and `Δψ/ψ`, using LU and the inverse per spin block, with Padé-style pair Jastrow terms for same and opposite spins. It is parallel over points. At `N = 2, 16, 32, 70` it evaluates 6.5 M, 0.85 M, 0.26 M and 57 k points/s (3D oscillator shells, 32 threads).
  - **Validated in the test suite:**
    - free fermions in a 1D harmonic trap, `N = 2…6`: `E = N²/2` proved, plus the same for a symbolic `ω`, and for **every `N`** (with `verify_many_body`, the ground state also proved antisymmetric for every `N`);
    - Calogero–Moser at `λ = 1`;
    - 2D oscillator closed shells: `N = 3` (`E = 5`) and `N = 6` (`E = 14`);
    - the helium-like singlet and triplet;
    - negative tests.
  - **Docs:** a new "Antisymmetry and Slater determinants" section of the [many-body page](docs/mdbook/src/many-body.md).
- **`fex.lift_many_body`: many-body FEX solutions proved for every particle number `N`.**
  - **Input:** results of one skeleton at several `N`, each from `finalize_many_body`.
  - **Families:** leaf weights and energies become exact families `(P(N) + σ√S(N))/N^k`. Each family is found by exact interpolation and checked on more `N` than it has unknowns. Square factors are pulled out of the radical: `√(9/4 (N−1)²(N+1)) = 3/2 (N−1)√(N+1)`.
  - **Wave function:** a `P[log]` leaf with weight `λ` lifts to the Jastrow product `∏_{i<j} r_ij^λ`. Every other pooled leaf lifts to `exp(α Σ φ)` over `Σ_{i<j}` or `Σ_m`.
  - **Potential:** lifted from the problem's `one_body` and `pair` functions.
  - **Proof:** `alkahest.experimental.verify_many_body` (#612) proves the result for every `N`. When its canonical form leaves `√a^{2k}` from a family's radical, those powers are folded to `a^k`, an exact rewrite, and the symbolic-`N` zero test runs again.
  - **Validated:** Calogero–Moser (`ψ = ∏|xᵢ−xⱼ|² e^{−Σx²/2}`, `E₀ = N² − N/2`) and `N` coupled oscillators in `D = 3` (`log ψ = −½Σ|x_m|² + (1 − √(N+1))/(2N) Σ r_ij²`, `E₀ = 3/2 + 3/2 (N−1)√(N+1)`), each from fits at `N = 3…10` (oscillators `2…10`), are `exactly_verified` for every `N`.
- **`alkahest_check`: a Lean 4 tactic that closes your own goals with the reflective kernel.** `import Alkahest.Tactic` and the tactic proves `HasDerivAt (fun y => F) f x`, `deriv (fun y => F) x = f` and equations `a = b` of real expressions built from field operations, numeral powers, `π`, `exp`, `log`, `log |·|`, `sqrt`, the trigonometric, inverse-trigonometric and hyperbolic functions, with any other subterm of an equation treated as an atom. It reifies the goal into `Alkahest.Kernel.AExpr`, takes the hypotheses `e ≠ 0`, `0 < e`, `0 ≤ e`, `a < b` (and conjunctions) from the context, and closes the goal with `integral_sound`, `deriv_sound` or `checkEq_sound`, whose premise Lean's kernel decides with `decide +kernel`. Alkahest is an untrusted oracle, as in `polyrith`: a wrong witness makes the tactic fail and cannot prove a false goal.
  - `alkahest_check` first computes a relation-free witness in Lean, which proves polynomial and rational-function identities in the atoms and most derivatives of compositions with no oracle at all. A goal that needs kernel relations (`sin² + cos² = 1`, `u·u⁻¹ = 1`, `√u² = u`, addition formulas) takes a witness: `alkahest_check using w`.
  - `alkahest_check?` suggests the self-contained `alkahest_check using ⟨…⟩` to paste. With `set_option alkahest.oracle "python3 -m alkahest.lean_oracle"` the tactic asks Alkahest for the witness online; without it, `alkahest_check?` prints the JSON query, and `alkahest.experimental.lean_witness(query)` (or `python -m alkahest.lean_oracle`) answers it offline, naming any side condition the hypotheses must add.
  - A missing differentiability condition is reported in Lean syntax (`x ≠ 0`), so a human or an agent can prove it and retry. The new mdBook page "The `alkahest_check` tactic" covers usage for theorem-proving agents. The Lean CI job runs `lean/test/TacticSmoke.lean` (offline) and `lean/test/TacticOracle.lean` (through the Python oracle).
  - Rust: `alkahest_cas::kernel_witness` computes the witness for a goal given as kernel data, mirroring the checker exactly (`KernelWitness`, reason `withheld_query_unparsable` for malformed data).
- **Rigorous energy bounds for trial wavefunctions** (`alkahest.experimental.rayleigh_bound`, `temple_bound`, `weinstein_bound`, `energy_moments`, `derive_e1_lower`; Rust `validated::rayleigh`). For `H = −(1/2m)Δ + V` and a trial `ψ`, `rayleigh_bound` certifies `E₀ ≤ ⟨ψ,Hψ⟩/⟨ψ,ψ⟩` with a rigorous enclosure. `temple_bound` adds Temple's lower bound, from a proved lower bound `ε₁` on the first excited level that the caller supplies or that alkahest derives by comparison with a harmonic or hydrogenic operator. `weinstein_bound` gives an interval that contains some point of the spectrum, which need not be `E₀`. Each result reports its tier:
  - **exact**: closed-form integrals. This tier covers polynomial × Gaussian trials in Cartesian coordinates (Isserlis moments, including Calogero–Moser `1/(x_i−x_j)²` terms cancelled by a Jastrow factor), polynomial trials on a Dirichlet box, radial Slater or Gaussian trials with Laurent-polynomial potentials, and Hylleraas-coordinate trials `P(r₁, r₂, r₁₂) e^{−a r₁ − b r₂}` (with `ln 2` and `π²` terms in `‖Hψ‖²`).
  - **validated_quadrature**: Taylor-model quadrature for Cartesian `n ≤ 3` or radial trials, with no tail bound needed, because it certifies the polynomially cut-off trial `ψ·Π(1 − (x_i/L)^{2p})²`, itself a valid trial.
  - **monte_carlo**: Metropolis with batch-means confidence intervals, used only on request and labelled `rigorous=False`, `STATISTICAL, NOT A BOUND`.

  `tier="auto"` never falls back to Monte Carlo. Results carry the interval, the tier, the assumptions (domain, boundary conditions, the `ε₁` used and its source) and a derivation log. Validation, all exact: for helium with `e^{−27/16 (r₁+r₂)}` the upper bound is `−729/256` and the Temple interval contains `−2.9037…`; for Hooke's atom at `ω = 1/2` the trial has zero variance and `E = 2`; for Calogero–Moser at `N = 2, 3` the energy is `E₀ = ωN/2 + ωλN(N−1)/2` with zero variance. New refusals `E-MB-200…207`; `TaylorModel::integrate_normalized` integrates a Taylor model over `[−1,1]ⁿ`. Documented in a new section of the [many-body page](docs/mdbook/src/many-body.md#rigorous-energy-bounds-for-trial-wavefunctions).
- **`alkahest.fex`: variational Monte Carlo for many-body candidates** (`docs/mdbook/src/vmc.md`). Trial wavefunctions are handled through `v = log|ψ|`: a FEX candidate (`fex.FexAnsatz`, evaluated by the fused exact-jet evaluator, log or Rayleigh form), a Padé–Jastrow pair factor `exp(Σ a r/(1 + b r))` (`fex.PadeJastrow`), a parameter-free factor such as a Slater determinant (`fex.FixedFactor`, with an adapter for a compiled Slater–Jastrow evaluator), and products of these. `fex.Sampler` samples `|ψ|²` with vectorised all-particle Metropolis–Hastings or Langevin drift–diffusion moves (capped quantum-force drift and a Metropolis–Hastings correction), burn-in with step adaptation to a target acceptance, then a fixed step and thinning. `fex.vmc_energy` returns a `VMCEstimate`: the mean local energy `Hψ/ψ` with a blocked, autocorrelation-aware error bar (`fex.reblock`: Flyvbjerg–Petersen with the Lee–Booth–Thom–Alavi block choice), the variance of `E_L` and the integrated autocorrelation time. `fex.vmc_optimize` / `fex.vmc_fit` minimise the energy (low-variance estimator `2⟨(E_L − Ē)(O − Ō)⟩`), the variance of `E_L`, or a mixture, with stochastic reconfiguration (default), Adam or SGD. Every sampled number is labelled `status = "statistical"` and never certifies anything; exact proofs remain `finalize_many_body`'s.
- **`fex.Problem.many_body(..., loss="vmc")` and `fex.vmc_search`.** `solve_many_body` on such a problem fits every canonical skeleton to the variance of `E_L` on collocation points redrawn from `|ψ|²` of the best candidate each round, scores the best by a VMC energy run, and ranks by energy, then (within the error bars) by the variance of `E_L`. Exact but unnormalisable solutions of the log-form equation are refitted from sign-flipped starts or dropped before scoring. The scale redundancy of `log(α s + β)` slots is normalised away so `finalize_many_body` can snap the result (Hooke's atom: `log(1 + r₁₂/2) − (r₁² + r₂²)/4`).
- **Kato cusp conditions.** `fex.cusp_coefficient` gives `c = 2μ q₁q₂/(2l + D − 1)` (`−Z`, `½`, `¼` in 3D; Kato 1957, Pack & Byers Brown 1966, Pan & Sahni 2003 for `D ≥ 2`). `fex.cusp_conditions` checks a closed-form `log ψ` exactly at every electron–electron and electron–nucleus coalescence (a one-sided symbolic limit of `∂_r v`, the other particles kept symbolic), reporting `satisfied` / `violated` with the exact limit / `undecided`. `PadeJastrow` fixes its amplitudes by the cusps (spin-resolved), and `vmc_optimize(cusps=...)` adds a cusp penalty for free FEX candidates.
- **Validation (`benchmarks/fex/bench_vmc.py`).** All VMC numbers are statistical (1σ). Calogero–Moser at `N = 4, 8` and coupled oscillators at `N = 2` (Moshinsky, `k = 4`) and `N = 8` reach the exact energies with zero variance (SR from a perturbed start recovers the exact weights); the `loss="vmc"` search finds the Calogero ground state (then proved by `finalize_many_body`) and Hooke's atom at `k = ¼` exactly (`E = 2`, closed form snapped, electron–electron cusp proved; the log-form zero test leaves its residual `unverified`). Helium (reference `−2.903724…` Eh, Nakashima & Nakatsuji 2007): screened hydrogenic `−2.8462 ± 0.0021` (exact for that trial `−2.84765625`), `Z = 2` × cusp-fixed Padé `−2.87910 ± 0.00072`, free exponent × Padé `−2.89138 ± 0.00043`, the FEX template `e^{−α(r₁+r₂)}(1 + c r₁₂)` `−2.89128 ± 0.00082`. Enforcing the cusps cuts the variance of `E_L` near coalescences by two to three orders of magnitude (`48.7 → 0.027` at `r₁₂ < 0.1`).
- **The per-point hooks of the FEX evaluator are faster.** `Evaluator.jets` at arbitrary points runs in parallel over the points (it was a serial loop), and `jets`, `jet_vjp` and `value_jacobian` tabulate only the many-body leaves the candidate uses instead of every operator of the template's table. Metropolis walker moves per second go from 0.10 M to 0.36 M (Calogero, `N = 32`) and from 0.05 M to 0.25 M (3D oscillators, `N = 32`); one SR step from 339 ms to 109 ms and from 416 ms to 134 ms (`benchmarks/fex/bench_vmc.py throughput`, shared 32-core machine). The search path is unchanged.
- **Errors `E-MB-150` … `E-MB-155`** (`FexError`): malformed VMC options, a trial wavefunction that does not fit the problem, a sampler that cannot start or never accepts, a non-finite local energy, a malformed cusp specification, a non-finite optimiser step.

## 3.15.1 — 2026-11-28

A patch release that undoes two performance regressions of 3.15.0 and adds an install extra for `alkahest.fex`. Compiling a large expression is back to 3.14 speed: `jit_compile_large` takes 0.27 s, down from 1.08 s with 3.15.0, and every compiled function computes the same bits as before. `integrate` no longer repeats the same verification, simplification and cancellation inside one call, which partly recovers `integrate_batch` (9.5 → 8.1 ms; 3.14.0 took 6.1 ms) with answers, derivation steps and Lean certificates byte-identical to 3.15.0. The rest of that gap is the extra search behind 3.15.0's integral forms, which are kept rather than traded back for speed. `pip install "alkahest[fex]"` installs NumPy for `alkahest.fex`, and the Finite Expression Method is now credited to its authors, Senwei Liang and Haizhao Yang, in the FEX guide, the module docstring and the README.

### Performance regressions fixed

- **Compiling a large expression is back to 3.14 speed.** The website's `jit_compile_large` case (`compile_expr` of 2000 damped oscillatory terms in `x, y, z`, about 14 000 nodes) took 1.08 s with the 3.15.0 wheel against 0.25–0.37 s with 3.14.0. It now takes 0.27 s, and it evaluates faster than with 3.15.0 too (23.5 against 27.5 µs per point). None of the changes alters the floating-point operations a function performs: on every expression checked (a corpus of polynomials, rational and transcendental sums, and the method-of-lines kernels), the results are the same bits as with 3.15.0. There were four causes, all in the Cranelift backend and the Horner pass:
  - **The two-lane vector loop is skipped where calls dominate.** Each math-library call in the vector loop becomes two calls, with the lanes split and rejoined and every live vector spilled around them. For call-heavy code that is slower than the scalar loop (2000 terms: 24.5 against 18.6 µs per point; `trig30`: 650 against 600 ns), and it doubled the compile time. The vector loop is now used only with at least 16 arithmetic operations per call. The kernels it was added for have no calls and keep it.
  - **The vector loop's tail no longer needs a second copy of the body.** A last odd point runs the vector body with the point in both lanes and keeps lane 0. Before, the column entry point held a vector body and a full scalar body for the tail.
  - **Wide sums are added up as their terms are computed.** A 2000-term sum was summed only after all 2000 terms had been computed, which kept them all live at once. Register allocation of that one-block function made up most of the compile time. Sums of 32 or more terms are now folded term by term, with the same additions in the same order. In a large call-heavy function (over 4096 nodes) `sqrt` also goes back to its library call, as in 3.14. The inline instruction made register allocation of each such function about three times slower (222 against 69 ms).
  - **The Horner pass no longer spends quadratic time on sums of unrelated terms.** When no two remaining terms share an atom, the scheme builder recursed once per term and recounted every atom at each level: about 150 ms for the benchmark sum, whose scheme is then rejected. It now computes that order directly and makes the same pool calls in the same order, so the nodes it builds get the same ids.
- **`integrate` no longer repeats the same verification, simplification and cancellation inside one call.** With the 3.15.0 wheel the website benchmark `integrate_batch` (16 textbook integrands) took 9.5 ms, against 6.1 ms with the 3.14.0 wheel. Almost all of the increase came from one integrand, `∫x²·eˣ·sin x`. Since #599 its first by-parts residual is closed by a nested by-parts search, about 30 sub-integrations that verify, simplify and `cancel` the same expressions many times over. Within one outermost `integrate` call, the antiderivative gate (`verify_antiderivative_status`), `simplify`, `simplify_expanded` and `cancel` now answer a repeated input from a memo. Each memo is bound to that call's pool, is not used under ambient assumptions, never stores a result reached after a budget trip, and is dropped when the call returns. All four are pure functions, so a repeated call reaches the same result and interns no new node. The memo therefore changes no answer, and it leaves the term order of later answers alone, which depends on node-creation order. Measured on one machine, comparing two builds of the same source with and without the change: `∫x²·eˣ·sin x` takes 3.5 ms instead of 5.2 ms, and `integrate_batch` 8.1 ms instead of 9.9 ms. Answers, derivation steps and Lean certificates are byte-identical to 3.15.0 on the 51-problem calculus suite, the 171-problem Rubi hard tier and the Lean integration corpora. The certified counts are unchanged. The rest of the gap to 3.14 is the extra search this answer needs, plus the real-valued-log rewrite of #599 (about 0.3 ms across the batch). Both produce the answers 3.15.0 returns, so they are kept.

### Added

- **`fex` extra: `pip install "alkahest[fex]"` installs NumPy (`>=1.23`) for `alkahest.fex`.** NumPy stays out of the core dependencies; 1.23 is the first release with the public `np.from_dlpack` that `fex` uses for DLPack input.

### Changed

- **`import alkahest.fex` without NumPy raises `ImportError: alkahest.fex requires NumPy: pip install 'alkahest[fex]'`** (chained from the original error) instead of a bare `ModuleNotFoundError: No module named 'numpy'`. `import alkahest` is unaffected.

### Documentation

- **The Finite Expression Method is credited to Senwei Liang and Haizhao Yang.** The FEX guide has an "Origin and credit" section citing the original paper (arXiv:2206.10121, 2022; JMLR 26(138), 2025) with BibTeX, the authors' reference implementation, and the committor (Song–Cameron–Yang, arXiv:2306.12268) and PIDE (Hardwick–Liang–Yang, arXiv:2410.00835) papers that `Problem.dirichlet` and `Problem.pide` implement. The `alkahest.fex` docstring, the README, the Python API table, the Sphinx install notes and the landing page carry a short credit line.

## 3.15.0 — 2026-11-27

The headline is an experimental PDE solver stack: a jet layer, PDE problems and `classify_pde` (M0); `pdsolve` for first-order equations by characteristics (M1); canonical forms, factorisation and the Laplace cascade for second-order equations (M2); Sturm–Liouville eigenproblems and transform methods (M3); separation of variables and eigenfunction series (M4); Green's functions (M5); Lie point symmetries, conservation laws and linearising transformations (M6); and exact stencils, von Neumann analysis and a compiled method of lines (M7), followed by system classification, n-D coordinates, Krylov method-of-lines solves and further Green's functions (G4, G5, G7). Symbolic answers are verified by substitution: on 400 problems of Abbasi's first-order chapter `pdsolve` answers 262 with no unverified answer, against 188 for Mathematica 14.3. `alkahest.fex` adds a Finite Expression Method engine whose fits `finalize` turns into exact closed forms, proved for every dimension `d`; with symbolic pruning the cubic Schrödinger equation is solved at every `d` from 6 to 48. Lean certificates move to Lean 4 / Mathlib v4.36.0 and are checked by a verified reflective kernel, `Alkahest.Kernel`; certified integrals go from 1/48 to 37/48 on the standard suite and from 7/135 to 100/135 on the Rubi hard tier. `integrate` answers 170 of the 171 Rubi hard-tier problems (135 in 3.14.0) and returns real-valued logarithms from every route, and `dsolve` gains Airy, Bessel, elliptic (℘, Jacobi), Hermite/Laguerre and Lagrange classes. On one thread cyclic-7 takes 2.3 s (was 25.1 s), katsura-7 lex 3.8 s (was 34.1 s), the Fateman-15 product 12.9 ms (was 28.3 ms), and compiled `(1+x+y)^20` about 35 ns per point (180–190 ns in 3.14.0). Behaviour changes, including `∫1/x = log|x|` and the new Lean toolchain, are listed under Changed.

### Added

#### Integration

- **More transcendental and trigonometric integrals, and special-function answers with non-trivial arguments.** On the 171-problem Rubi independent-suite tier, `integrate` now solves 154 problems (was 135), every answer verified by differentiation and none wrong; on the 45-problem standard suite, `∫ dx/cosh x` (`2·atan(eˣ)`) is the newly solved one. Each new route gates its candidate against the integrand before returning it, and none of them can produce a non-elementarity verdict.
  - Rational functions of one exponential `u = e^{g·x}`, including hyperbolic functions and constant-base powers rewritten into that form: `sech`, `csch`, `coth`, their powers and products, `eˣ/(3e^{2x} + 2)`, `e^{x+1}/(eˣ + 1)` (`e·log(1 + eˣ)`), `10ˣ·eˣ`. Integrands that are not rational in a single exponential after the rewrite (`x·sech²x`) are handed to the Risch tower as plain exponentials.
  - Bioche's `u = cos x` and `u = sin x` substitutions for rational functions of `sin`/`cos` that are odd under `x ↦ −x` or `x ↦ π − x` (`sin x/(sin²x + 1)`); the `atan(P(t))` form of half-angle integrands `c·P′/(P² + k)` (Jeffrey's continuity examples, whose `RootSum` the half-angle route cannot verify); trig rational functions at several commensurable angles or with only monomial denominators (`cos x/(sin x·(1 + tan(x/2)))`, `cot x·(tan x − sec x)`), reduced to one angle first; and `∫ cot²u = −cot u − x`, continuous where the integrand is.
  - After a non-elementary verdict (or when nothing else closes the integral), a structured post-pass beside the existing `erf`/`Ei` table: the `Ei` part of `R(x)·e^{g(x)}` for non-linear rational `g`, found as the constant residue `c ≡ R·g/g′ (mod p)` at the zeros of `g` with the elementary rest handed back to the integrator (Hebisch: `Ei(x/(x² + 2))` and `(x² + 2)·e^{x/(x²+2)} + Ei(x/(x² + 2))`); the `li` part of `R(x, log x)` (Bronstein: `li(x) + ½log(x + log x) − ½log(x − log x)`); derivative-divides substitutions whose reduced integral goes through the **full** integrator, including through an invertible inner function (`Si(eˣ)`, `Ci(eˣ)`, `Ei(x + eˣ)`, `½li(x²)`, and the elementary `∫ x³·e^{asin x}/√(1 − x²) dx` via `u = asin x`); and `₂F₁` for binomial integrals `xᵐ(a + b·xⁿ)ᵖ` with `n ≤ 4` (`∫ x/√(1 − x³) dx = x²/2·₂F₁(½, ⅔; 5/3; x³)`). These answers are classified as non-elementary closed forms (`integrate_classified`, `special::basis_functions_used`), and their derivation step is `special_function_integral`.
  - The substitution routes return real-valued logarithms (`log|a|`, or `log(−a)` where `a` is never positive on the integrand's real domain): `∫ sin x/(sin²x + 1) dx` used to come back with `log(2cos x − 2√2)`, negative on all of ℝ and so correct only up to an imaginary constant.
  - `erfi`, the imaginary error function, as a registered primitive (derivative, `f64` and ball kernels, parser, Python `alkahest.erfi`), and the Gaussian matchers for a provably positive leading coefficient: `∫ e^{x²} dx = (√π/2)·erfi(x)`, shifted and scaled Gaussians and even moments `x²ⁿ·e^{a x²}`.
- **More algebraic integrals are answered**, each one checked by differentiating it back on every real component of the domain. On the Rubi hard tier Alkahest goes from 135/171 to 143/171 (Charlwood 33/50 → 39/50) with no wrong answers, and the standard suite's last algebraic miss is closed.
  - **Chebyshev's `∫ x dx/√(x⁴+10x²−96x−71)`**, the textbook elementary genus-1 integral (Trager 1984), now returns `⅛·log(x⁸ + 20x⁶ − 128x⁵ + … + (x⁶ + 15x⁴ − … + 781)·√(…))`. Its residues sit at the two places over ∞, which the existing genus-1 models both sent to the origin, so FIND-ORDER answered "not decided". A new model for quartics whose leading coefficient is a rational square keeps those two places apart (`T = y/s + x² + (b/2)x`). FIND-ORDER now decides these divisors completely, by Mazur's bound. The twin `x⁴+10x²−96x−72` is certified non-elementary.
  - **Two square roots, or a square root of a rational function**, such as `√x·(x+1)^{5/2}`, `x/(√(1−x²)·√(1+x²))` or `√((x²−1)/x²)`. The integrand is normalised exactly in `ℚ(x)(√P, √Q)` and each Galois-eigen piece is integrated with a single polynomial radicand. The answer is written back in the integrand's own radicals, so it holds on every branch the integrand does.
  - **Radicals of one linear radicand with different indices** (`1/(x^{1/3}+√x)`) are rationalised by a single `s = x^{1/6}`, and two square roots of linear polynomials by `s = √L₁`.
  - **Quartics symmetric under `x ↦ c/x`**, `∫(x²+1)dx/((1−x²)√(x⁴+1))` and its sibling, via `t = x + c/x`. The curve drops from genus 1 to genus 0, and the log part with coefficients over `ℚ(√2)` comes out of the genus-0 engine.
  - **Binomial differentials** `x^m(a + bx^n)^p` in Chebyshev's three elementary cases. Outside them the integral is certified non-elementary (`E-INT-004`), but only once every other route, including the elliptic closed forms, has declined.
  - **Transcendental × algebraic with a radical in a denominator**, such as `asin(x)/(1+√(1−x²))`, `log(x+√(x²+1))/(1−x²)^{3/2}` and `x·atan(x+√(1−x²))/√(1−x²)`. The algebraic cofactor is rationalised before by-parts and termwise integration. `∫R(x)√(k²−x²)` with a rational `R` keeps its `asin` as an `asin`, rather than turning it into an Euler-substitution `atan` that a later by-parts step cannot recognise.
- **The remaining hard integrals of the Rubi independent suite.** Each answer is checked by differentiation against the integrand, and on the hard tier there are no wrong answers.
  - **Pseudo-elliptic integrals by a norm equation.** A third-kind integral `∫N/(D·√P)` whose residue divisor is torsion has a logarithmic part `c·log(p + q√P)`, or `c·atan(q√P/p)` when the divisor is anti-invariant under conjugation. The polynomials `p`, `q` solve a *linear* system once a square root of `±P` modulo `Dᵏ` is known: a root of the form `c·tʲ` modulo `D`, lifted by Newton's method. Charlwood #5, `∫cos²x/√(cos⁴x + cos²x + 1)`, which Mathematica answers with `EllipticPi`, is elementary: `⅓·atan(tan x·√(tan⁴x + 3tan²x + 3))`.
  - **Two square roots whose radicands differ by a constant** are rationalised together by `s = √R₁ + √R₂`, where the radicands are linear-fractional with a common denominator: Charlwood #3, `∫asin(√x − √(x+1))`.
  - **A radical function of one `sin θ` or `cos θ` alone** is integrated by `s = sin θ`, keeping the sign of `cos θ` explicit: `∫h(sin θ)dx = sign(cos θ)·G(sin θ)`. This covers Charlwood #41, `∫√(1 + sin x)·log(sin x)`, and `∫√(1 ± sin x)`, `∫√(1 ± cos x)`. When the reduced integral has a radical pair (`√(1/s + 1)`, `√(1/s − 1)` from `sec x`), the pair substitution is tried on it.
  - **By parts.** On the caller's own integrand, a first-step residual larger than the integrand gets one attempt to close, where it used to be abandoned. Inside that attempt one more level of by-parts nesting is allowed. This covers Bronstein #7, `∫(x − tan x)/tan²x = −x²/2 − x·cot x`, Charlwood #46, `∫x·log(x²+1)·atan²x`, and Charlwood #9, `∫sin x·atan(√(sec x − 1))`.

#### Ordinary differential equations

- **`dsolve`: Airy, Bessel and `y`-free second-order equations.** `y'' + p·y' − (a·x + b)·y = 0` gives `e^{−px/2}·Ai/Bi(a^{1/3}(x + b/a))`. The Bessel family `x²y'' + (1 − 2α)x y' + (±β²γ²x^{2γ} + α² − ν²γ²)y = 0` gives `x^α·J_ν/Y_ν(βx^γ)` (or `I_ν/K_ν`), which covers Bessel's equation, scaled arguments, the modified equation and the `x^α u(βx^γ)` transforms. A nonlinear equation without `y`, `F(x, y', y'') = 0`, is reduced to first order in `p = y'` (`y'' = y'²` gives `y = C2 − log(C1 − x)`). Every solution is verified by substitution like the other classes.
- **`dsolve`: exact characteristic roots.** Constant-coefficient and Euler–Cauchy equations of any order, homogeneous or forced, no longer pass through floats. The characteristic or indicial polynomial is factored over ℚ by FLINT. Each irreducible factor's roots are given in closed form: rational, quadratic radicals, Cardano with real cube roots or the trigonometric form for cubics, and a Ferrari split into two real quadratics for quartics. Degree five and up uses `RootOf` when the roots are real. `y''' − y = 0` now gives `e^{−x/2}cos(√3x/2)` where it used to give `cos(0.866…·x)`, and `y'''' + y = 0` (λ⁴ + 1, irreducible over ℚ) now solves. Undetermined coefficients are exact: they are solved over ℚ(i) from the Taylor coefficients of the characteristic polynomial at `a + ib`, including resonance and repeated complex roots. Euler–Cauchy equations are recognised at every order.
- **`dsolve`: autonomous and further second-order classes.** `F(y, y', y'') = 0` is reduced through `p(y) = y'` to first order, then integrated as `x + C₂ = ∫ dy/p(y)`. The result is inverted for `y` when the quadrature allows it (`y·y'' = y'²` gives `y = e^{C₁(x+C₂)}`), and is otherwise returned as an implicit relation that is verified by implicit differentiation, with `y'` and `y''` eliminated and the residual sampled on the curve. Linear equations with polynomial coefficients are searched for polynomial solutions by an exact null-space computation, and then for weighted solutions `w·(polynomial)` with `w = a₂^{±1/2}` or `e^{±x}, e^{±x²}, …`. This solves the Legendre and Chebyshev equations at integer parameter outright. Bernoulli equations accept a symbolic exponent, and Riccati equations a particular solution `a/x + b`. `dsolve`'s quadratures also try folding `exp(k·log u) → u^k`, and scaling a symbolic parameter out of the variable, before giving up.
- **`dsolve` inverts elliptic quadratures for autonomous equations.** `y'' = f(y)` whose energy integral `∫dy/√(2F(y) + C₁)` is elliptic now returns the classical closed form instead of declining: `y'' = 6y²` gives `y = WeierstrassP(x + C2, 0, C1)` (any quadratic `f`: a shifted, scaled `℘` with `g₂ = (b² − 4ac)/12`); a cubic without constant term after the shift gives Jacobi `cn` (`y'' = y − y³`: `y = √(2C₁/(2C₁ − 1))·cn((x + C₂)/√(2C₁ − 1) | C₁)`) or `nc(… | ½)` (`y'' = 2y³`); the pendulum `y'' + k·sin y = 0` gives `y = 2·am(√(k/C₁)(x + C₂) | C₁)`. Liouville's `y'' = a·e^{by}` gives `y = (1/b)·log(C₁²/(2ab·cos²(C₁(x + C₂)/2)))` (`cosh` when `ab < 0`). Every answer goes through the ordinary substitution gate.
- **Second solutions of Hermite's and Laguerre's equations.** Reduction of order now closes `∫R(x)·e^{g(x)} dx` for rational `R` and linear or quadratic `g` as elementary + one `Ei`/`erf`/`erfi` term (Hermite reduction against `e^g`, a linear system over ℚ; a pole the special basis cannot carry is a decline). `y'' − 2xy' + 4y = 0` returns `C1·(x² − ½) + C2·(… e^{x²} … erfi(x))`, `xy'' + (1 − x)y' + y = 0` returns an `Ei(x)` second solution, and Gaussian first solutions (`y'' + xy' + y = 0`) are now found. `erfi(z)` is written `−i·erf(i·z)`, the parser's spelling.
- **Lagrange (d'Alembert) equations in parametric form.** `y = x·f(y') + g(y')` (Clairaut excepted, which stays explicit) is solved through the linear equation for `x(p)`: Rust `dsolve_parametric` → `ParametricReport { branches: [ParametricBranch { parameter, x_of_p, y_of_p, constants, method }], singular }`; Python `experimental.dsolve` returns `form == "parametric"` with `x_of_p`, `y_of_p`, `parameter` and `singular_solutions` when no explicit or implicit class answers. The curve is verified by `F(x(p), y(p), p) = 0` and `y'(p) = p·x'(p)`, each singular line by substitution.

#### PDE solver stack (milestones M0–M7, gap rounds G4, G5 and G7)

- **A PDE foundation layer (experimental, milestone M0 of the PDE plan).** The groundwork every PDE solver tier builds on, in `alkahest_cas::pde` and `alkahest.experimental`; no kernel node is added — unknowns are applied undefined functions `u(x, t)` and partials the existing `Derivative` head.
  - `Function("u")(x, t)` builds an unknown, `D(f, x, t)` / `D(f, x, 3)` takes mixed and higher partials, and `diff(expr, var, n)` now takes an order. `parse` accepts a `Function` in `symbols`, so `Derivative(u(x, t), x, t)` round-trips.
  - `JetSpace(independent, unknowns, max_order)`: the multi-index bijection `Derivative(u(x, t), x, t) ↔ u_xt` with stable names (`u`, `u_x`, `u_xt`, `u_xx`; `u_x1_x2` for long variable names), the total derivative `D_{xᵢ}`, prolongation, and conversion to a polynomial system in the jets (numerators plus non-vanishing denominators) for `GroebnerBasis` / `rosenfeld_groebner`. The ODE spellings — `dsolve`'s `y'`, `functions_to_symbols`' `q_dot`, the DAE's `dy/dt` — are naming conventions of the same map (`to_ode_input`, `dae_pairs`); the old entry points are unchanged. `functions_to_jets` is the multi-variable `functions_to_symbols`.
  - `PDE(eq | [eqs], u | [u, v])` with `.on(domain)`, `.bc(...)`, `.ic(...)`, and domains `Interval`, `HalfLine`, `Line`, `Box`, `Disk`, `Ball` and products of them (`Interval(x, 0, L) * HalfLine(t, 0)`). Disks and balls carry their data for the separation-of-variables milestone.
  - `classify_pde`: order; linear / semilinear / quasilinear / fully nonlinear; homogeneity and constant coefficients; elliptic / parabolic / hyperbolic / ultrahyperbolic from the principal symbol, with **regions** for variable coefficients — the discriminant's real roots are isolated exactly, so Tricomi's `y·u_xx + u_yy` is hyperbolic for `y < 0`, parabolic on `y = 0` and elliptic for `y > 0`, and `(x² − 2)u_xx + u_yy` gets `RootOf` ends `±√2`; `solution_dependent` when the principal coefficients depend on the solution. Named equations are recognised by exact decomposition into jet monomials, however the equation is scaled or spelled: heat, wave, Laplace, Poisson, Helmholtz, transport, Burgers (viscous and inviscid), KdV, Fisher–KPP, sine-Gordon (both forms), Klein–Gordon and telegraph, with their constants and the conditions on them (`c² > 0` for a symbolic wave speed). A 40-equation table is in the tests.
  - `verify_pde_solution(pde, u, bcs, ics)`: substitutes the candidate into every equation and condition (derivatives at any argument included) and reports each residual with the `zero_test` status — `proved_zero` is symbolic, never sampled; numeric ball evidence can only refute. The overall `status` uses `integrate`'s vocabulary plus `refuted`. Arbitrary functions in a general solution stay symbolic (`F1(x − c t) + F2(x + c t)` verifies for the wave equation); when that is inconclusive they are also instantiated with concrete test functions, which can refute but never certify. `ArbitraryFunctions` hands out fresh `F1, F2, …` like `dsolve`'s `C1, C2, …`.
  - New reserved heads. `Sum(body, k, lo, hi)` is a binder that `subs` respects (shadowing and capture-avoiding renaming, as for `RootSum`), with symbolic bounds, term-wise `diff`, numeric evaluation once the bounds are integers, `truncate`, `coefficient`, `expand_sum` and `simplify_sums`. Indexed symbols `Indexed(x, i)` (`IndexedBase("x")[i]`) are variables with `∂xᵢ/∂xⱼ = KroneckerDelta(i, j)`, so for a symbolic dimension `d`, `laplacian_indexed(Sum(x[i]²/2, i, 1, d), x, 1, d)` is exactly `d`. `RootOfFamily(F, λ, n, branch)` is the `n`-th root of a transcendental equation such as the Robin condition `h sin λ + λ cos λ = 0`, with certified ball-arithmetic enclosures (every piece of `(0, λₙ]` is certified root-free or holding exactly one root; anything else is refused with `E-PDE-031`) and exact derivatives in its parameters by implicit differentiation.
  - `laplace_transform` and `fourier_transform` act on unknowns and their derivatives: `L{u_t − u_xx} = s·U(x, s) − u(x, 0) − U_xx(x, s)`, `F{u_xx} = (2πiξ)²·û(ξ, t)` (the module's existing convention), with the transformed unknown an undefined function so the result feeds back into the rest of the library. Before, these raised "no rule".
  - Error codes `E-PDE-001 … E-PDE-040` (`PdeError`), documented in the errors reference.
- **`pdsolve`: first-order PDEs (experimental, milestone M1 of the PDE plan).** `alkahest.experimental.pdsolve(problem_or_eq, u, hint=None, ics=..., solvefun="F", all=False)` (Rust `alkahest_cas::pde::pdsolve`) returns a `PdeSolution` with `value`, `kind` (`general` / `particular` / `implicit` / `complete_integral` / `singular_integral`), `method`, `side_conditions`, `verification`, `steps`, `constants` and `alternatives`. **Every answer is verified before it is returned** — explicit ones by M0's `verify_pde_solution` with the arbitrary functions `F1, …` kept symbolic, implicit relations `Φ(x, u) = 0` by implicit differentiation plus the data checked on the relation — and a candidate that does not verify is discarded and named in the refusal, never returned.
  - The solver is a dispatcher over method tiers (`pdsolve_hints()`, `alkahest_cas::pde::TIERS`); later milestones add rows to the table. The first-order tiers: linear and semilinear `Σ aᵢ(x) u_{xᵢ} = c(x, u)` in any number of variables (first integrals of the characteristic system, then the reduced ODE along characteristics — solved directly when it is linear in `u`, by `dsolve` otherwise); quasilinear equations by Lagrange's method (`F1(ξ₁, ξ₂) = 0`, explicit when `u` isolates); Clairaut (complete and singular integrals), `f(p, q) = 0`, `f(u, p, q) = 0`, additively separable / Hamilton–Jacobi equations, and Lagrange–Charpit with Charpit's system restricted to the equation's surface.
  - First integrals come from vanishing characteristic components, from pairs `dxⱼ/dxᵢ` solved by `dsolve` or as separable quadratures after eliminating a third variable through an integral already found, and from an ansatz search over monomials and logarithms solved as a linear system over `ℚ(parameters)` (the integrable combinations `x + y + u`, `x² + y² + u²`). Quadrature falls back to integration by parts and to `t = e^{λv}` for hyperbolic and exponential integrands with symbolic `λ`.
  - Cauchy problems: data `u(curve) = φ` (typically `.ic(u(x, 0), f(x))`). The data manifold must be non-characteristic — an identically vanishing Jacobian refuses with `E-PDE-052`, a non-constant one is a `side_conditions` entry — and the parameters are eliminated by isolation, the polynomial solver or the transcendental solver. For `u_t + c(u) u_x = 0` the breaking time `t_b = t₀ − 1/min g′` (`g = c(f)`) is the side condition `t_b − t > 0`; `u_t + u u_x = 0, u(x, 0) = sin x` returns the implicit `u = sin(x − u t)`.
  - **Unevaluated integrals as answers.** A new reserved head, `Integral(f, t, lo, hi)` (and the indefinite `Integral(f, x)`, defined as `∫₀ˣ`), is available as `alkahest.experimental.Integral`. `diff` applies the Leibniz rule and the fundamental theorem; `subs` treats `t` as bound; f64 evaluation uses Gauss–Legendre quadrature; it prints and parses. When a characteristic quadrature has no closed form — an arbitrary coefficient `f(x)`, a symbolic power such as `tanh(λx)^k`, or a non-elementary integrand — `pdsolve` answers with `Integral(…)`. The answer is still verified exactly: verification merges `Σ cᵢ ∫ fᵢ dt` into one integral and proves its integrand zero, and a numeric value never certifies.
  - Characteristic ODEs beyond `dsolve` are handled by heuristics that keep symbolic parameters. Each candidate first integral is checked exactly:
    - linear and Bernoulli equations (symbolic exponent) by integrating factor;
    - separable equations, including ones written as a sum;
    - `y′ = F(κx + y)` by substitution;
    - exact equations, and equations made exact by an integrating factor `μ(x)` or `μ(y)`;
    - Riccati equations with a particular solution `c₁h + c₀`, where `h = x^e` or `e^{λx}` with the exponent found by balancing the coefficients (`y′ = a xⁿ y² + b m x^{m−1} − a b² x^{n+2m}` ⇒ `y_p = b x^m`).
  - Corpus (`tests/pde_corpus/`, a regression test asserts no unverified answer and no lost solve), verified solves against Mathematica 14.3 (`DSolve`, answers checked by substitution with `FullSimplify`) and SymPy 1.14 (`pdsolve` + `checkpdesol`) run locally; "closed" excludes answers containing an unevaluated integral (Mathematica's `Inactive[Integrate]`):

    | corpus | problems | Alkahest (closed + with `Integral`) | Mathematica 14.3 (closed + unevaluated) | SymPy 1.14 |
    |---|---|---|---|---|
    | SymPy's `test_pde.py` | 25 | 25 (25 + 0) | 25 (25 + 0) | 24 |
    | textbook (Debnath, Sneddon, Evans) | 46 + 1 must-refuse | 46 (46 + 0) | 39 (39 + 0) | 13 |
    | Abbasi benchmark, first-order handbook chapter, first sample | 155 | 102 (28 + 74) | 82 (65 + 17) | 12 |
    | Abbasi, 400 of the chapter's 1579 problems (superset of the 155) | 400 | 262 (76 + 186) | 188 (143 + 45) | 31 |

    Alkahest returns no unverified answer. Mathematica returns 102 answers on the 400 that `FullSimplify` cannot confirm; SymPy returns 50. The benchmark's own (unverified) verdicts on the 400 are Mathematica 15 305 and Maple 2026.1 362. Mathematica returns no general solution for the quasilinear and Cauchy–Burgers problems of the textbook set.
  - Error codes `E-PDE-050 … E-PDE-054`.
- **Second-order linear PDEs in two variables (experimental, milestone M2 of the PDE plan).** `A u_xx + B u_xy + C u_yy + D u_x + E u_y + F u = G`, in `alkahest_cas::pde::second_order` and `alkahest.experimental`. Every returned solution has been substituted back with `verify_pde_solution`, arbitrary functions kept symbolic, and is `exactly_verified`. Anything else is refused with `E-PDE-100 … E-PDE-108`.
  - `canonical_form(eq, u)` / `canonical_forms(eq, u)`: characteristic coordinates from `A dy² − B dx dy + C dx² = 0`. The first integrals come from closed patterns (λ(x), λ(y), separable, linear, homogeneous) with `dsolve` as a fallback, each checked by `φ_x + λ φ_y = 0`. The result is the hyperbolic `w_ξη + … = 0`, parabolic `w_ηη + … = 0` or elliptic `w_αα + w_ββ + … = 0` form. It returns the transformation, its inverse when one is found, and the coefficients in the new variables, checked by substituting back. Mixed-type equations get one form per region of constant type (Tricomi: hyperbolic for `y < 0`, elliptic for `y > 0`).
  - `solve_second_order(eq, u)` / `solve_second_order(PDE(...))` returns general solutions in arbitrary functions `F1, F2`. The methods, in order:
    - an ODE in one variable (`dsolve`, constants become functions of the other variable);
    - constant coefficients:
      - the full symbol `P(ξ, η)` is factored into first-order operators, over ℚ with FLINT, or over algebraic and complex extensions by the quadratic formula, matching the lower-order terms;
      - each factor is solved by characteristics, and repeated factors give `F(φ) + x G(φ)`;
      - a source gets a particular solution by quadrature along the characteristics;
      - the shift `u = e^{αx+βy} v` removes first-order terms;
    - the Laplace cascade;
    - the canonical form, then the same methods in the new variables.

    d'Alembert's `F(x + ct) + G(x − ct)` falls out of the factoring step.
  - Cauchy data `u(x, y0) = f`, `u_y(x, y0) = g` is solved by d'Alembert's formula, generalised to any constant non-parabolic principal part and to a source. When `∫ g` has no closed form (an arbitrary `g(x)`), it stays an unevaluated `Integral(g, x)` and the answer is verified through the fundamental theorem of calculus.
  - When no general solution exists in closed form (heat, Klein–Gordon, telegraph, Helmholtz), the exponential family `e^{kx + ω(k)y}` of the dispersion relation is returned with `kind="particular"` and its parameter, or refused when `allow_particular=False`.
  - `laplace_cascade(eq, u, max_steps=8)` / `laplace_invariants`: the Laplace cascade (Tsarev) for `u_xy + a u_x + b u_y + c u = s` with variable coefficients. Laplace transformations run in both directions until an invariant vanishes. `∫ W G(y) dy` of an arbitrary `G` is removed exactly when `W = p(x) q(y) r(x, y)` with `r` polynomial in `y`, by repeated integration by parts. Otherwise it stays an unevaluated `Integral` (`u_xy + x u_x = 0`), verified through Leibniz's rule. Euler–Poisson–Darboux equations and `u_xy = n(n+1) u/(x+y)²` solve this way. Termination has no a priori bound, so the step budget (and a cap on coefficient growth) ends in `E-PDE-103`.
  - `pdsolve` gains a `second_order` tier: linear second-order equations in two variables are dispatched to `solve_second_order`, ahead of the nonlinear M6 tiers (a linear equation no tier covers, such as third order, is still `E-PDE-050`).
  - Corpus: 70 equations in `tests/pde_corpus/` (textbook, Polyanin, and the general-solution and whole-line Cauchy items of the hyperbolic and parabolic chapters of Abbasi's benchmark), with a Mathematica runner. See the PR for the head-to-head.
- **Sturm–Liouville eigenproblems and transform methods for PDEs (experimental, milestone M3 of the PDE plan).** In `alkahest_cas::pde::{sturm_liouville, transform_methods}` and `alkahest.experimental`.
  - `sturm_liouville(x, (a, b), bc, p=, q=, w=)` solves `(pX')' + qX + λwX = 0` with Dirichlet, Neumann, Robin (`("robin", α, β)` for `αX + βX' = 0`) or periodic conditions and returns an `Eigensystem`: the eigenvalues as a family in an integer index `n`, in closed form (`(nπ/L)²`, `((n − ½)π/L)²`, `(2nπ/ℓ)²`, `(nπ/ln 2)²` for the Euler problem) or as a `RootOfFamily` whose defining equation has no poles (`h·sin(νL) + ν·cos(νL) = 0` for `X(0) = 0, X'(L) + hX(L) = 0`), the eigenfunctions, the weight, the squared norms, certified enclosures of the first eigenvalues when the data is numeric, and whether `λ = 0` or eigenvalues below it occur — as side conditions when the signs of the parameters are symbolic (`h + 1 = 0` for the zero mode; the Rayleigh condition `α_a β_a ≤ 0 ≤ α_b β_b` for no negative eigenvalues), and as a certified negative eigenvalue when the condition is refuted and one exists. Constant coefficients and Euler–Cauchy equations are solved in closed form, other variable coefficients through `dsolve`; `SturmLiouville.from_ode` reads the problem off an ODE in `X(x)` and `λ`.
  - The singular classics: Bessel on a disk (`SturmLiouville.bessel`, roots of `J_ν` or of the Neumann / Robin combination as a `RootOfFamily`, the Bessel norm formula, the `λ = 0` mode for Neumann), Legendre, Chebyshev, Hermite and Laguerre (polynomial eigenfunctions, `n(n+1)`, `n²`, `2n`, `n`).
  - Every eigen-family is verified exactly: the eigenfunction satisfies the ODE identically in the frequency and the left condition identically; the right condition holds at the closed-form eigenvalue with `n` an integer, or — for a `RootOfFamily` — because its residual is a nonzero multiple of the defining equation. The polynomial families are checked member by member. A refuted pair raises `E-PDE-153` instead of being returned.
  - `transform_solve(pde)`: the Fourier method in `x` on the line (heat, wave, Schrödinger, telegraph, Klein–Gordon; Laplace in the upper half-plane with the bounded solution), the Laplace method in `t` on the half-line (`erfc` for heat with constant boundary data, Duhamel's convolution for general data, the retarded `g(t − x/c)·θ(t − x/c)` for waves), and the image method on the half-line through the new Fourier **sine** and **cosine** transforms; with data of both kinds the two parts are superposed. The result is a closed form (`e^{−x²/(1+4t)}/√(1+4t)`, d'Alembert's formula with `∫ g` kept as an integral of the symbolic data) or a kernel representation `∫ G(x − s, t) f(s) ds` with `G` closed — heat, Poisson, Schrödinger and image kernels, the Duhamel kernel — and `kind = "integral_representation"`; Klein–Gordon and telegraph, whose kernels involve Bessel functions, come back as Fourier integrals with the transfer function closed. Closed forms are verified by substitution (initial conditions of half-line solutions as `t → 0⁺` limits); for a representation the kernel is verified to solve the PDE exactly, image kernels to meet the boundary condition, and heat-type kernels to have unit mass where the integral closes.
  - `fourier_sine_transform`, `fourier_cosine_transform` and their inverses (`alkahest_cas::transform::sincos`), table-based, acting on unknowns too (`F_s{u_xx} = −ω²Û_s + ω u(0, t)`).
  - `RootOfFamily` enclosures step over a root of any multiplicity at 0, so the zeros of `J₂` are enclosed.
  - A corpus of 21 eigenproblems and 19 transform problems (Haberman, Strauss, DLMF) is in `tests/pde_corpus/`, with Mathematica 14.3 references. All 21 eigenproblems and 19 transform problems are answered and exactly verified, and the numbers match the references; Mathematica's symbolic `DEigenvalues` solves 6 of the 21 eigenproblems (it leaves mixed, periodic, most Robin and every singular problem unevaluated), and both systems give 8 of the 19 transform problems in closed form — Alkahest closes the `erfc` problem that `DSolveValue` leaves as a Duhamel integral, `DSolveValue` closes Laplace in the half-plane with Lorentzian data and heat on the half-line with `e^{−x}` data, which come back here as kernel integrals. `tests/pde_corpus/score_m3.py` prints the table.
  - Error codes `E-PDE-150 … E-PDE-163` and `E-TRANSFORM-021 … E-TRANSFORM-024`.
- **Separation of variables and eigenfunction-series solutions on bounded domains (experimental, milestone M4 of the PDE plan).** In `alkahest_cas::pde::separation` and `alkahest.experimental`.
  - `separate(eq, u, kind="product" | "additive")` substitutes `u = X(x)T(t)…` (or `X(x) + T(t)` for Hamilton–Jacobi equations) and tests, in the jets of the factors, whether `L[XT]/(XT)` splits, with the classical multipliers (`r²` for the polar Laplacian, `r² sin²θ` for the spherical one). It returns the separated ODEs and the separation constants; `is_separable` is the predicate.
  - `separation_solve(pde)` solves linear heat, wave, Laplace, Poisson, Helmholtz, Schrödinger, telegraph and Klein–Gordon problems on intervals and boxes, on curvilinear regions (`PolarDisk`, `Annulus`, `Sector`, `Cylinder`, `SphericalBall`, or `Curvilinear("polar" | "cylindrical" | "spherical", coords, bounds)`, radial and axisymmetric problems included) and on the Cartesian `Disk` / `Ball` domains of M0, which it rewrites in polar / spherical coordinates. Conditions may be Dirichlet, Neumann, Robin, periodic or mixed. Each separated direction is a Sturm–Liouville problem solved by M3 (closed-form or `RootOfFamily` eigenvalues), with Legendre functions in the polar angle of a ball and spherical Bessel functions in its radius. Ball problems that depend on the azimuth (associated Legendre `P_n^m` with `m ≠ 0`) are not yet solved end to end (`u(1, θ, φ) = sin θ cos φ` is refused with `E-PDE-151`).
  - Inhomogeneous boundary data are lifted: the steady state when the data and source do not depend on time, otherwise a polynomial lifting, with the remainder solved by Duhamel's principle (a source expanded in eigenfunctions, one ODE per mode). Laplace / Poisson problems with data on several faces are split by superposition. The Poisson integral formula is returned as an alternative representation on the disk.
  - The answer is a nested `Sum` over the mode indices. Coefficients are projections `∫ W f Φ / ‖Φ‖²` computed by an antiderivative that is checked exactly, with piecewise data split at its breakpoints and a table for `xᵏ J_ν(ax)`. A coefficient that does not close stays an unevaluated `Integral(f, s, lo, hi)` with a fresh dummy variable. Index values where a closed-form coefficient's denominator vanishes (`1/(n² − 1)`) are expanded on their own, and the sum is split around them, so `sin x + 3 sin 2x` data give a closed form and a source `t cos 2001x` gives no 2001-term expansion. Data polynomial in `cos θ` give finite Legendre expansions.
  - Verification: every mode satisfies the PDE identically in its indices (for a `RootOfFamily` member identically in its frequency), every amplitude solves its ODE and meets its data (through Leibniz's rule when a Duhamel integral is unevaluated), and every eigenfunction meets the homogeneous conditions. The projection of the data is compared numerically on the first members, coefficients in ball arithmetic against quadratures at two resolutions; this check can only refute (`E-PDE-208`). A truncated series is never claimed equal to the data pointwise: `convergence` is `"uniform"` or `"l2"`, and `notes` name the Gibbs phenomenon at an incompatible Dirichlet end.
  - A constant-coefficient direction with a first-derivative term (convection, `a₂X'' + a₁X' + (b + cμ)X = 0`) is reduced by `X = e^{−σx}Y`, `σ = a₁/(2a₂)`, to a self-adjoint problem for `Y`, with Neumann / Robin conditions shifted accordingly and the weight `e^{2σx}`.
  - A wrong zero found by the comparison with Mathematica: Haberman 2.3.3(b) with symbolic `L` (`u(x, 0) = 3 sin(πx/L) − sin(3πx/L)`) came back as `0`, because the exceptional indices `n = 1, 3` of a parametric denominator were not detected. They are now found by an exact scan, and the numeric projection check also runs on a group whose terms all vanish; both have regression tests.
  - `SeriesSolution.truncate(N)`, `.numeric(N, params)` (`RootOfFamily` members and unevaluated integrals evaluated) and `.compile(N, inputs, params)` (JIT with the multivariate Horner pass); `curvilinear_laplacian`.
  - Corpus in `tests/pde_corpus/`: 50 textbook problems (Haberman, Strauss, Mathematica's `DSolve` documentation) and the 215 bounded-domain items of chapters 3–5 of Abbasi's PDE benchmark, stored as the benchmark's own Mathematica input and translated by a small parser. In CI (Linux, 120 s per problem) all 50 textbook problems and 159 of the 215 Abbasi items are answered and exactly verified (94 of 109 in §3, 24 of 53 in §4, 41 of 53 in §5). The other 56 are refusals with a code, problems outside the translated subset, or one timeout (abbasi-270, 197 s locally). For comparison, the benchmark's published verdicts count 188 solved by Mathematica 15 and 175 by Maple 2026.1; those count returned answers and are not exact checks. Head to head with Mathematica 14.3 `DSolveValue` (60 s per problem) on the same translated problems (`run_mathematica_sep.py`, scored by `score_m4.py`): on the textbook set Mathematica returns 31 of 50 and alkahest verifies all 50; on the Abbasi items Mathematica returns 111 (67 without unevaluated integrals), and alkahest verifies 162 in a local run (83 answered by both, 79 by alkahest only, 28 by Mathematica only). Where both partial sums could be evaluated, 52 of 57 agree. The other five are not alkahest errors. In two, Mathematica's answer is wrong: Haberman 2.5.1(b) and 2.4.1(b) come back as `0` and as `6`, dropping the one non-trivial mode, the same exceptional-index failure fixed here. The remaining three are truncation conventions: Mathematica's sum starts at `K = 0` where alkahest's starts at `n = 1`, or Mathematica gives a closed form (`PolyLog` on the sector, the polynomial solution of abbasi-327) that alkahest's partial sum approaches as `N` grows. During development the comparison also found one alkahest wrong answer (above). `tests/test_pde_m4.py` runs every corpus problem in its own process, so a crash or a hang is reported against its problem, and requires the 209 problems listed in `separation_expected.json` to stay exactly verified.
  - Error codes `E-PDE-200 … E-PDE-209`.
- **Green's functions and fundamental solutions (experimental, milestone M5 of the PDE plan).** In `alkahest_cas::pde::green` and `alkahest.experimental`; convention `L G = δ` for the operator as written (Mathematica's), causal evolution kernels, outgoing Helmholtz kernels.
  - `fundamental_solution(op, space, time, **params)`: Laplace (1–3 D, and `n` D with a symbolic `n` via `dimension=n, radius=r`), heat (1–3 D and symbolic `n`), wave (d'Alembert, Poisson and Kirchhoff kernels), Helmholtz (`−i e^{ik|x|}/2k`, `−(i/4)H₀⁽¹⁾(kr)`, `−e^{ikr}/4πr`), modified Helmholtz (`K₀` in the plane), biharmonic (1–3 D), and the light-cone Bessel kernels of Klein–Gordon (`J₀((m/c)√(c²t² − x²))/2c`) and the telegraph equation (`e^{−at} I₀(…)/2c`). Each entry carries its derivation, the distributional identity, the theorem that proves it from the checks, references and exact checks: `L G = 0` off the singular set (Bessel residuals reduced by the three-term recurrences), the jump formula for 1-D operators (so `L G = δ` is proved distributionally), the unit flux at the source (on the DLMF leading terms for `K₁`, `H₁⁽¹⁾`), unit mass and the transfer function for heat, `∫G = t` for every wave kernel (sifting for Kirchhoff's `δ`), the value 1 of the Riemann function on the characteristics, the Sommerfeld condition.
  - `image_green_function`: half- and quarter-spaces with Dirichlet or Neumann walls for every operator in the table; strips and slabs as an infinite image `Sum` (heat with any wall combination, the Dirichlet Laplacian, with the conformal-map closed form `(1/4π) log[(cosh(πX/L) − cos(π(y−η)/L))/(cosh(πX/L) − cos(π(y+η)/L))]` in the plane); the disk and ball by Kelvin inversion, with the Poisson kernels. Wall conditions are checked by substitution, series term by term with the cancelling pairs (`j ↔ −j`, `j ↔ 1 − j`), Poisson kernels against `∂G/∂n_ξ`.
  - `green_function(SturmLiouville(...), ξ, kind)`: the closed form by variation of parameters (`kind="closed"`; continuity, the jump `−1/p(ξ)`, both conditions, symmetry and Abel's identity checked; `E-PDE-254` when `λ = 0` is an eigenvalue) and the eigenfunction series from M3's `Eigensystem` (`"static"`, `"heat"`, `"wave"`; `RootOfFamily` eigenvalues allowed; the modified Green's function when a zero mode exists). For closed-form families the series is proved to be the expansion of the closed form: `∫ G φₙ w dx = φₙ(ξ)/λₙ` for symbolic `n`.
  - `green_solve(pde)`: `u = ∫ G f + boundary terms` for two-point problems `a₂u'' + a₁u' + a₀u = F` with Robin data at both ends (Sturm–Liouville form by an integrating factor; symbolic data verified exactly through antiderivatives of the integrands), the heat and wave equations on the line with sources (Duhamel), and Poisson's equation in the upper half-plane (the Poisson kernel), closed where `integrate` closes the integrals and verified by substitution.
  - `transform_solve` returns Klein–Gordon and telegraph problems with the light-cone Bessel kernels instead of a Fourier integral: `u = e^{−Dt/2}(f(x − ct) + f(x + ct))/2 + ∫_{x−ct}^{x+ct} K_f f + ∫ K_g g`, the kernels verified to solve the equation and the Riemann function to equal 1 on the characteristics.
  - A 59-problem corpus (Strauss ch. 3/7, Evans §2.2–2.4, Haberman ch. 9 and 11, Duffy) is in `tests/pde_corpus/green_problems.json` with Mathematica 14.3 references; `tests/pde_corpus/score_m5.py` prints the table. All 59 are exactly verified (one by the expected `E-PDE-254` refusal); `GreenFunction` / `DSolveValue` return a correct closed form for 26 (9 of the 20 fundamental solutions, 6 of the 7 two-point problems, 2 of the 6 series, 9 of the 10 representations; none of the 14 image domains, the symbolic-dimension kernels, the 1-D Laplacian, the biharmonic, Klein–Gordon or telegraph operators, or 1-D and 3-D (modified) Helmholtz), and values agree at the sample points wherever both are closed. Mathematica's 3-D heat kernel is missing a factor `(4π)^{−1/2}` (mass `√(4π)`); the test documents it.
  - Error codes `E-PDE-250 … E-PDE-256`.
- **Nonlinear PDEs: Lie point symmetries, conservation laws, reductions and linearising transformations (experimental, milestone M6 of the PDE plan).** In `alkahest_cas::pde::{symmetry, conservation, nonlinear, linearize}` and `alkahest.experimental`. As everywhere in the PDE layer, nothing is returned unverified: each symmetry generator is re-checked by recomputing `pr X(F)` on solutions, each conservation law as the identity `D_t T + D_x X = Λ·F`, each solution by substitution, and each transformation as a jet identity. A candidate that fails its check is discarded.
  - `pde_symmetries(eq, u)` returns `PointSymmetries`. It holds a verified basis of the finite part, the structure constants, `.lie_algebra()` (an `alkahest.LieAlgebra` on noncommutative `X1, X2, …`), any infinite-dimensional part (`superposition`, `passive` or `residual`), and `complete`. The determining equations come from the prolongation formula on M0's jet space. They are split by the parametric derivatives, including fractional powers `u^(p/q)`, and then solved by RIF-style steps: integrating trivial equations, elimination, and `dsolve` on linear ODEs whose coefficients carry the other variables as parameters. A linear differential-Gröbner completion is the backstop. `cases=True` gives the group classification over the equation's parameters. For example, `u_t = (u^m u_x)_x` has 4 generators for generic `m`, 5 at `m = −4/3` and the heat algebra at `m = 0`. Also `determining_equations`, `verify_symmetry` and `commutator`.
  - `conservation_laws(eq, u, order=2)`, `conservation_multipliers`, `conserved_flux`, `verify_conservation_law` and `euler_operator` cover the multiplier method: `E_u(Λ·F) ≡ 0` solved by the same determining-system engine, then the density and flux recovered by integrating out the highest derivative step by step (not by the homotopy operator) and verified exactly. A multiplier whose flux is not recovered is reported with `verified=False`, not dropped. An equation with infinitely many multipliers, such as the heat equation, reports `infinite`.
  - Reductions. `traveling_wave_solutions` integrates the reduced ODE as far as it is exact, then calls `dsolve`, then looks for separatrices of autonomous second-order ODEs (solitons and kinks). `ansatz_solutions(method="tanh" | "sech" | "tan")` balances the pole order and solves the coefficient system with Gröbner bases (F4). `invariant_solutions` reduces by a given generator, `similarity_solutions` by every generator and by combinations `X + λY` made exact through the choice of `λ` (heat source, Barenblatt). `reduce_by_generator` returns the reduction itself.
  - Linearising transformations: `cole_hopf` (Burgers to heat), `miura` (mKdV to KdV), `hodograph` (2×2 quasilinear systems to linear ones) and `hopf_lax` (the Legendre dual and the minimisation formula for `u_t + H(u_x) = 0`).
  - `pdsolve` gets three tiers for nonlinear equations in two variables: `cole_hopf`, `traveling_wave` and `similarity`. They return the new solution kind `special`, a verified family of exact solutions that is not a general solution. `pdsolve` no longer refuses every equation of order above one up front; it refuses only when no tier applies.
  - Symmetry dimensions match the literature (Olver 1993; Bluman, Cheviakov & Anco 2010) on all 20 equations of `tests/pde_corpus/corpus_nonlinear.py`, each with every generator verified and `complete`:

    | equation | finite part | infinite part |
    |---|---|---|
    | heat `u_t = u_xx` | 6 | superposition |
    | potential Burgers `u_t = u_xx + u_x²` | 6 | passive |
    | Burgers `u_t + u u_x = u_xx` | 5 | — |
    | KdV `u_t + u u_x + u_xxx = 0` | 4 | — |
    | mKdV `u_t + u² u_x + u_xxx = 0` | 3 | — |
    | Boussinesq `u_tt − u_xx − 3(u²)_xx − u_xxxx = 0` | 3 | — |
    | sine-Gordon `u_xt = sin u` | 3 | — |
    | `u_tt − u_xx + u³ = 0` | 4 | — |
    | φ⁴ `u_tt − u_xx − u + u³ = 0` | 3 | — |
    | `u_t = (uᵐ u_x)_x`: generic `m`, `m = 1`, `m = −4/3` | 4, 4, 5 | — |
    | `u_t = (eᵘ u_x)_x` | 4 | — |
    | Fisher, Allen–Cahn | 2 | — |
    | wave, Laplace | 1 (`u∂_u`) | passive (conformal) |
    | Liouville `u_xt = eᵘ`, `u_t + u u_x = 0`, `u_t + u_x = 0` | 0 | passive |

  - Conservation laws with multipliers of order ≤ 2, every one verified: KdV 4 (multipliers `1`, `u`, `2u_xx + u²` and the Galilean `tu − x`), mKdV 4, Burgers 1, the porous-medium equation 2 (`1`, `x`), Fisher 0, and the heat equation infinitely many.
  - Exact solutions. On 22 standard soliton and front equations (KdV, mKdV, Gardner, Burgers, KdV–Burgers, Fisher, Newell–Whitehead, Zeldovich, Huxley, FitzHugh–Nagumo, sine-Gordon, φ⁴, BBM, Boussinesq, Kawahara, porous medium, …) `pdsolve` returns a verified family for 21. The exception is Liouville, whose general solution is not a reduction. Examples are the KdV soliton `A0 − 2k² tanh²(k(x − (6A0 − 8k²)t))`, the Fisher front with speed `5/√6`, and the sine-Gordon kink `4 atan(exp(…))`. On the nonlinear chapter of Abbasi's benchmark (problems 2001–2012, reaction–diffusion equations from Polyanin & Zaitsev), Alkahest returns verified solutions for 5 of 12. The benchmark's own published verdicts, which count an answer as returned without checking it, are Maple 2026.1 5 of 12 and Mathematica 15 1 of 12. Mathematica was not run for this release.
  - Error codes `E-PDE-300 … E-PDE-306`.
- **`alkahest.experimental.numeric_pde`: exact discretisation and scheme analysis (PDE milestone M7a).** The module has three parts:
  - **Stencils.** `fd_weights(order, offsets)` runs Fornberg's algorithm over exact rationals. It handles uniform, staggered, one-sided and symbolic non-uniform offsets, and returns the leading truncation error `C h^p u^{(m+p)}` as an expression (central second difference: `−h²/12 u⁗`). `stencil` builds tensor products, and `laplacian_stencil` gives the 5/9-point and 7/19/27-point Laplacians; the compact (Mehrstellen) ones have leading error `−h²/12 Δ²u`. `cheb_diff_matrix` and `fourier_diff_matrix` return spectral matrices, exact or numeric. Stencils compile to kernels through `compile_expr`, or to C through `emit_c_expr`.
  - **`von_neumann(scheme)`** returns the amplification factor and the stability condition, and every condition is **proved** or reported `proof_status="unknown"`, never taken from sampling. It handles explicit, implicit and multi-level schemes. Miller's root-location recursion and the substitution `t = tan(θ/2)` reduce the question to polynomial sign conditions, which an exact one-parameter CAD decides. Irrational boundaries are decided in ℚ(α). Results: FTCS heat `0 ≤ r ≤ 1/2`, upwind `0 ≤ c ≤ 1`, Lax–Friedrichs `|c| ≤ 1`, Crank–Nicolson `r ≥ 0`, leapfrog `|c| < 1`.
  - **`modified_equation`** returns the numerical dissipation and dispersion terms from the exact symbol, and **`consistency`** returns the truncation error and the orders `O(Δt^p + Δx^q)`.

  Errors are `NumericPdeError`, codes `E-PDE-350…358`.
- **`alkahest.experimental.method_of_lines`: a symbolic PDE problem compiled to an ODE/DAE system (PDE milestone M7b).** It takes `PDE(...).on(domain).bc(...).ic(...)` in one to three space dimensions and returns a `MolSystem` with `.rhs`, `.jacobian`, `.integrate`, `.to_jax()`, `.to_stablehlo()`, `.grid` and `.stability_report()`.
  - **Discretisation.** Every spatial `Derivative` becomes an exact Fornberg stencil of any order (`fd_weights`), on uniform or stretched grids. Near a boundary the most centred window that fits is used, which keeps diffusion operators stable up to order 8. `scheme="upwind"` writes each advective term `a·u_x` as `½(a − |a|)·D⁻u + ½(a + |a|)·D⁺u`, so the bias follows the sign of the coefficient at each point, nonlinear ones included. `scheme="weno5"` uses Jiang–Peng WENO-5 derivatives, and `"chebyshev"` / `"fourier"` use collocation. Systems are supported, and so are equations of second order in time and algebraic fields.
  - **Boundaries.** Dirichlet, Neumann, Robin (time-dependent data allowed) and periodic conditions. They are either eliminated (the boundary value solved from the discrete condition) or, with `bc_mode="algebraic"`, kept as algebraic equations, which makes the system a DAE. Constraints of index > 1 are refused (`E-PDE-369`) with the result of `dae_index_reduce` on `to_dae()`.
  - **Nothing is generated per grid point.** Points that share a stencil form a class, and each class gets one kernel, compiled once by the JIT (`compile_expr` on a list) and applied by a new native runtime (`alkahest_cas::pde::mol::MolProgram`) over the class's index box through shifted slices of the field arrays. The kernel count depends on the stencils, not on the grid. A 10⁶-point heat equation is discretised and compiled in 0.15 s, and its right-hand side runs at 250 M points/s on one core. Against Mathematica 14.3 `NDSolve` on the same grids and stencils, integration is 5–22× faster in 1-D and 4–140× faster in 2-D (Allen–Cahn 129²: 2.0 s against 204 s, at the same error). The **exact sparse Jacobian** comes from compiled symbolic partials of each kernel, composed through the boundary closures, periodic halos and spectral matrices.
  - **Native integrators** (`MolProgram` in Rust): Dormand–Prince RK45, and a variable-order BDF 1–5 (the Shampine–Reichelt scheme of `ode15s` and SciPy's `BDF`) with a diagonal mass matrix for DAEs. The BDF uses the exact Jacobian and a banded LU after reverse Cuthill–McKee ordering (periodic problems stay banded). Fixed-step Euler and RK4 are also available, as are `ode_integrate_rk45` on `to_ode()` and SciPy's `solve_ivp` with the sparse Jacobian.
  - **Stability hook.** `stability_report()` takes the linear constant-coefficient part of each scalar equation, discretised with the interior stencil the system uses. For explicit Euler on three-point stencils it calls `von_neumann` (proved). For symmetric stencils it uses the exact real stability interval over the symbol's range, and for non-symmetric stencils it samples the symbol, reported as `numeric`. In 2-D and 3-D it analyses the diagonal modes, a necessary condition. `integrate(method="euler" | "rk4", dt=...)` warns with `MolStabilityWarning` when `dt` violates the condition, and names the stable step.
  - Validated against exact solutions with the expected convergence orders. The cases are heat (Fourier modes, including Neumann, Robin with time-dependent Dirichlet data, stretched grids, Chebyshev, 2-D and 3-D), d'Alembert, Burgers via Cole–Hopf, the KdV soliton, bistable Allen–Cahn and Fisher–KPP travelling fronts, and a coupled reaction–diffusion system. The new page is [Method of lines](docs/mdbook/src/method-of-lines.md). Errors are `E-PDE-359…372`.
- **PDE gap round G4: system classification, an n-D coordinate layer, and more closed forms from `pdsolve` (experimental).**
  - `classify_pde` classifies **systems**: a list of equations or unknowns (or `PDE([...], [...]).classify()`) returns a `PdeSystemInfo` (Rust `classify_pde_system`, `PdeProblem::classify_system`) instead of raising `E-PDE-012`. It reports the order (and each equation's), the linearity class, homogeneity and constant coefficients, and for first-order square systems the coefficient matrices `A_k`, the principal symbol `Σ ξ_k A_k` and the characteristic determinant. The characteristic speeds (roots of `det(B − λA_t)`) are computed exactly by factoring over ℤ with parameters, and decide the type: hyperbolic (strictly when the speeds are distinct; a repeated speed only when the rank drop is proved, so a Jordan block is not called hyperbolic), elliptic when no speed is real, hyperbolic under a stated condition when the discriminant is a monomial of unknown sign (`g·h(x, t) > 0` for shallow water, `γ·p/ρ > 0` for Euler), mixed with regions when it depends on the independent variables. In three or more variables the type is only asserted through Friedrichs' symmetric-hyperbolic criterion. Named systems: `shallow_water` (primitive and conservative), `euler_1d` (primitive and conservative), `cauchy_riemann`, `maxwell_1d`. The Rust `PdeProblem::classify` keeps its `E-PDE-012` for systems.
  - **n-D coordinates** (plan decision D7): `CoordinatesN` (Rust `alkahest_cas::pde::CoordinatesN`) is an orthogonal chart on ℝⁿ for any concrete `n` — `cartesian`, `polar`, `hyperspherical`, or `from_embedding` with orthogonality and non-degenerate scale factors *proved* — with `gradient`, `divergence`, `laplacian` on expressions holding unknowns and `Derivative` nodes. `SymbolicCartesian(x, d)` is ℝᵈ for a symbolic `d` with coordinates `Indexed(x, i)`: `∂f/∂xⱼ`, `Σⱼ ∂Fⱼ/∂xⱼ` and `Δf` (so `Δ Σᵢ xᵢ² = 2d`). The 3-D `Coordinates` is unchanged. New error `E-PDE-041` (malformed chart).
  - **Closed forms in `pdsolve`.** Characteristic quadratures the integrator declines for symbolic parameters now have candidate closed forms: `∫ P(v) e^{αv²+βv+γ}` (`erfi` and the moment recursion), `∫ vᵐ e^{a vᵖ}` and `∫ e^{βv + c e^{λv}}` (`uppergamma`), and `∫ Wᵏ` with `W′ = λ(1 ± W²)` (`tan`, `cot`, `tanh`, `coth` powers, as `₂F₁(1, (k+1)/2; (k+3)/2; ∓W²)`). Riccati characteristics with no particular solution are linearised (`y = −w′/(q₂w)`) and the second-order equation handed to `dsolve` (Airy, Bessel, …), giving the first integral `(w₂′ + q₂yw₂)/(w₁′ + q₂yw₁)`. Every candidate is still verified exactly. Verification gained two identity-only normalisations: merging powers (`zᵃzᵇ = z^{a+b}`, integer powers of products, `(eˣ)ᶜ = e^{cx}` for real `x`), and the contiguous relation `₂F₁(2, c; c+1; z) = c(1/(1−z) − ₂F₁(1, c−1; c; z))/z`, which is what the derivative of the `₂F₁` antiderivatives reduces to; `hyper` is now opaque to refutation, like `Sum`.
- **Method of lines: Krylov linear solves, threaded and SIMD kernels, conservative WENO fluxes (PDE gap G5).**
  - The native BDF integrator solves its Newton systems either with the banded LU or with restarted GMRES left-preconditioned by ILU(0) of the exact sparse iteration matrix, in the integrator's weighted RMS norm (so the stopping test bounds the error, also on badly scaled algebraic rows) (`linear_solver="auto" | "direct" | "krylov"` on `MolSystem.integrate`; Rust `integrate_with`, `MolSolverOptions`, `MolLinearSolver`, `MolLinearStats`, `Ilu0`, `gmres`, all additive). `"auto"` (the default) takes GMRES from 2000 states with a band of 32 or more, and instead of refusing when the band would not fit in memory; a GMRES failure is a failed Newton iteration, and repeated failures or an ILU zero pivot fall back to the direct solver. A 33³ heat problem integrates in 0.41 s instead of 53.7 s and a 257² Allen–Cahn front in 1.8 s instead of 19.9 s, with the same steps and errors.
  - With `parallel`, kernels over many points, the state copies, the Jacobian rows of interior kernels and (above 262 144 states) GMRES's products and reductions run on all cores in fixed chunks; results are bitwise identical for every thread count. Narrow boundary boxes are evaluated by one gathered kernel call instead of one call per row. A 10⁶-point WENO-5 Burgers right-hand side runs at 241 Mpts/s on 16 threads (18 before), a 1001² fourth-order heat one at 473 (111). `MolSystem.integrate(threads=k)` and Rust `with_threads` run on a dedicated pool.
  - The Cranelift column loop evaluates two points per iteration with `f64x2` vector code where the expression allows it (arithmetic, powers, one-argument math functions), bitwise identical to the scalar loop (`ALKAHEST_JIT_SIMD=0` disables it); `abs`, `sqrt` and `sign` are emitted inline instead of through a call.
  - `scheme="weno5_fv"`: a conservative WENO-5 flux (Shu–Osher flux-difference form, Rusanov or global Lax–Friedrichs splitting, Jiang–Shu or WENO-Z weights) for `u_t + div F(u) = rest`, with `flux=` (inferred and checked for a scalar `u_t + a(u)u_x`), `wave_speed=`, `flux_splitting=` and `weno_variant=`. Fifth order on smooth data, mass conserved to rounding through shocks, and the Sod and Lax shock tubes match the exact Riemann solution. A flux that does not account for the advective terms is refused with `E-PDE-373`.
- **Green's functions: the M5 gaps.** In `alkahest_cas::pde` and `alkahest.experimental`; every answer exactly verified, refusals in `E-PDE-257 … E-PDE-260`.
  - Klein–Gordon and telegraph kernels in 2 and 3 space dimensions: `H(ct − r) cos((m/c)σ)/(2πcσ)` and `H(ct − r) e^{−at} cosh((a/c)σ)/(2πcσ)` in the plane, `σ = √(c²t² − r²)`, proved by descent from the 3-D wave kernel (the sifting integral is evaluated and checked exactly) and by the mass `∫G dx = sin(mt)/m` (resp. `e^{−at} sinh(at)/a`); in space the light-cone `δ(t − r/c)/(4πc²r)` plus the tail `−(m/c)J₁((m/c)σ)/(4πcσ)` (resp. `+e^{−at}(a/c)I₁`), proved by the dimension walk `E₃ = −(2πr)^{−1}∂ᵣE₁` from the 1-D kernel, with the commutation `L₃[(1/r)∂ᵣf] = (1/r)∂ᵣ(L₁f)` checked for arbitrary `f`.
  - The Neumann problem on a disk. `image_green_function(..., ("disk", R), "neumann")` returns the Neumann function `N = (1/4π) log(|x − ξ|² Q/R²) − (|x|² + |ξ|²)/(4πR²)` (`ΔN = δ − 1/(πR²)`, `∂N/∂n = 0`, symmetric; its boundary kernel `−N` on `|ξ| = R`). `neumann_disk_solve(x, y, R, f, g, θ)` solves `Δu = f`, `∂u/∂r = g(θ)` for a polynomial `f` and trigonometric-polynomial `g`: the compatibility condition `∫f dA = ∮g ds` is decided exactly (`E-PDE-257` when it fails), the answer carries its arbitrary additive constant (the whole non-uniqueness), and `Δu = f` and `∂ᵣu = g` are verified as polynomial identities in `cos θ`, `sin θ`.
  - Helmholtz on strips and slabs: the transverse mode series `Σ φₙ(y)φₙ(η)/‖φₙ‖² gₙ` (modes from M3's Sturm–Liouville solver, Dirichlet / Neumann walls) with outgoing longitudinal kernels of wavenumber `κₙ = √(k² − λₙ)` on the principal branch, which is the radiation condition (propagating modes outgoing, the rest evanescent; both checked). A numeric guide at a cutoff `k² = λₙ` refuses with `E-PDE-260`; otherwise the absence of cutoffs is certified, or recorded as a side condition when `k` is symbolic.
  - `count_lower_eigenvalues(problem, params)`: a certified count of the eigenvalues below the threshold `λ₀ = −q/w` (and of the negative ones when that follows) for constant-coefficient problems with Robin ends. The eigenvalues correspond to the positive roots of `G(κ) = A cosh κL + (Bκ² + C) sinh(κL)/κ` (identity checked symbolically); the roots are counted by the Rayleigh test or by an outward-rounded MPFR interval cover of `[0, K]` with a proved tail bound `K` and monotonicity from `G'`, and the count is checked against the min–max bound of 2. Anything it cannot separate refuses (`E-PDE-259`). `sturm_liouville` uses it to turn an undecided lower spectrum of a numeric problem into `None` or `Present { count: Some(n) }`.

#### Finite Expression Method (`alkahest.fex`)

- **`alkahest.fex` (experimental): a fast, exact evaluation engine for Finite Expression Method search** (Liang & Yang, arXiv 2206.10121). A `Template` fixes a binary tree of operator slots (the paper's tables `0 1 id sq cube quartic exp sin cos` and `+ * -`, plus `log`, `abs`, `/`), with leaves `Σᵢ αᵢ φ(xᵢ) + β` contracted over the `d` coordinates rather than expanded into `d` nodes; `Template.instantiate(e, θ)` gives an ordinary `Expr`. An `Evaluator` computes, for a whole batch of candidates and points in one parallel call, the exact `u`, `∇u` and `Δu` of each candidate by a fused Forward-Laplacian pass (O(d) per node instead of `d` autograd passes), the PDE and boundary residuals, and the full Jacobian with respect to `θ` (one reverse sweep per point), all in float64. It is one ahead-of-time compiled interpreter dispatching each slot's operator from the opcode vector, so scoring a new candidate never compiles anything, and point-only quantities (`φ(xᵢ)`, `φ′`, `φ″`, the source term, the boundary data) are computed once per point set. Problems cover the paper's four operators — Poisson, the linear conservation law (with a designated time coordinate), the cubic Schrödinger operator (with the reference's normalised loss) and the Rayleigh-quotient eigenproblem — and any operator written as an expression in `Jet` symbols (its jet partials are taken symbolically and compiled once; constant-coefficient linear operators are recognised and take the fast path). `fit` runs Levenberg–Marquardt on the exact Jacobian, or Adam / BFGS (the paper's 20 + 20 coarse fit). `canonical_key` normalises a skeleton under a slot-algebra rewrite table (constants, id chains, `x + 0·x²` padding, commutativity, absorbed constants, `cos` of a shift-closed argument) so equivalent skeletons are scored once; `Template.same_function` decides with the zero test whether two fitted candidates are the same function. `search` is a small reference controller (risk-seeking policy gradient over per-slot distributions). A candidate that overflows, divides by zero or takes `log` of a non-positive number scores `+inf`, never NaN. Malformed input raises `FexError` (`E-FEX-001` … `E-FEX-008`). Benchmarks are in `benchmarks/fex/`.
- **`alkahest.fex.finalize` (experimental): exact, verified closed forms from FEX fits, for symbolic dimension `d`** (FEX milestone F3). A fitted candidate goes through redundant-parameter pins, coefficient filtering (`|θ| < tau` → 0), grouping of equal leaf weights into one tied parameter, pins of degenerate scales and shifts, and snapping of each value to an exact constant — a rational by continued fractions, a rational multiple of `π, √2, √3, e, log 2, log 3` or of a product or quotient of two of them, or a two- or three-term relation from PSLQ (`guess_relation`) or LLL (`alkahest.lattice`); a constant of description cost `c` bits must match within `snap_tol·2^-c`, so a dense supply of complicated constants cannot "match" an arbitrary number. After every step the free parameters are refitted (Levenberg–Marquardt on tied parameters, or BFGS for normalised and Rayleigh losses), and the step is kept only if the loss stays within the gate. Shifts by multiples of `π/2` inside `sin`/`cos` are removed when the two forms are proved equal. Tied leaves `Σᵢ α φ(xᵢ)` then lift to `α·Sum(φ(Indexed(x, i)), i, 1, d)` with M0's heads, the problem's operator is written for symbolic `d` (`laplacian_indexed`, `Σⱼ ∂u/∂xⱼ`) and its source terms are lifted the same way; because a lift from one dimension is not unique (`−10` at `d = 10` may be `−d`), constant alternatives `c·n^-k·d^k` are tried in order of description cost, and the family proved is reported together with any others that also hold (`family=` takes an explicit family, checked to reduce to the problem at the fitted `d`, `E-FEX-010`). Verification uses `verify_pde_solution`'s D9 statuses: the PDE residual and the boundary condition on **every face of `[lo, hi]^d` for every `d`** (sums over the other coordinates become independent stand-ins, so a zero is a proof and a nonzero is never reported as a refutation), or the initial condition; at the fitted `d` every face is checked exactly; when no exact form exists, Arb-ball enclosures of the residual at the sample points are reported as evidence, never as a proof. The eigenproblem is refined first as in Liang–Yang §4.4.2 (alternating a fit of `−Δu + V u − λu` with the projection for `λ`), and the trivial `u = 0` is never reported as a solution. A Lean 4 theorem about Mathlib's `deriv` of the candidate (`HasDerivAt` built node by node, closed by `ring_nf`, no `sorry`) is emitted for Poisson and transport problems up to `d = 24`; otherwise the certificate is withheld with a reason code. `recovery_metric(found, truth)` is SSDE/SymPlex skeleton equivalence plus an exact zero test. On the FEX paper's problems: Poisson `d = 10, 20, 50` and the conservation law `d = 5, 20` are recovered exactly from `search` and **proved for every `d`** (`u = ½Σxᵢ²` with `−Δu = −d`; `u = sin(t + π/4·Σxᵢ)` with `(πd/4)·u_t − Σu_{xᵢ} = 0`), the cubic Schrödinger solution `⅓·exp(Σcos xᵢ / d)` (found at `d = 6` up to sign and at `d = 24`; at `d = 12` the search returned a non-solution and nothing is claimed) lifts with its `1/d` and the paper's potential, and the harmonic ground state at `d = 4` gives `λ = d` exactly (its `u = 0` on the truncated box is reported as not holding); at `d = 10`, and with the quartic perturbation, the search does not find the ground state and finalize claims nothing. `search` now picks BFGS for losses without a residual vector instead of failing with `E-FEX-008`, and its result carries the template and points. Errors `E-FEX-009` … `E-FEX-011`. Benchmarks: `benchmarks/fex/bench_finalize.py`.
- **FEX search with symbolic pruning (experimental, FEX milestone F4).** `fex.analyze(problem)` reads the operator and source terms and proposes restricted searches: the data's leaf and inner operator vocabulary, separability, radial symmetry, variable dependence (Song–Cameron–Yang), the dispersion relation of a linear constant-coefficient operator (characteristics for first order, exponentials or sines from the zeros of `P(k)` / `P(ik)`), the scaling degree of a polynomial solution, and the substitutions `u = e^v` / `u = log w`. `fex.transform_problem` derives the substituted operator through M0's jet layer (`D(φ(v), x)`, `D(φ(v), x, x)` → `functions_to_jets`), so `−Δu + Vu = λu` becomes `−Δv − |∇v|² + V = λ` under the new **centred least-squares loss** (`loss="centered"`, the interior mean removed, Levenberg–Marquardt applies, the fitted mean is `λ`); `fex.reduce_problem` drops coordinates the solution cannot depend on. `fex.solve(problem, points, boundary)` searches each proposal in turn, maps the result back to `u` and the full coordinates (`fex.lift_candidate`), picks among exact solutions of a substituted equation by the original problem (for the eigenproblem: the solution that decays towards every face of the box), refuses saturated `tanh` steps and huge parameters as "exact", and returns a `SearchResult` that `finalize` takes with the original problem; `restrict="soft"` uses a proposal as an operator prior over the full tables instead. `fex.search` gains controller options, all off by default: per-slot operator restrictions (`slot_ops`) and priors, entropy regularisation, quantile / EWMA / mean baselines, priority-queue training, a population with restarts, a depth curriculum, seed skeletons, early stop on a stalled search, and a pluggable scorer. `fex.TorchEvaluator` is a PyTorch (CUDA) template interpreter for the built-in problems that never forms a `(batch, points, d)` tensor (gradients are kept as leaf coefficients and dotted through leaf Gram terms); it agrees with the Rust evaluator to ~1e-15 and scores 310–630 candidates/s in float64 on one RTX 3090 against 50–107 on 8 CPU threads (batched Adam, 40 steps, batch 1024). New unary operator `tanh`. On the FEX paper's suite (3 seeds each, relative L² on 20 000 fresh points): the cubic Schrödinger equation is solved at **every `d` from 6 to 48 (24/24 runs, unpruned 7/24)** through `u = e^v` and proved for every `d` by `finalize`; the harmonic eigenproblem at **`d = 10 … 18` (15/15, unpruned 0/15)** with `λ = d` exactly; Poisson `d = 10 … 50` in 0.2–0.4 s instead of 3–23 s; the conservation law `d = 5 … 53` 27/27 (unpruned 26/27); the quartic eigenproblem to rel. L² 6–8e-3 with the eigenvalue within 0.5 % (no closed form exists); the double-well committor at `d = 10` to 2.9e-3 (paper 3.5e-3). Errors `E-FEX-012` (a transform or reduction that does not apply), `E-FEX-013` (malformed controller options), `E-FEX-014` (torch evaluator unavailable or not covering the problem). Benchmarks: `benchmarks/fex/bench_f4.py`.
- **FEX for partial integro-differential equations (FEX-PG, Hardwick–Liang–Yang, arXiv 2410.00835).** `fex.Problem.pide(dim, time=, drift=, diffusion=, jump=, rhs=, terminal=, T=)` builds `u_t + b·∇u + ½Tr(σσᵀ∇²u) + λ∫(u(x+G) − u − G·∇u)φ(z)dz = rhs`, `u(T, x) = terminal`, with `fex.GaussianJump(rate, mean, var, multiplicative=False)` (i.i.d. `N(μ, σ²)` jumps, additive `G = z` or multiplicative `G = x(e^z − 1)`), `fex.RadialDrift(β)` (`b = β(|x|)·x`), and a scalar, `fex.BidiagonalDiffusion` or matrix `σ`. The integral enters through the paper's **Taylor-moment replacement**, built symbolically by `fex.taylor_moment`: a local part `−λu − λE[G]·∇u` in the operator and a nonlocal part `λ(u(x+μ) + ½σ²Δu(x+μ))` that the Rust interpreter evaluates at shifted points with its exact Jacobian (Gauss–Hermite nodes for multiplicative jumps). The replacement is exact on polynomials of degree ≤ 3 per coordinate. **`finalize` verifies a PIDE solution against the exact integral**, not the replacement: `fex.gaussian_expectation` computes `E[u(x+z)]` in closed form from the Gaussian moment generating function (polynomials, `exp` and `sin`/`cos` of linear forms; anything else is reported as not verifiable), at the fitted `d` and, for candidates affine in their sums, for symbolic `d`. It also reports whether the Taylor replacement was exact on the solution. Parameter grouping is `finalize`'s tying step; `fex.group_weights(w, η)` exposes the paper's threshold clustering. On the paper's two high-dimensional examples (§4.3, 3 seeds each, rel. L² on 20 000 fresh points), `u = |x|²/d` is recovered at every `d` from 2 to 100 (eq. 32) and 25 to 100 (eq. 33) to rel. L² 1e-16–1e-15, against the paper's 2e-7–9e-7, and proved for every `d`. For eq. (33) the right-hand side printed in the paper, `(2d−2)/d·θ²`, is refuted for the solution it states. With `σ` as printed the solution satisfies `(2d−1)/d·θ²`, and the benchmark uses that. Errors: `E-FEX-015` (malformed nonlocal terms, second-order forms or jump laws).
- **The FEX interpreter takes nonlocal terms and second-order forms.** Rust `Problem::with_nonlocal(Vec<NonlocalTerm>)` adds `c_u·u(s⊙x + m) + c_Δ·Δu(s⊙x + m)` per interior point, and `Problem::with_second_order(SecondOrderForm)` makes the jet's `lap` mean `Tr(A∇²u)` for a constant symmetric `A` (diagonal plus sparse off-diagonal entries). The Forward-Laplacian pass carries `Tr(A∇²u)` exactly, so no off-diagonal Hessian is formed.
- **`fex.Problem.dirichlet(jet, weight, bc)`: the variational (Ritz) energy** `mean(w·|∇u|²) + λ·mean((u − g)²)` (Rust `LossKind::Dirichlet`), the committor formulation of Song–Cameron–Yang, fitted by BFGS and also on the GPU evaluator.
- **`fex.TorchEvaluator` covers expression operators** (`Problem.from_operator`, the problems `transform_problem` / `reduce_problem` derive, and PIDEs with their nonlocal terms) and the centred loss. An operator is split once as `F₀(u, Δu, x) + Σᵢ aᵢ(x)∂ᵢu + b·|∇u|²` and the gradient terms reuse the leaf Gram contractions. A gradient inside a non-polynomial function, or a non-diagonal second-order form, stays on the CPU (`E-FEX-014`). The losses agree with the Rust evaluator to within 4e-15.

#### Polynomials, Gröbner bases and the JIT

- **`horner(expr, [x, y, …])` and `horner(expr)`: multivariate Horner form.** A list or tuple of variables, or `None` for every free symbol, builds a nested scheme; coefficients may be rationals, floats, constants or parameters, and an expression not written as a sum of monomials is expanded first (integer coefficients). `horner(expr, x)` with one variable keeps its univariate contract. Rust: `alkahest_cas::horner_multivariate(expr, vars, pool)`.
- **`compile_expr` rewrites polynomials into multivariate Horner schemes.** Before lowering, every sum that is a polynomial in the inputs and in any non-polynomial subexpression (`sin(k*x)`, `exp(…)`, `sqrt(…)`) is rebuilt as a nested Horner scheme: the variable occurring in the most terms is factored out first, the links are fused multiply-adds on CPUs with FMA, and coefficient polynomials shared between terms or between the outputs of a vector compile are evaluated once. Expanded `(1+x+y)^20` (231 terms, 10⁶ points, one thread) drops from 180–190 to 55 ns per point and compiles in 3 ms instead of 10 (a 10 000-term polynomial in 0.3 s instead of 6 s), with the maximum relative error on `[0.05, 0.95]²` going from 5.2·10⁻¹⁵ to 4.0·10⁻¹⁵; `Σ sin(kx)·cos(ky)/k + …` is untouched. A sum is rewritten only when it has at least six terms and the scheme saves at least a fifth of its operations, so smaller polynomials keep their bit-exact agreement with `eval_expr`; a rewritten one can differ in the last few bits. `compile_expr(…, optimize=False)` or `ALKAHEST_JIT_HORNER=0` compiles exactly as written. It applies to the native tiers (Cranelift, LLVM), including `CompiledVecFn` and `CompileCache`; the interpreter tier evaluates the expression as written, so a small function that `numpy_eval` upgrades to native code for a large batch can change in those last bits. Rust: `CodegenOptions`, `compile_with_options`, `compile_many_with_options`.
- **`GroebnerBasis.compute(..., verify="modular")`**, a weaker check you have to ask for (Rust: `GroebnerBasis::compute_with_verification`, `try_compute_with_verification`, `try_compute_lex_with_verification` with the new `GroebnerVerification::Modular`). It skips the exact check over ℚ. The lifted basis must instead agree with the modular basis at three random primes not used to reconstruct it, and the result reports the new `proof_status` `"probabilistic_modular"` (`GroebnerProofStatus::ProbabilisticModular`). Neither that the generators form a Gröbner basis nor that they lie in the ideal is proved, even for homogeneous input. A wrong basis passes only if all three primes divide one fixed numerator of *h* bits, a chance below (*h* / 1.5·10⁹)³, which is the check Giac and Groebner.jl make by default. On one thread katsura-8 takes 0.36 s instead of 1.8 s and cyclic-7 1.0 s instead of 1.6 s. The default (`verify="exact"`) is unchanged, and `{1}` and the exact routes are still proved. It cannot be combined with `certify=True` or `params`.
- `GroebnerBasis.compute(..., certify=True)` (Rust: `GroebnerBasis::compute_certified`, `try_compute_certified`, `try_compute_lex_certified`) proves a `"probabilistic"` grevlex or lex basis and reports `"proved"`. It costs one more multimodular run, on the homogenised system, whose verified result is proved. The dehomogenised leading monomials of that basis generate the leading ideal of the input ideal *I*. *I* ⊆ ⟨*B*⟩ is already verified, so *B* is the basis of *I* exactly when each of its leading monomials is divisible by one of them. A basis that fails this test was wrong and is recomputed exactly. If the homogenised run is inconclusive, the status stays `"probabilistic"`. On one thread the certified basis takes 7.5 s for cyclic-7 (2.3 s uncertified) and 4.2 s for katsura-8 (2.0 s). The default is unchanged (`certify=False`).

#### Special functions, sums, limits and the parser

- **Jacobi elliptic functions and Weierstrass `℘` as primitives**: `JacobiSN`, `JacobiCN`, `JacobiDN`, `JacobiAmplitude` (`(u, m)`, parameter `m = k²`) and `WeierstrassP`, `WeierstrassPPrime` (`(z, g2, g3)`, by invariants). Each has a derivative rule in its first argument (a parameter that depends on the variable is declined, not dropped), an `f64` kernel for every real parameter (Landen/AGM with the reciprocal-parameter transformation; `℘` by Laurent series and duplication), LaTeX output and a parser entry. Python: `jacobi_sn`, `jacobi_cn`, `jacobi_dn`, `jacobi_am`, `weierstrass_wp`, `weierstrass_wp_prime`.
- `evaluate(..., mode="complex")` and the dsolve gate's complex evaluator know `erf` on ℂ (Maclaurin series, `|z| ≤ 4`, refused beyond), so `erfi` answers are evaluable; the dsolve gate's complex pass also falls back to a registered primitive's real kernel at real arguments (`Ei`, the Jacobi functions).
- **Limits of Gamma-function ratios at `+∞`.** `limit` replaces `gamma`, `loggamma`, `digamma` and `polygamma` (so also `factorial` and `binomial`) by their Stirling equivalents where that is sound, then takes the limit of the result: `lim Γ(x+½)/(Γ(x)√x) = 1`, `lim loggamma(x)/(x log x) = 1`, `lim Γ(x)/Γ(x+1) = 0`. The rewrite applies only in multiplicative position (a product of factors with constant exponents, every argument tending to `+∞`) and, at the top level of a sum, to `c·loggamma(u)` and `c·digamma(u)` terms, where the dropped `O(1/u)` error provably vanishes. A gamma inside a sum term (`Γ(x+1)/Γ(x) − x`) or with a variable exponent is not rewritten.
- **Finite sums of rational functions through the digamma family.** When Gosper finds no rational antidifference, `sum_definite` splits the summand into partial fractions and returns `ψ`/`ψ⁽ᵐ⁾` differences, exact at integer and half-integer points: `Σ_{k=1}^{n} 1/k = digamma(n + 1) + EulerGamma` (`harmonic(n)`), `Σ_{k=1}^{n} 1/k² = π²/6 − trigamma(n + 1)`. A pole inside the range is refused, irreducible quadratic denominators are not claimed, and each closed form is checked numerically against its partial sums before it is returned.
- **`harmonic(n, m=1)`**: exact rationals for integer `n ≥ 0`, otherwise `digamma(n + 1) + EulerGamma` (`m = 1`) or `zeta(m) − hurwitz_zeta(m, n + 1)`.
- **Parser spellings.** `alkahest.parse` (and the Rust `parse`) now read `factorial`, `binomial`, `harmonic`, `acot`, `asec`, `acsc`, `acoth`, `asech`, `acsch`, `erfi`, `Abs`, `ln`, `re`, `im`, `arg`, `conjugate`, `min` and `max`. Those without a node of their own are built from their definitions, as the Python constructors build them: `factorial(n) = gamma(n + 1)` (exact for an integer literal), `acot(u) = atan(1/u)` and the like (SymPy's real-branch conventions). `erfi` reads as the `erfi` primitive (see Added).

### Lean certificates

- **Lean 4 certificates for most indefinite integrals.** `integrate` now certifies `∫ f dx = F` with a theorem `HasDerivAt (fun x => F) (f) x` whose hypotheses state the domain: `log` arguments `≠ 0`, `sqrt` and rational-power bases `> 0`, denominators `≠ 0`, `arcsin`/`arccos` arguments in `(-1, 1)`, `cos u ≠ 0` under `tan u`. Hypotheses that hold everywhere (`x² + 1 > 0`, `exp u > 0`, `√3 ≠ 0`) are discharged by `positivity` instead. The proof is built mechanically from `F`'s expression tree (one Mathlib `HasDerivAt` lemma per node, with the derivative they produce printed and ascribed), and the remaining identity `F' = f` is closed by a single `linear_combination` whose cofactors Alkahest computes and checks before emitting. They are taken over the facts `√v² = v`, `sin² + cos² = 1`, angle addition, `tan = sin/cos`, `exp (a + b) = exp a · exp b`, `log (exp a) = a`, `v^(p/q) = (v^(1/q))^p` and `u · u⁻¹ = 1`. Polynomial × exp/sin/cos, rational functions with log/atan parts, log/exp towers, inverse trig, `sinh`/`cosh`, multiple-angle trig and algebraic (`sqrt`, rational power) answers are covered. On the CAS comparison's integral suites, certified answers go from 1/48 to 37/48 (standard) and from 7/135 to 100/135 (Rubi hard tier) among the integrals the earlier baseline verified; counting everything the integrator now answers, 37/51 and 107/163. All 144 emitted certificates compile under Lean 4.9 / Mathlib with `-DwarningAsError=true -DautoImplicit=false`. Still withheld: answers with special functions (`erf`, `Si`, `Ei`, `li`), `RootSum` answers, identities outside those facts, and certificates whose combination would be too large for `ring` to check quickly. Real-valued logarithms `log |a|` and `log (-a)` are certified on `a ≠ 0` (through `Real.log_abs`; the statement keeps the `abs`). Rational powers `b^(p/q)` are stated as `√b ^ p` or `(b ^ (1/q)) ^ p`, which equal the original on the stated domain `b > 0`. `certificate_status` gains a `detail` key naming the reason (`withheld_special_function`, `withheld_rootsum`, `withheld_identity_not_reduced`, `withheld_empty_domain`, …). A domain with no sample point is withheld rather than stated, so the theorem cannot be vacuous. New in the Rust API: `emit_integration_hasderiv_cert`. The Lean CI job compiles a new corpus, `tests/lean_integrate_corpus.py`.
- **The Lean checker moves from Lean 4 / Mathlib v4.9.0 (mid-2024) to v4.36.0.** `lean/lean-toolchain` and the Mathlib tag in `lean/lakefile.lean` are both `v4.36.0`, and `lean/lake-manifest.json` is now committed so every dependency revision is pinned. CI fetches Mathlib's prebuilt oleans with `lake exe cache get`. Every emitter is ported; the porting notes are in the book's *Lean certificates* chapter.
  - Certificates switch off the `unusedSimpArgs`, `unusedTactic` and `unreachableTactic` style linters. Under `-DwarningAsError=true` they would reject a `simp` set naming an unneeded lemma; `sorry` still fails the check.
  - Renamed lemmas: `mul_inv_cancel₀`, `Finset.Ico_add_one_right_eq_Icc`, `Set.notMem_uIcc_of_lt`, `Real.tendsto_one_add_div_rpow_exp`, `differentiableAt_id`, `differentiableAt_inv h`, `deriv_fun_pow`, `ite_eq_left` / `ite_eq_right`.
  - `HasDerivAt.add` / `.mul` / `.neg` / `.pow` / `.inv` / `.div` and `deriv_add` / `deriv_mul` now state the derivative of a pointwise `f + g`. Proofs that `rw` or `simpa` against a `fun x => …` use the `fun_` forms, and the `simp` sets carry both.
  - Moved modules: `Trigonometric.DerivHyp` (sinh/cosh derivatives), `IntervalIntegral.{Basic,FundThmCalculus}`, `BigOperators.Group.Finset.Basic`, `Integrals.Basic`.
- **More integration answers get certificates.**
  - `erf`, `erfi` and `Si`. Mathlib still has none of them, so the certificate defines each by its integral (`erf x = 2/√π ∫₀ˣ e^(-t²) dt`, `erfi x = 2/√π ∫₀ˣ e^(t²) dt`, `Si x = ∫₀ˣ sinc t dt`) and proves the derivative lemma from Mathlib's FTC in the same file. `∫ exp(-x²)`, `∫ x² exp(-x²)` and `∫ sin(x)/x` are certified; `Si` answers state `x ≠ 0`.
  - `tanh`, through `sinh / cosh` and `Real.tanh_eq_sinh_div_cosh`. `asinh`, through Mathlib's `HasDerivAt.arsinh`. `acosh`, through `Real.hasDerivAt_arcosh` on `1 < u`.
  - `Ei`, `li`, `Shi`, `Ci`, the Fresnel integrals and elliptic integrals stay withheld with `withheld_special_function`.
  - The size budget rises from 36 KB to 800 KB of `linear_combination` (1 MB of source). Under v4.9.0, `ring1` took minutes above 36 KB. Under v4.36.0 the 25 calculus-suite answers that were withheld as `withheld_certificate_too_large` all check, the largest (740 KB) in under 2.5 minutes on one core including the Mathlib import. Examples are `∫ 1/(x⁶-1)`, `∫ 1/(2+cos x)`, `∫ √(tan x)` and `∫ x⁴/(1-x²)^(5/2)`.
- **Integration certificates are now checked by a verified reflective kernel, `Alkahest.Kernel`** (`lean/Alkahest/`, built by `lake build Alkahest`). A certificate is *data*: the antiderivative and integrand as an expression AST, plus a witness (atom table, relations, cofactors). One soundness theorem, `integral_sound`, proved once in the library, turns `checkIntegral … = true` into `HasDerivAt (fun x => F) f x` on the stated domain. The checker computes the derivative itself (`D`, with `D_hasDerivAt`), decides the domain conditions with a structural sign checker, and checks `D F − f` against proved atom relations (`sin² + cos² = 1`, `u·u⁻¹ = 1`, addition formulas, …) as a polynomial identity over ℚ. Certificates are closed by `decide +kernel`, with no tactic search and no `sorry`. The book chapter *The reflective certificate kernel* has the details. On the calculus suites, 41 of the 44 certified standard integrals and 122 of the 124 hard-tier ones use the kernel; the rest fall back to tactics, so totals are unchanged. Checking is faster on every one of the 163 certificates both paths produce: median 0.32 s against 0.58 s beyond the import, worst ratio 0.82, largest 13 s against 108 s. The import is also lighter, 5.5 s against 7.2 s. Of the 26 answers that were withheld as too large before the tactic budget was raised, 24 now carry kernel certificates, checking in 97 s in total against 867 s for their tactic versions.
  - Shapes the kernel does not encode (special functions, `RootSum`, roots other than `√`) fall back to the `HasDerivAt` tactic emitter. `certificate_status` gains `path` (`"kernel"`, `"kernel_native"`, `"tactic"`) and `kernel_detail` (why the kernel path withheld).
  - `alkahest.set_lean_certificate_mode("auto" | "kernel_native" | "tactic")` selects the path. `"kernel_native"` closes the same certificate with `native_decide`, which is faster on very large certificates but adds Lean's compiler to the trusted base. It is opt-in only, and CI rejects it in the default corpora.
  - Certificates are still built only when `.certificate` / `.certificate_status` is read; `integrate` does no extra work.
  - `alkahest.experimental.dsolve_certificate(equation, x, y, derivs, y_of_x)` certifies that a `dsolve` solution satisfies its equation. It states the derivative chain `S, S', …` (each a `HasDerivAt`) and that the substituted equation is identically zero, via `ode_sound`.
  - Rust: `emit_integration_kernel_cert`, `emit_ode_solution_kernel_cert` and `KernelCheckMode` (additive).
  - The Lean CI job builds `Alkahest.Kernel`, rejects admissions in it, runs `lean/test/KernelSmoke.lean`, and checks the integration corpus twice (the default kernel mode, and the tactic emitter alone), and checks a new ODE-solution corpus (`tests/lean_ode_corpus.py`, 15 kernel certificates).
- **PDE-residual certificates through the reflective kernel (`Alkahest.Kernel.Pde`).** `checkPde u op n w` builds the jet `(u, Δu, ∇u)` of an explicit `u` with the kernel's own derivative, substitutes it into the operator (`AExpr.bind`) and decides the residual is zero with `checkEq`. `pde_sound` states the result with Mathlib's `deriv` along the coordinate lines at every point of `ℝⁿ`. Differentiability conditions must hold with no hypotheses. `fex.finalize` now emits these certificates for Poisson, the cubic Schrödinger equation, the eigenproblem and linear transport (Rust `emit_pde_kernel_cert`, additive). They were previously blocked on `exp(a)·exp(b)` rewriting, which the kernel's `expAdd` relations supply. The tactic `HasDerivAt` path remains the fallback for Poisson and transport. The Lean CI job checks a new corpus, `tests/lean_fex_corpus.py` (10 certificates, `d` up to 12).
- **Lean `HasDerivAt` certificates for `log|a|` answers** now type-check in tactic mode. Removing `abs` from the statement re-sorted the sum, so `hd` and the goal printed in different orders. Integration certificates were measured over the integrate corpus, the kernel list and both calc tiers: 177 in `auto` mode (175 on `main`) and 175 in tactic mode (175 on `main`).
- The Lean CI job checks every certificate four at a time. It prints per-corpus and total `verified/total` counts, lists every failure rather than stopping at the first, and always uploads the generated proofs.

### Changed

- **`integrate` returns real-valued logarithms from every route.** #575 rewrote `log(a)` on its own routes only: as `log(−a)` where `a < 0` on the integrand's real domain, or as `log|a|` where `a` changes sign. The rewrite now runs as the last step of every `integrate` call, so it also covers the rule engine's u-substitution, Rothstein–Trager, Risch–Norman, the pre-normaliser and the rationalised-cofactor route. For example, `∫1/x = log|x|` and `∫coth x = log|tanh x| − ½log(1 − tanh²x)`. `∫asin(x)/(√(1−x²) + 1)` (Charlwood #14) is now real on all of `(−1, 1)`. It used to carry `log((√(1−x²) − 1)/x)`, which is complex on `0 < x < 1`.
  - The rewrite runs only on answers that contain a logarithm of the variable and are built from elementary functions, `erf` and `erfi`. It is checked numerically: the new answer must be real wherever the integrand is, and it must differentiate back to the integrand there. If either check fails, the original answer stands.
  - When the integrand also has a complex branch on the real line, a sign-changing `a` becomes `½·log(a²)`, not `log|a|`. The two agree on the real domain, but only `½·log(a²)` is still an antiderivative on the complex branch, as the original was.
  - Definite integrals take the principal-log antiderivative first. They retry with the real one only when the first is refused for a domain hole: `∫_{−½}^{½} atanh x dx = 0` used to be refused. `|c|` is folded at numeric bounds.
  - `dsolve`, `pdsolve` (characteristics, the Laplace cascade, Sturm–Liouville and Green's-function integrating factors) and the Euler–Maclaurin expansion keep principal-branch logarithms in their quadratures. There a free constant absorbs the difference, so `exp(∫dx/x)` stays `x` and does not become `|x|`.
- **`dsolve` writes `erfi` as the real primitive.** The Hermite and Laguerre second solutions from reduction of order, such as `y'' − 2xy' + 4y = 0` and `y'' + xy' + y = 0`, now come out as `erfi(z)`, not `−i·erf(i·z)`. The dsolve gate and `evaluate(..., mode="complex")` evaluate `erfi` on ℂ.
- **`classify_pde` accepts systems (#602).** A list of equations or unknowns, or `PDE([...], [...]).classify()`, now returns a `PdeSystemInfo` where it used to raise `E-PDE-012`. The Rust `PdeProblem::classify` keeps its `E-PDE-012` for systems; systems go through `classify_pde_system` / `PdeProblem::classify_system`. See *PDE gap round G4* under Added.
- **The method of lines picks a Krylov solver for large grids (#604).** `MolSystem.integrate` defaults to `linear_solver="auto"`, which solves the BDF Newton systems with GMRES + ILU(0) from 2000 states with a band of 32 or more, and also where the banded LU would previously have been refused for not fitting in memory. Small problems stay on the banded LU; `linear_solver="direct"` keeps it everywhere. See *Method of lines* under Added.
- **The Cranelift JIT evaluates two points per iteration with SIMD (#604).** The column loop of a Cranelift-compiled function gets an `f64x2` body when every node is arithmetic, a power or a one-argument math function (x86-64 with hardware FMA). Results are bitwise identical to the scalar loop. `ALKAHEST_JIT_SIMD=0` disables it.
- **Compiled sums are rewritten before lowering (#576, #595).** `compile_expr` turns polynomial sums of six or more terms into multivariate Horner schemes, blocked into short chains, and shares repeated operand pairs (common-pair elimination). A rewritten sum is reassociated, so its value can differ from `eval_expr` in the last bits; smaller expressions stay bit-exact. `compile_expr(…, optimize=False)` or `ALKAHEST_JIT_HORNER=0` compiles exactly as written, and `ALKAHEST_JIT_CPE=0` switches off common-pair elimination alone.
- **The Lean toolchain moves from v4.9.0 to v4.36.0 (#593).** `lean/lean-toolchain` and the Mathlib tag are `v4.36.0`, and `lean/lake-manifest.json` pins every dependency. Certificates are emitted for the new Mathlib (renamed lemmas, `fun_` derivative forms), so checking them locally needs the new toolchain (`lake exe cache get` fetches Mathlib's prebuilt oleans). See *Lean certificates*.
- **Integration certificates default to the reflective kernel (#596).** In the default `"auto"` mode, a certificate is a `decide +kernel` proof against `Alkahest.Kernel` wherever the kernel encodes the answer, and the `HasDerivAt` tactic proof otherwise. `alkahest.set_lean_certificate_mode("tactic")` emits tactic proofs only, and `certificate_status` reports which path produced a certificate in its new `path` key.
- **`sturm_liouville` uses the certified eigenvalue count on numeric problems (#603).** An undecided lower spectrum of a numeric problem is now sharpened with `count_lower_eigenvalues`: what used to be `Conditional` becomes `None` when the count is 0, and `Present { count: Some(n) }` otherwise. For example, `X(0) = 0, X'(1) = X(1)/2` used to be `Conditional` and is now proved `None`. A count that disagrees with a member M3 certified leaves the result unchanged. See *Green's functions: the M5 gaps* under Added.
- **`pdsolve` dispatches second-order equations (#600).** Linear second-order equations in two variables go to a new `second_order` tier (`solve_second_order`), ahead of the nonlinear M6 tiers, where order 2 used to be refused with `E-PDE-050`. `E-PDE-050` now means order 3 or more, or order 2 in more than two variables. Two quadratures with no closed form are kept as unevaluated `Integral`s instead of refusals: d'Alembert's formula with arbitrary data (was `E-PDE-107`) and a Laplace-cascade weight that does not split (was `E-PDE-106`). See *Second-order linear PDEs in two variables* under Added.

### Performance

- **Compiled polynomials evaluate about 1.5× faster, and the compile optimiser gains common-pair elimination.** Expanded `(1+x+y)^20` (`poly20`, 231 terms) now takes about 35 ns per point, down from 56 (single-threaded, Zen 2 core, 10⁶ points). Symbolica takes 39–42 ns on the same machine. `Σ sin(kx)·cos(ky)/k + …` (`trig30`) is unchanged. There are three changes:
  - **Blocked Horner chains.** A Horner chain is a serial dependency. In `poly20` the scheme's 230 multiply-adds include chains of twenty, each link waiting for the one before, so the evaluation ran at about half the rate the FMA units allow. Every chain longer than eight links is now cut into blocks of four, and the blocks are combined by a second chain in `v⁴`, with the squarings shared per variable. This costs about one extra multiply-add per four links. Expanded `(1+x)^60` drops from 36 to 11 ns per point and `(1+x+y+z)^15` from 120 to 93. Short chains, as in `(1+x+y+z+w)^8`, are left as they were. The public `horner(...)` still builds one chain per variable.
  - **Common-pair elimination (CPE)**, in the style of Symbolica's evaluator optimiser. A pair of operands that occurs in several sums or products, of one output or across the outputs of a vector compile (a Jacobian), is hoisted into one shared node. The pass hoists the most frequent pair first, recounts and repeats. Pairs are counted in hashed tables with per-node and per-round caps. CPE runs on each Horner candidate (two tie-break orders for sums of up to 4 096 terms) and on the whole DAG. It is kept only when it lowers the operation count, and fused multiply-adds are credited only in that final choice. On `poly20` it finds nothing more to share: hash-consing already shares every repeated node, and 231 distinct coefficients need about 230 multiply-adds. Symbolica's evaluator reaches the same count, 457 instructions.
  - **The x86 FMA operand order.** `vfmadd213` overwrites its first operand. That operand was the live variable, which cost a register copy per Horner link. It is now the dying running value. Results are unchanged bit for bit.

  Rounding: a sum or product that CPE rewrites is reassociated, like a Horner link, so its value can differ from `eval_expr` in the last bits. The blocked chains multiply by `v⁴` computed with two squarings. The Horner pass's 256-bit reference and cancellation property tests pass with both changes on, and `poly20`'s maximum relative error on `[0.05, 0.95]²` is 4.1·10⁻¹⁵ (4.0·10⁻¹⁵ before). Compile time goes from 3.2 to 3.9 ms. `compile_expr(…, optimize=False)` and `ALKAHEST_JIT_HORNER=0` still compile exactly as written. The new `ALKAHEST_JIT_CPE=0` switches off pair elimination alone. Rust: `CodegenOptions::cpe` and `CodegenOptions::with_cpe`. The interpreter tier is unchanged. Timing harness: `cargo run --release --example codegen_bench --features cranelift`, plus a `codegen` criterion group behind the `cranelift` feature.
- **Less conversion between Alkahest's polynomials and FLINT.** `MultiPoly` keeps its terms in a `BTreeMap` of `rug::Integer`s, so every product, GCD and factorisation that FLINT computes was converted into FLINT and back, and on a large product that round trip cost more than FLINT's multiplication. Single-threaded, against python-flint (raw FLINT) on the same machine:

  | task | before | after | python-flint |
  |---|---|---|---|
  | Fateman-15 product `f·(f+1)`, `f = (1+x+y+z+t)^15` | 28.3 ms | 12.9 ms | 11.3 ms |
  | Fateman-20 | 203 ms | 137 ms | 136 ms |
  | `MultiPoly.factor_z` of `x^2310 − 1` (FLINT 3.5) | 6.7 s | 0.26 ms | 0.98 s |
  | `expand` of the Fateman-15 product | 103 ms | 49 ms | |
  | `gcd` (sparse, 5 variables) | 3.1 ms | 2.8 ms | 2.8 ms |

  - The Python `MultiPoly` holds its term map, its FLINT form or both (new `alkahest_cas::LazyMultiPoly`), each built on first use. A chain of products, GCDs and factorisations converts each polynomial into FLINT once, and converts a result back only when its terms are read (`str`, `total_degree`, …).
  - Terms move between the two forms in bulk: they are pushed already in FLINT's order, so FLINT's sort pass is skipped, and read back in ascending order into a bulk-built map, with no per-term insertion and no copy of each coefficient.
  - A product with a one-term factor (a constant or a monomial) no longer goes through FLINT.
  - `RationalFunction::new` (behind `cancel`, `together`, `factor` and `expand`) skips the GCD when the numerator or denominator is constant, which after content removal is always 1, and otherwise divides out the GCD with one `fmpz_mpoly_gcd_cofactors` call instead of a GCD and two exact divisions.
  - `MultiPoly.factor_z` factors a polynomial in a single variable through `fmpz_poly`, which has the cyclotomic shortcut for `x^n ± 1`. The factors and their order are unchanged.
  - `expand` of an expression without denominators returns the cancelled sum directly instead of re-adding its monomials one at a time.

  Every path is pinned against the code it replaced: proptests compare products, one-term products, conversions, `RationalFunction::new` and `LazyMultiPoly` chains with the term-map arithmetic, and the univariate `factor_z` route with `fmpz_mpoly_factor`.
- **Gröbner bases over ℚ are 7–11× faster on one thread.** This covers `GroebnerBasis.compute(..., order="grevlex")`, and through it `"lex"` on a zero-dimensional ideal (grevlex, then FGLM) and `solve`. Single thread, best of 2, against 3.14.0: cyclic-7 takes 2.3 s (was 25.1 s), katsura-8 2.0 s (was 15.0 s), katsura-7 0.21 s (was 1.7 s) and cyclic-6 0.015 s (was 0.095 s). With all cores, cyclic-7 takes 0.94 s and katsura-8 0.68 s. Katsura-7 lex takes 31 s (was 48.5 s). The reduced bases are identical to 3.14.0's, and so is `proof_status`. The changes are all in the multimodular engine:
  - **Learn and apply.** A full F4 run modulo a prime records which matrix rows it built and which of them reduced to something new. Once two full runs at independent random primes agree on the shape of the basis, the other primes replay one of those records, as msolve and Groebner.jl do. A replay does no pair handling and no symbolic preprocessing, and never builds the rows that reduced to zero (most of them). Two primes are replayed in one pass. A replay that diverges from the recorded run is discarded, and repeated divergence goes back to full runs.
  - **The verification over ℚ uses F4's layout.** The exact check still runs: every input and every needed critical pair of the lifted basis must reduce to zero, so the lift is a Gröbner basis of an ideal containing the input. Symbolic preprocessing now gives every reachable monomial one reducer row and a column, and each row is reduced over ℤ in a dense accumulator. Before, the reduction worked term by term on ordered maps keyed by exponent vectors. Since every leading monomial is known in advance, Buchberger's chain criterion applies with any witness, which leaves about a quarter fewer pairs to check on katsura-8 than the Gebauer–Möller criteria.
  - **F4 itself.** It uses the normal selection strategy and forms pairs only with elements still in the basis, as in Gebauer and Möller's UPDATE. Monomials are hashed linearly, the reducer search scans a flat list of the non-redundant leading monomials, and critical-pair updates no longer allocate.
  - **The lift is tried at every prime.** The coefficient that stopped the last attempt is probed alone first, so a lift is no longer attempted only after the number of primes has grown by half.
- **Lex Gröbner bases in shape position are 6–9× faster.** This covers `GroebnerBasis.compute(..., order="lex")` on a zero-dimensional ideal, and `solve` through it. On one thread katsura-7 lex takes 3.8 s (was 34.1 s) and katsura-6 lex 0.21 s (was 1.29 s); with 8 threads katsura-7 lex takes 1.7 s (was 11.5 s). The bases are hash-identical to before, and the conversion is still verified exactly against the grevlex basis.
  - **Sparse FGLM.** When `1, t, …, t^(d−1)` are independent modulo the ideal (`t` the last variable, `d` the number of solutions), the lex basis is `f(t), x_i − g_i(t)`. Modulo a prime it now comes from the Krylov vectors of `t`'s multiplication matrix and one dense solve with `n` right-hand sides, as in Faugère and Mou's sparse FGLM, instead of the general traversal. Every prime that passes is a good one: the images are reductions of the rational answer, so there is no unlucky prime to out-vote. Ideals not in shape position, such as cyclic-5 and cyclic-6, and ideals with fewer than 8 solutions keep the general path.
  - **The Kronecker representation is lifted instead of the basis.** The `g_i` have about `d` times the height of `f`, and lifting them took 2572 primes on katsura-7. When `f` is squarefree, `f` and `h_i = g_i·f' mod f` are lifted instead (42 primes), and the `g_i` are rebuilt from them at further primes. Each of those costs an inverse and `n − 1` products modulo `f` in machine words, and the residues are combined through a product tree.
  - Only the multiplication matrix of `t` is built exactly, plus the coordinates of each variable, where the general path builds all `n` matrices. The exact check of the lex basis cancels no gcd per term and runs one basis element per thread.
- **Faster replay of the F4 trace.** The replay reduces four primes per pass and, where the CPU has AVX2 (detected at run time; other CPUs keep the portable code), multiplies all four lanes with one vector instruction. Remainders modulo `p` use Barrett reduction instead of a 64-bit division. On one thread the replay of cyclic-7 takes 0.42 s (was 0.98 s) and cyclic-7 takes 1.6 s (was 2.1 s). katsura-8 is unchanged at about 2 s: its time is the exact check.
- **`fex.finalize` on normalised losses is about 20–80× faster.** The cubic Schrödinger equation takes 2.9 / 5.4 / 7.0 s at `d = 12 / 24 / 48` (was 50–350 s). Three changes: refits use Levenberg–Marquardt on the exact Jacobian of the normalised residual `r/√mean|u|^p`, built from one least-squares twin evaluator, where they used BFGS. A gated step whose constrained point already passes the gate (an exact snap, a coefficient that is zero to rounding) is accepted without a refit. Coefficients at rounding level, and near-equal weights of one leaf, are filtered as blocks. The fitted-`d` verdict on the cubic Schrödinger equation is now `exactly_verified` (was `numerically_checked`): a new normal form splits each `exp` over the terms of its argument, so `exp(2S/d)` and `exp(S/d)³` meet.

### Fixed

- **`integrate` no longer certifies elementary integrals non-elementary when they are written with `exp`/`log` identities.** `integrate(1/exp(log(y)), y)` raised `E-INT-004` ("no elementary antiderivative exists"); the answer is `log(y)`. The Risch tower adjoined `exp(log y)`, which *is* `y`, as a fresh transcendental monomial, so its "the Risch DE has no rational solution" was not a theorem; `exp(-log x)`, `exp(-log(x)/2)` and `1/exp(log(x+1))` were certified the same way. Two changes: the integrand is first normalised with the exact identities `exp(c·log u) = u^c` (rational literal `c`, principal branch) and `log(exp u) = u` (real `u`), and the answer is gated against the original integrand; and the Risch entry point issues `E-INT-004` only when every monomial is provably transcendental over the field below it (no logarithm inside an `exp`, no `exp` factor inside a `log`, no two `exp` or two `log` generators with rationally dependent derivatives). Otherwise it declines with `E-INT-001`. `tests/test_integrate_disguised_elementary.py` integrates a few dozen elementary functions written in that disguise, and their derivatives, and requires a verified answer or a non-certifying refusal for every one.
- A `MultiPoly` whose term map holds only zero coefficients (possible only when the map is assembled by hand through the Rust API) no longer aborts the process. `MultiPoly::is_zero` now reports such a map as zero, `RationalFunction::new` canonicalises both maps before it checks the denominator (so a zero-coefficient denominator is `ZeroDenominator`, not a division by zero inside FLINT), and `FlintMPoly::divides` returns `None` for a zero divisor instead of calling `fmpz_mpoly_divides`, which aborts on one.
- `RationalFunction::new` (behind `cancel`, `together` and the rational-function arithmetic) gave different answers on its fast and reference reduction paths for a hand-assembled `MultiPoly` whose exponent keys differ only in trailing zeros (`[]` and `[0]` are both the constant term in one variable). The FLINT conversion added such terms together while the univariate path let one overwrite the other. Both paths now see the map canonicalised first: trailing zeros stripped, terms that share a key added up, and zero coefficients dropped. A proptest found this on the Windows merge-queue run of #578.
- `diophantine` now proves primality before trusting a factor. Its internal primality check, which decides whether a factor that Pollard rho could not split is prime before Cornacchia and divisor enumeration, used a probable-prime test (`rug`'s `is_probably_prime(40)`) while documented as deterministic. It now uses FLINT's `fmpz_is_prime` and accepts only a proved prime, like `isprime`. The PARI docs now name the hypothesis behind `certification == "grh_conditional"`: GRH for the field's Hecke L-functions. The November 2026 Lean proof of RH covers the Riemann zeta function and Dirichlet L-functions only, so that label is unchanged.

## 3.14.0 — 2026-11-11

Python 3.10 is now the minimum (3.13.2 was the last release with Python 3.9 wheels), and macOS support is Apple Silicon only: a source build targeting an Intel Mac stops with a clear message. The Python bindings move from PyO3 0.21 to 0.30, so Python 3.13 and 3.14 are supported natively rather than through PyO3's forward-compatibility mode. `Fraction ** Expr` no longer inspects the calling stack frame: the base is exact on Python 3.12+ and a float on 3.10–3.11, where `pool.rational(p, q) ** x` is the exact spelling.

### Changed

- **Python 3.9 is no longer supported.** It reached end of life in October 2025. The minimum is now Python 3.10 (`requires-python = ">=3.10"`), and no cp39 wheels are built for any platform or variant (default, `+jit`, `+full`). 3.13.2 is the last release with Python 3.9 wheels; on 3.9, `pip install alkahest` resolves to it. The `alkahest[rl]` extra no longer needs a `python_version` marker on `verifiers`, since every supported Python satisfies it.
- **Intel Macs are not supported.** macOS support is Apple Silicon only (arm64, macOS 11+). No Intel Mac (`x86_64-apple-darwin`) wheel was ever published, and the docs used to say Intel Macs could build from the source distribution; that guidance is gone. `alkahest-cas`'s build script now refuses that target before any FLINT probe, with `alkahest supports macOS on Apple Silicon only; Intel Macs are not supported`. So `pip install alkahest` on an Intel Mac, which falls back to the sdist, stops with that message — the intended outcome — instead of attempting a FLINT build. Linux, Windows and `aarch64-apple-darwin` builds, and docs.rs (`DOCS_RS`), are unaffected.
- **`Fraction(1, 2) ** x` has a float base on Python 3.10 and 3.11 again.** 3.13.2 recovered the exact `Fraction` there by inspecting the calling stack frame (`sys._getframe`) for `Fraction.__pow__`'s locals; that frame inspection is removed. On Python 3.12+, `Fraction.__pow__` returns `NotImplemented`, `Expr.__rpow__` receives the `Fraction`, and the base is exactly `1/2` as before. On 3.10/3.11, `Fraction.__pow__` itself returns `float(a) ** b`, so Alkahest only sees `0.5` and the result is `5.0e-1^x`, the same as `0.5 ** x`. Write `pool.rational(1, 2) ** x` for a base that is exact on every Python; a `Fraction` exponent (`x ** Fraction(1, 3)`) is exact everywhere.
- The Python bindings moved from PyO3 0.21 to 0.30, which supports CPython 3.9 through 3.15 natively, so the 3.13 and 3.14 wheels no longer build through `PYO3_USE_ABI3_FORWARD_COMPATIBILITY`. The module still declares that it needs the GIL. Two details are visible from Python: calling a class that has no constructor is still a `TypeError`, but the message is now `cannot create 'alkahest.BDD' instances` where it was `No constructor defined`; and a getter with no docstring reports `__doc__` as `None` where it was `''`.

## 3.13.2 — 2026-11-11

Fixes `import alkahest` on macOS without Homebrew (the wheels now bundle FLINT, GMP and MPFR, for macOS 11 and later), a `compute_f5` soundness bug that returned a wrong basis marked proved, and SMT export treating π and other named constants as free variables, so that `pi > 4` came back `sat`. `integrate` now honours its wall budget on inputs that used to hang, several classic refusals are answered (`∫₀¹ atan(x)/x`, `Σ C(n,k)`, composite `discrete_log`, `zeta''`), and more result types pickle. New: Linux aarch64 wheels and a source distribution on PyPI.

### Added

- Linux aarch64 wheels (`manylinux_2_28`, CPython 3.9–3.14), built on native ARM runners. GMP, MPFR and FLINT target plain ARMv8-A (`-march=armv8-a`, no runner-specific tuning), and `scripts/check_wheel_isa.py` rejects any SVE in them.
- A source distribution on PyPI, so `pip install alkahest` on a platform with no wheel compiles instead of failing with "no matching distribution". It needs a Rust toolchain and FLINT ≥ 3.3, and stops with the install instructions if FLINT is missing. It builds the default Cargo features (`egraph`, `groebner`).


- **`ArbBall` pickles, bit-for-bit at any precision**, and so do `EvaluationResult`,
  `RootInterval`, `Series`, `Domain`, `GroebnerBasis` (a `"probabilistic"` basis stays
  probabilistic), `NumberField` and `NumberFieldElement`, which makes PARI's `NumberFieldData` and
  `EllipticCurveData` picklable too. `pickle.dumps(ak.ArbBall(1.0, 0.0, 300))` raised
  `TypeError: cannot pickle 'builtins.ArbBall' object`, so a ball could not go through
  `multiprocessing.Pool.map`. The midpoint and radius are serialised as their exact binary
  values (`mantissa · 2**exp` at each float's own precision), never as decimals; tested at 53,
  300 and 3400 bits, through `multiprocessing`, and for ±0, ±∞ and NaN. A malformed payload
  (negative radius, mantissa wider than its precision) raises `ValueError`.
- `alkahest_cas::horner::c_param_names(vars, fn_name, pool)`: the default C parameter names
  `emit_c_expr` / `emit_c_vec` now use. `GroebnerBasis::from_parts`, for deserialisation.

### Fixed

- `import alkahest` failed with a dyld error (`Library not loaded: /opt/homebrew/opt/flint/lib/libflint.24.0.dylib`) on any Apple Silicon Mac without exactly those Homebrew libraries. Every macOS wheel on PyPI, 3.12.0 and 3.13.1 included, linked Homebrew's FLINT, GMP and MPFR by absolute path and shipped no copies; the release smoke test passed only because the runner had them, and the `macosx_11_0` tag was untrue of those libraries, whose bottles need macOS 15. The wheels now bundle FLINT, GMP and MPFR under `alkahest/.dylibs` (via `delocate`), built from source for macOS 11 with a generic `armv8-a` target, so `pip install alkahest` needs no Homebrew on macOS 11 or later. `scripts/check_wheel_macos.py` fails a wheel with any dependency outside the wheel and the system, or any library newer than its tag, and the macOS smoke test now moves the build-time libraries away first.
- **`GroebnerBasis.compute_f5` returned a basis that was not a Gröbner basis (3.13.0, 3.13.1), with `proof_status == "proved"`.** For `⟨1 + y² + x·y²·z + x²·z², 1 + x²·y², y + y·z⟩` under grevlex it returned 5 polynomials where the reduced basis has 4 (`z + 1`, `x·y² − x² − y² − 1`, `x³ + x² + x + y² + 2`, `y⁴ + x² + 3y² − x`): the ideal was right but `contains` gave false negatives, since the basis lost `x³ + …`. SymPy (`buchberger`, `f5b`), Wolfram and `compute` agree on the 4-element answer. The rewrite criterion kept the newest element at a signature, but the singular-reduction drop that the engine also uses is only sound if the rewriter has the smallest leading monomial; an S-pair was discarded with nothing left to represent it. The rewriter is now chosen by signature ratio, and every `compute_f5` result is **verified exactly** before it is returned — every generator and every remaining S-pair reduces to 0, and the basis is reduced — with Buchberger as the fallback, so `"proved"` no longer rests on the criteria being right.

- A `Budget` now reaches the rational reconstruction, the lex verification and the exact-FGLM elimination, three Gröbner stretches that had no interrupt point. `tests/test_groebner_engines.py` runs each engine under a `Budget` and SymPy under a deadline: a positive-dimensional lex run over ℚ (`compute`'s fallback) can take hours on three small generators, and one such example stalled a full `pytest` at 14 GB for over 80 minutes.

- Release and CI jobs failed outright when a download hit a 504 or received an HTML error page in place of a tarball (2026-11-08, a GitHub incident). Every source and tool download now retries, tarballs keep their sha256 checks and count a mismatch as a failed attempt, GMP, MPFR and FLINT fall back to a mirror, and the manylinux builds install maturin (pinned to 1.16.0) from PyPI rather than from a GitHub release.

- **`to_smtlib` and `smt.solve` declared named constants as free variables, so a false statement came back `sat`.** `smt.solve(pool.gt(pool.pi(), pool.integer(4)))` returned `status='sat'`, `model={'pi': Fraction(5, 1)}` and `verification['status']='exactly_verified'`: the script said `(declare-fun pi () Real)`, z3 chose `pi = 5`, and the back-substitution check bound `pi` to that value too. `EulerGamma`, `Catalan`, `Glaisher`, `GoldenRatio`, the Stieltjes constants and `∞` did the same (`Catalan > 100` was `sat`, `oo < 0` was an `unsat` about a finite positive variable). They are now refused with `E-SMT-002`, except `GoldenRatio`, which is algebraic: the script pins it down with `φ² = φ + 1 ∧ φ > 0`, the logic becomes `QF_NRA` / `QF_NIRA`, and a `sat` model is confirmed at the true value of φ by exact arithmetic in ℚ(φ) (`φ > 1` is `sat`, `φ > 2` and `φ² ≠ φ + 1` are `unsat`). `I`, `exp(1)` and every transcendental function head were already refused. `smt.supported` now recommends `prefer_in_tree`, not `smt`, for any formula the emitter refuses.
- `integrate` no longer runs past its wall budget, or out of memory, in the by-parts route's
  clean-up `cancel`. `∫ d/dx[atan x + atan x·log x·√(x+1)] dx` under `Budget(wall_ms=4000)` was
  still running when killed at 60 s; given 40 s it grew past 8 GB. One `cancel` on a 25 kB
  intermediate over 30 opaque generators was the whole of it, and nothing in the rational-function
  arithmetic looked at the clock. It now raises `E-BUDGET-001` at 4.00 s and uses 45 MB; with a
  budget long enough to finish it refuses with `E-INT-001` after about 12 s. `cancel` / `together`
  poll the budget between arithmetic steps and raise `BudgetExceededError` from Python, and the
  by-parts route skips its optional `cancel` above 12 polynomial variables.
- The algebraic Risch-DE solver (ansatz search and non-existence proof) polls the budget and
  declines when it is spent, never reporting an interrupted system as inconsistent: its overrun
  on `∫eˣ·√(x²+3)·√x dx` under `wall_ms=300` was 2.3× and is now 1.0×.
- Rational roots with large coefficients no longer cost `√|a₀|` trial divisions in the integrator's
  Puiseux, integral-basis, residue and order-finding routines (never finishing at 80 bits, with no
  budget poll inside). Above 20 bits the roots come from FLINT's factorisation over ℤ; smaller
  inputs keep the classical search and its order.
- `integrate(atan(x)/x, x, 0, 1)` was refused with `E-INT-001` ("irreducible product"): its antiderivative, the inverse tangent integral `Ti₂`, is not elementary, so the FTC route could not see it. It now returns `Catalan`. A table of classical non-elementary definite integrals (`integrate/classics.rs`) covers it and its relatives: `∫₀¹ log(x)/(1+x²) = −G`, `∫₁^∞ log(x)/(1+x²) = G`, `∫₀^∞ atan(x)/(x(1+x²)) = (π/2) log 2`, `∫₀¹ log(1+x²)/(1+x²) = (π/2) log 2 − G`, Serret's `∫₀¹ log(1+x)/(1+x²) = (π/8) log 2`, `∫₀^{π/4} log tan x = −G`, `∫₀^{π/2} x/sin x = 2G`, `∫₀^∞ x/cosh x = 2G`, Euler's `∫₀^{π/2} log sin x = −(π/2) log 2`, and a few more — matched up to a constant factor, a reversed interval, or as one term of a sum whose other terms integrate on their own. Every entry is checked against mpmath to 30 digits.
- `sum_definite(binomial(n, k), k, 0, n)` was refused with `E-SUM-001` ("gamma argument must be polynomial in k: unexpected free symbol 'n'"). A definite sum whose bounds and summand share one parameter now goes through Zeilberger: an exactly verified first-order certificate, the boundary verdict over the declared range, and the recurrence solved from an exact initial value by a definite product (plus a Gosper sum when the boundary term is nonzero). The closed form is compared with the sum, evaluated term by term, before it is returned, and its domain (`n` an integer, `n ≥ n₀`) is a side condition. `Σ C(n,k) = 2ⁿ`, `Σ k·C(n,k) = n·2ⁿ⁻¹`, `Σ C(n,k)² = C(2n,n)`, Vandermonde `Σ C(n,k)·C(2n,n−k) = C(3n,n)`, `Σ C(n,k)/(k+1) = (2ⁿ⁺¹−1)/(n+1)`. Sums with only an order-2 recurrence (Franel) are refused with the reason.
- `series(sqrt(x), x, 0, 3)` (and `sqrt(x)*exp(x)`, `x**(1/3)*sin(x)`) was refused as "an indeterminate form (0/0, 1/0, log(0) or similar)", which nothing was. It is still `E-SERIES-004` — a `Series` cannot hold fractional exponents — but the message now says the point is a branch point, names `puiseux_series`, and (in Python) ends with the verified Puiseux expansion, e.g. `x^(1/2) + O(x^(3))`. New `SeriesRefusalCause::BranchPoint`.
- `diff(diff(zeta(x), x), x)` raised `E-DIFF-001` ("cannot differentiate unknown function 'zeta_prime'"). New node `zeta_deriv(n, s)` (`ζ⁽ⁿ⁾(s)`, `ak.zeta_deriv`): `d/ds zeta_prime(s) = zeta_deriv(2, s)`, `d/ds zeta_deriv(n, s) = zeta_deriv(n+1, s)`, `zeta_deriv(0, s) = zeta(s)`, `zeta_deriv(1, s) = zeta_prime(s)`; it evaluates in `f64`, balls and at complex `s` from Arb's zeta jet for a literal order up to 200 (checked against mpmath's `zeta(s, 1, n)`). It was the only derivative-generated special function without a derivative rule (`diracdelta`, the derivative of `heaviside`, still has none: its derivative is a distribution with no node).
- `number_theory.discrete_log` refused every composite modulus with `E-NT-004`. It now factors the modulus, solves each prime power (Pohlig–Hellman in `(ℤ/pᵏ)^×`, including the non-cyclic `(ℤ/2ᵏ)^×`; saturation to 0 for primes dividing the base), and merges the exponent classes by the CRT for non-coprime moduli, returning the smallest exponent; neither the base nor the residue needs to be a unit (`discrete_log(2, 2, 12) == 1`). No solution is `E-NT-003`, and the budget is honoured as in the prime case. The reported `discrete_log(3, 13, 100)` has no solution (13 generates an index-2 subgroup of `(ℤ/100)^×` that does not contain 3), so it is now `E-NT-003`. Checked against brute force for every modulus up to 2000 and against SymPy.
- **A user symbol named `pi` leaked an invisible character into emitted code.**
  `emit_c_expr(pi*x + sin(pi), [pi, x])` for `pi = pool.symbol("pi")` declared
  `double pi​` (the kernel's zero-width marker that keeps the variable distinct from π),
  which is not valid C; `to_sympy` gave `Symbol("pi​")`. Default C parameter names are
  now the symbol's printed name made a valid, collision-free C identifier — `pi` is `pi`, and
  a variable called `out`, `sin`, `M_PI`, `v`, `_t0` or the function's own name is renamed
  (`out_1`, …) instead of shadowing the output pointer, a `<math.h>` function or a generated
  temporary. `to_sympy` maps the variable to `Symbol("pi")` and the "missing variable"
  errors of `emit_c_expr` / `to_stablehlo` name it without the marker. Each backend (C
  scalar and vector, StableHLO, JAX, LaTeX, `to_sympy`) is tested with the variable bound to
  2.0. `to_smtlib` declared `|pi​|` and now declares `pi`; a formula holding both the
  variable and the constant π is refused (`E-SMT-002`) rather than merged.
  `plot_dot` labels drop the marker too.
- **`to_sympy` translated π as a free variable.** `to_sympy(pool.pi())` was
  `Symbol("pi")`, so a cross-check compared `sin(π) = 0` against an unknown; `GoldenRatio`
  likewise. They are now `sympy.pi` / `sympy.GoldenRatio`, SymPy's `pi`, `E`, `EulerGamma`,
  `Catalan` and `GoldenRatio` lift back to the kernel constants, and `Glaisher` (which SymPy
  lacks) is refused with `E-XCHECK-001` instead of becoming a symbol. The numeric rung no
  longer samples kernel constants as if they were free variables.
- **`Fraction(1, 2) ** x` had a float base on Python 3.9–3.11.** `Fraction.__pow__`
  converts itself with `float(a) ** b` there before Alkahest sees it, so the result was
  `5.0e-1^x`. `Expr.__rpow__` now recovers the exact `Fraction` when the running frame is
  `Fraction.__pow__` with this expression as `b` and `float(a)` equal to the float received;
  a float the caller wrote (`0.5 ** x`) stays a float. Python 3.12+ already passed the
  `Fraction` itself. The spelling that is exact everywhere, `pool.rational(1, 2) ** x`, is
  documented.
- The nightly CI has been red since 3.13.0's Gröbner work (2026-11-06 and 11-07), for test and CI reasons only; no library behaviour changes. `proptest`: `random_ideals_match_buchberger` aborted with "Too many global rejects" under `PROPTEST_CASES=50000` because it rejected the all-zero ideal with `prop_assume!` — its strategy now repairs that draw into a one-monomial ideal instead, leaving every previously accepted ideal equally likely; `cyclic6_solve_honours_a_wall_budget` asserted a budget trip that the multimodular engine no longer gives in a release build (cyclic-6 `solve` finishes in well under 200 ms), and now uses cyclic-7 (as the Python budget tests do) and asserts the trip is the wall clock. `hypothesis`: the random-tree generator of `test_numpy_eval_interpreter.py` built `a / (x - x)`, which construction refuses since `x - x` folds to 0 — the generator now checks that refusal (code `E-DOMAIN-001`, denominator numerically zero) and keeps the numerator; the interpreter-throughput bound (8× NumPy) failed at 19–28× because the shard builds unoptimised — not a regression: in that build #509 measures 17.8× and main 17.7×, while optimised the same interpreter is 0.75× (3.11.0: about 30×). An unoptimised timing does not track the interpreter (#509 halved the optimised cost and made the unoptimised cost a quarter worse). The bound is now skipped in debug builds (new private `alkahest.alkahest._DEBUG_BUILD`) and checked by a separate `--release` step of the shard. `valgrind`: the shard hit GitHub's 6 h cap every night from 11-01 to 11-07 on three FLINT factorisations of degree up to 300; it now reads `.github/valgrind-scope.txt`, which skips those three (ASan and LSan still run them) and fails on any stale filter or skip, and sets `ALKAHEST_TEST_TIME_SCALE=50` so two fixed wall-clock bounds (now `test_time::limit_secs`) no longer fail for memcheck's slowdown. TESTING.md §3 lists what each valgrind shard covers.

## 3.13.1 — 2026-11-08

A hotfix for the Linux x86_64 wheels of 3.13.0. If you installed 3.13.0 on Linux, upgrade.

### Fixed

- The 3.13.0 Linux x86_64 wheels on PyPI crashed with `SIGILL` (illegal instruction) in `factor`, multivariate GCD, `limit` and anything else that reaches FLINT's multivariate polynomial code, on every CPU without AVX-512 (all AMD Zen 2/3, most Intel desktop/laptop parts). FLINT's `configure` picks `-march` from the CPU it is built on, and the release runner that built 3.13.0 had AVX-512, so the bundled `libflint` contained ~22,700 AVX-512 instructions. (3.12.0 used the same build and was unaffected only because its runner lacked AVX-512.) FLINT is now configured with a generic `x86_64-pc-linux-gnu` triple for every wheel, the `+jit`/`+full` wheels' GMP is built `--enable-fat` like the default wheel's, and a new release step, `scripts/check_wheel_isa.py`, fails the build if the bundled FLINT or MPFR contains any AVX/AVX2/AVX-512 instruction. macOS and Windows wheels use Homebrew's and MSYS2's portable FLINT and were not affected.

## 3.13.0 — 2026-11-05

A launch release. It fixes every silent wrong answer, crash and hang found by the two blind
usage evaluations since 3.12.0 (W1–W10, N1–N12, C1–C5, H1–H3) and by the pre-launch review:
`real_roots` dropping roots, false "no elementary antiderivative" proofs, false divergence
claims for convergent improper integrals, `GoldenRatio` identities proved non-zero, and
`simplify` leaving textbook identities untouched. It also brings the Python surface closer to
SymPy habits (`2**x`, `ak.sin(2)`, `ak.pi`, `ak.factor`, `ak.expand`, picklable results),
Python 3.14 wheels, a docs site whose every code block is run in CI, and
`python -m alkahest.playground`, which serves the playground's Math tab from your machine.
Gröbner bases over ℚ are now multimodular for grevlex with modular FGLM for lex (cyclic-6 in
about 40 ms, where it used to time out); each `GroebnerBasis` reports `proof_status`
(`"proved"` or `"probabilistic"`), and a "no solutions" answer is always proved.

### Added

- `python -m alkahest.playground` runs the Math playground's calculation server on your own machine (127.0.0.1:8765, standard library only), so the hosted playground at alkahest-cas.github.io/playground computes locally with no hosted backend: two commands, `pip install -U alkahest` and `python -m alkahest.playground`. It serves `/health`, `/math` and `/math/interpret` with the demo server's JSON contract; the plain-language translator and the sandboxed executor (one resource-limited `python -I` child per calculation, hard wall-clock kill) moved into `alkahest.playground` (not re-exported from `alkahest`), and `demo-playground/server` now reuses them. Browser requests are accepted only from an origin allowlist (`https://alkahest-cas.github.io`, `localhost:3000`; `--allow-origin` adds more), only with a loopback `Host` (DNS-rebinding guard), with CORS and Private Network Access preflights answered. The Math tab finds the server by itself once the browser allows the page to reach apps on the device (Chrome/Edge, Firefox); Safari still blocks HTTPS pages from `http://127.0.0.1`. Without a server, the starter cells show precomputed, labelled results instead of an empty page.

- SymPy's first-reach names at the top level: `ak.pi`, `ak.E` (`exp(1)`), `ak.I`, `ak.oo` (in the active `context(pool=...)` pool, else `ak.default_pool()`); `ak.factor(e)` — numerator and denominator factored over ℤ (multivariate FLINT, opaque generators as in `cancel`), returned as one `Expr` product (`factor(x**2 - y**2)` is `(x - y)*(x + y)`; float coefficients are refused); `ak.expand(e)` — multiplies out completely with like terms collected and each term's denominator distributed (`expand((x + 1)**2/x)` is `x + 2 + 1/x`), with no product-size cap (`simplify_expanded((x + y + z)**8)` stops at its cap and returns the input); `ak.binomial(n, k)` and `ak.factorial(n)` — exact integers for integer arguments (generalised for negative `n`, `DomainError` for `factorial` of a negative integer), gamma ratios otherwise; and `ak.default_pool()`. Rust gains `poly::rational_function_of`, `kernel::USER_SYMBOL_MARKER` and `kernel::symbol_display_name`.

- `ArbBall.mid` / `.rad` could only be read as doubles, so past ~16 digits `mid ± rad` was not an enclosure (`interval_eval(zeta(3), {}, 3400)` read back `mid = 1.2020569031595942`, `rad = 5e-324`; `str` printed `± 0.00e0`). `ArbBall` now exposes `prec`, `mid_str()`, `rad_str()`, `mid_exact()`, `rad_exact()` (exact `Fraction`s) and `to_mpf()`; the f64 accessors are documented as rounded (`lo`/`hi`/`rad` round outward), and `str`/`repr` print the midpoint to the radius' precision and the radius from the MPFR value.

- A printed `RootOf(x^3 - x - 1, 0)` did not parse back (`E-PARSE-003`), and `eigenvects`, `diagonalize`, `jordan_form` and `matrix_exp` refused every `RootOf` eigenvalue (`E-EIGEN-004`). Both parsers now read `RootOf(poly, index)` / `RootOf(poly, var, index)` with the variable bound by the call, so `parse(str(r)) == r`. For matrices with rational entries the eigenvector, Jordan-chain and spectral-projector computations run exactly in the number field ℚ(α) = ℚ[x]/(p), and their results are polynomials in the `RootOf` node, valid for every conjugate. `matrix_exp` of `A` or `A·t` writes the sum over the roots of a degree-≥3 factor as a `RootSum`, which `eval_expr` and the complex evaluator read. The zero test decides rational expressions in one `RootOf` exactly. Symbolic entries with a `RootOf` spectrum, and irreducible parametric factors of degree ≥ 3 (`E-SOLVE-002`), are still refused.
- `Derivative` nodes (`f(t)`, `f'(t)`, …) stopped at `diff`: `integrate(f', t)` had no rule, `limit` of an expression with `f(t)` treated it as an ordinary expression, `dsolve_system` / `ODE` refused equations written with `y(t)` and `Derivative(y(t), t)`, and `solve`, `eigenvals` and `dsolve_system` returned complex-exponential / `√(negative)` forms for real data that `to_real_form` had to be called on by hand. `integrate` now reverses the chain rule (`∫f′ = f`, `∫f·f′ = f²/2`, `∫f′/f = log f`, `∫2t·f′(t²) = f(t²)`, `∫t·f″ = t·f′ − f`) and refuses anything that is not an exact derivative (`∫f dt`); every antiderivative is differentiated back before it is returned. `limit` refuses an undefined function (`E-LIMIT-007`) unless it is declared `continuous=[f(t), …]`, then substitutes only where the expression is jointly continuous (a `0/0` derivative quotient is refused). `dsolve_system(equations, functions=[y(t), …], t=t)` and `ODE.from_equations` reduce first- and higher-order linear systems in `y(t)` form to first order (singular leading matrix: `E-ODE-030`; symbolic one: `det ≠ 0` side condition) and return `"functions": {y(t): …}`. `dsolve_system`, `Matrix.eigenvals` and `solve` apply `to_real_form` (only where the imaginary part is proved zero; opt out with `real_form=False`).

- `integrate` refused the Beta-family and Feynman-parameter integrals of one-loop physics — `∫₀¹ xᵃ(1−x)ᵇ dx` with symbolic exponents, `∫₀^∞ x^{s−1}/(1+x)^{s+t} dx`, `∫₀^{π/2} sinᵖx cosᑫx dx`, `∫₀¹ log(m² − x(1−x)p²) dx`, `∫₀¹ dx/(m² − x(1−x)p²)ⁿ` — and every improper integral from a nonzero lower bound (`∫_a^∞ x^{s−1}e^{−x} dx`), and there were no `beta`, `uppergamma` or `lowergamma` functions to express them; definite results were also returned unsimplified for display (the convolution `∫₀ᵗ e^{−aτ}e^{−b(t−τ)} dτ` came back with `e^{−bt + t(b−a)}`). New primitives `beta(a, b)`, `uppergamma(s, z)`, `lowergamma(s, z)` (SymPy's names and argument orders; Arb `f64`/ball values; derivatives; exact values — integer orders elementary, half-integer orders in `erf`/`erfc`, `Γ(s, 0) = Γ(s)`; parse/LaTeX/Unicode; SymPy crosscheck), and `integrate` now returns those integrals as `Γ` ratios and incomplete-gamma functions (`∫_a^∞ e^{−bx²} dx` as `erfc`), and `∫ log Q`, `∫ Q^{−n}` for a quadratic `Q` by completing the square — a `Piecewise` on `κ = m²/p² − ¼` (`p² < 4m²`, `=`, `>`; the principal-branch `2πi√−κ` above threshold) or the stated condition `κ > 0` where `Q^{−n}` would diverge, each form cross-checked by quadrature. Unestablished convergence conditions (`a + 1 > 0`) are stated as side conditions, established divergence is refused (`E-INT-001`), and exponents of definite results are re-collected (`e^{−at}`).
- There was no tensor layer: curvature had to be hand-rolled from `diff` and `cancel` loops, the Kerr metric's Ricci tensor could not be shown to vanish (`simplify_trig_normal_form` ran 12 s on R₀₀ without finishing), and FLRW needed jet-symbol workarounds for `a(t)`. The new `alkahest.Metric(g, coords)` computes the inverse metric, Christoffel symbols, Riemann, Ricci, Einstein and Weyl tensors, the Ricci and Kretschmann scalars and the geodesic equations in an exact canonical field (`sin² = 1 − cos²`, rationalised denominators, FLINT gcds; undefined functions such as `a(t)` allowed), computing only independent components; Kerr is proved Ricci-flat in well under a second, Schwarzschild gives `K = 48M²/r⁶`, FLRW gives the Friedmann equations. `Tensor`, `TensorIndex` and `tensor_indices` add abstract indices with Einstein summation, raising/lowering through the metric and (anti)symmetrisation, so `R_ab − ½ R g_ab` can be written declaratively. Refusals are `TensorError` `E-TENSOR-001`…`010` (F27).
- `hyper` had no complex values (`evaluate(hyper([1, 1], [2], z), {z: 3+2j}, mode="complex")` was refused), no `₂F₁` transformations, and `digamma`/`polygamma` were exact only at integer shifts of ½, ⅓, ¼, ⅙. Complex `ₚFq` values now come from Arb's `acb_hypgeom_*`, with `₂F₁` continued analytically past `|z| = 1` (on the cut `[1, ∞)` the limit from below, as in mpmath) and other `p = q + 1` series declining for `|z| ≥ 1`; `gamma`/`digamma`/`trigamma`/`polygamma` evaluate at complex points too. New `hyper_transform(expr, kind)` applies Euler, both Pfaff, the four two-term connection formulas (`1−z`, `1/z`, `1/(1−z)`, `1−1/z`, Gamma prefactors), the quadratic transformations (`c = 2b`, `c = a−b+1`, `2c = a+b+1`) and Kummer's `₁F₁` transformation, each valid on a stated region of `z`; the logarithmic case, a literal `z` outside the region and parameters in no quadratic family are `E-SPECFN-009`. `expand_hyper` adds the `₂F₁(a, a+½; c; z)` families, `₁F₁(a; 2a; z)` as Bessel `I`, and retries after one Euler/Pfaff/Kummer step (`₁F₁(1; 3/2; z) = eᶻ√π erf(√z)/(2√z)`). `digamma(p/q)` is exact for every `q ≤ 100` by Gauss's digamma theorem, and `polygamma(n, p/q)` for every rational — classical (`ψ″(¼) = −2π³ − 56ζ(3)`, thirds and sixths for even `n`) or the exact `hurwitz_zeta(n+1, f)`. `₁F₁(a; a+1; −w)` becomes `a·w^{−a}·lowergamma(a, w)` (and `₁F₁(1; a+1; w)` through Kummer); `U(a, b, z)` ↔ `uppergamma` waits for a `U` primitive.
- `solve` refused every trigonometric equation beyond `f(affine) = c` — `2*sin(x)**2 = 1`, `sin(x) = cos(x)`, `sin(2x) = cos(x)`, `tan(x)**2 = 3` — every system with an unknown inside a function (`exp(x) + y = 3, exp(x) - y = 1`), and had no complex mode for `exp(x) = c`. Equations polynomial in `sin`/`cos`/`tan` of integer multiples of one angle now return merged periodic families in an integer `k` (via `sin θ = r`, `cos θ = r`, `tan θ = r`, or `tan(θ/2)` with `θ = π` checked directly; `tan`-undefined families dropped; identities refused); a system whose unknown occurs only inside one `exp`/`log`/`sin`/`cos`/`tan`/`b**(…)` is solved for the function value and inverted with its domain condition; and `solve(..., domain="complex")` (or a complex unknown; `solver::with_complex_domain` in Rust) returns `log(c) + 2πik` families for exponentials and refuses Lambert-W shapes. Every family is substituted back before it is returned.

- `diff`, `diff_forward` and `symbolic_grad` refused `abs`, `sign`, `floor`, `ceil`, `round`, `min` and `max` (`E-DIFF-001`), `integrate` refused `abs(x)`/`max(x, x**2)`/any `Piecewise` integrand, and `emit_c` folded only two-argument `min`/`max`. They now give the almost-everywhere derivative with the kink set stated as a side condition (`diff(abs(x), x)` is `sign(x)` with `x != 0`; `floor`/`ceil`/`round`/`sign` give `0` with the jump set; `min`/`max` give a `Piecewise` whose tie value is the midpoint of the one-sided slopes), readable from the new `DerivedResult.side_conditions`; the new `rewrite_piecewise` lowers `abs`/`sign`/`min`/`max`/`heaviside` to `Piecewise`; `integrate` splits `Piecewise` integrands at the exact roots of their conditions (rational or quadratic surds, univariate, no parameters; higher-degree factors are refused) and returns a `Piecewise` antiderivative made continuous at every breakpoint, so `∫_{-1}^{2} |x| dx = 5/2` and `∫ max(x, x²) dx` work, with definite integrals cut at the breakpoints and `±∞` bounds handled per piece; and `emit_c` folds `min`/`max` of any arity to nested `fmin`/`fmax`.
- Definite integrals `∫_a^b R(x)/√P(x) dx` with `P` a cubic or quartic with rational roots were refused (their antiderivatives come from the numeric elliptic reduction, whose float-lifted constants the definite path rejects), and `integrate((x⁷+3x²−1)/(x¹⁵+x⁴+2x+1)², x)` ran for minutes in a Euclidean gcd over a degree-15 number field and then could not check its own `RootSum` in `f64`. The definite integral is now an exact Legendre reduction (cross-ratio Möbius map, rational parameter, `EllipticF/E/K/Pi` with rational arguments, cross-checked by quadrature); the Lazard–Rioboo–Trager log argument is read off the subresultant chain over `ℚ[t]` (verified by division in `ℚ(α)[x]`), and `RootSum`s of degree ≥ 8 are evaluated with 256-bit roots, so that integral returns a verified `RootSum` in about a second. Also: incomplete `EllipticPi` now evaluates through Carlson `R_J` to full double precision (was a `1e-11` Simpson rule), and the algebraic integrator reads radicands written as products (`√(x(1−x)(2−x))`).
- `emit_c_expr` / `emit_c_vec` refused every special function outside `<math.h>` (`E-CODEGEN-001`) and printed a repeated operand pair (`a+b` in both `a+b+c` and `a+b+d`) once per sum. Integer-order `bessel_j`/`bessel_y`/`bessel_i`/`bessel_k` (and `bessel_j0`/`bessel_j1`), `digamma`, `trigamma`, `polygamma` of order 0/1, `dilog`, complete `EllipticK`/`EllipticE`, `fresnels`/`fresnelc`, `Ei`, `li`, `Si`, `Ci`, `Shi` and `Chi` now lower to self-contained `static` ISO C99 helpers (no POSIX `jn`/`yn`), emitted only when called and measured against mpmath at about 1e-15 relative error on the domain stated above each helper; Airy, zeta, polylog, hyper, spherical Bessel, a Bessel function of a literal non-integer order and `polygamma` of order > 1 stay `E-CODEGEN-001`. Operand pairs shared between sums or products are computed once (n = 4 pendulum equations of motion: 2882 → 953 multiplications; Black–Scholes price + gradient + Hessian: 383 → 172), which re-associates the sum by a few ulps against `eval_expr`.
- Noncommutative algebra stopped short of the follow-ups G10c listed: `gamma_trace` worked in four dimensions only (no `γ^μγ_μ = d`, no dimensional-regularisation traces), there were no Lie-algebra commutator tables, and a `make_rule` pattern could not bind a stretch of a noncommutative product. `gamma_trace(slots, dim=d, indices=[...])` now takes symbolic `d` (up to 14 slots, dummy indices contracted with `g^{μν}g_{μν} = d`), `lorentz_contract` contracts products of traces, `gamma_contract` reduces gamma strings (`γ^μγ^νγ_μ = (2−d)γ^ν`, …), and γ⁵/explicit components are refused in `d` dimensions (`E-NC-005`); `lie_algebra`, `lie_su2`, `lie_su3`, `su3_f`, `su3_d` give `[T_a, T_b] = i f_{abc} T_c` tables (Jacobi-checked) with `commutator`, `normal_order` and `casimir`; `make_rule(A*X*B, ..., sequence=[X])` matches `X` against any contiguous, possibly empty, run (leftmost-shortest, budget-honouring; malformed patterns `E-NC-009`, bad tables `E-NC-008`).
- `prove_nonneg(constraints=...)` searched only Handelman certificates (non-negative constants times constraint products), so it could not prove `1 − x² ≥ 0` on the unit disk at any level, and `CertificateKind::Putinar` was never constructed. New `prove_nonneg_on(f, vars, constraints, equalities=..., level=k)` searches the quadratic module `f = σ₀ + Σσᵢgᵢ + Σλⱼhⱼ` (an exact LP over scaled diagonally dominant Gram blocks, then the existing numeric PSD search with exact rounding and exact `LDLᵀ` per block), returns a `putinar` `PositivityCertificate` that re-expands exactly (with `multipliers` listing every σ as explicit rational squares, and Lean export), refutes a false claim with `E-SOS-003` and an exact `witness` point of the set, checks the Archimedean condition (certifying `N − Σxᵢ²` and retrying with it as a generator), and otherwise refuses with `E-SOS-002` naming the next level to try.
- There was no validated ODE integration (report10-9 §4.3 SC6): `experimental.ode_integrate_rk45` gives a floating-point estimate with no guarantee. New `verified_ode(rhs, vars, t, y0, t_span)` (Rust `validated::ode::verified_ode`) returns boxes that provably contain the solution of `y' = f(t, y)` — from point or interval initial values — on an adaptive grid and at any `t` in the span, by an interval Taylor series method (automatic differentiation in ball arithmetic, Picard–Lindelöf a-priori enclosures, Lagrange remainders, Lohner QR frames against the wrapping effect). Lorenz on `[0, 2]` is enclosed to ~4e-13. It refuses with `E-VALIDATED-006` near a finite-time blow-up (`y' = y²`) or non-Lipschitz point, `E-VALIDATED-007` when the enclosure loses all relative accuracy, `E-VALIDATED-008` past `max_steps` (stiff problems), and honours `Budget`.
- `diophantine` on a generalized Pell equation `x² − D·y² = N` reports a single solution class although `N` can have several inequivalent fundamental solutions (`x² − 10y² = 9` has `(3, 0)`, `(7, 2)` and `(13, 4)`). New `pell_classes(D, N)` (Rust `diophantine_pell_classes`) lists every class — one canonical `(x, y)` per orbit of the unit group — with the fundamental `+1` and `−1` units, so all solutions are `±(x_c + y_c√D)·(ux + uy√D)^k`. The search is complete (Nagell's bound, or the convergents when `|N| < √D`), refuses with `E-DIOPH-003` when it cannot be, and honours `Budget`.
- `integrate(cot(x)**(3/2), x, 1/5, 1)` was refused (it is `2.17202966873…`): the route it took wrote `(1/tan x)^{3/2}` with a branch-losing rewrite and float-lifted constants, so the antiderivative was wrong where `tan x < 0` and the outermost branch check rejected it; and substitution antiderivatives were only valid between poles of the substituted tangent — `∫dx/(1 + sin²x)`, `∫dx/(3 + sin x·cos x)` and other integrands invariant under `x ↦ x + π` were not integrated at all, `∫_0^{10} dx/(2 + cos x)²` was refused at `x = π`, and `atan(N/D)` terms from `u = √x`/`u = tan(x)^{1/3}` made definite integrals across a zero of `D` refuse. `∫R(cot u)` through a radical now goes through the reflection `cot u = tan(π/2 − u)`; integrands invariant under `x ↦ x + π` are integrated by `t = tan x` (Bioche) with the same continuous `θ + atan2(N, D)` forms the half-angle route uses; rational terms in `tan θ` are rewritten in `sin θ`/`cos θ` so no pole is left; any jump that remains on a tangent's pole lattice is cancelled exactly by a `J·x/T − (J/2π)·atan2(sin φ, cos φ)` term (log step `int_continuous_step_correction`), so indefinite results are antiderivatives on every interval where the integrand is continuous; and a definite integral whose antiderivative still jumps inside the interval is evaluated as `F(b) − F(a)` minus its branch crossings (exactly `±π` times each `atan` coefficient, Jeffrey's correction), re-scanned for any jump left and cross-checked against tanh–sinh quadrature before it is returned. The FTC jump and hole scans also no longer stand down when the antiderivative mentions `π`.
- `to_lean` refused (E-CERT-001) every `ZeilbergerCertificate`, the derivative of a `Piecewise`, and any resultant whose Sylvester matrix was larger than 5×5; its 5×5 proof also failed to typecheck on dense matrices (`resultant(x**3 - 2*x + 1, x**2 + x + 1, x)`), because the full simp set rewrote `Fin.succ (Fin.succ 0)` to `2` and then could not evaluate `![…] (Fin.castSucc 2)`. A Zeilberger/WZ certificate is now the theorem that every `F : ℝ → ℝ → ℝ` satisfying the summand's shift relations (denominators cleared, polynomials factored) satisfies `Σ_j a_j(n)·F(n+j, k) = R(n,k+1)·F(n,k+1) − R(n,k)·F(n,k)` away from the zeros of the factors it divides by, proved by an explicit `linear_combination` and checked in CI on `C(n,k)²`, the `Σ C(n,k) = 2ⁿ` WZ pair, Dixon, Apéry and Franel (also `ZeilbergerCertificate.to_lean()`); a `Piecewise` derivative is certified branch by branch, each on the open region where the branch is selected, through `Filter.EventuallyEq.deriv_eq` and the branch's own derivative certificate; and resultants use a controlled `simp only` determinant expansion, splitting 7×7 matrices into explicit minors, with the determinant recomputed and compared with the result before anything is printed. 8×8 resultants, conditions other than `x ⋈ c`, and the recurrence for the *sum* still refuse.
- `solve(..., numeric=True)` refused any single equation with no closed form (an implied volatility `BS(σ) = price`, `sin x = x/10`) with `E-SOLVE-001`, a Lambert equation with a root on the lower branch (`x·eˣ = −1/4`, `x**x = 4/5`, `x − 2·log x = 1`) was refused because only `W₀` existed, and `solve([x - y], [x], numeric=True)` raised `E-SOLVE-006` although the exact answer `x = y` was at hand. New `nsolve(eq, x, bracket=(a, b) | x0=… | all_in=(a, b))` finds real roots by Brent, damped Newton, or subdivision of an interval, and proves each enclosure in 128-bit ball arithmetic — `NumericRoot.status` is `"verified"` (sign change plus a derivative enclosure excluding zero: exactly one root inside), `"exists"` or `"heuristic"`, and an `all_in` `RootIsolation` lists anything it could not settle (a double root) in `unresolved` rather than guessing; `solve(..., numeric=True, interval=(a, b))` returns the same certified roots and refuses (`E-SOLVE-012`) when the list cannot be proved complete, and without an interval the refusal now points there. New primitive `lambert_wm1` (`W₋₁`, also `lambert_w(x, k=-1)`): certified `f64`/ball values on `[−1/e, 0)`, derivative, `W₋₁(a·eᵃ) = a`; such Lambert equations now return both real roots (`lambert_w(-1/4)`, `lambert_wm1(-1/4)`), with `c + exp(-1) > 0` recorded for a symbolic negative argument. A numeric solution that depends on a free parameter is returned as its exact `Expr` and `solve_side_conditions()` says so; `E-SOLVE-006` remains where no symbolic solution exists. New codes `E-SOLVE-009` and `E-SOLVE-012`.
- `sum_definite` to `∞` still refused (`E-SUM-002`) `Σ qᵏ/k!`, `Σ rᵏ/k`, `Σ rᵏ/k²`, every other hypergeometric term that is not polynomial × geometric, and rational series with irreducible quadratic denominators such as `Σ 1/(k²+a²)`. It now sums rational × geometric terms with integer poles as polylogarithms (`Σ rᵏ/k = −log(1−r)`, `Σ rᵏ/k^s = polylog(s, r)`, `Σ (−1)ᵏ/k = −log 2`), any term with a rational ratio `t_{k+1}/t_k` (`gamma`/`factorial`/`binomial`/`pochhammer` of integer-slope arguments, `q^k`, polynomials with rational roots) as `t₀·hyper(a, b, z)` expanded by `expand_hyper` when a closed form is known (`Σ qᵏ/k! = exp(q)`, `Σ x^{2k}/(2k)! = cosh x`, `Σ (−1)ᵏ/(2k+1) = π/4`, `Σ binomial(2k, k)xᵏ = (1−4x)^{−1/2}`) and kept as the exact node otherwise, and quadratic denominators through `Im ψ(x + iβ)` (`Σ_{k≥1} 1/(k²+a²) = (πa·coth(πa) − 1)/(2a²)`, `Σ k/(k⁴+4) = 3/8`); convergence (`|z| < 1`, Gauss's `Σb − Σa > 0` at `z = 1`, `a² > 0`) is decided from the assumptions or stated as a side condition, divergent series (`Σ k!·xᵏ`, `Σ 2ᵏ/k`) raise `E-SUM-003`, and sums that would need the non-elementary `Re ψ(1 + i)` stay `E-SUM-002`. `expand_hyper` also gives real forms for a negated argument (`atan`, `asinh`, `cos`, `sin`) and `ₛ₊₁Fₛ(1,…,1; 2,…,2; z) = polylog(s, z)/z`.
- Four G10 units gaps. A sum of the same dimension in different units (`t_h + t_min`) could only be refused (`E-UNIT-006`); the new `units.unify_units(expr, units, prefer="finest"|"coarsest"|"first")` rewrites such sums (and `min`/`max`/`atan2` arguments and `Piecewise` values) with exact conversion factors and returns the formula with its unit (`60*a + b` in `min`), while `dimension_of` still refuses and every other refusal stands, including `E-UNIT-007` for an irrational root. `simplify_units` kept `kg*m/s^2`; it now renames an exact match to `N, Pa, J, W, C, V, ohm, F, H, T, Wb, S, Hz` (power-of-1000 prefixes allowed, `Gy`/`Sv`/`Bq` never, `rad/s` not `Hz`), with `derived=False` to opt out and `allowed=[...]` to restrict (`Unit.to_derived`). `dimension_of` returned `E-UNIT-005` for any `Derivative(f(t), t)` node; it now gives `unit(f)/Π unit(uᵢ)^kᵢ` (and `unit(f)·unit(x)` for `Integral` nodes). `dB`/`Np`/`pH` are refused as units with a pointer to the new explicit conversions `db_to_ratio`, `ratio_to_db`, `np_to_ratio`, `ratio_to_np`, `ph_to_concentration`, `concentration_to_ph` (exact for powers of ten, symbolic otherwise).
- The joint-law probability work left four things refused. `order_statistic(dist, n, k=k)` now gives the `k`-th smallest of `n` iid draws from any continuous law with a closed-form CDF (Normal, LogNormal, Uniform, Exponential, Gamma/Beta with integer parameters): density `n!/((k-1)!(n-k)!) F^{k-1}(1-F)^{n-k} f` (a Gamma ratio for symbolic `n`, `k`), the binomial-tail CDF for a literal `n`, `U_(k:n) ~ Beta(k, n-k+1)`, and mean/variance through the integrator and the quadrature gate for a literal `n ≤ 24` (exact rationals for Beta/Gamma/Uniform, `5/(6λ)`-style closed forms for Exponential, `μ + σ·3/(2√π)`-style for Normal `n ≤ 3`; `E-PROB-003` where the integrator declines, as for a Normal `n ≥ 4`); a discrete base law is `E-PROB-002` (ties). The entropy of a symbolic-`n` `Binomial`, `NegativeBinomial` and `Poisson` is still refused by `entropy` (there is no closed form), but the new `entropy_asymptotic` returns the labelled Edgeworth expansion `½log(2πeσ²) − γ₁²/12` (error `O(σ⁻⁴)`, derivation rule `prob_entropy_asymptotic_edgeworth`), checked against exact sums. `expectation` of `xᵏ·e^{ax}·cos(ωx+φ)` / `sin` under a Normal, previously only `k = 0`, now closes for `k ≤ 12` via the complex-tilted Hermite moment. `MultivariateNormal` gains `entropy` (`½log((2πe)^d det Σ)`), `kl_divergence(other)` and `mutual_information(a, b)`; a bivariate normal gives `−½log(1−ρ²)`.
- `linprog` only had a dense Bland's-rule tableau (47 s on a 100×100 sparse LP that the new method solves in 13 ms), could not start from a previous basis, `milp` branched on the bare relaxation, and there was no parametric LP. `linprog(..., method="revised")` (chosen automatically above 12 rows) is a revised simplex with an exact product-form factorisation of the basis over ℚ, Dantzig pricing with a Bland fallback (cannot cycle), and warm starts from a previous result's `basis` (`basis=`; phase 2 when still primal feasible, a dual simplex with a Farkas proof when still dual feasible, else a cold start), with the same exactly verified certificates. `milp` now adds root Gomory mixed-integer cuts read off the exact optimal tableau before branching (`cut_rounds`, `max_cuts`; listed in `MILPResult.cuts`, each valid at every integer-feasible point) and warm-starts every node LP from its parent. New `linprog_parametric` (and `linprog_expr(..., parameter=t)`) solves a programme whose right-hand side or objective is affine in `θ`, returning the exact breakpoints and every critical region's basis, affine value, point and multipliers, each region's certificate verified for all `θ` in it; a parameter in the constraint matrix, non-linear, in both objective and right-hand side, or with integers is refused (`E-LP-007`).
- `series(gamma(eps), eps, 0, 2)` and `m**(-2*eps)*gamma(eps)` were refused (`E-SERIES-004`), so dimensional-regularisation ε-expansions were impossible; `series(gamma(1 + eps))`, `simplify(digamma(1))` and `simplify(digamma(n))` folded the Euler–Mascheroni constant into the float `-0.5772…` (a float in an exact path); `trigamma(1)` stayed unevaluated and `trigamma` had no derivative. `EulerGamma`, `Catalan` and `Glaisher` are now exact named constants (`euler_gamma`, `catalan`, `glaisher`; LaTeX `\gamma`, `G`, `A`) that every numeric evaluator, both JITs and the C/StableHLO emitters resolve and nothing folds; `gamma`, `digamma`, `trigamma` and the new `polygamma(n, x)` simplify exactly at integers, half-integers and (for `digamma`) every integer shift of ⅓, ¼, ⅙ (`digamma(1) = -EulerGamma`, `trigamma(1) = pi²/6`, `trigamma(1/4) = pi² + 8·Catalan`, `polygamma(2, 1) = -2·zeta(3)`), `d/dx polygamma(n, x) = polygamma(n+1, x)` closes the derivative ladder (`d/dn` is refused, a non-integer or negative order is `E-SPECFN-008`), and `series` expands `gamma`, `digamma`, `trigamma` and `polygamma` at their poles `0, −1, −2, …` with exact coefficients (`1/eps − EulerGamma + (EulerGamma²/2 + pi²/12)·eps + O(eps²)`; `1/eps − EulerGamma − 2·log(m)` for the dim-reg product). New generalized hypergeometric `hyper(a, b, z)` (`pFq` node: cancellation, `d/dz` by parameter shift, `f64`/ball values from Arb) and `expand_hyper` (terminating series, `₀F₀`, `₁F₀`, the `log`/`atanh`/`asin` cases of `₂F₁`, Gauss's sum at `z = 1`, `₁F₁(1; 2; z)`, the erf case, `₀F₁` via `cosh`/`sinh` or Bessel `J`/`I`).
- Oscillatory results came back written through complex eigenvalues even for real inputs: `matrix_exp([[0, t], [-w²t, 0]])` gave `exp(√(−4w²t²)/2)`-style entries, the two-compartment PK inverse Laplace gave `cos(t·√(k₁₀k₂₁ − (k₁₀+k₁₂+k₂₁)²/4))` (even with `Domain.Positive` rates), and `dsolve(y'' + k²y)` under `k > 0` gave complex exponentials of `√(−4k²)` — so real-mode `eval_expr` refused them (E-EVAL-009) and the JIT and emitted C returned NaN. New `to_real_form(expr, assumptions=None)` rewrites `exp(±iθ)` pairs to `cos`/`sin`, `√X` with `X ≤ 0` proved to `i·√(−X)`, `cosh(i·x)` to `cos x` and `√(c²k)` to `|c|·√k` (`c·√k` under `c ≥ 0`; `√(9m²k² − 4k²m²)` → `√5·k·m`), returning the real part only when the imaginary part is proved zero, with signs decided by a new real-sign prover (symbol domains, assumptions, AM–GM and factorisation certificates). `matrix_exp`, `dsolve` and `inverse_laplace_transform` (hence `TransferFunction.step_response`) now return real forms: `cos(w·t)`/`sin(w·t)/w`, a biexponential (`cosh`/`sinh`) two-compartment curve with no `> 0` hypothesis, `C1·cos(k·x) + C2·sin(k·x)` for buckling; when the damping regime is undecided the existing side conditions are still reported.
- Beyond `bessel_j0`/`bessel_j1` and `dilog` there were no Bessel, Airy, zeta or polylogarithm functions, and `Σ 1/k³` was refused (`E-SUM-002`) for want of a `zeta` to name it with. New primitives `bessel_j`, `bessel_y`, `bessel_i`, `bessel_k`, `spherical_jn`, `spherical_yn`, `airy_ai`, `airy_bi`, `airy_ai_prime`, `airy_bi_prime`, `zeta`, `hurwitz_zeta` and `polylog` (new `alkahest_cas::specfun`, Python constructors of the same names and `expand_special`): half-integer-order Bessel functions expand to their exact elementary forms (`bessel_j(1/2, x) = √2·sin x/(√π·√x)`, `spherical_jn(n, x)` for integer `n`), integer orders are canonicalised (`bessel_j(0, x)` is `bessel_j0(x)`, `J_{−n} = (−1)ⁿJ_n`, `K_{−ν} = K_ν`, `J_n(0)`), `ζ(2n)` and `ζ(−n)` are exact through Bernoulli numbers (`zeta(4) = π⁴/90`, `zeta(0) = −1/2`), `polylog(2, z)` is `dilog(z)`, `Li_1`, `Li_0` and `Li_{−n}` are elementary, and the Airy functions are exact at 0; `d/dx` follows the DLMF recurrences while a derivative in the order or in `s` (and any derivative of `zeta`) is refused with `E-DIFF-001`; values come from Arb in `f64` (certified to 53 bits), rigorous balls and — through `evaluate` with complex bindings — at complex points, with non-real values declined rather than replaced by a real part; `zeta(1)` and `polylog(s ≤ 1, 1)` raise `E-SPECFN-006`, a non-integer spherical order `E-SPECFN-007`. `sum_definite` now names odd zeta values (`Σ 1/k³ = zeta(3)`, `Σ 1/(2k+1)³ = 7/8·zeta(3)`) and other Hurwitz values (`hurwitz_zeta`), and `integrate` knows `∫x·J₀ = x·J₁`, `∫J₁ = −J₀` and the other `x^{±ν}` Bessel recurrences.
- `solve` was polynomial-only: the double-pendulum equations of motion solved for `[qdd1, qdd2]` raised `E-SOLVE-001` ("sin is not polynomial") although they are linear in the unknowns, the time of peak concentration `ka·e^{-ka·t} = ke·e^{-ke·t}` was refused, and `sin(x) = 1/2` returned only `asin(1/2)`. A sub-expression free of the unknowns (`sin(q1)`, `cos(q1 - q2)`, `sqrt(a)`) is now a coefficient: the system is solved with it as an opaque parameter, and every answer is substituted back into the equations as written (in ball arithmetic, or at generic parameter values) and refused when a hidden identity between coefficients (`sin² + cos² = 1`) would make it divide by zero. Single equations now also solve when they reduce by taking logs (`t = log(ke/ka)/(ke − ka)` under `ke/ka > 0`, `ke − ka ≠ 0`; `2**x = 5`), in the Lambert-W shapes `x·e^{a·x} = b`, `a·x + b·log(x) = c` (integrated Michaelis–Menten), and `x**x = c`, and trigonometric equations return the whole periodic family indexed by an integer `k` (`x = asin(c) + 2πk`, `x = π − asin(c) + 2πk`; with `numeric=True`, the `k = 0` members). Hypotheses are listed by `solve_side_conditions()`. A Lambert equation whose second real root lies on `W₋₁` (`x·eˣ = −1/4`, `x**x = 4/5`) is refused instead of answered from `W₀` alone.
- The probability layer had no joint laws or covariance, refused `Binomial(n, p)` with a symbolic `n` (E-PROB-001, while the remediation said "leave it symbolic"), refused `E[x²eˣ]`/`E[cos x]` under a Normal and `E[x²]`/`E[log x]`/`E[1/x]` under a Gamma (E-PROB-003), returned the Normal skewness and kurtosis unsimplified, and could not do order statistics with symbolic `n`. `experimental` now has `MultivariateNormal(mean, cov)` (symbolic entries; Sylvester-checked; `pdf`, MGF/CF, `linear_transform`, `marginal`, Schur-complement `conditional`, `quadratic_form_expectation`), `joint_expectation` / `covariance` / `joint_variance` over mutually independent blocks `(var, Distribution)` or `([vars], MultivariateNormal)` (Gaussian moments exact by Stein's identity and exponential tilting), `sum_independent` for closed-family sums (Normal, common-scale Gamma/Exponential, Poisson, common-`p` Binomial/Bernoulli/NegativeBinomial), `order_statistic(dist, n, "max"|"min")` for Uniform/Exponential with symbolic `n`, symbolic-`n` `Binomial` (closed-form moments and generating functions; `n ∈ ℤ` published on `prob_side_conditions()`; CDF/entropy refuse) and `NegativeBinomial(r, p)`; `expectation` closes `x**s`, `log x`, `exp(a·x)`, `cos/sin` of an affine argument under Normal/Gamma/Exponential/Beta/LogNormal from a closed-form table (still quadrature-gated; a decidably violated hypothesis such as `E[1/X]` under `Gamma(1, θ)` is E-PROB-006); Normal skewness and excess kurtosis are the literal `0`.
- `context(budget=…)` did not reach the expensive algebraic paths: a Gröbner basis (cyclic-6 grevlex, `compute_f5` on cyclic-5) ran for minutes whatever the budget, and `solve` ran 9.1 s against a 300 ms budget. Gröbner bases (Buchberger, F5, FGLM, parametric), `solve` and its back-substitution, homotopy continuation, `primary_decomposition`, `radical`, `triangularize`, `rosenfeld_groebner`, `zeilberger`, `guess_holonomic` and two-variable `decide` now poll the budget (wall clock, `max_steps`, `max_bytes`, `request_cancel()`) in every unbounded loop and raise `BudgetExceededError` (`E-BUDGET-*`) — never a partial result — stopping within a fraction of a second of the limit (cyclic-6: 0.6 s against 500 ms). Rust gains `GroebnerBasis::try_compute`/`try_compute_lex`/`try_compute_f5`, `budget::arm`/`interrupted` and `ParamGroebnerError::Budget`; the infallible constructors are unchanged. There is deliberately still no default budget: an unattended loop should set one (documented in the budgets chapter).
- `diff` refused any undefined function — `diff(q(t), t)` raised `E-DIFF-001` — so Euler–Lagrange for a multibody system, a metric with `a(t)` and an ODE written as `y(t)` had to be hand-rolled with symbols. An undefined function (a name with no built-in, registered or reserved meaning, built with `pool.func("q", [t])`) now differentiates to a canonical `Derivative(q(t), t)` node counted per argument slot, so mixed partials commute and the chain rule gives `f'(g(t))·g'(t)`; `diff`, `diff_forward` and `symbolic_grad` agree on it, it prints as SymPy does and reads back through `parse` (declare `f` with `{"f": f(t)}`; `Derivative(…)` and `Subs(…)` parse), pickles, and renders in LaTeX/Unicode, `subs(expr, {f(t): body})` differentiates `body` into the derivative nodes, and `eval_expr` refuses it with `E-EVAL-005`. New `euler_lagrange(L, [q1(t), …], t)`, `functions_to_symbols(exprs, funcs, t)` (q, q̇, q̈ → `q`, `q_dot`, `q_ddot`) and `replace_function(expr, f(x), body)` (refusing with `E-DIFF-005`–`007`), and `dsolve(eq, t, y)` accepts an equation written with `y(t)` when `derivs` is omitted.
- `sum_definite` refused (E-SUM-001/E-SUM-002) the infinite and parametric sums of steady-state dosing, perpetuities and partition functions — `Σ_{k≥0} rᵏ`, `Σ k·rᵏ`, `Σ e^{-ke·k·τ}`, `Σ e^{-βω(n+½)}`, `Σ 1/(k²+k)`, `Σ 1/(4k²−1)` — summed `1/k**2` only when spelled `k**-2`, and a parsed `oo` was a plain symbol that came back substituted into closed forms (`r^(1 + oo)`). It now sums `P(k)·q^k` for any ratio free of `k` (finite and infinite bounds; `|q| < 1` decided from the assumptions, refused when refuted, otherwise returned as a side condition) and convergent rational series with linear poles (telescoping, even zeta values exactly, `digamma`/`trigamma` elsewhere); divergent series raise E-SUM-003, odd zeta values E-SUM-002; `parse("oo")` is `pos_infinity()`. `limit` now takes `r^n → 0` under `0 < r < 1`, and the assumption sign oracle reads literal bounds such as `r < 1`.
- `integrate` refused integrands it could solve once rewritten — `(σz)²·e^{−z²/2}`, `(1+x²/L²)²`, `e^{−aτ}·e^{−b(t−τ)}`, `x·x^{n−1}`, `τ·(aτ)⁻¹` — and anything with a symbolic rate or coefficient: `x·e^{−kx}` (while `x·e^{kx}` worked), `1/(k²+m²)`, `1/(ax²+b)`, `x^n·e^{αx}·sin(ωx)`; and `∫₀^∞` of a sum of decays (Bateman AUC/AUMC) or of `e^{−y/2}/√y` failed. On a decline it now normalises the integrand (expands powers of sums, merges exponentials, combines powers) and integrates termwise with closed forms that take parameters — tabular `x^n·e^{αx}·{sin,cos}(ωx)`, `(px+q)/(ax²+bx+c)` as `atan` (stated side condition `4ac−b² > 0` when its sign is unknown) or logs — recording each division by a parameter as a side condition and checking the result against the original integrand; `∫₀^∞ Σ c·x^p·e^{−αx}` is `Σ c·Γ(p+1)/α^{p+1}` when `α > 0` is established (unknown sign still refuses, E-INT-001), and the limit of a sum at an infinite bound is taken termwise when every term's limit is finite.
- There was no linear or integer programming at all (`linprog`/`milp` absent, no simplex outside the frozen SOS-internal solver). New `alkahest.linprog` (SciPy's calling convention), `alkahest.milp` and `alkahest.linprog_expr` (affine objective and `<=`/`>=`/`==` relations over `Expr`s) solve exactly over ℚ — a two-phase Bland's-rule simplex that cannot cycle, with branch and bound on top — and return every status with an exactly re-checked certificate: duals with complementary slackness for `optimal`, a Farkas vector for `infeasible`, a ray for `unbounded` (an integer point plus integral ray for MILP); floats are refused (`E-LP-002`), budgets are honoured at every pivot and node, and a node-capped search refuses (`E-LP-005`) carrying its unproven incumbent and open bound (Rust: `alkahest_cas::linprog`).
- `emit_c_expr` / `emit_c_vec` had no common-subexpression elimination — any sum or product shorter than a heuristic was re-printed at every use, so the n = 4 pendulum's equations of motion came out as 320 kB of C and a Black–Scholes price + gradient + Hessian as 35 kB with 664 `sqrt` and 131 `log` calls — emitted `pi` as a free symbol (refused unless passed as an input), and refused `heaviside` and `lambert_w` with an uncoded `ValueError`. The emitter now lowers all outputs jointly to a hash-consed IR and gives every node used twice a `const` temporary (pendulum: 25 kB; Black–Scholes: 9.6 kB with one `log`, one `sqrt`, two `erf`), strength-reduces `x^2…x^4`, their reciprocals and half-integer powers to products, divisions and one shared `sqrt`, writes `a·b⁻¹` as `a / b`, emits `pi` and `exp(1)` as round-trip `double` literals, lowers `sign`/`heaviside` to ternaries and `asinh`/`acosh`/`atanh` to C99, and emits `lambert_w` through a guarded `static` Halley helper (≤ 1e-15 relative against mpmath away from the branch point). Refusals are `AlkahestError` (still a `ValueError`) with the new codes `E-CODEGEN-001` (no C lowering), `-002` (no straight-line form) and `-003` (unlisted free symbol).
- There were no orthogonal polynomials, spherical harmonics or angular-momentum coupling coefficients beyond `bessel_j0/j1`, so hydrogen wavefunctions and other QM probes rebuilt Legendre/Laguerre by Rodrigues' formula by hand. New primitives `legendre_p`, `assoc_legendre_p` (Condon–Shortley phase), `hermite_h`, `hermite_he`, `laguerre_l`, `assoc_laguerre_l`, `chebyshev_t`, `chebyshev_u`, `gegenbauer_c`, `jacobi_p`: an integer degree expands to the exact polynomial (symbolic family parameters allowed; `expand=False` keeps the node), a symbolic degree stays a node that differentiates in `x`, evaluates in `f64` and in rigorous balls (Arb, any real degree) and simplifies at `P_ν(1) = 1`, `U_ν(1) = ν+1`, rational points and parity; `expand_orthopoly` expands nodes after `subs`. Also `spherical_harmonic_y` (SymPy's `Ynm` convention) and exact `wigner_3j`, `wigner_6j`, `clebsch_gordan` (Racah's formulas over big integers, `q·√r` results, selection rules → 0). Refusals `E-SPECFN-001..005` (`SpecialFunctionError`).
- The logic layer had binary `And`/`Or` only (`And(a, b, c)` raised `TypeError`), no Boolean simplification (`(a∧b)∨(a∧¬b)` came back unchanged), no normal forms and no decision diagrams, and `satisfiable` gave up (`None`) on propositional formulas over more than 64 symbols or with shared sub-formulas such as parity chains. `And`/`Or`/`Xor` are now n-ary with flattening, constant folding and canonical argument order, alongside new `Implies`, `Equivalent` and `ITE`; `simplify_logic`/`minimize_logic` minimise to DNF/CNF exactly (Quine–McCluskey + Petrick branch-and-bound, fewest terms then literals) up to 12 variables (16 on demand) and with an equivalence-checked espresso-style heuristic beyond, flagged `exact=False`, with don't-care support; `to_cnf`/`to_dnf`/`to_nnf`; ROBDDs via `bdd()` (apply/ITE, `restrict`, `exists`/`forall`, exact `sat_count`, `to_expr`, variable-order heuristic, node ceiling and `Budget` honoured); `equivalent` by truth table, BDD or SAT with a checked counterexample; `truth_table`; and `satisfiable` decides wide or shared propositional formulas on their DAG. Refusals raise the new `LogicError` (`E-LOGIC-002`…`006`).
- `asymptotic_expand` refused Stirling's series, `J₀` and `erfc` (`E-ASYMPT-005`), there was no `loggamma`, and products of `gamma` could not be rewritten. `asymptotic_expand` now builds the classical expansions at `+∞` from exact coefficients — Stirling for `loggamma`, `gamma`, `factorial`, `binomial` and products/quotients of `Γ(a·x + b)` (`Γ(x) ~ √(2π) x^{x−½} e^{−x}(1 + 1/(12x) + 1/(288x²) − …)`, `C(2n, n) ~ 4ⁿ/√(πn)(1 − 1/(8n) + …)`), `digamma`/`trigamma`/`polygamma` (Bernoulli polynomials), Hankel's expansions of `bessel_j/y/i/k` of rational order (`J₀(x) ~ √(2/(πx)) cos(x − π/4) + …`), `erfc`, `Ei`, `uppergamma(s, x)` and the Airy functions — each still gated against 640-bit ball values of the function. New `loggamma(x)` primitive (principal branch, Arb `arb_lgamma`/`acb_lgamma`; f64, ball, complex and Taylor-model values; `d/dx` is `digamma`; exact at integers and positive half-integers; `E-SPECFN-006` at a pole) and `gammasimp(expr)` (recurrence `Γ(x+n)/Γ(x)` → rising factorial, reflection `Γ(x)Γ(1−x) = π/sin(πx)`, duplication `Γ(x)Γ(x+½) = 2^{1−2x}√π Γ(2x)`; `beta(a, b)` is written through `Γ`), which `is_zero` now also uses, so those identities are proved.


- Batch numeric evaluation (`numpy_eval`) was 1.3–5× slower than NumPy/`lambdify` at 10⁶ points, 7–27× on the Python 3.9/3.10 wheels, and `numpy_eval_par` barely helped: the Python 3.9/3.10 wheels copied every array through `.tolist()`, every power (`x**2`, `r**-7`, every division) was a libm `pow` call, `erf`/`gamma`/`atan2`/… dropped the whole expression to the interpreter, and the parallel path made one scalar call per point. `numpy_eval` now runs one native loop over the arrays in place on every build; small integer powers use compensated squaring (within one ulp, shared bit for bit by `evaluate`, the interpreter and both JITs) and `x**(1/2)` is `sqrt`; every registered function is JIT-compiled through its own numeric kernel; and `numpy_eval_par` splits the loop across cores — single-threaded, the report's workloads (Lennard-Jones gradient, degree-10 polynomial, Bateman, Black–Scholes, double pendulum) now take 0.1–0.9× `lambdify`'s time. New: `compile_expr([e1, e2, …], vars)` returns a `CompiledVecFn` evaluating all outputs in one pass with shared subexpressions computed once (Rust: `compile_many`). `compile_expr` on an expression applying a function with no numeric implementation (an undefined `f(x)`, a `Derivative` of one) used to return `NaN` at every point; it now raises `JitError` `E-JIT-006`.
- `solve` refused every univariate of degree ≥ 3 with `E-SOLVE-002` — `s**3 + 6*s**2 + 11*s + 6`, `s*(s**2 - 5)`, `s**4 + 1`, Legendre `P₃`/`P₄`, and back-substitution through such a tail in systems. Rational-coefficient univariates (directly or as a Lex tail) are now factored over ℚ and each irreducible factor solved by formula, by an even / palindromic / pure-cubic reduction to radicals, or as an exact `RootOf(f, k)` (new; index order: real roots ascending, then complex by real then imaginary part; no free symbols; evaluates in `eval_expr`/`evaluate(mode="complex")` and to any precision in `interval_eval` via FLINT root isolation; built directly with the new `root_of(poly, var, index)`, `E-SOLVE-008` on bad input). Parametric univariates are factored over ℚ[params] (`s**3 - a*s**2 - s + a` → `a, ±1`); an irreducible parametric factor of degree ≥ 3 still raises `E-SOLVE-002`. `eigenvals` factors a symbolic characteristic polynomial over ℚ[params] first (SEIR Jacobians, a three-site ring with its double eigenvalue, a symbolic Hückel chain) and returns radicals or `RootOf` for numeric factors of degree ≥ 4 (`eigenvects`/`jordan_form`/`matrix_exp` still refuse a `RootOf` eigenvalue); `routh_hurwitz` accepts the factored polynomial `characteristic_polynomial_lambda_minus_m` returns instead of raising `E-CAD-001`.
- There were no units: a pharmacokinetic AUC, a clearance in L/h or an engineering formula in psi and lbf could not be dimension-checked or converted. New `alkahest.units` (Rust `alkahest_cas::units`): `Unit` — rational exponents over the seven SI base dimensions with an exact scale (`1 inch = 127/5000 m`, `1 deg = π/180 rad`, never a float), parsed from strings such as `"mg*h/L"`, `"m/s^2"`, `"kg m s^-2"`, `"m^(1/2)"`, with SI prefixes and the SI-derived, pharmacometric and US-customary staples; `Quantity` arithmetic that refuses sums of different dimensions naming both (`E-UNIT-001`), converts like units exactly, and requires pure-number arguments for `exp`/`log`/`sin`/… (`E-UNIT-004`); `convert_units`/`to_base_units`/`simplify_units`; `dimension_of(expr, {symbol: unit})`, which checks a whole formula (the Bateman curve comes out in `mg/L`; `ke·t` with `t` in min is refused); `units.diff`/`units.integrate`, which carry units (`∫C dt` is in `mg*h/L`); and `°C`/`°F` as affine scales that convert exactly and are refused in any product, power or sum (`E-UNIT-003`).
- There was no controls layer: state-space → transfer function had to be done by hand with `Matrix.inverse` + `cancel`, Lyapunov and Riccati equations by hand with `solve`, and there was no transfer-function/LTI object, Kronecker product, Bode data or margins; `Matrix([[a]]).rank()` returned `1` with no `a ≠ 0` hypothesis. New `alkahest.controls`: `TransferFunction` (SISO, symbolic parameters; exact poles/zeros with multiplicity via `solve`/`RootOf`, DC gain, series/parallel/feedback, `minreal` stating the cancelled factor, controllable canonical form matching `scipy.signal.tf2ss`, step/impulse responses via the inverse Laplace transform, Tustin and ZOH discretisation) and `StateSpace` (MIMO: transfer matrix, poles, controllability/observability matrices and generic ranks, interconnection, exact ZOH via `matrix_exp` and Tustin); `kronecker`; `lyapunov` (`A X + X Aᵀ + Q = 0`, exact by vectorisation with a verified residual, numeric otherwise); `care`/`lqr` (exact for n ≤ 2 with the stabilising branch's Hurwitz conditions stated, Hamiltonian/Schur numeric otherwise); numeric `bode` and `margins` (crossovers isolated exactly for rational coefficients). Hypotheses are read with `controls_side_conditions()`; refusals are `E-CTRL-001`…`006`. `Matrix.rank()`/`rref()` now record the non-constant pivots they divided by, read with the new `matrix_rank_side_conditions()` (the rank is exact where they hold and an upper bound everywhere).
- `simplify`, `simplify_trig` and `simplify_egraph` left `sqrt(2)**2`, `exp(-x)*exp(x)`, `erf(-x)+erf(x)`, `cos(pi)`, `asin(1)`, `gamma(1/2)`, `dilog(1)`, `(mu*I)**2`, `(S/K)*(S/K)**-1` and `sin(n*pi)` (integer `n`) as written, and `simplify_trig` stopped at `m*c + m*c*-1` and `2*2**-1`, so identities never reached `0`. Every simplifier entry point now folds exact special values (trig at rational multiples of `pi`, inverse trig, `gamma` at half-integers, `erf(0)`, `dilog(±1, 1/2)`, `exp(I*pi*q)`), radical powers, `I**2` inside products and cancelling exponentials, ends with the default rule set's coefficient arithmetic, and replaces any sum it can prove identically zero by `0`. New `is_zero(expr, *, assumptions=None)` returns `True`/`False`/`None` and `equals(a, b)` a `ZeroTest` with provenance (`proved_zero` by exact symbolic normal form, `proved_nonzero` by an exact form or a rigorous Arb ball at an admissible point, `probably_zero` — never `True` — from sampling alone); Rust gains `zero_test` and `simplify_trig`.
- Noncommutative algebra stopped at the first product: `make_rule(X*P, P*X + I*hbar)` fired on a bare `X*P` but not inside `X*P*P` (and a commutative `A*B → C` not inside `A*B*D`), `simplify_pauli` left `sz^2`, `sx*sy*sx` and `(sx+sy)^2` unreduced, and there were no ladder operators, commutators or Dirac traces. Rules now match a contiguous run of a noncommutative product or a sub-multiset of a commutative one, `simplify_with` re-expands noncommutative results until the rules stop firing (`X*P*P - P*P*X` → `2*I*hbar*P`), noncommutative symbols are never pattern wildcards, and `simplify_pauli` reduces any σ word to at most one σ (its imaginary unit is now the pool's `I`, not a `ImagUnit` symbol). New `nc_expand`, `nc_terms`, `nc_rewrite` (normal form, `E-NC-001` for rules that do not terminate), `commutator`/`anticommutator`, `normal_order` and `vacuum_expectation` for bosonic and fermionic modes, and `gamma_trace` (4D, γ⁵, slashed vectors, up to 14 slots). Refusals `E-NC-001`…`E-NC-007`.
- BDDs had a fixed variable order, so `x0·y0 + … + x7·y7` built with the operands apart needed 510 nodes (16 under the interleaved order) and a bad order could only be answered by hand-picking `order=`; and `minimize_logic` took one formula at a time, so a decoder or adder could not share product terms between its outputs. `BDD.reorder()` now runs Rudell sifting (growth bound, swap limit, `Budget` honoured) and `bdd(..., auto_reorder=…)` / `BDD.set_auto_reorder` trigger it once the manager passes a node threshold (default 50 000 unless an explicit `order=` is given), leaving `sat_count`, `equivalent` and `to_expr` unchanged; `minimize_logic([f1, f2, …])` returns a `MultiMinimizedLogic` whose outputs share product terms — exact (multi-output Quine–McCluskey plus a minimum cover) up to 12 variables, a flagged heuristic beyond, never more distinct terms than the per-output covers, every output verified, at most 64 outputs. Rust: `BddManager::{reorder, maybe_reorder, set_auto_reorder, pin, unpin}`, `ReorderOptions`, `ReorderStats`, `simplify_logic_multi`, `MultiMinimizedLogic`.
- The new orthogonal polynomials and special functions were pointwise-only: `bound_on_box`, `verified_integral` and the other validated routines refused `legendre_p`, `bessel_y`, `airy_ai`, `zeta`, `polylog`, `polygamma`, … with `E-VALIDATED-001`, `diff(zeta(s), s)` was refused, there was no `Y_lm` in the real basis, no Hankel functions, and the Bessel/orthopoly/zeta/polylog families rendered in LaTeX as `\operatorname{bessel_j}(n, x)`. Taylor-model rules (and truthful `taylor_model` capability flags) now cover the orthogonal polynomials (integer literal degree, expanded exactly), integer-order `bessel_j/y/i/k`, the four Airy functions, `zeta`, `polylog` (literal `s`, `|z| < 1`) and `polygamma` (literal order), using exact derivative identities and an Arb ball enclosure of the `(p+1)`-th derivative over the whole box as the Lagrange remainder (a symbolic or non-integer order is `E-VALIDATED-005`/`-001`, `Y`/`K` on a box reaching `x <= 0`, `zeta` over its pole and `polylog` past `|z| = 1` are `E-VALIDATED-003`). New `real_spherical_harmonic_y(l, m, theta, phi)` (the real tesseral basis, Wikipedia's convention, orthonormal), `hankel1`/`hankel2` (`J ± iY`, complex-valued, exact `exp(±ix)` forms at half-integer orders) and `zeta_prime(s)` (exact at `0, -1, 2` and the negative even integers, numeric through `acb_dirichlet_zeta_jet`; `diff(zeta(s), s)` is now `zeta_prime(s)`, a second derivative is still `E-DIFF-001`). LaTeX prints `P_{n}^{(\alpha,\beta)}(x)`, `J_{\nu}(x)`, `H^{(1)}_{\nu}(x)`, `\operatorname{Li}_{s}(z)`, `\operatorname{Ai}(x)`, `\zeta'(s)` and the rest of the family in textbook notation.


- Number fields had arithmetic only, elliptic curves had no invariants and modular forms did not exist; Alkahest could not give a ring of integers, class group, units, prime splitting, Galois group, conductor, `a_p`, rank, `L(E,1)` or a Hecke eigenform. New optional `alkahest.pari` (pure Python; a separately installed `cypari`/`cypari2` is detected at call time, never bundled or imported by `import alkahest`, because PARI is GPL; without one every call raises `E-PARI-001`): `number_field_invariants`, `elliptic_curve_invariants` and `modular_forms` return exact objects (`int`, `Fraction`, `NumberFieldElement`, `ArbBall`) and re-check them in Alkahest's arithmetic — Gram-determinant discriminant and closure of the integral basis, unit norms, prime-ideal lattice index `p^f` and `Σef = n`, Galois parity against `disc(f)`, imaginary-quadratic class numbers by form counting, `a_p` by point counting, torsion orders in Alkahest's own `Pic⁰`, `L(E,1)`/`L'(E,1)` recomputed from `a_n` with a rigorous tail bound, Hecke relations in the eigenvalue field and `Δ` against `q∏(1−qⁿ)²⁴` — raising `E-PARI-003` on any mismatch and labelling each result `certified` / `grh_conditional` / `proven` / `numerical` / `bounds_only`.
- A Quickstart page in the docs: one worked problem (integrate `x·eˣ`, check it, read the derivation log and `verification`), then the `∫₋₁¹ x⁻² dx` refusal beside its convergent control. `tests/test_docs_quickstart.py` runs the page and checks each `# =>` output against what the code prints.
- `GroebnerBasis.proof_status` (`"proved"` or `"probabilistic"`, read-only) and `alkahest.solve_proof_status()` say how sure a result is of being the input's. A multimodular basis of an inhomogeneous ideal is verified over ℚ to be the reduced Gröbner basis of an ideal containing the input, but that the two ideals are equal rests on random primes (the chance is of order `(k / 5·10⁷)²` for `k` unlucky primes), so it reports `"probabilistic"`, as does a lex basis converted from it. Buchberger, `compute_f5`, homogeneous input and, once its separate proof succeeds, the basis `{1}` report `"proved"`. Tuples from `solve` are substituted back either way, so the status concerns whether the list is complete; an inconsistent system's `[]` is proved. Rust gains `GroebnerProofStatus`, `GroebnerBasis::proof_status`, `GroebnerBasis::compute_exact` and `solver::take_solve_proof_status`. See "How sure is this answer?" in the solving guide.

### Changed

- The interpreter tier — every build without a JIT feature, and every `Piecewise` in any build (the JITs decline it) — evaluated a batch one point at a time, and `Piecewise` through a tree walk that built a hash map per point. It now runs a flat program over blocks of up to 256 points (one dispatch per operation per block; sums, products and integer powers vectorised), with `Piecewise` as a masked select and per-point failure flags, so a branch a point does not select can never fail it; every value is bit for bit that of a single-point call. At 10⁶ points on a build without a JIT, the G7 workloads are 2–5× faster (degree-10 polynomial 119 → 25 ms, 1.0–2.3× the Cranelift time) and `Piecewise` 12–19× (508 → 41 ms). A `Piecewise` compared inside another's condition, a predicate used as a value, and a `RootOf` inside a `Piecewise` evaluated to `NaN` in a compiled function; they now give `eval_expr`'s value. The LLVM (`jit`) backend now emits the same column entry point as Cranelift, so `numpy_eval_par` on an LLVM-compiled function splits one native loop across cores instead of making a call per point.


- The G4 zero-sum sweep at the end of every `simplify` walked the whole result, hashed every node into a thread-local memo and ran even on expressions with no sum that could be zero; the homotopy tracker (#451) re-converted every rational coefficient and re-differentiated the system on each evaluation and allocated per step. The sweep now skips subtrees the pool marks at intern time as unable to hide a zero sum (no sum, or only sums of plain monomials) or already found clean, memoises screen values per node, `√n` declines without bignum work, and the tracker evaluates precompiled polynomials (bit-identical) in allocation-free steps: locally `expand_power_deg14` 5.8→4.3 µs, `diff_sin_x_squared` 6.6→5.1 µs, `rsolve_fibonacci` 148→139 µs, `matrix_det_4x4` 95→91 µs, `numerical_homotopy_size3` 757→406 µs. `simplify` also now collects like terms that meet only through a sum factor when that shortens the sum (`-a²(b-1) + a²b → a²`), without expanding.
- The controls layer stopped short in five places: `care` refused every exact problem with `n > 2` (`E-CTRL-005`), `lyapunov` was exact only to 8×8 rational / 3×3 symbolic through an `n²×n²` Kronecker system, `StateSpace.minreal` was SISO-only, `margins` refused discrete-time systems, and `step_response`/`impulse_response` refused any denominator with an irreducible factor of degree > 2. `care` now computes the Hamiltonian's stable invariant subspace exactly over ℚ (characteristic polynomial factored over ℚ, each factor classified by an exact Routh test, kernels of `f(H)^m`, `X = U₂U₁⁻¹`, residual verified to be exactly zero) for rational data of any size, and falls back to the numeric Schur route with the fact stated in `controls_side_conditions()` when a factor straddles the imaginary axis; `lyapunov` solves rational systems of any size by a structured Cayley–Hamilton/Sylvester solve over ℚ (`O(n)` matrix products, verified exactly) and the new `dlyap` solves the discrete Stein equation exactly via the Cayley transform; `StateSpace.minreal` does the exact Kalman decomposition for MIMO (and symbolic, with the pivot hypotheses stated) and verifies the Markov parameters, hence the transfer matrix, are unchanged; discrete-time `margins` work on the unit circle (exact Chebyshev-polynomial crossover isolation), `d2c` inverts `discretize` (Tustin exactly, ZOH exactly for integrator chains and numerically otherwise), and the new `dare`/`dlqr` give the numeric discrete Riccati solution; step and impulse responses for higher-order denominators are returned as exact sums over `RootOf` roots (partial fractions over ℚ(α), repeated factors included) instead of refusing.
- `GroebnerBasis.compute(..., order="grevlex")`, and through it `"lex"` on a zero-dimensional ideal and `solve` on a parameter-free zero-dimensional system, are multimodular: F4 modulo random primes below 2³¹, a majority vote on the shape against unlucky primes, Chinese remaindering and rational reconstruction, and a verification over ℚ before the basis is returned, with Buchberger over ℚ as the fallback. Cyclic-6 grevlex takes 0.05 s (over 120 s before; SymPy 1.14 48 s), katsura-7 0.2 s, katsura-8 1.7 s, cyclic-7 3.4 s on 8 cores (26 s on one). With the `parallel` feature primes and verification run on all cores, under the caller's `Budget` on every worker. The reduced basis is unchanged, now ordered by decreasing leading monomial. Primary decomposition, `triangularize` and `rosenfeld_groebner` stay on exact Buchberger. `poly/groebner/f4.rs`, dead code that called itself parallel F4, is gone (the `poly::groebner::f4` re-export stays).

### Fixed

- `solve` on cyclic-5 (`x+y+z+t+u, xy+yz+zt+tu+ux, …, xyztu − 1`) ran for over 14 minutes (killed at 900 s, 1.9 GB RSS), although `GroebnerBasis.compute` of the same system takes 5 ms. The solver computed its lex basis by a direct lex Buchberger run, which is where all the time went; it now uses grevlex + FGLM (`GroebnerBasis::compute_lex`, falling back to direct lex when the ideal is not zero-dimensional), which yields the same reduced basis. Cyclic-5 now answers in ~0.05 s with a coded refusal (`E-SOLVE-002`: back-substitution meets a degree-7 factor with algebraic coefficients; `numeric=True` gives `E-HOMOTOPY-004`), and `x⁷ + y⁵ − 3xy − 1 = y⁷ − x³y + 2 = 0` went from 8.4 s to 0.1 s with the same 49 roots. Systems with parameters keep the direct lex run. A wall budget on the long remaining path (cyclic-6) stops within 1.01–1.07× of `wall_ms`.
- Every ```` ```python ```` block in the docs site (`docs/mdbook/src/*.md`) and `README.md` now runs: 150 of 324 failed before, mostly on undefined names (`x`, `expr`, `hard_expr`, `ExprPool`, …), and also on a wrong `make_rule` signature, invalid syntax, nonexistent names (`AcbBall`, `ArbBall ** 2`, `grad(grad(f))`) and output comments that did not match what the code printed. `scripts/check_doc_blocks.py` runs each page in a fresh interpreter (opt-outs: `<!-- doc-check: skip -->` for blocks that need a GPU or the network, `<!-- doc-check: needs MODULE -->` for optional packages), and CI runs it in the wheel-smoke job. The docs no longer call the Gröbner engine a "compiled F4 core" or "parallel F4": it is sequential Buchberger over ℚ (grevlex + FGLM for lex), and the `parallel` feature does not affect it.
- The nightly asan, tsan, lsan, valgrind and valgrind-validated shards failed at `pyo3-ffi`'s build script because they ran on the runner image's default Python 3.14, which PyO3 0.21 rejects; every nightly shard now installs Python 3.11 like the other jobs.

- `real_roots` could return a partial list with no error: `real_roots(x**20 - 2*(10**6*x - 1)**2, x)` (a Mignotte polynomial) gave 1 root of 4 after ~10 s (degrees 40 and 60 too). The VAS frame stack was capped at 500 000 frames and the cap ended the search with a bare `break`, dropping the roots of every frame still pending. It was reached because the continued-fraction lower bound only searched integer points up to 10⁶, so frames whose roots lay beyond (the two roots near 10⁻⁶ agree to ~60 digits, i.e. a partial quotient of ~10⁵⁴) got no shift and crept forward by unit bisection steps. Frames now fall back to the Akritas–Strzeboński–Vigklas local-max-quadratic bound, a power of two with no size limit, and take the whole step at once; the cap is gone (VAS terminates on a squarefree input), so the only early exit is the caller's `Budget`, which raises `BudgetExceededError`. The report repro returns all four roots in milliseconds; tests compare root counts with Sturm sequences (Rust) and SymPy `count_roots` (Python) on random polynomials with planted clusters.
- `is_zero`/`equals` "proved" a zero expression non-zero: with `phi = parse("GoldenRatio", pool)`, `is_zero(phi**2 - phi - 1)` was `False` and `equals` reported `proved_nonzero` by `rational_normal_form`, which treated `φ` as an independent indeterminate. `φ` is now rewritten as `(1 + √5)/2` inside the normal form, so the identity is `proved_zero` and `simplify` reduces it to `0`. The other named constants (`EulerGamma`, `Catalan`, `Glaisher`, `StieltjesGammaN`), for which no independence theorem is known, are no longer counted as independent atoms either (nor `exp(EulerGamma·x)` as an independent exponential): a non-zero verdict for them now needs a rigorous Arb ball. The positivity test behind `log` splitting no longer treats the negative Stieltjes constants (`γ₁ = −0.0728…`) as positive. A hypothesis test checks random polynomial identities in `φ` are proved zero and never proved non-zero.
- `integrate` issued a false E-INT-004 "no elementary antiderivative exists" for the derivative of an elementary function: `integrate(diff(log(x)*log(log(x))/x, x).value, x)` (and, depending on term order, `integrate(log(log(x))/x**2 - log(x)*log(log(x))/x**2, x)`) was certified non-elementary although the antiderivative is `log(x)·log(log x)/x` (resp. `+ 1/x`). The Risch log tower was entered at whichever `log` the operand walk met first instead of the outermost one, so with `log(x)` first `log(log x)` became part of a coefficient whose own integral (`∫ log(log x)/x² dx`) is non-elementary, and that sub-verdict was reported for the whole sum. The tower now starts at the outermost logarithm, and a coefficient's `NonElementary` is passed up only when the coefficient really lies in the base field below the tower generator (otherwise it is a decline, E-INT-001). A 120-integrand fuzz over derivatives of random log/exp/rational/algebraic expressions is pinned in `tests/test_launch_integrate.py`.
- E-INT-004 messages named a template instead of the integrand (`integrate(sin(x)/log(x), x)` said "1/log(x) is the logarithmic integral li"); they now start with the caller's integrand (`∫ sin(x)/ln(x) dx — the reason is the factor 1/ln(x): …`). The Risch-DE certificate for `exp(x**2)` read `v'(x) + 1·((x * 2)(x))·v(x) = 1(x)`; it now reads `v′ + (2·x)·v = 1`. The E-INT-001 remediation "only power, linearity, sin/cos/exp rules … are implemented" was stale and now says what the refusal means (no method decided the integrand; not a proof).
- Definite integrals with a removable or integrable singularity were refused with a false "the integrand has a pole at x = 0 … does not converge": `integrate(sin(x)/x, x, 0, oo)` (π/2), `log(1+x)/x` on [0, 1] (π²/12), `sqrt(x)/x` on [0, 1] (2, an integrable `x^{-1/2}`). A zero of the denominator is now called a pole only when the numerator is a polynomial (so the gcd has already divided shared roots out) or has a finite non-zero limit there; a finite limit of the integrand means removable, a bounded `|x−r|^β·f` with `β < 1` means integrable, and anything undecided is refused without a divergence claim. `sin(x)**2/x**2` over ℝ now returns π (this also needed `lim_{x→−∞} sin(x)/x`, which the limit engine refused: the `x ↦ −1/t` substitution left `(−1·t⁻¹)⁻¹` undistributed). `atan(x)/x` on [0, 1] (Catalan's constant) is refused with an honest "not implemented" reason, since its antiderivative is outside the integrator, not a false divergence claim.
- `limit(atan(x), x, oo)` raised E-LIMIT-005; `atan(±∞) = ±π/2` is now in the special-function limit table (for any argument whose limit is ±∞), which also makes `integrate(1/(1+x**2), x, 0, oo)` return π/2.
- `integrate(1/(1+x**3), x, 0, oo)` failed with "limit refinement depth exceeded" on the log/atan antiderivative, and `integrate(1/(x**4+1), x, 0, oo)` on its `RootSum`. Limits at ±∞ of `Σ cᵢ·log(pᵢ(x)) + (finite terms)` with polynomial `pᵢ` are now read off the leading coefficients (finite exactly when `Σ cᵢ·deg pᵢ = 0`), and an even rational integrand over a half-line is half the residue-theorem value: 2π/(3√3) and π/(2√2).
- `integrate(cos(x)/(1+x**2), x, -oo, oo)` raised E-INT-004 (the antiderivative is non-elementary, the integral is π/e). `∫_{-∞}^{∞} R(x)·cos(ax)` and `R(x)·sin(ax)` for rational `R` with simple non-real poles in quadratic fields and `deg Q ≥ deg P + 2` are now evaluated by the residue theorem with Jordan's lemma, cross-checked against quadrature.
- Python numbers were rejected where a SymPy user writes them first: `2**x` and `(-1)**k` raised `TypeError` (`Expr` had no `__rpow__`), `ak.sin(2)`, `ak.sqrt(2)`, `ak.exp(1)` (and every other function constructor) took only an `Expr`, and `ak.Matrix([[1, 2], [3, 4]])` raised `TypeError` outside a `context(pool=...)`. Python `int`s and `Fraction`s are now coerced exactly (integer / rational nodes; a `float` stays a float node) on either side of every operator including `**`, as arguments of every function constructor (`sin`, `gamma`, `atan2`, `elliptic_pi`, …), and as `Matrix` entries. A call with no `Expr` argument uses the active `context(pool=...)` pool, else the new process-wide `ak.default_pool()`, which `ak.parse(text)` (its `pool` is now optional) and `ak.symbol(name)` (which used to raise `RuntimeError`) also use. A closed value from the default pool (`ak.pi / 2`, `ak.sqrt(2)`) is copied into the other operand's pool by the operators, the function constructors, `subs` and `Matrix`, so `x + ak.pi` works for `x` from any pool; expressions with free symbols still never cross pools (`E-POOL-001`).
- Python numbers were rejected where a SymPy user writes them first: `2**x` and `(-1)**k` raised `TypeError` (`Expr` had no `__rpow__`), `ak.sin(2)`, `ak.sqrt(2)`, `ak.exp(1)` (and every other function constructor) took only an `Expr`, and `ak.Matrix([[1, 2], [3, 4]])` raised `TypeError` outside a `context(pool=...)`. Python `int`s and `Fraction`s are now coerced exactly (integer / rational nodes; a `float` stays a float node) on either side of every operator including `**`, as arguments of every function constructor (`sin`, `gamma`, `atan2`, `elliptic_pi`, …), and as `Matrix` entries. A call with no `Expr` argument uses the active `context(pool=...)` pool, else the new process-wide `ak.default_pool()`, which `ak.parse(text)` (its `pool` is now optional) and `ak.symbol(name)` (which used to raise `RuntimeError`) also use. A closed value from the default pool (`ak.pi / 2`, `ak.sqrt(2)`) is copied into the other operand's pool by the operators, the function constructors, `subs`, `Matrix` and the bounds / points of `integrate`, `limit`, `series`, `sum_definite` and `product_definite` (which now also take Python numbers: `limit(sin(x)/x, x, 0)`), so `x + ak.pi` and `integrate(exp(-x), x, 0, ak.oo)` work for `x` from any pool; expressions with free symbols still never cross pools (`E-POOL-001`).
- `Matrix.from_rows(...)` returned a different class from `ak.Matrix(...)` (a Python subclass), so `isinstance(Matrix.from_rows(...), ak.Matrix)` — and the same for `A @ B`, `A.transpose()` and every other native result — was `False`, and `StateSpace(Matrix.from_rows(...), …)` / `lyapunov(...)` failed with `TypeError: 'Matrix' object is not iterable`. `ak.Matrix` is now the native class itself, and the controls entry points accept every matrix.
- A user symbol named `pi` silently was π: `simplify(sin(pool.symbol("pi")))` returned `0` and `pool.symbol("pi") == parse("pi")` was `True` (likewise `EulerGamma`, `Catalan`, `Glaisher`, `GoldenRatio`, `∞`, and `I` in the complex domain), because the kernel recognises those constants by symbol name. `pool.symbol(name)` / `ak.symbol(name)` now always make an ordinary variable, which prints as its name (`pi`, never the glyph `π`); the constants are the new `pool.pi()`, `pool.E()`, `pool.euler_gamma()`, `pool.catalan()`, `pool.golden_ratio()`, `pool.glaisher()`, `ak.pi`, and `parse("pi")`. Code that built π as `pool.symbol("pi")` must switch to `pool.pi()`.
- `capabilities()` advertised `diff_forward` for 41 primitives of which `diff_forward` refused 35 with `E-DIFF-003` (`tan`, `asin`, `acos`, `sinh`, `cosh`, `tanh`, `erf`, `gamma`, `zeta`, `Ei`, `Si`, `lambert_w`, `bessel_j0`, `airy_ai`, …): forward mode had hand-written dual rules for six functions and never consulted the primitive registry that the capability bit is probed from. It now falls back to the registry's derivative rule — the one symbolic `diff` uses — for every other unary and multi-argument function, so the bit is true; a test walks the capability table and checks `diff_forward` against `diff` numerically for every claimed function.
- `from alkahest.experimental import *` raised `AttributeError` on a build without CUDA (or without `groebner`): `__all__` listed `CudaCompiledFn` / `compile_cuda` unconditionally. It now lists only the names the build defines.
- `ak.latex(series(...))` raised `AttributeError`; `latex` and `unicode_str` now accept a `Series` (rendering its expansion with the `O(·)` term) and a `DerivedResult` (its `.value`).
- `pickle.dumps(ak.simplify(x + x))` raised `TypeError: cannot pickle 'builtins.DerivedResult'`, and `Matrix` did not pickle either, so results could not go through `multiprocessing.Pool.map`. A `DerivedResult` now pickles as its value, its whole derivation log (rules, steps, side conditions) and its certificate inputs, and a `Matrix` as its entries and shape, in the same pool scheme as `Expr` (results sent to a worker come home to the original pool); `.steps`, `.derivation` and `.verification` are unchanged by a round trip. The default pool unpickles as the receiving process's own.

- `simplify(sin(x)**2 + cos(x)**2)` returned its input, as did `cosh(x)**2 - sinh(x)**2`, `exp(log(x))`, `(x**2-1)/(x-1)`, `(sqrt(2)+1)*(sqrt(2)-1)`, `(x+y)**2-(x-y)**2` and `1/(1/x+1/y)` — while `simplify_trig`, `simplify_egraph` and `is_zero` knew the answers. Python `simplify` (and `simplify_auto`) now run the rule engine and then the domain passes it leaves out — Pythagorean/hyperbolic collection (also inside larger sums: `y + sin²x + cos²x → y + 1`), the trig identities, log/exp (`exp(log u) → u`, recording `u ≠ 0`; `exp a·exp b → exp(a+b)`), radical denesting (`√(3+2√2) → 1+√2`), rational cancellation (`→ x + 1`, recording `x − 1 ≠ 0`) and bounded expansion (`→ 4xy`, `→ 1`) — keeping a candidate only when it is strictly smaller, so the result is never larger than before. The core is `simplify_full` / `simplify_domain_passes` in `alkahest-cas`; the Rust `simplify` that subsystems call on intermediate results is unchanged. Rules with no Lean tactic (`cosh_sq_minus_sinh_sq`, the double-angle / angle-sum rules, `pow_of_exp` and the new ones) now withhold the certificate instead of emitting the generic `ring_nf; simp`, which did not compile.
- `simplify(sin(x)**2 + cos(x)**2)` returned its input, as did `cosh(x)**2 - sinh(x)**2`, `exp(log(x))`, `(x**2-1)/(x-1)`, `(sqrt(2)+1)*(sqrt(2)-1)`, `(x+y)**2-(x-y)**2` and `1/(1/x+1/y)` — while `simplify_trig`, `simplify_egraph` and `is_zero` knew the answers. Python `simplify` (and `simplify_auto`) now run the rule engine and then the domain passes it leaves out — Pythagorean/hyperbolic collection (also inside larger sums: `y + sin²x + cos²x → y + 1`), the trig identities, log/exp (`exp(log u) → u`, recording `u ≠ 0`; `exp a·exp b → exp(a+b)`), radical denesting (`√(3+2√2) → 1+√2`), rational cancellation (`→ x + 1`, recording `x − 1 ≠ 0`) and bounded expansion (`→ 4xy`, `→ 1`) — keeping a candidate only when it is strictly smaller, so the result is never larger than before. The core is `simplify_full` / `simplify_domain_passes` in `alkahest-cas`; the Rust `simplify` that subsystems call on intermediate results is unchanged. Certificates: the generic `ring_nf; simp` fallback was checked against Lean 4 / Mathlib for the rules these passes reach, and does not close `sin x·cos y − cos x·sin y = sin(x − y)`, `cos²x − sin²x = cos 2x`, `2cosh²x − 2sinh²x = 2` or `exp(x)³ = exp(3x)` — those rules (`sin_angle_sub`, `cos_angle_sub`, `cos_double_angle`, `cosh_sq_minus_sinh_sq`, `pow_of_exp`) and the new ones now withhold the certificate, except for the instances Lean does close (`cosh²u − sinh²u = 1`, `cos a·cos a + sin a·sin a`). The certificate ledger gains a `head` feature so `simplify(exp(log x))` (withheld: it holds for `x ≠ 0` over ℂ, not over Mathlib's `Real.log`) and `simplify(log(exp x))` (certified) are separate classes.
- `simplify_expanded((x+1)**13)` and `((x+y+z)**8)` silently returned their input: `ExpandPow` declines past 4096 distributed products (8192 for `(x+1)¹³`, whose expansion is 14 terms). A declined power whose expansion has at most 4096 monomials is now expanded as one polynomial power (`expand_polynomial` step); one that really is too large keeps its `expand_pow_limit_reached` step and Python `simplify_expanded` warns, naming it.
- `x - x` was not folded when written (`(x + (x * -1))`), so `limit(sin(x)/(x - x), x, 0)` ran >90 s with no budget and 16 s under `Budget(wall_ms=5000)`, and `simplify(1/(x - x))` returned `0^-1` as a success. The `-` / `+` operators now fold `a - a` / `a + (-a)` to `0` (not for `∞`, `O(·)` or an undefined `0⁻¹`), so `x/(x - x)` raises like `x/0` (`parse` still reads the text structurally, so `parse(str(e)) == e`); `simplify` / `simplify_auto` / `diff` / `limit` raise the coded `DivisionByZeroError` (`E-DOMAIN-001`, both a `DomainError` and a `ZeroDivisionError`, also what `Expr / 0` now raises) when a denominator simplifies to `0` (`limit` before any rule runs); and the series coefficient loop stops before a step it predicts will not finish inside the wall budget, reporting the wall-clock budget error (and checks the budget even with no coefficient ceiling).
- Printed results carried unfolded literal arithmetic: `series(exp(x), x, 0, 6)` showed `(1 * 1) + (x * 1) + …`, `Matrix([[1,2],[3,4]]) @ eye` showed `((1 * 1) + (2 * 0))`, `R(1,3) + R(1,6)` showed `(1/3 + 1/6)`, and definite integrals kept endpoint artifacts (`∫₀¹ x^(-1/2) dx = (2 + (-2 * 0^(1/2)))`, `∫₀¹ √(1−x²) dx = π/4 + ½·sqrt(0)`). The producers now fold them: series terms drop the unit factors, matrix products do their literal arithmetic, adding two exact literals with `+` folds, and the definite-integral value folds `0^r` (`r > 0`) / `sqrt(0)` once its gates have passed.
- `try_real_roots` (and so Python `real_roots` under a `Budget`) could panic with `index out of bounds` instead of raising `BudgetExceededError` when the budget tripped inside the squarefree gcd: the interrupted gcd handed back an empty coefficient vector, which was then indexed. It now stops as soon as a trip is recorded; a test sweeps the step budget through every stage of the gcd path.
- `tests/test_batch_eval_g7.py::test_bateman_and_black_scholes_match_numpy` failed every night in a build without a JIT backend (the nightly hypothesis shard): its JIT-tier assertion is now made only when `jit_is_available()`.
- `diophantine(x**2 + y**2 - n)` returned only the non-negative representatives (`n = 25` gave 4 of the 12 integer points, `n = 406250` 14 of 56). It now returns every sign and order, enumerated from the Gaussian-integer factorisation of `n` (`4·∏(e_i+1)` points, checked against brute force), and refuses with a coded `DiophantineError` rather than returning a partial list when `n` is too large to factor completely or has more than a million points. The factoriser behind it also no longer treats an unsplit composite (e.g. `41²`, where Pollard rho with one fixed constant failed) as prime.
- `verify_wz_pair` returned `False` for valid WZ pairs such as `F = C(n,k)²/C(2n,n)` (`G = R·F`): it compared two `simplify`d sides structurally, which cannot cancel ratios of gamma/binomial values, and so reported "could not decide" as "not a pair". It now divides the identity by `F` and decides it exactly in `Q(n)(k)` for proper hypergeometric `F`, `G` (new Rust `verify_wz_pair_verdict` / `WzVerdict`), returns `True` only when proved and `False` only when refuted (a non-zero rational residual or an exact integer counterexample), and raises `SumError` (`E-SUM-001`, "undecided") otherwise. It now has a docstring.
- `parse(str(e))` did not return `e` for the named constants: `str` prints the imaginary unit as `I`, but `parse("I")` made a free real symbol (`is_zero(I**2 + 1)` is True, `is_zero(parse(str(I**2 + 1)))` False), `E` and `GoldenRatio` (SymPy's spellings) were free symbols, the printed `+oo` (`∞`) did not lex, a rational prints as `1/2` but read back as `1 * 2^-1`, and `a * 1/2` (a rational that is not the leading factor of a product) re-read as `(a * 1)/2`. Both parsers now read `I` as the imaginary unit, `E` as `exp(1)`, `∞` and `oo` as `+∞`, and `3/4` between integer literals as the exact rational; `GoldenRatio` is a new named real constant (evaluates, encloses in ball arithmetic, prints as `\varphi`) like `EulerGamma`/`Catalan`/`Glaisher`; a non-leading rational factor prints parenthesised. A symbol bound by the caller in `symbols` still wins over a reserved name. A randomised round-trip test over every constant, unary function and operator (hypothesis, and proptest in Rust) asserts `parse(str(e)) == e`.
- `real_roots` on a random degree-1500 integer polynomial aborted the process inside GMP (`GNU MP: Cannot allocate memory`, exit 134) and ignored `Budget(wall_ms=..., max_bytes=...)`: the squarefree gcd (primitive pseudo-remainder sequence), the Taylor shifts, the Descartes/VAS frame loop and the rational-root recovery never consulted the budget. They now poll it and raise `BudgetExceededError` (`E-BUDGET-*`) before GMP is asked for an allocation it cannot satisfy; a prime-modulus certificate that `p` is squarefree skips the pseudo-remainder sequence in the common case. Rust gains `try_real_roots` / `try_real_roots_symbolic` (returning `TryRealRootsError::Budget`); `real_roots` itself is unchanged.
- `alkahest.pari.number_field_invariants` rejected every correct class group with more than one invariant (e.g. `Q(√−65)`, `Cl = [4, 2]`) with a false `E-PARI-003`: the divisor-chain check assumed ascending invariants, but PARI lists them descending. `examples/products.py` no longer prepends the repo's `python/` to `sys.path`, which shadowed an installed wheel and failed with `No module named 'alkahest.alkahest'`.
- `emit_c_expr` and `emit_c_vec` silently dropped a repeated operand of a sum or product: `m*v*v/2` compiled to `((m*v)*0.5)`, `x + y + y` to `x + y`, `x*x*y` to `(x*y)*(x*y)` and `x + x + 1` to `(x + 1) + (x + 1)`. The operand-pair sharing pass counted the pair `x, y` in `x + y + y` twice through the same `x` slot and rewrote both occurrences. It now replaces only occurrences that use disjoint operand slots, and shares a pair only when at least two such occurrences remain. A randomised differential test compiles about 1200 expressions with repeated and nested-repeated operands, powers, `Piecewise` and helper-backed special functions through both entry points with `gcc -std=c99 -O2`, and checks them against `eval_expr`.
- `solve` with symbolic parameters returned non-solutions, dropped real ones and produced `0*0^-1`: `solve([a*x - b*x*y, -c*y + d*x*y], [x, y])` gave `(0, (ac+|a||c|)/(2bc))` and lost `(c/d, a/b)`, the SEIR disease-free equilibrium came back with the endemic `S`, `[(x-a)*(y-b), (x-c)*(y-d)]` returned a `0/0` point, the line `x*(y-a) = x*(y-b) = 0` collapsed to one point, and `solve_side_conditions()` listed `(d*0) ≠ 0` from a discarded branch. A leading coefficient that is identically zero on a branch is no longer divided by, parametric steps are solved by factoring over ℚ[params] instead of the quadratic formula, each equation that factors is solved as the union of its factor choices, every parametric tuple is substituted back and dropped when its residual is provably not zero, a condition on the parameters alone in the ideal gives `[]` with that condition stated, a positive-dimensional component is returned as the `GroebnerBasis`, and only the kept branches' divisors are reported (factored: `b ≠ 0`, `d ≠ 0`). `solve` also honours the unknown's declared domain: a `Positive`, `NonNegative`, `NonZero` or `Integer` unknown no longer gets `-3`, `±2` or `3/2` it cannot take, and a membership that depends on a parameter is stated (`a > 0`) rather than assumed. (`Real`, the default symbol domain, is unchanged: use `domain="real"`.)
- `pantelides` reported the Cartesian pendulum as index 1, returning a "reduced" system that left the Lagrange multiplier undetermined, and reported `x' = y, x = sin t` as index 0. The cause was that it matched an equation to a variable whenever the equation mentioned the variable or any of its derivatives, and it reported the number of matching rounds as the index. It now matches on highest derivatives (Pryce's Σ-method, equivalent to Pantelides). It differentiates each equation exactly as often as required, reports the differentiation index (pendulum 3, `x' = y, x = sin t` 2), and checks that the reduced Jacobian with respect to the highest derivatives is non-singular, refusing with `DaeError` `E-DAE-005` when it is not. Non-square or structurally singular systems raise `E-DAE-003`, where before they returned a wrong reduction. `DAE.new` now refuses malformed input with `E-DAE-004`: more derivatives than variables, non-symbols, duplicates, or the time variable among the unknowns. `rosenfeld_groebner` panicked (`PanicException`, which `except Exception` misses) on a DAE with an algebraic variable (fewer derivatives than variables, the documented way to declare a multiplier). It now gives such variables a synthesised `d{name}/dt`. The DAE entry points now raise any internal panic as `AlkahestError` `E-INTERNAL-001`. Rust gains `pantelides_checked`, `DaeStructureError` and `DAE::try_new`.
- `series(zeta(s), s, 1, 2)` (and `series(zeta(1 + s), s, 0, 2)`) returned `zeta(1) + (s−1)·zeta_prime(1) + O((s−1)²)` — a Taylor formula built from the pole value, although `zeta(1)` itself raises `E-SPECFN-006`. It now returns the Laurent series `1/(s−1) + EulerGamma − StieltjesGamma1·(s−1) + StieltjesGamma2/2·(s−1)² − …` (also `hurwitz_zeta(s, m)` for an integer `m`), with the new exact named constants `StieltjesGamma1..30` (`ak.stieltjes_constant(pool, n)`, balls from Arb, never folded to floats). More generally, any series coefficient containing a special function at one of its poles (`zeta(1)`, `Γ(0)`, `ψ(−1)`, `Li₁(1)`, `Y_ν(0)`, `K_ν(0)`, `H_ν(0)`, …) is now an indeterminate coefficient and `series` refuses (coded) instead of returning it — `series(bessel_y(0, x), x, 0, 2)` and `bessel_k` returned `bessel_y(0, 0) − x·bessel_y(1, 0) + …`.
- `limit` at `+∞` returned `0` for `log(exp(-2*t))/t` (true `-2`), for `log(e^{-2t} + e^{-3t})/t` and the Bateman terminal slope, `1` for `(e^{-2t} + e^{-3t})^{1/t}` (true `e^{-2}`) and `0` for `e^{1-3t}/(e^{-3t} + e^{-4t})` (true `e`), and `log(exp(t))/t` aborted the interpreter on a 14 GB allocation (`log(exp(2t))/t`, `log(exp(t)+1)/t` ran for minutes). The Gruntz step Taylor-expanded `log ω` at `ω = 0` and dropped the lower-class factor `exp(h − c·h_ω)` from every rewritten mrv element. It now computes leading terms through `log` (`log(c·ωᵖ) = p·h_ω + log c`), `exp`, sums, products and powers — including symbolic rates, whose order is taken from the assumptions (`ka > ke` gives `-ke` for the Bateman slope; unstated, it refuses) — keeps the factor, and uses a Taylor expansion only where it is sound. Separately, a limit whose value contains a zero inside a product raised to a negative power (`erf(log(S/K)·(σ·√0)⁻¹)` for the Black–Scholes price at `T → 0` with symbolic `S`, `K`), or the `log` of one, is now refused instead of returned as a value; and the sign algebra reads `a > b` as a sign for `a − b`. The same change fixes other silent wrong limits at `+∞`: `(√x − x)/x` and `(x − log x)/x` were `0` (true `−1`; a Taylor coefficient `0·(pole)` was read as zero), `sinh(x)/eˣ` was `0` and `(1 + 1/x)^{x²}/eˣ` was `0` (exponentials in disguise were taken for slow coefficients), `(e^{-t} − e^{-2t})^{1/t}` was `1`; and a Taylor step that would overshoot the work ceiling now stops the expansion instead of allocating past it.
- `alkahest-mlir`'s `arith`/`math` and `llvm` lowerings turned any symbol missing from the inputs, and every `Piecewise`, into `arith.constant 0.0 : f64  // unresolved`, emitted an undeclared `func.call @name` for any function other than `sin`/`cos`/`exp`/`log`/`sqrt`/`abs`, and its StableHLO stage passed through the `""` that `emit_stablehlo` returns on refusal. `emit_mlir`, `emit_mlir_with` and `lower` now return `Result<String, LoweringError>`: an unbound symbol is `E-MLIR-001`, an unsupported function or arity `E-MLIR-002`, a node with no numeric value (`O(x)`, quantifier, bare predicate) `E-MLIR-003`, a non-finite constant `E-MLIR-004`, and the StableHLO stage calls `try_emit_stablehlo` and forwards its `E-STABLEHLO-NNN`. `Piecewise` (with `<`, `<=`, `>`, `>=`, `==`, `!=`, `and`, `or`, `not`) now lowers to `cmpf`/`fcmp` + `select` chains with first-match-wins order, and an unbound `pi` lowers to its value.
- `to_stablehlo` returned `''` with no error for any function it could not lower (`erf`, `lambert_w`, `max`, …), so a caller got an empty "module" and no diagnostic. It now lowers every function StableHLO expresses exactly — `max`/`min`, `sign`, `floor`/`ceil`/`round`, `atan2`, `atan`/`asin`/`acos`/`atanh`, `heaviside`, `Piecewise` and predicates (via `select`/`compare`), an unbound `pi` — computes `sinh` without cancellation near 0, and raises `AlkahestError` with `E-STABLEHLO-001` naming the function for the rest (`-003` for a free symbol missing from the inputs, `-004` a non-finite constant, `-005` an invalid MLIR function name). Rust callers get the reason from the new `try_emit_stablehlo`; `emit_stablehlo` still returns `""` on refusal.
- `diophantine` refused most Pell equations `x² − D·y² = 1` (D = 7, 13, 14, 19, …) with a false "no fundamental unit", because the continued-fraction step of `√D` used an exact division where the recurrence takes a floor; and `x² − D·y² = −1` with no solution ran an unbounded loop that ignored the active budget. The unit now comes from one period of the expansion, negative Pell is decided by the period's parity, other `N` by Nagell's complete search bound (refusing with `E-DIOPH-003` rather than claiming "no solution" when that bound is too large), every loop honours `Budget` (raising `BudgetExceededError`), and three sign/role slips in the same classifier are fixed: `−x² − y² + n` answered for `x² + y² = −n`, `y² − D·x² = N` was reported with `x` and `y` swapped, and `a·x² = b·y²` returned the wrong line.
- `piecewise([(value, condition)], default)` — the order the API docs showed —
  was silently read as `(condition, value)`, so `diff` turned the value into a
  `0` "condition" and `eval_expr` refused the result (E-EVAL-008). Both orders
  are now accepted (a pair with no predicate in it raises `TypeError`), the
  docs show the native `(condition, value)` order, `diff_forward` now
  differentiates a Piecewise branch by branch instead of returning `0`, and
  `series` about a piece boundary refuses (E-SERIES-004) instead of returning
  one side's expansion.
- `solve(..., numeric=True)` returned `NaN` for complex roots (`s**2 + 1` gave `[nan, nan]`), dropped them on the degree > 2 fallback (`s**4 + 1` gave `[]`, `s**3 + 1` only `-1`), and turned a free parameter into `NaN` (`solve([x - y], [x], numeric=True)`). Values are now taken over ℂ, the default domain: a non-real root comes back as a Python `complex`, the fallback uses a new complex solver (`solve_numerical_complex`) that returns every finite root or raises `E-HOMOTOPY-004`, and a solution that depends on a free parameter raises `SolverError` `E-SOLVE-006`.
- `symbolic_grad` (reverse mode) returned `0` for every partial through a node it had no rule for — `erf`, `gamma`, `lambert_w`, the hyperbolic and inverse-trig functions, Bessel, `Si`/`Ei`, `dilog`, Fresnel, `elliptic_k`, `atan2`, `Piecewise`, and any power with a symbolic exponent (`x**y`, `x**a`, `2**x`) — so a Black–Scholes price had vega = 0. It now differentiates every function `diff` can (registry reverse rules, else the forward rule), applies the general power rule, and raises `DiffError` (`E-DIFF-001`) for a function with no derivative rule instead of returning `0`; Rust gains `try_grad`, and `grad` returns `NaN` rather than `0` when it cannot differentiate. `diff` and `diff_forward` also apply the general power rule now, so `diff(x**y, x)` no longer refuses with `E-DIFF-002`. Separately, `series` no longer returns a half-simplified last coefficient (such as `0·(1/14!)·x¹⁴` or a raw `tan(0)` tree) when its budget runs out inside that coefficient's `simplify`; it refuses, as it already did for earlier coefficients.
- `integrate(1/sqrt(1 - sin(x)**2/4), x, 0, pi/2)` returned an "exact" expression built from float-derived rationals (`4503599618403511/4503599627370496`) and `tan(pi/2)`, 3e-9 away from `K(1/4)`. Integrands `(A + B·sin²u)^(∓1/2)` (also `cos²u`, `cos u`, `sin u`) now integrate exactly to `EllipticF`/`EllipticE`, and complete integrals reduce to `EllipticK(m)`/`EllipticE(m)`; a definite integral whose antiderivative carries float-lifted constants is refused (`E-INT-001`) instead of being presented as exact; an antiderivative that substitutes into a pole of `tan`/`cot`/`sec`/`csc` at an endpoint is evaluated by a one-sided limit (or refused), and one with such a pole inside the interval is split there (`∫_0^{2π} dx/(2 + cos x)` now returns `2π/√3` instead of refusing); `limit(atan(2*tan(x)), x, pi/2, '-')` returns `π/2` instead of `atan(2·tan(π/2))`; and incomplete `EllipticF`/`EllipticE` now evaluate to full double precision (Carlson forms) instead of to `1e-11`.
- `series` about `pool.pos_infinity()` substituted the symbol `∞` into the Taylor formula and returned, as a success, a `Series` full of `∞⁻¹`, `(x − ∞)` and `0·∞`. At `+oo` and `-oo` (new `pool.neg_infinity()`) it now expands in powers of `1/x` — `1/x + 1/(x²+1)` at order 4 is `x⁻¹ + x⁻² + O(x⁻⁴)`, SymPy's convention — and a function with no such expansion (`exp(x)`, `log(x)`, `√x`), or a point that mentions `∞` without being `±∞`, raises the new `E-SERIES-007`; `puiseux_series` raises it for an infinite point instead of a misleading `E-SERIES-006`, and `series` refuses (`E-SERIES-004`) any expansion whose coefficients would contain `∞`. `asymptotic_expand` also returned fewer terms than asked for (`x·log(1 + 1/x)` gave 2 of 4) because its numeric gate measured the residual in `f64`, where rounding at `x = 10⁶` swamps the later terms; the residual is now bounded with ball arithmetic.
- `guess_relation` searched at a precision unrelated to its inputs. An `mpmath.mpf` reached the engine through `float()`, so 120-digit `ζ(4)`, `π⁴` were searched as doubles and returned the junk relation `[-54836443260404016, 609293814004489]` (residual −6.49), which `relation_confidence(..., digits=110)` then called `credible`; and decimal strings were searched at the 664-bit default whatever their length, so on 115-digit strings `90·ζ(4) = π⁴` came back `None` and the degree-6 minimal polynomial of `2^(1/3) + √3` raised a raw `OverflowError: coefficient overflows i64`. The search now runs at the smaller of `precision_bits`, `digits=` and the precision the inputs carry — an `mpf` passed as its exact binary value and capped at its mantissa, a decimal string or `Decimal` at its significant digits, a `float` at 53 bits, an `ArbBall` at what its radius leaves, a `Fraction` exactly instead of through `float` — with the detection threshold derived from that width (also in the Rust `guess_integer_relation`, which caps at the narrowest input `Float`). `relation_confidence` now also evaluates the relation exactly on the values supplied and is `credible: False` unless it cancels to the precision the inputs carry with `margin_digits` to spare beyond what the coefficient size explains (new `residual_digits` and `excess_digits` keys); a literal's length caps a declaration (`digits=60` on 20-digit strings judges at 20). Coefficients are returned as Python ints of any size, so no `OverflowError` escapes.
- `to_lean(resultant(x**2 - 2, x**3 - 3, x))` emitted `example : x^2 + 2*(-1) = 1 := by ring_nf; simp`, a false statement with `x` unbound: any log step whose rule had no table entry was printed as the equality `before = after`, although the resultant step records an input and its output. The certificate is now the definition, `Matrix.det` of the Sylvester matrix of `p` and `q` (up to 5×5) equal to the result. Plain-equality steps are withheld when their rule records no equality (resultants, probability, algebraic-integration steps, a derivative rule outside a derivative certificate) or when the two sides differ numerically at a sample point. Every statement binds its free variables with explicit `(x : ℝ)` binders, and the CI Lean job compiles with `-DautoImplicit=false`. `to_lean` no longer returns `""` (for example on a `Piecewise` result) or raises `TypeError` on an Alkahest object it has no emitter for (such as `ZeilbergerCertificate`). Both cases raise `CertificateUnavailableError` (`E-CERT-001`). On a `DerivedResult`, `to_lean` returns exactly `.certificate`, so an empty derivation no longer yields a vacuous `e = e := rfl`.
- `experimental.dsolve(y'' + y − cos³t, …)` returned a particular solution containing `sin t·atan(tan(t/2))`, a sawtooth whose `y′` jumps at every odd multiple of π, with empty `notes`: variation of parameters handed `integrate` `cos⁴t/(cos²t + sin²t)` and the half-angle substitution `t = tan(x/2)` left `atan(a·tan(x/2) + b)` in its antiderivatives. `integrate` now integrates a trig polynomial over a Pythagorean denominator by power reduction (`∫cos⁴t dt = 3t/8 + sin 2t/4 + sin 4t/32`), rewrites every half-angle `atan(a·tan(x/2) + b)` into its continuous form `x/2 + atan2(N, D)` and every `log(quadratic in tan(x/2))` into `log` of a trig polynomial (so `∫ dx/(2 + cos x)` and `∫ sin x/(2 + cos x)` are continuous on ℝ, with no `tan(x/2)` pole left for definite integration to take limits through), and marks any half-angle antiderivative it cannot make continuous with the side condition `π − |x| > 0`. `dsolve` no longer builds a solution from such a local antiderivative, and its verification gate now also checks the residual at points spread over [−20, 20] and refuses (`E-ODE-011`) a candidate whose `y, …, y⁽ⁿ⁻¹⁾` jumps where the equation is regular.
- `limit(x*(log(2/x) - log(1/x)), x, oo)` (that is `x·log 2`) returned `0`, true `+∞`; so did `(log(2t) − log t)/t` as `t → 0⁺`. L'Hôpital tested for `0/0` by substituting the point and simplifying, and `log 0 − log 0` folds to `0` as `a − a`, so it differentiated a numerator that tends to `log 2`. A numerator or denominator whose substituted form is not a value (`log 0`, `0⁻¹`) is now tested by its own limit instead. A SymPy differential test over randomised `(exp(f + g) − exp(f))/h` and `(F(a + ε) − F(a))/ε` limits at `+∞` now pins the class.
- The `calculus::series::tps_differential` unit tests failed once in a while under AddressSanitizer: the general route's 5 s wall clock tripped on a loaded runner, `simplify` handed back a half-simplified coefficient on the trip, and the test read it as a disagreement with the fast path (the process-wide cancellation flag, suspected earlier, is never set by any unit test). A run that trips its clock is now retried once under 60 s and only an input that trips that too counts as a budget refusal. Test-only; no library behaviour changes.
- Wall-clock assertions in tests flaked under ASan and loaded runners (`simplify::egraph::dag_tests::deep_chebyshev_dag_is_polynomial` failed a nightly ASan run on a 1 s bound). The "linear, not exponential" and "budget trip returns" bounds in about two dozen Rust tests and a dozen Python tests are now generous (an exponential or hanging run misses them by orders of magnitude) and scale with `ALKAHEST_TEST_TIME_SCALE` or automatically under a sanitizer; ratio checks (`numpy_eval`, `call_batch_buffer`, modular Apery sweep, GIL overlap) use best-of-N. Test-only; no library change.
- `integrate` refused `P(x)·e^{ax+b}` times a product or power of `sin`/`cos` of linear arguments (`eˣ·sin²x`, `x²·eˣ·sin(x)·cos(2x)`, `x³·e^{−x}·sin³x`) with `E-INT-001`; only a single trig factor reached the tabular formula. The pre-normalisation tier now applies product-to-sum to every summand with two or more trig factors (merging equal harmonics, so `sin⁸` gives 5 terms) before integrating termwise, and the results are real and verified by differentiation. The benchmark repro `∫ x⁶·e^{2x}·sin(x) dx` (refused by the 3.11.0 wheel) is answered on `main` in about 4 ms (SymPy: ~4 s) and is now pinned by a test, with a randomised (hypothesis) derivative check over `deg P ≤ 8` and rational `a, b, c, d`.
- `compile_expr` (and `numpy_eval`, `numpy_eval_par`, `emit_c_expr`/`emit_c_vec`) returned `nan` with no error, and `eval_expr` raised E-EVAL-009, for real values whose closed form passes through complex numbers: the two-compartment inverse Laplace `L⁻¹{(s+k21)D/V1/(s²+(k10+k12+k21)s+k10k21)}` with undeclared rates (`cos(t·√ω²)` with `ω² < 0`; 3.117450651919716 by `expm`), the symbolic Cardano eigenvalues of a 3-DOF chain, and symbolic ZOH matrices. A point whose real evaluation gives NaN is now re-evaluated in complex arithmetic (principal branches, as `evaluate(mode="complex")`) with a running rounding-error bound, and the real part is returned when the imaginary part is zero within that bound; NaN / E-EVAL-009 now means the value is not real there (`log(−1)`, `√−2`, `asin 2`) or is undecidable in double precision. With `Domain.Positive` rates the same inverse Laplace returns the condition-free cosh/sinh form.
- Four paths ignored `ak.context(budget=...)`: `number_theory.discrete_log` was a linear sweep (`p = 2³¹−1` ran 55 s under a 2 s budget, `2¹²⁷−1` never finished), `PermutationGroup.order()` re-checked every Schreier generator on every revisit (~n⁶; `symmetric(100)` 74 s), `verified_sign` and the other validated-bounds searches ran on a worker thread that never saw the caller's budget (115 s on a 2-D Black–Scholes box), and `Lattice.leech().kissing_number()` ignored `wall_ms` (8 s). `discrete_log` is now Pohlig–Hellman with baby-step giant-step / Pollard rho (verified, smallest exponent, `E-NT-003`/`E-NT-004` refusals unchanged), Schreier–Sims checks only new Schreier generators, the validated worker re-enters the remaining budget, and lattice enumeration polls it; every trip raises `BudgetExceededError` (`E-BUDGET-*`) instead of running on or returning a partial or budget-caused `"undecided"`.
- `numpy_eval` in a build without a JIT backend took 2.4 s for a ten-operation expression over 10⁶ points, against 0.08 s for `sympy.lambdify`, on the 3.11.0 wheel (benchmark B2). The block interpreter (#509) already brings it to 0.05 s, but no test pinned that: the existing speed check is skipped without a JIT, and a JIT build never sends a large batch to the interpreter. `tests/test_numpy_eval_interpreter.py` now times interpreter batches against NumPy in every build (38× NumPy before, 0.75× now), and checks random expression trees through `numpy_eval` bit for bit against single-point calls and against NumPy within a forward-error bound.
- `GroebnerBasis.compute_f5` timed out (over 120 s) on cyclic-5, katsura-5 and every larger benchmark, where `compute` took a fraction of a second. It ordered signatures lexicographically whatever the polynomial order, applied neither the syzygy nor the rewrite criterion, and added every partially reduced remainder to the basis, so it reduced almost every S-pair. It is now a signature-based algorithm of the F5 family (incremental, position-over-term signatures in the polynomial order, regular reduction, Koszul and zero-reduction syzygy criterion, rewrite criterion): cyclic-6 grevlex in 0.07 s, katsura-8 in 8 s. Under `"lex"` it goes through grevlex and FGLM. The reduced basis is unchanged (tests compare it with Buchberger's term for term).
- `GroebnerBasis.compute(..., order="lex")` took 34 s on katsura-5 (over 120 s on katsura-6), although the grevlex basis it starts from takes milliseconds: FGLM computed every normal form by division from scratch and eliminated in rational arithmetic, where the lex coefficients reach thousands of bits. FGLM now runs modulo primes with multiplication matrices, is lifted by Chinese remaindering and rational reconstruction, and the lift is verified exactly against the grevlex basis before it is returned, with the exact algorithm as fallback: katsura-5 lex 0.05 s, katsura-6 0.5 s, katsura-7 14 s.
- The cross-CAS benchmark harness (`benchmarks/cas_comparison.py`) timed SymPy cache hits: after the warm-up call, `timeit.repeat` re-ran SymPy with its memo cache full. It now clears `sympy.core.cache` before every timed SymPy call (documented in `BENCHMARKS.md`). Two tasks compared different operations: `rational_simplify` timed building a `RationalFunction` from coefficients against `sympy.simplify` (now `RationalFunction.from_symbolic` against `sympy.cancel`), and `subresultant_chain` timed SymPy's educational `subresultants_qq_zz` module (now `sympy.subresultants`). New `gb_cyclic_*` / `gb_katsura_*` tasks time Gröbner bases under grevlex and lex. A task can list sizes a system is known not to finish (`skip_sizes`), and these are reported as skipped instead of stalling the run.

## 3.12.0 — 2026-10-02

3.12.0 is mostly a correctness and performance release. An audit of the
kernel and its FFI boundary, plus two rounds of Kani bounded model
checking, turned up wrong answers that no test had caught: a Laurent series
that dropped terms at a pole and still claimed `O(h)`, antiderivatives off by
a sign wherever the integrand is not real, `oo - oo` and `NaN - NaN`
simplified to `0`, `subs` capturing a bound variable, exact comparisons
decided in `f64`, printers that turned `10**20` into `0`, and polynomial
exponents that wrapped past `u32` and answered for a different polynomial.
Each is listed below with who it affects. Inputs that used to kill the
interpreter inside FLINT or GMP — a hostile pool file, a composite modulus,
a degree-`2³¹` polynomial, a 100 000-level nesting — now refuse with a
stable error code instead. The performance work made the hot walks linear on
shared expression DAGs and moved arithmetic into FLINT: `x^720 − 1` factors
in 7.7 µs instead of 4.77 s, an 8×8 symbolic polynomial-matrix inverse takes
39 ms instead of 7.6 s, katsura-6 goes from 4.2 s to 0.24 s, and the pool
stores a node in half the memory. New and experimental: linear algebra over
GF(q), permutation, matrix and finitely presented groups with exact character
tables, algebraic number fields, lattices, linear and stabilizer codes,
divisors and Riemann–Roch on hyperelliptic curves, and Riemann theta
functions as rigorous balls. Expressions can now be pickled. Building from
source now needs **FLINT ≥ 3.3**; the published wheels are built against
FLINT 3.6 with a single GMP.

### Silent errors fixed — do results you already computed need rechecking?

- **`series` dropped terms at a pole and labelled the remainder `O(h)`.**
  For a Laurent series it computed `order` coefficients past the pole and
  then wrote `O(h)`, a false claim whenever the pole order was at least
  `order`: `series(sin(x)**-4, x, 0, 4)` omitted the `11/45` constant term,
  `(x + x**2)**-3` at order 3 omitted `-10`. The working precision is now
  raised by the valuation shift, and `order` means what it means for
  `puiseux_series`: every term with exponent `< order`, remainder
  `O(h**order)`. Separately, `((x - 2)/x)**-1` expanded to a bare `O(x**4)`
  because `simplify` folded its singular-in-form coefficients
  (`(-2·0⁻¹)⁻¹ → 0`); such a coefficient is now kept unsimplified, recognised
  as indeterminate, and the expression is expanded as the quotient `x/(x−2)`.
  Checked against Mathematica `Series` over `f**-k` for eleven `f`,
  `k = 1..6`, orders 1–5 (audit A9).

  *Who is affected:* anyone who took a `series` (or anything built on
  `local_expansion`) of an expression with a pole at the expansion point where
  the pole order is at least `order`: the result was missing terms and its
  `O(h)` was false. Taylor series at regular points were not affected.

- **`series` dropped the terms of `x·tanh(x)⁻³` below order 1, and left
  `tanh(0)`, `atanh(0)` and `asinh(0)` in coefficients.** `simplify` does not
  fold those three heads at `0`, so the derivative route carried them along:
  `series(tanh(x), x, 0, 3)` printed `tanh(0) + (1 − tanh(0)²)·x + …`,
  `atanh(x)⁻¹`, `asinh(x)⁻³` and `log(1 + atanh x)⁻³` were refused
  (`E-SERIES-004`), and `x·tanh(x)⁻³` at order 1 came back as a bare `O(x)`
  where the series is `x⁻² + 1 + O(x)`. The power-series route above computes
  these from recurrences and returns rational literals (`x − x³/3 + 2x⁵/15`
  for `tanh x`); all checked against Mathematica.

  *Who is affected:* `series` of an expression with a `tanh`, `atanh` or `asinh`
  factor raised to a negative power; `tanh(0)`-style coefficients were correct
  but unsimplified, the dropped terms were not.

- **`integrate` answers that were wrong where the integrand is not real, and
  a pole hidden behind a non-real constant.** Every numeric gate sampled only
  where the integrand is a finite real, so the substitution routes'
  sign-losing rewrites (`(a³)^{1/2} ↦ (a^{1/2})³`) went unseen on the other
  half of the line: `∫ 3/2·tan²x(1+tan²x)/√(tan³x) dx` returned `(√tan x)³`,
  off by a sign wherever `tan x < 0`, and `∫(1/tan x)^{3/2}`, `∫√(tan³x)`
  likewise. The outermost `integrate` now also checks `d/dx F = f` at points
  where `f` is finite and non-real (principal branch), the generator
  substitution uses the same check to pick its sign-repaired candidate, and
  a definite integral whose integrand is non-real on part of the interval
  walks `F` on that branch for jumps: `∫_1^{5/2} cot^{3/2}` gave
  `0.108 + 2.668i` across `π/2` (the value is `0.108 − 0.446i`) and is now
  refused. `∫_{-1}^{2} (1/x + tanh(i)) dx` returned a finite value because
  the non-real constant turned every pole scan off; the scans now ignore
  summands and factors free of the variable (audit A10).

  *Who is affected:* indefinite integrals through the substitution routes of
  integrands with fractional powers of a function that changes sign (`tan`,
  `cot`, …), checked only on the half of the line where they are real; and
  definite integrals whose integrand contains a non-real constant.

- **`integrate` treated a `Piecewise` or `RootSum` in the variable as a
  constant.**
  The integrator's `is_free_of` looked only through `Add`/`Mul`/`Pow`/`Func`
  and called every other node free of the variable, so the constant rules
  pulled a `var`-dependent `Piecewise` or `RootSum` out of the integral:
  `∫ y·Piecewise((x>0, x), 0) dx` returned `x·y·Piecewise(…)` and
  `∫ sin(Piecewise((x>0, x), 0)) dx` returned `x·sin(Piecewise(…))` — both
  wrong. It, the Risch/transform `is_free_of_var`, and the `depends_on`
  checks in `limit`, the Puiseux and asymptotic expanders and summation now
  share one visited-set walker that descends into every node kind.

  *Who is affected:* `integrate` of any integrand containing a `Piecewise` or a
  `RootSum` that depends on the integration variable.

- **Three integrator helpers truncated big integer exponents instead of
  using them exactly.** `numer_denom` in the Risch tower integrator (whose
  residue criterion *certifies* NonElementary) read `x^k` through
  `to_i64().unwrap_or(0)` and then negated into an `i32`, so `x^-(2^32+1)`
  split as `1 / x` and an exponent below `i64::MIN` stayed a negative power in
  the "numerator"; the radical substitution's `split_num_den` sent
  `x^k` with `k < i32::MIN` to the denominator as `x^0 = 1` (the factor
  dropped) and overflowed on `i32::MIN`; and `collect_radical_powers` mapped
  `a^(m/n)` to `u^m` with `m` cut to its low 32 bits. All three now negate /
  multiply the `rug::Integer` exactly. The rest of `integrate/` was swept for
  the same `to_*().unwrap_or(…)` pattern: the three resonance-search bounds
  fall back to `i64::MAX`, which the next line declines, so they were
  already safe; the algebraic integrator's extension-degree refusal now
  reports a huge degree rather than `0`.

  *Who is affected:* only integrands with an exponent past `i32`/`i64`; a
  NonElementary verdict on such an integrand may have been wrong.

- **`simplify` folded indeterminate forms to numbers: `oo - oo → 0`,
  `oo * 0 → 0`, `oo / oo → 1`, and for IEEE floats `NaN - NaN → 0`,
  `NaN * 0 → 0`, `inf * 0 → 0`, `inf - inf → 0`, `x*inf - x*inf → 0`.**
  `oo` is a positive symbol and float literals are atoms, so the field
  identities `x − x = 0`, `0·x = 0` and `x/x = 1` fired on them. Collecting
  like terms and like factors, `0·…` folding, and the e-graph and
  assumption-aware `x·x⁻¹ → 1` rewrites now leave a term alone when it
  contains `∞` or a non-finite float and the merge would be indeterminate
  (coefficients or exponents of mixed sign, or a zero factor): the result
  stays unevaluated. Same-sign merges (`oo + oo → 2·oo`, `oo·oo → oo²`) and
  every rule on ordinary symbols are unchanged.

  *Who is affected:* any expression mixing `oo` (or IEEE `inf`/`NaN` float
  literals) with the cancellations above; `simplify` returned a finite number
  for an undefined expression. See *Behaviour changes*.

- **One value had two nodes, and floats did not print back as floats.**
  `rational(4, 2)` and `integer(2)` were different expressions (so
  `subs(x + rational(2, 1), {2: y})` missed), `pool.add([x])`/`pool.mul([x])`
  were not `x`, `pool.add([])`/`pool.mul([])` printed `()`, and `-0.0` was kept
  as whichever zero was interned first. `ExprPool::intern` now canonicalises:
  a denominator-1 `Rational` is the `Integer`, a one-argument `Add`/`Mul` is
  its argument, the empty sum/product is `0`/`1`, a float zero or NaN is stored
  with a positive sign. Pool files are loaded through the same path, with child
  references remapped, so a non-canonical node saved by an older build no
  longer duplicates (or shifts) the nodes after it; a child reference that is
  not to an earlier node is refused. `Float(0.0)` printed `0`, which re-parsed
  as the integer `0`; it now prints `0.0`. Both parsers read a literal of more
  than 17 significant digits at a precision that keeps them, instead of
  cutting a printed 200-bit float to an `f64`.

  *Who is affected:* `subs` and pattern matching on an expression that contained
  a denominator-1 rational, and anyone who round-tripped a printed float through
  `parse` (`0.0` came back as the integer `0`; a high-precision float came back
  at 53 bits).

- **`subs` captured variables under a binder, rewrote bound variables, and
  skipped `RootSum`.** `subs(∀y. x + y > 0, {x: y})` gave `∀y. y + y > 0`; the
  binder is now alpha-renamed to a fresh `y_1` (`∀y_1. y + y_1 > 0`) whenever a
  substituted value mentions the bound variable, for `Forall`, `Exists` and
  `RootSum` — the kernel's only binders. A compound key that mentions the bound
  variable (`subs(∃y. y² > 1, {y²: 0})`) names the outer variable and no longer
  applies inside the binder. `subs` now descends into a `RootSum`'s polynomial
  and summand, with its root variable bound in both, so substituting a
  parameter into an antiderivative such as `∫ dx/(x³+x+1)` no longer returns it
  unchanged (and unevaluable).

  *Who is affected:* `subs` on a `Forall`/`Exists` whose replacement mentions
  the bound variable, and `subs` into a `RootSum` (for example a parameter of a
  rational antiderivative), which was silently a no-op.

- **Pattern matching treated every integer past `i64` as the same number.**
  `match_pattern(X·10²⁰, X·10²¹)` matched, and a rule `f(2⁶⁴) → 0` rewrote
  `f(2⁷⁰)`, because both the matcher and `PatternRule` compared integer
  literals through `to_i64()` with a shared fallback value. Numeric literals
  now match by node identity, which is exact because the pool hash-conses them.

  *Who is affected:* `match_pattern` and `PatternRule`s with an integer literal
  outside `i64` on either side.

- **Expressions from different pools were silently mixed.** An `ExprId` only
  means something inside the pool that interned it, but most entry points read
  every argument's id against the first argument's pool: `diff(x*y, a_other)`
  differentiated by `y`, `integrate(x, a_other)` gave `x²/2`,
  `eval_expr(x, {a_other: 2})` gave `2.0`, `x.pow_expr(y_other)` built `x^x`,
  and `pool.func`/`pool.forall`/`pool.gt`/… accepted foreign ids. Every Python
  entry point that takes more than one pool-bound argument (expressions,
  lists and dicts of them, `DerivedResult`s, rules, matrices, distributions,
  ODE/DAE systems) now raises `PoolError` (`E-POOL-001`, a `ValueError`)
  naming the offending argument. A `CompileCache` no longer returns a function
  compiled from one pool for another pool's expression that shares its ids;
  it raises instead (`clear()` releases it).

  *Who is affected:* any program that uses more than one `ExprPool`. Separately,
  `Expr.__eq__`/`__hash__` compared the id alone, so expressions from two pools
  with the same id compared equal and collided as dict keys (fixed in the
  Python-boundary entry under *Performance*).

- **Comparisons of exact numbers were decided in `f64`.** `subs` (and
  everything that folds a constant predicate, including `Piecewise` branch
  selection and the JIT's constant conditions) rounded both sides to a double:
  `Eq(x, 10**30)` at `x = 10**30 + 1` folded to `True`, `x < 10**30 + 1` at
  `x = 10**30` to `False`, `Ne(3333333333333333/10**16, 1/3)` to `False`,
  `Eq(x, 1/10**400)` at `0` to `True`, and `Piecewise((1, x > 2**53))` took its
  default at `2**53 + 1`. Integers, rationals and floats are now compared
  exactly; a comparison between closed constants (`√2 > 1`, `π < 355/113`) is
  decided by rigorous ball arithmetic and left unevaluated when the enclosures
  overlap, never guessed. The ball constructors behind that also enclosed
  inexactly: an integer or float wider than the working precision was rounded
  with radius `0`, and a float was squeezed through `f64` first.

  *Who is affected:* `subs`, `Piecewise` branch selection and JIT constant
  conditions on numbers that differ beyond 53 bits, or are outside the `f64`
  range.

- **The sign of a float past the `f64` exponent range was read as zero.**
  `assumed_sign` reported `1e-400` as `Zero`, and the `sqrt`/`log` realness
  checks in `simplify` treated `-1e-400` as non-negative, because both went
  through `to_f64`. They now use the sign of the arbitrary-precision value.

  *Who is affected:* only floats below about `1e-308` in magnitude.

- **`latex()` and `unicode_str()` dropped or corrupted integers past `i64`.**
  Coefficients, rationals and exponents were read through
  `to_i64().unwrap_or(0/1)` and multiplied in a wrapping `i64`, so
  `latex(x + 10**20)` printed `x + 0`, `10**30·x` printed `x`, `x/2**64`
  printed `x`, `unicode_str(1/21!)` printed `1/1` (the `x²¹` coefficient of the
  `exp` series printed as `1`), `10**30/7` printed `0/7`, `x**(1/10**20)`
  printed `x^(1/1)`, and `-2**63·x` printed `--9223372036854775808·x`. They now
  print the exact value. The Rust parser (`alkahest_cas::parse`) also rejected
  integer literals past `i64` with "integer literal out of range", so a printed
  large coefficient did not read back; it now parses them exactly.

  *Who is affected:* any LaTeX or Unicode rendering — including in derivation
  logs and reports — of a number outside `i64`; the expression itself was right,
  its printed form was not.

- **`to_stablehlo(x**n)` lost the sign for an odd `n` past `2^53`.** The
  exponent is emitted as an `f64`, and every double that large is even, so the
  module computed `(-1)**(2**63 + 1)` as `+1`. An odd exponent `f64` cannot
  hold now lowers to `|x|**n` negated where `x < 0`.

  *Who is affected:* StableHLO exports of `x**n` with an odd `n > 2^53`
  evaluated at negative `x`.

- **Polynomial exponents past `u32` wrapped silently, returning answers for a
  different polynomial.** The sparse polynomial types key terms by `u32`
  exponents and multiplied monomials with a plain `+`, so in a release build
  `x^(2^31)·x^(2^31)` became `x^0 = 1`: `MultiPoly.from_symbolic` returned `1`,
  `total_degree(x^(2^31)·y^(2^31))` returned `0`, `solve([x^(2^32) − 2, y − x])`
  reported no solutions, `factor_z(x^(2^32) − y²)` factored `1 − y²`,
  `real_roots(x^(2^32) − 4)` found none, `horner(x^(2^32) + x)` gave `1 + x`
  and `poly_normal(x^(2^32)·y − y)` gave `0`. Every exponent and every
  monomial's total degree is now checked where it is formed (`MultiPoly`,
  `UniPoly`, the Gröbner, rational-function and `solve` conversions), and one
  that does not fit is refused with `E-POLY-004` (or `E-SOLVE-001` from the
  solver) instead of wrapped. The infallible Rust operators (`MultiPoly * …`,
  `GbPoly::mul`, `FlintMPoly::terms`, the Gröbner monomial arithmetic) panic
  rather than wrap if they are ever handed such a value; `MultiPoly::checked_mul`
  is new for callers that want the error, and the Python `MultiPoly * MultiPoly`
  uses it (it used to wrap too).

  *Who is affected:* polynomial routes given an exponent of `2^31` or more (or a
  monomial whose total degree reaches it), in release builds.

- **`resultant` truncated result exponents to 32 bits.** `res(x² − y^N, x − y^N, x)`
  for `N = 3·10⁹` came back as `−y^3000000000 + y^1705032704` (`6·10⁹ mod 2^32`).
  The result is now read from FLINT with 64-bit exponents and is exact:
  `y^6000000000 − y^3000000000`.

  *Who is affected:* resultants whose result has an exponent of `2^32` or more.

- **Exponents truncated or wrapped in a few more places of the same kind:**
  the Risch rational and exponential conversions (`n as u32`:
  `residue(x^−(2^32+1), x, 0)` answered `1`, and `c^(−2^63)` read as `1`), the
  algebraic `sqrt(P)^n` decomposition (`sqrt(P)^(2^32+2)` read as `P`), the
  mixed-volume path choice of `solve_numerical` (exponents ≥ 2^31 cast to
  negative `i32`), a sparse-interpolation discrete log above 2^32, and the
  parametric Gröbner conversion (`x^(2^32)` read as `1`, and one squaring too
  many that overflowed on `x^(2^31)`). These now decline or refuse. `cancel`
  and `together` raise a power by repeated squaring instead of `|n|` successive
  products (a hang for `x^(2^40)`), and `solve_transcendental` bounds a
  constant base's exponent likewise. The sum-of-squares `RatPoly` conversion
  (`sos_decompose` and friends) multiplied exponents with a plain `+` too
  (`x^(2^31−1)·x^(2^31−1)·x²` read as `1`) and raised powers by `n` successive
  products; it now refuses with `E-POLY-004` and squares.

  *Who is affected:* inputs with exponents past `u32`/`i32` reaching those
  routes.

- **Machine-word overflows that returned wrong answers, found in a second
  Kani round** (each has a regression test next to its fix):
  - Risch exponential case: `is_perfect_mth_power` compared a wrapped
    `k.pow(m)`, so in release `8922003266371364727 ≡ 7^23 (mod 2^64)` was
    taken for a perfect 23rd power (a debug build panicked). Now
    `checked_pow`; `is_perfect_square` likewise no longer overflows near
    `i64::MAX`.
  - Three private `lcm`s wrapped their product and slipped under a size cap:
    radical substitution (`lcm(3, 6148914691236517207)` came out `5`),
    Puiseux limits (`lcm_small(2, 2^31 + 1)` came out `2`), and Trager's
    torsion order (`lcm_u32(65536, 65537)` came out `65536`, reported as
    `Principal`; now `NotDecided`).
  - Sparse interpolation (`poly::interp`): `add_mod`/`sub_mod` wrapped for a
    prime above `2^63`, which the public entry points accept.
  - Algebraic-integral parametrisation kept the low 32 bits of an integer
    exponent (`to_i64()? as i32`): `(…)^(2^32 + 1)` was rewritten as `(…)^1`,
    and `(x^3)^(2^30)` overflowed an `i32` product. Exponents stay exact.
  - The FLINT factor containers' `base_at`/`exp_at`/`poly_at` bounds check was
    a `debug_assert!` in a safe `pub fn`: an index past `len()` read out of
    bounds (UB) in release. Now an `assert!`.
  - Four private `i64` gcds (by-parts, algebraic RDE, `find_order`,
    q-Zeilberger terms) called `.abs()`, which panics on `i64::MIN` in debug
    and stays negative in release; they are one `modular::gcd_i64` now.
  - Trial-division loops formed `d * d` (or `d⁴`) before the bound check and
    overflowed for a large prime `n` (`elliptic_output`'s squarefree and
    quartic tests, `character::dixon`, `poly::interp::prime_factors`).

  *Who is affected:* inputs near the machine-word limits listed, in release
  builds (a debug build mostly panicked instead).

- **A compiled function of no inputs batched to zeros: `compile(5, [])`
  gave `[0, 0, 0]` from `call_batch` while `call([])` gave 5.** `call_batch`
  returned early when `n_inputs == 0`, leaving the caller's zero-filled
  buffer as the answer (`CompiledFn.call_batch_raw([], 0, 3)` and
  `call_batch_buffer` in Python). Every tier now fills the batch with the
  constant.

  *Who is affected:* batch evaluation of a constant compiled function.

- **`factor_univariate_mod_p` killed the interpreter for a composite
  modulus.** `factor_univariate_mod_p([6, 5, 1], 15)` (and moduli 4, 9, 12,
  21, …) reached FLINT's `nmod_poly_factor`, which aborted with "Cannot invert
  modulo 3*5"; `[1, 0, 1]` mod 15 returned a meaningless "factorisation". The
  modulus must now be prime (`E-POLY-009`).

  *Who is affected:* callers who passed a composite modulus (for which FLINT
  sometimes returned rather than aborting).

- **`factor_univariate_mod_p` dropped the unit.** `[5]` mod 7 factored as the
  empty product and `[0, 2]` (`2x`) as `x`. The factors are still monic; the
  new `UniPolyFactorModP.unit` (Rust: `factor_univariate_mod_p_with_unit`) is
  the leading coefficient that restores the input. A polynomial that is zero
  mod `p` now raises `E-POLY-008`, as over ℤ, instead of returning `[]`.

  *Who is affected:* anyone who multiplied the factors back together and
  expected the input, for a non-monic polynomial.

- **`sum_of_squares(k, n)` aborted or truncated for large `n`.** For `k ≥ 6`
  FLINT expands a series of length `n + 1` and aborts once `n` passes a
  machine word; for `k = 3, 5` it silently used `n mod 2^64`. Those paths now
  refuse `n` above 10^5 (`k ≥ 6`) and 10^12 (`k = 3, 5`) with `E-NT-006`; the
  closed forms for `k = 1, 2, 4` still take any `n`.

  *Who is affected:* `sum_of_squares(3, n)` and `sum_of_squares(5, n)` with
  `n ≥ 2^64`.

- **Coding-theory bounds truncated or killed the interpreter for huge
  lengths.** `singleton_bound` and `hamming_bound` cast the exponent to `u32`,
  so `singleton_bound(2**32 + 5, 1, 2)` returned `2**5`, and a bound too large
  to hold reached GMP, which raised `SIGFPE` or aborted; they now refuse with
  `BudgetExceededError` (`E-CODE-005` from Rust). `LinearCode.hamming` over
  GF(2³² − 5) enumerated the whole field (~100 GB) before its size check and
  aborted; the field order is now checked first (`E-CODE-004`).

  *Who is affected:* `singleton_bound` / `hamming_bound` with a length or
  exponent past `u32`.

- **`nt.discrete_log` missed answers for negative inputs.**
  `discrete_log(2, -1, 5)` reported no solution although `2² ≡ −1 (mod 5)`:
  rug's `%` truncates, so a negative residue or base was never normalised.
  `nthroot_mod` had the same reduction. Also `discrete_log(1, 0, p)` now
  returns `0` (`0⁰ = 1`) instead of no solution.

  *Who is affected:* `discrete_log` / `nthroot_mod` with a negative base or
  residue (a false "no solution").

- **`ModularValue::sub` overflowed for a modulus above 2^63.** It formed
  `value + modulus` in `u64`, which panics in a debug build and, in release,
  wraps and returns a wrong residue with no error — e.g. modulo the largest
  64-bit prime `2^64 − 59`, `(m−1) − 1` came out as `m − 61`. It now works in
  `u128` like `add` already did. Rust API only (`ModularValue` has no Python
  binding) and no in-crate caller uses a modulus that large. Found by Kani.

  *Who is affected:* Rust callers of `ModularValue` with a modulus above `2^63`.

- **`alkahest.parse` let non-`ParseError` exceptions escape, and read
  `1e999999` as infinity.** Deep nesting (`((…x…))`, `x^x^…`, `----x`,
  `sin(sin(…))`) raised `RecursionError`; a 100 000-digit integer raised
  Python's int-string-limit `ValueError`; `2/0` raised `ZeroDivisionError`;
  `1e999999` parsed silently as `inf` and `1e-999999` as `0`. The Python
  parser is now a trampoline over generator productions — nesting costs list
  entries, not interpreter frames — with the Rust parser's 2048-level limit
  (`ParseError` `E-PARSE-004`, the `E-DEPTH-001` ceiling); integer literals go
  to the kernel as digits (exact at any length); division by a literal zero
  is `E-PARSE-002` with the `/`'s span (still a `ZeroDivisionError` too, for
  existing handlers); and a float literal past `f64`'s
  exponent range is read at 53 bits through MPFR (in both parsers), or
  refused as out of range (`E-PARSE-001`) past MPFR's — never `inf` or `0`.
  `ParseError` takes an optional `code` (audit D). Out-of-range integer
  arguments elsewhere now raise the error their neighbours do instead of
  PyO3's `OverflowError` / a misleading `TypeError`: `interval_eval(prec=2**40)`
  (`ValueError`, as for `2**31`), `Matrix([[]])` (`ValueError`, no columns),
  `Matrix.get(-1, 0)` (`IndexError`, as for `get(5, 0)`), `binomial_mod` with a
  negative or oversized argument (`HolonomicError` `E-HOLO-004` / `E-HOLO-006`),
  and `EgraphConfig(-1)` (`ValueError`).

  *Who is affected:* parsing a float literal with an exponent past `f64`'s
  range, which became `inf` or `0`; the other inputs raised the wrong exception
  rather than returning a wrong value.

### Behaviour changes to plan for

- **A Laurent series now ends in `O(h^order)`, not `O(h)`.** `series` at a
  pole returns every term with exponent `< order`, matching `puiseux_series`;
  it used to compute `order` coefficients past the pole and then label the
  remainder `O(h)`. A caller that expected `order` *terms* from a series with
  a pole gets fewer, and the remainder exponent changes (see *Silent errors*).

- **`diff` of a compact power stays factored.** `d/dx (x+1)^800` is
  `800·(x+1)^799`, not an 800-term expansion: the dense polynomial fast path
  now runs once at the root, and only when the expanded result is at most
  about twice the input's size. Code that relied on `diff` returning an
  expanded polynomial should call `simplify_expanded` (see *Performance*).

- **Factor lists come in a canonical order, the same on every FLINT
  version.** `UniPoly.factor_z()`, `MultiPoly.factor_z()`,
  `factor_univariate_mod_p` and the internal factorisations behind `apart`,
  rational integration, residues, Σ/Π, eigenvalues, primary decomposition and
  the parametric Gröbner code used to list factors in whatever order FLINT's
  recombination produced them — for `fmpz_poly_factor`, the row order of an
  LLL-reduced lattice, which differs between FLINT 3.5 and 3.6 (`x^156 − 1`,
  `x^168 − 1`, `x^240 − 1`, `x^300 − 1` all came out in different orders). The
  factors, multiplicities and unit are unchanged; only their order is now
  fixed: ascending degree (total degree for several variables), then the
  coefficients compared as signed integers from the leading term down (over
  descending-lex monomials for several variables, residues mod `p` over 𝔽ₚ),
  then multiplicity. `x^12 − 1` lists `x − 1, x + 1, x² − x + 1, x² + 1,
  x² + x + 1, x⁴ − x² + 1`, as SymPy's `factor_list` does. Code that indexed
  into `factor_list()` positionally may see a different factor at a given
  index. `factorint` lists its primes in ascending order.

- **`∞` and `NaN` indeterminate forms stay unevaluated.** `oo - oo`,
  `oo * 0`, `oo / oo` and their float counterparts (`NaN - NaN`, `inf * 0`, …)
  no longer simplify to a number. Same-sign merges (`oo + oo → 2·oo`) and every
  rule on ordinary symbols are unchanged.

- **Canonical forms at intern time.** `rational(n, 1)` is the `Integer` `n`;
  a one-argument `Add`/`Mul` is its argument; the empty sum and product are `0`
  and `1`; a float zero or NaN is stored with a positive sign; and
  `Float(0.0)` prints `0.0` (it printed `0`). A pool file saved by an older
  build is canonicalised on load. Code that inspected `node()` for a
  `Rational` with denominator 1, or a singleton `Add`, sees the simpler node.

- **A built-in function at the wrong number of arguments is refused.**
  `pool.func("sqrt", [])` raises `PoolError` `E-POOL-002`, and `parse("sin()")`
  raises `ParseError` `E-PARSE-002`; both used to build a node that panicked in
  every consumer. User-defined function names still take any number of
  arguments. Rust: `ExprPool::func` stays unchecked; `ExprPool::try_func` and
  `kernel::known_func_arity` are new.

- **Arguments from two different pools are refused.** Every Python entry
  point that takes more than one pool-bound argument raises `PoolError`
  `E-POOL-001` (a `ValueError`) naming the argument, and `Expr.__eq__` /
  `__hash__` compare the pool as well as the id, so expressions from two pools
  are never equal. A `CompileCache` used with a second pool raises; `clear()`
  releases it.

- **`subs` alpha-renames binders.** When a substituted value mentions a
  variable bound by `Forall`, `Exists` or `RootSum`, the binder is renamed to a
  fresh symbol (`∀y. x + y > 0` with `x ↦ y` is `∀y_1. y + y_1 > 0`), and `subs`
  now descends into a `RootSum`. Code that compared such results against a
  hard-coded bound-variable name will see `y_1`, `y_2`, …

- **`match_pattern` returns one match per distinct shared node.**
  Expressions are hash-consed DAGs, and a shared sub-expression is now one match
  site, in pre-order of first occurrence; it used to be reported once per path
  (Chebyshev T₂₄: 75 024 matches, now 23).

- **Every malformed input to `parse` raises `ParseError`, with a code.**
  `E-PARSE-001` lexical (including a float literal past MPFR's exponent range,
  which used to become `inf` or `0`), `E-PARSE-002` syntactic (including a
  wrong-arity built-in and division by a literal zero — the latter still also a
  `ZeroDivisionError`), `E-PARSE-003` unknown function, and `E-PARSE-004` for
  nesting past 2048 levels, which used to raise `RecursionError`. `ParseError`
  takes an optional `code`. Integer literals are exact at any length. Some
  out-of-range integer arguments elsewhere raise `ValueError`/`IndexError`
  instead of PyO3's `OverflowError` or a `TypeError` (see *Fixed*).

- **Compiling an expression with an unbound free symbol is refused.**
  `compile_expr(x + y, [x])` (and `compile`, `compile_with`,
  `compile_jit_only`, `CompileCache`) raises `JitError` `E-JIT-005` naming the
  unbound symbols; it used to compile and return `NaN` at every point. `π`
  needs no binding. Rust: `JitError::UnsupportedNode` with
  `take_unbound_symbols()`, or `check_inputs_bind` beforehand.

- **Derivation logs record different steps in two places.**
  `simplify_expanded` logs one `expand_polynomial` step per polynomial part it
  expands in FLINT, instead of the `expand_mul` / `expand_pow` / `collect_*`
  steps that built it; and `diff` logs an inner polynomial (the `x²` in
  `sin(x²)`, a monomial `x³`) as `power_rule` rather than
  `diff_univariate_poly`. The resulting expressions are unchanged.

- **New refusals where the process used to die or hang.** Inputs that
  reached a FLINT/GMP abort, an unbounded allocation or an unbudgeted loop now
  raise: `BudgetExceededError` (new `E-BUDGET-006` for a single result larger
  than memory or GMP's limit, with no budget active), `E-IO-004`/`E-IO-009` for
  corrupt pool files, `E-LIMIT-005` for a `limit` of an expression with an
  undefined constant such as `0⁻¹`, `E-RSOLVE-004` for a recurrence order above
  4096 or a shift past `i64`, `E-POLY-004` for an exponent past `u32` or a
  power that cannot fit, `E-POLY-009` for a composite modulus in
  `factor_univariate_mod_p` and `E-POLY-008` for a polynomial that is zero mod
  `p`, `E-NT-006` for oversized number-theory arguments, and
  `DepthLimitError` (`E-DEPTH-001`) on deep nesting in dozens of entry points
  that used to segfault. Every one is listed under *Fixed*. `factorint` under a
  wall-clock budget now honours it.

- **`import alkahest` no longer imports jax.** `to_jax` resolves lazily on
  first use. Code that relied on `import alkahest` having imported jax as a
  side effect must import it itself.

- **Building from source needs FLINT ≥ 3.3** (≥ 3.4 for genus-`g` Riemann
  theta; on 3.3 the theta backend is stubbed and reports `E-THETA-001`).
  `build.rs` reads the FLINT version and stops with a message saying so;
  Ubuntu 24.04's `libflint-dev` (3.0.1) and Debian 12's (2.9) are too old. The
  new **`system-gmp`** Cargo feature links rug against the system GMP/MPFR that
  FLINT uses (GMP ≥ 6.3, MPFR ≥ 4.2); it is **opt-in for source builds**, so
  their default is unchanged. **Every published wheel** is built against FLINT
  3.6.0 with `system-gmp`, so it has one GMP per process and
  `Budget(max_bytes=...)` counts FLINT's bignums. See *Build and packaging*.

### Performance

Headline numbers, before → after, each measured on one machine on a release
build (details and the comparisons with SymPy and Mathematica are in the
entries below): `factor_z(x^720 − 1)` 4.77 s → 7.7 µs; the symbolic inverse of
an 8×8 polynomial matrix 7.6 s → 39 ms; katsura-6 Gröbner basis 4.2 s →
0.24 s; `Product[x+i y+z+i, {i,0,19}]` expanded 194 → 6.2 ms;
`series(sin(tan x) − tan(sin x))` at order 15 12.3 → 0.24 ms; `diff` of the
iterated `e ← e·e + 1` at k = 12 1.4 s → 0.24 ms; `simplify_egraph` at depth
30 out of reach → ~2–3 ms; `evaluate` of Chebyshev `T_28` 238 ms → ~20 µs;
`pool.integer` of a 10⁶-digit int 10.9 s → 4 ms; resident memory per pool
node 225 → 114 bytes. Outputs are unchanged unless an entry says otherwise.

- **`x^n ± 1` factors through cyclotomic polynomials instead of van Hoeij.**
  FLINT's `fmpz_poly_factor` reached the factors of `x^n − 1` by Zassenhaus /
  van Hoeij recombination and spent nearly all of its time in LLL:
  `UniPoly.factor_z()` took 40 ms on `x^120 − 1` (SymPy 12 ms, Mathematica
  0.1 ms) and 5 s on `x^720 − 1`. A binomial `a·x^(k+n) + b·x^k` whose
  primitive part is `u^n·x^n ± v^n` (in particular `x^n ± 1`) is now factored
  directly as `∏ Φ_d(u·x, v)` over `d | n` (or `d | 2n, d ∤ n`) with
  `fmpz_poly_cyclotomic`, giving the same factors and unit — tested against
  FLINT for every `n ≤ 300` with both signs and for scaled, shifted and
  non-primitive binomials. Factors past the cyclotomic degree cap (#414), or
  whose coefficients would not fit the memory budget, still go to FLINT.
  `factor_z` on `x^n − 1`, before → after (SymPy 1.14 / Mathematica):
  `n = 120` 37.9 ms → 3.0 µs (10.0 ms / 0.105 ms); `n = 360` 915 ms →
  5.3 µs (75 ms / 0.18 ms); `n = 720` 4.77 s → 7.7 µs (254 ms / 0.27 ms);
  `n = 1001` 167 ms → 7.8 µs (183 ms / 0.41 ms).
- **The symbolic inverse of a polynomial matrix is computed by fraction-free
  elimination.** `Matrix::inverse` on a matrix with symbolic entries needs
  `det(A)` and all `n²` first minors in expanded form; it built each as a
  memoised cofactor expansion (`O(n·2ⁿ)` nested sub-determinants) and then
  had the simplifier expand it. When every entry is a polynomial with
  rational coefficients in commutative symbols (and `n ≥ 4`), one
  fraction-free Gauss–Jordan elimination of `[A | I]` over `ℤ[x₁,…,x_k]`
  (FLINT `fmpz_mpoly`, exact divisions, rows scaled by the lcm of their
  denominators) now yields the determinant and the whole adjugate in `O(n³)`
  polynomial operations. Measured on one machine (release build, the
  benchmark matrix `x + i` / `x^|i−j| + (i+1)·y`): 6×6 121 → 9 ms, 7×7
  868 → 20 ms, 8×8 7.6 s → 39 ms; a dense random 8×8 in `x, y, z`
  4.5 s → 0.35 s. Each entry is the same `ExprId` the cofactor route returns
  (differential tests against it, kept as the reference). Inputs where that
  route would stop short of a full expansion — a power `ExpandPow` declines
  to distribute — keep the cofactor route, as do non-polynomial entries.
  `Matrix::det` is unchanged: it returns the unexpanded cofactor expression.
- **Symbolic determinants and inverses no longer take factorial time.**
  `Matrix::det` on a matrix with symbolic entries expanded cofactors along the
  first row recursively, re-deriving every sub-minor once per path that
  reached it — `O(n!)` calls. The expansion is now memoised on the
  `(rows, columns)` bit masks of each sub-minor, so each of the `O(2ⁿ)`
  distinct sub-determinants is computed once, by exactly the step the plain
  recursion takes (numeric Bareiss for an all-numeric block, `ad − bc` for a
  2×2, first-row expansion otherwise), and the hash-consed result is the same
  `ExprId`. `Matrix::inverse` shares one memo across all `n²` cofactors of the
  adjugate. Measured on one machine (release wheel, a dense matrix of
  polynomials in `x`, `y`): 7×7 42 → 11 ms, 8×8 336 → 74 ms.
  Output is unchanged (differential tests against the unmemoised expansion).
- **`simplify_expanded` expands polynomials in one sparse product.**
  Expanding `∏(x + i·y + z + i)` by term rewriting distributed one sum at a
  time, interned every intermediate product and collected like terms over
  many passes. The polynomial parts of the input — products and powers of
  sums over symbols with integer or rational coefficients — are now
  converted to sparse polynomials and multiplied with FLINT
  (`fmpz_mpoly`), and the rule engine runs on the result. Only parts the
  rules are certain to expand completely are taken (not a power past
  `ExpandPow`'s bound, `(x·y)ⁿ`, `(x/2)ⁿ`, `(−x)^odd`, a negative or symbolic
  exponent, five or more copies of one sum in a product, …), so the value is
  the `ExprId` the rules alone produce, pinned by a differential proptest
  against the old path. Products and powers are pre-flighted against memory
  and the active budget before FLINT allocates; a refusal leaves the input
  to the rules as before. The derivation log records one `expand_polynomial`
  step per expanded part instead of the `expand_mul` / `expand_pow` /
  `collect_*` steps that built it. Measured (release wheel, one machine):
  `Product[x+i y+z+i, {i,0,19}]` 194 → 6.2 ms (Mathematica 5.0 ms, SymPy
  5.5 s), the same with 12 factors 21 → 1.2 ms (Mathematica 1.1 ms),
  `(x+y+z+1)^5` 0.56 → 0.084 ms, `(x+1)(x+2)` 9.5 → 5.8 µs; an expression
  with nothing to distribute pays one structural walk (`x²+2x+1` 2.2 →
  2.5 µs).
- **`series` uses truncated power-series arithmetic when every coefficient
  is rational.** Coefficients came from `order` rounds of differentiate,
  substitute and simplify, whose derivative trees grow with the order —
  geometrically for a composition such as `sin(tan x)`. Expressions built
  from `+ − × ÷`, integer and rational powers, `exp`, `log`, `sin`, `cos`,
  `tan`, `sinh`, `cosh`, `tanh`, `atan`, `asin`, `atanh`, `asinh` and `sqrt`,
  wherever no irrational constant appears, are now expanded once per
  subterm as exact rational vectors: truncated convolution, the reciprocal
  recurrence, J. C. P. Miller's power recurrence, and the ODE recurrences
  for the heads, with the working precision raised automatically past
  cancellations and poles. Everything else — a free parameter, `sin(1 + h)`,
  a branch point — takes the old route unchanged. The same `local_expansion`
  serves `limit`, `asymptotic_expand`, `puiseux_series` and the FPS code.
  Release wheel, best of N: `sin(tan x) − tan(sin x)` at order 15
  12.3 → 0.24 ms (Mathematica 14: 2.0 ms), `exp(sin x)` at order 20
  4.5 → 0.058 ms (0.52 ms), `1/cos x` at 20 1.42 → 0.062 ms (0.56 ms),
  `log(1+x)/(1−x)` at 30 4.7 → 0.18 ms (0.52 ms), `sin x` at 12
  0.062 → 0.016 ms. Differential tests run the old route in the same pool:
  the 330-case f⁻ᵏ grid from #435 and the benchmark shapes give the same
  `ExprId`. Over 9 000 random compositions the only differences are
  coefficients the old route left as unevaluated constants such as `tanh(0)`
  (numerically identical, now rational literals) and 12 expansions it
  refused or got wrong (see Fixed), which match Mathematica `Series`.
- **Gröbner reduction runs in place, and Buchberger reduces fraction-free.**
  The division algorithm rebuilt the whole dividend on every step
  (`p.sub(..)` via `add(neg(..))`), cloned it again to drop the leading term,
  rescanned it for that leading term and every divisor for theirs, and
  `interreduce` cloned the basis once per element. The dividend now lives in a
  map keyed by an order-preserving encoding of its monomials (leading term =
  last entry) and is updated in place; divisors' leading data is extracted
  once, incrementally as the basis grows; `interreduce` skips by index. Inside
  Buchberger and `interreduce`, where every remainder is made monic anyway,
  reduction runs over ℤ on primitive integer divisors with periodic content
  removal instead of paying `mpq`'s gcd canonicalisation on every operation.
  Divisor choices are unchanged, so the bases are **identical, term for term
  and in order** — checked against the previous implementation (kept as a
  test oracle) on cyclic-3/4/5, katsura-2…5 and proptest-generated systems.
  GRevLex, single core: cyclic-4 0.54 → 0.16 ms, cyclic-5 47 → 5.3 ms,
  katsura-4 12.7 → 2.2 ms, katsura-5 219 → 19 ms, katsura-6 4.2 s → 0.24 s.
  `reduce`, FGLM's normal forms and `solve` on polynomial systems use the same
  engine (the exact rational variant where the remainder itself is returned).
- **`diff`, `subs`, `match_pattern` and the free-of-variable checks are linear
  on shared expressions — and `integrate` no longer treats a `Piecewise` or
  `RootSum` as a constant.** (The integrator fix is listed under *Silent
  errors*.) Expressions are hash-consed DAGs, and these walks
  treated them as trees, so their cost grew with the number of root-to-leaf
  paths (exponential for a recurrence like Chebyshev's) rather than with the
  number of distinct nodes.
  - `diff` tried its dense ℤ-polynomial fast path at *every* node. On
    `e ← e·e + 1` iterated that meant expanding a degree-2^k polynomial
    (k = 12: 1.4 s → 0.24 ms; the Python call at k = 14 took 36 s and returned
    an 18.7 MB derivation), and `Σ aᵢ·xⁱ` was quadratic (n = 5000: 12 s →
    60 ms). The fast path now runs once, at the root, and only when the
    expanded result is at most about twice the input's size. **Output shape
    changes:** a compact power stays factored — `d/dx (x+1)^800` is
    `800·(x+1)^799`, not an 800-term expansion — and an inner polynomial (the
    `x²` in `sin(x²)`, a monomial `x³`) is logged as `power_rule` rather than
    `diff_univariate_poly`.
  - A registry primitive (`tan`, `atan`, `erf`, …) differentiates its argument
    with a nested `diff` call; nested calls now read the enclosing call's memo
    instead of re-deriving it (`tan` nested 16 deep: 1.5 s → 0.4 ms).
  - `subs` and `fold_predicates` are memoised per call (with a separate scope
    under a `∀`/`∃` that shadows a key) and return the original node when
    nothing below it changed (Chebyshev T₂₈: 540 ms → 0.04 ms).
  - `match_pattern` visits each distinct node once, so a shared sub-expression
    is **one** match site: Chebyshev T₂₄ returned 75 024 duplicate matches
    and now returns 23, in pre-order of first occurrence.
- **`simplify` no longer pays per path, per pool node, or per clone.** The
  static-domain fact walk that ends every `simplify` visited a shared DAG once
  per *path*: re-simplifying an already-simplified 104-node Chebyshev-style
  expression took 491 ms and now takes 0.05 ms. `simplify_redex` /
  `simplify_auto` sized their per-pass tables by the whole pool — a 7-node
  expression cost 18–20 ms in an 8M-node pool, now 0.008 ms. The hot rewrite
  rules decline without cloning the node, and `collect_mul_factors` /
  `collect_add_terms` without building a bignum map: the derivative of a
  depth-4000 nested `sin` dropped from 7.9 s to 1.3 s. The fixed-point loop
  keeps nodes it has proved settled between passes, so the confirming pass
  only revisits what the previous one built. Results and derivation logs are
  unchanged, checked step for step against the old code.
- **`simplify_egraph` is sized by the expression DAG, not its tree, and no
  longer re-parses its rule program on every call.** A subterm shared by many
  parents used to be written out once per path to it — `e_{k+1} =
  sin(e_k)·cos(e_k)` doubled per level, so depth 14 took 1.3 s and depth 30 was
  out of reach, and the `node_limit` guard, which counts *distinct* nodes, let
  a 120-node DAG through to build ~10⁸ terms. Shared nodes are now bound once
  by egglog `let`s, the result is decoded from egglog's hash-consed `TermDag`
  instead of re-parsed from its printed tree, and the post-extraction passes
  are memoised per node, so the guard now bounds the real work: depth 30 takes
  ~2–3 ms and the Chebyshev DAG `T_40` ~5–8 ms. The configuration-only prelude
  (datatype and rulesets) is parsed once per thread and cloned, which takes a
  trivial call such as `x + 0` from ~1.2 ms to ~0.3–0.45 ms. Results are
  identical to the tree pipeline, which is kept as a differential-test
  reference. `expr_contains_noncommutative_symbol` now reads the O(1)
  commutativity flag cached at intern time instead of walking the tree.
- **Numeric evaluation no longer walks a shared DAG once per path, and small
  expressions stop paying interpreter prices on large batches.**
  `evaluate` (`f64`, `exact` and `complex` modes) memoizes per call: on the
  Chebyshev recurrence `T_28` went from 238 ms / 1.1 s / 379 ms to ~20 µs /
  ~110 µs / ~30 µs, and `T_40` (~1.6e8 paths) now finishes in microseconds.
  The interpreter tier of `compile_expr` flattens the expression once into a
  post-order slot program — 2.0 µs → 0.10 µs per point, with no per-point
  allocation — and `eval_expr` borrows nodes instead of cloning them. The
  batch entry points behind `numpy_eval` recompile an interpreter-tier
  function natively (cached on the `CompiledFn`) once a batch reaches 4096
  points: the audit's small expression at 1e6 points went from 2.05 s to
  0.22 s. `compile_expr` takes an additive `expected_evals=` hint and reports
  `CompiledFn.tier`. `trace`/`grad` compile once per traced function instead
  of on every array call (1k points: 2.2 ms → ~0.3 ms; gradient 3.9 ms →
  ~0.3 ms). All tiers agree bit for bit with the tree-walking interpreter
  (property-tested). The "no JIT" warning now points at the dependency-free
  `cranelift` feature instead of only at LLVM.
- **Polynomial construction does its arithmetic in FLINT.**
  `UniPoly::from_symbolic` built a `BTreeMap` of rug coefficients with
  schoolbook products and only then copied it into an `fmpz_poly`; it now
  builds the `fmpz_poly` directly (`(x+1)^1000`: 120–190 ms → 0.12 ms), and
  `FlintPoly::derivative` is one `fmpz_poly_derivative` call instead of a rug
  round trip per coefficient. `diff` tries that conversion at every non-atom
  node, so `diff((x+1)^300·sin x)` goes 26 → 2.6 ms. The conversion also
  memoises shared DAG nodes (in `MultiPoly::from_symbolic` too): a
  Chebyshev-style recurrence `T_{n+1} = 2x·T_n − T_{n−1}` used to be walked once
  per path, so `diff(T_24)` took 280–430 ms and now takes 0.2 ms. `MultiPoly`
  products and powers above a small size go through `fmpz_mpoly_mul` /
  `fmpz_mpoly_pow_ui` (`p·p` for 286 terms 17 → 0.8 ms;
  `from_symbolic((x+y+z+1)^20)` 40–70 → 1.3 ms). Results are unchanged,
  including which error a non-polynomial input reports; proptests pin every
  path against the previous algorithms, which stay as the fallback for
  degrees too sparse to hold densely and for exponents that would overflow.
- **ℚ[x] GCDs, rational determinants and rational `rref` go through FLINT.**
  `RatUniPoly::gcd` (every rational-function operation in summation, Gosper's
  shifted GCD, polynomial Smith/Hermite forms) was the textbook Euclidean
  algorithm over `ℚ`; it now clears denominators and calls `fmpz_poly_gcd`,
  sharing one crate-private helper with the Risch code that already did so, and
  with the Puiseux and holonomic-asymptotics GCDs (degree 40: 12 ms → 0.06 ms;
  degree 80: 235 ms → 0.1 ms). `Matrix::det` on numeric entries takes
  `fmpz_mat_det` after scaling each row by its denominators' lcm instead of
  Bareiss over `rug::Rational` (60×60: 14 ms → 1.4 ms), and the rational path
  of `rref`/`rank`/`nullspace`/`row_space_basis` uses `fmpz_mat_rref` (60×50:
  6.1 ms → 1.5 ms). Outputs are unchanged — the monic GCD, the determinant and
  the reduced row echelon form are unique — and differential property tests
  pin each new path to the algorithm it replaced.
- **Integers cross between rug and FLINT by limbs, not decimal strings.**
  `FlintInteger::from_rug` / `to_rug` (and the internal `fmpq` ⇄
  `rug::Rational` conversion) printed the number in base 10 and parsed it on
  the other side — superlinear in the bit size, on every path that hands an
  integer to FLINT: polynomial factoring and gcds, Hermite/Smith normal forms,
  number theory, primary decomposition, the Risch rational RDE. They now copy
  64-bit limbs (`fmpz_set_ui_array` / `fmpz_get_ui_array`, both in FLINT 2.9
  and 3.x), with an `fmpz_set_si` / `fmpz_get_si` fast path for word-sized
  values. No `mpz_t` crosses between the two libraries — rug's limbs are only
  read and FLINT writes only into a Rust-owned buffer — so the conversion is
  safe whether rug and FLINT share one GMP or each link their own. Measured on
  one machine (release build, FLINT 3.5.0), per conversion: 100 000 bits
  `from_rug` 854 µs → 2 µs and `to_rug` 744 µs → 1.6 µs; 1 000 000 bits
  19.3 ms → 22 µs and 14.4 ms → 13 µs. Public signatures are unchanged.
  `fmpq` built from a `rug::Rational` also skips the redundant
  `fmpq_canonicalise` (a gcd), since rug keeps rationals in lowest terms.
- **Big Python ints cross the binding by bytes, not decimal text — and no
  longer break past 4300 digits.** Every `int` that did not fit an `i64` went
  through `str(n)` → GMP parse on the way in and `int(text)` /
  `Fraction("p/q")` on the way out. CPython caps that conversion at
  `sys.get_int_max_str_digits()` (4300 digits by default), so
  `ExprPool().integer(10**5000 + 7)`, `x ** 10**5000`, `x + Fraction(10**5000, 3)`,
  `number_theory.isprime(10**5000 + 1)`, `evaluate(3**12000, mode="exact")` and
  big polynomial coefficients all raised `ValueError`, and
  `evaluate(y + 1, {y: 10**5000}, mode="exact")` misreported `E-EVAL-002`. It
  was also quadratic: `pool.integer` of a 10⁶-digit int took 10.9 s and now
  takes 4 ms; reading it back 4.1 s → 2 ms. One helper module
  (`alkahest-py/src/bigint.rs`, `int.to_bytes`/`from_bytes` ↔
  `rug::Integer::{from_digits,to_digits}`) now serves every binding file, and
  `Fraction`s are built from two ints. `Expr.node()` keeps returning decimal
  strings; the internal Python helpers use the new `Expr._node_exact()`, which
  returns ints. The `nt_*` / `modular_*` natives also accept ints directly.
- **The expression pool stores each node once, and its hot tables use a fast
  hasher.** The intern index was a map *keyed by* `ExprData`, so every node
  lived twice — in the node array and, deep-cloned, as the map key — and every
  miss paid for the clone. The index is now a table of ids (plus 32 hash bits)
  that compares through the node array, sharded behind `RwLock`s under
  `parallel`; a miss re-probes under the shard's write lock before it inserts,
  so two threads interning the same value still get the same id. The pool
  index and the `ExprId`-keyed memo tables in `simplify`, `diff` and
  `eval_interp` hash with foldhash instead of SipHash (these keys are
  pool-assigned indices, so HashDoS resistance bought nothing there). Resident
  memory for 1.5 M distinct nodes: 225 → 114 bytes/node (1 M integers: 284 →
  116); interning a fresh integer 377–403 → 170–193 ns, a fresh `Add`
  448–462 → 264–298 ns; hits 20–40 % faster (`add([x, c])` 79–89 → 63–67 ns).
  No output, id assignment order or persisted format changes.
- **Number atoms hash without allocating, and `intern` hashes each node
  once.** `BigInt`, `BigRat` and `BigFloat` used to hash by formatting
  themselves as a hex string — a heap allocation on every intern lookup and
  on every key each time the intern table grew. They now hash their limbs
  (value-based, so `Hash` still agrees with `Eq`: `+0`/`-0` and every NaN hash
  alike, and a `BigFloat`'s internal MPFR precision does not leak in, while
  its `prec` field still does). The intern index also stores each key's hash
  alongside it, so a miss no longer hashes the `ExprData` a second time and a
  resize rehashes nothing. Hashing a small integer: 80 → 27 ns; `3^2000`:
  1.3 µs → 0.1 µs; a `pool.integer(k)` hit 109–125 → 73–109 ns;
  `pool.float(1.1, 53)` 213–224 → 106–143 ns; a 100 000-bit integer hit
  38 µs → 3.3–4.2 µs; interning a fresh integer ~1 µs → ~0.5 µs. Nothing
  persisted these hashes, so no file format or output order changes.
- **Python boundary: pool-aware `Expr` identity, linear parsing of long sums,
  and `import alkahest` without jax.** `Expr.__eq__`/`__hash__` compared the
  interned id alone, so `pool_p.symbol("x") == pool_q.symbol("zzz")` was
  `True` and expressions from two pools collided as dict keys; they now
  compare (pool, id), and `pool.add`/`mul`/`func` refuse an expression from
  another pool with `PoolError` (`E-POOL-001`) instead of reading its id as a
  local one. `parse` interns each run of `+`/`-` (and `*`) with one
  constructor call instead of a left fold that re-interned a one-wider `Add`
  per term — the same node, now linear (10 000-term sum 1.8 s → 86 ms).
  `to_jax` resolves lazily, so `import alkahest` no longer imports jax
  (~480 ms → ~70 ms on one machine). The ambient certificate gate on every
  derivation entry point costs ~0.2 µs instead of ~2 µs, and research
  dependency lookup keys by `Expr` instead of rendering `str()` per
  subexpression and no longer interns partial sums into the caller's pool.
  `docs/mdbook/src/kernel.md` now says how to build large sums
  (`pool.add(terms)`, not `sum()`).
- **`DerivedResult` renders its derivation lazily, and the heavy entry points
  release the GIL.** `.derivation` and `.steps` used to be rendered — twice,
  every `before`/`after` of every step — when the result was built, whether or
  not anyone read them: 41% of `diff` on a 200-term polynomial. They are now
  rendered from the stored log on first access; the strings are identical.
  `simplify` (and its variants), `diff`, `solve`, `cancel`/`together`/`apart`,
  `sum_*`/`product_*`, `rsolve`, `evaluate`, `integrate_definite`, `factor_z`,
  `GroebnerBasis.compute*` and the symbolic `Matrix` operations now run their
  core call under `py.allow_threads`, as `integrate` already did, so
  `batch_map(parallel=True)` overlaps them. Budgets, ambient assumptions and the
  `*_side_conditions()` channels are unaffected: the work stays on the calling
  thread.
- **Validated Taylor-model arithmetic stops cloning its operands.**
  `TaylorModel::mul`, `add`, `scale`, `poly_bound` and `range` cloned every
  ball coefficient they read (two MPFR allocations each) and rebuilt each
  product's exponent vector twice. They now borrow, using the in-place
  `ArbBall` operations, and reuse one scratch exponent vector. The balls are
  bit-identical, and a differential test checks this against the cloning
  `mul`. The verification gate that dominates algebraic integration gets
  faster: six `∫ p(x)/√q(x)` integrals ×3 went from 2.26–2.40 s to
  1.59–1.73 s, and `bound_on_box` on four bivariate functions at orders
  2/6/10 went from 5.49–5.88 s to 4.64–4.66 s, both with identical results.
- **Small-input regressions from this cycle's performance work, recovered.**
  CodSpeed flagged five micro-benchmarks. The instruction counts were bisected
  across #394–#407 with a fixed toolchain, and each regression was fixed where
  it was introduced:
  `MultiPoly::from_symbolic` on a quartic or a four-term bivariate had gained
  11% / 8% (#399's shared-node memo inserted every compound node into a
  SipHash `HashSet`, which allocated and rehashed three times on a quartic).
  The UniPoly and MultiPoly builders now record visited nodes in an inline
  16-slot set that spills to an `ExprId`-hashed set, which brings the
  overhead to ~2.5%. `ArbBall` multiplication now builds its radius in place.
  It allocates 5 MPFR temporaries instead of 9 and addition 4 instead of 5,
  with bit-identical results (a proptest checks this against the old
  formulas). That is −15% instructions per `arb_mul` and −6% per `arb_add`.
  `intern::build_add3` (+5% at #397) is superseded by #411's pool index;
  `gcd_deg4` did not move in any commit and follows the CI's FLINT 3.5 → 3.6
  update (#410).

### Fixed

- **`limit((sin(tan x) − tan(sin x))/x⁷, x, 0)` was refused; it is `−1/30`.**
  Both symbolic routes found `−1/30`; the numeric refutation check then
  sampled at `x = 10⁻³` and `10⁻⁴`, where the numerator `−x⁷/30` is far below
  one ulp of either term, so both terms rounded to the same double and the
  samples settled on `0` — refuting the right answer. A sample is now kept
  only if a rigorous 53-bit ball evaluation at the same point is resolved to
  `10⁻⁷` of its magnitude, so cancellation noise can no longer outvote the
  symbolic result; a sample the ball evaluator cannot evaluate is kept as
  before, and `x/|x|` is still refuted.
- **`compile_expr(x + y, [x])` compiled, and returned `NaN` at every point,
  while `eval_expr` on the same expression raised.** A free symbol the input
  list does not bind has no value anywhere, so `compile`, `compile_with`,
  `compile_jit_only`, `CompileCache` and `compile_expr` now refuse it with
  `E-JIT-005` (`JitError` in Python), naming the unbound symbols. `π` needs
  no binding, and a `RootSum`'s placeholder is bound by the `RootSum`. Rust
  callers get `JitError::UnsupportedNode` in band and the code from
  `take_unbound_symbols()`, or can check first with `check_inputs_bind`.
- **A built-in function at the wrong arity panicked in every consumer.**
  `pool.func("sqrt", [])`, `pool.func("EllipticPi", [x])`, `parse("sin()")`,
  `parse("sin(x, x)")` built nodes that raised `PanicException` (index out of
  bounds) in `latex`, `unicode_str`, `diff`, `series`, `simplify`,
  `integrate` and `to_lean`. `pool.func` now raises `PoolError`
  (`E-POOL-002`) and both parsers `ParseError` (`E-PARSE-002`) for a built-in
  name at the wrong number of arguments; user-defined names take any number.
  The Rust API adds `ExprPool::try_func` and `kernel::known_func_arity`
  (`ExprPool::func` stays unchecked), and the renderers, the Lean emitter and
  the primitive registry treat a wrong-arity node that still reaches them as a
  plain call or a declined operation instead of panicking.
- **`simplify_egraph_with(EgraphConfig(iter_limit=N))` always panicked** with
  "Unknown option 'iteration_limit'": the cap was emitted as a `set-option`
  the vendored egglog 0.4 does not have. It now caps every `(run …)` step of
  the schedule at `N` rounds, as documented (`0` runs no rewrite rules).
- **`limit` of an expression with an undefined constant hung or ran out of
  memory.** `limit(0**-1 + x, x, 1)` ran for hours and `limit(x*0**-1, x, 1)`,
  `limit(log(0) + x, x, 1)` exhausted memory: `0⁻¹` stays unevaluated, every
  rule treats it as an opaque constant, and differentiating it for a Taylor
  coefficient triples its size per order. An expression containing a negative
  power or `log` of a constant that is exactly `0` is undefined at every point
  and is now refused up front (`E-LIMIT-005`) (audit C4).
- **`integrate` ran for minutes past its budget in the tower Risch-DE
  ansatz.** `∫(2x + log x)^{-1/2} dx` spent 400 s before declining and a 3 s
  budget took 8.6 s to fire; nothing between `integrate`'s entry checkpoint
  and the answer looked at the clock. The ansatz now checks the budget per
  candidate denominator, per basis column, per linear-system row block and
  per elimination pivot (the same budget now fires at 3.1 s), and with no
  budget at all spends at most 600 such steps per top-level `integrate` call
  before declining — a deterministic ceiling; the whole Python suite spends
  none, and `∫(2x + log x)^{-1/2} dx` now declines in about 2.4 s instead of
  400 s (audit C5).
- **`factorint`, `apart` and `integrate` ignored a wall-clock budget.**
  `factorint((2⁸⁹−1)(2¹⁰⁷−1)(2¹²⁷−1))` under `Budget(wall_ms=1000)` ran past
  20 s inside one uninterruptible `fmpz_factor`; under a budget it now climbs a
  ladder of bounded-effort `fmpz_factor_smooth` passes with a check between
  them and raises `BudgetExceededError` about one pass after the deadline
  (unbudgeted it is unchanged, and documented as unbounded). `apart` and
  `integrate` of `1/(x^(2^31)+1)` built a dense degree-`2³¹` ℚ[x] polynomial by
  repeated multiplication; that conversion now declines past degree 8192 and
  checks the budget per multiplication (audit C6).
- **`q_zeilberger` hung, instead of refusing, when a budget check tripped
  inside its field arithmetic** — a pending `request_cancel()`, an expired
  `Budget` wall clock, or the address-space guard under `ulimit -v`. The
  `gcd` that saw the trip gave up (correctly, but leaving its result
  unreduced), every `gcd` after it gave up too, and the unreduced fractions
  compounded with each operation until the next checkpoint that happened to
  look — the `q`-Vandermonde square summand, 0.4 s normally, ran without
  end. The call now checks the budget before any field arithmetic and
  between the steps that assemble the search's inputs, stops on a budget
  refusal a `gcd` has already recorded even if the budget reads clear again,
  and refuses in milliseconds with the trip's own code (`E-BUDGET-003` /
  `-001` / `-005`). Once the search's gcd work ceiling is spent it also
  stops, instead of retrying every remaining `(order, degree)` probe on
  arithmetic that can no longer cancel.
- **The address-space guard refused, once, at the first checkpoint after a
  long idle stretch.** Its reserve grows with the address space mapped since
  the thread's previous probe — meant as one probe interval's growth, but the
  previous probe could belong to a call that finished minutes earlier, so
  everything the process had mapped since read as growth. A full
  `pytest tests/` run under `ulimit -v 16G` hit a 34 GB "reserve" at 15.6 of
  17.2 GB mapped, and the refusal cleared again at the next probe. A sample
  older than one second (`GROWTH_WINDOW`) now starts a fresh history.
  Together these made `test_novelty.py::test_a_q_certificate_becomes_a_claim`
  and the `test_q_root_of_unity.py` tests hang in a full run under
  `ulimit -v` while passing on their own and in CI (no `ulimit`). The
  depth-limit tests' threads leave ~10 GB of glibc malloc-arena reservations
  on a 32-core machine, which is what put the process near its limit;
  `tests/conftest.py` now caps glibc's arena count so the suite's
  address-space footprint no longer scales with the core count.
- **Loading a corrupt or hostile `.akp` pool file could abort the
  interpreter or panic.** `ExprPool.load_from` allocated every
  length-prefixed field (a name, a child list, a piecewise branch list) at
  its declared size before reading it, so a four-byte length of
  `0xFFFFFFF0` was a 4 GiB allocation that killed the process; a rational
  with denominator 0 and a float at precision 0 panicked inside `rug`, and a
  float at precision `u32::MAX` was allocated. Every length and the node
  count are now checked against the bytes left in the file first
  (`E-IO-004`), a zero denominator and a precision outside `1 ..= 2^24` bits
  are refused (`E-IO-009`), and a duplicated node no longer shifts later
  child references (audit B8/B9). A fuzz test loads truncated and
  bit-flipped files in a subprocess and asserts none of them dies.
- **Dozens of entry points segfaulted on a deeply nested argument** instead
  of raising `DepthLimitError` (`E-DEPTH-001`): `routh_hurwitz`,
  `cad_project` and `cad_lift` (audit B7), and — found by calling every public
  callable with a 100 000-level argument in each expression slot — the point
  of `limit`/`series`/`puiseux_series`, the bounds of `sum_definite` and
  definite `integrate`, `verify_wz_pair`, `dsolve`, `series_solve`,
  `multilimit`, `asymptotic_expand`, the integral transforms, `zeilberger`,
  `q_zeilberger`, `telescope2d`/`telescope_md`, `euler_maclaurin`,
  `coefficient_asymptotics`, `asymptotics_from_recurrence`, `diophantine`,
  `expr_to_gbpoly`, `GroebnerBasis.compute`/`compute_f5`, parametric Gröbner
  bases, `primary_decomposition`, `radical`, `triangularize`,
  `solve_numerical`, `UniPoly`/`MultiPoly`/`RationalFunction.from_symbolic`,
  the `Matrix` decompositions and eigen-routines, `ODE.new`/`with_ic` and
  `DAE.new` (every ODE/DAE analysis walks them), the probability
  distributions' parameters and `pdf`/`cdf`/`quantile`/generating functions,
  `expectation*`, `variance_affine_independent` and the information measures'
  `base`. `smt.supported`/`smt.solve` walked the formula recursively in Python
  before reaching the emitter's guard; that walk is now iterative.
- New error code **`E-BUDGET-006`** (`BudgetTrip::Oversized`): a single
  result larger than physical memory or than GMP can represent. It fires with
  no budget active, replacing an abort, and is raised as `BudgetExceededError`.
  Rust: `budget::preflight_bytes` and `budget::preflight_bignum_bits`.
- **`UniPoly.from_symbolic(x^(2^31) + 1)` aborted the interpreter** in FLINT's
  16 GiB allocation, even under `Budget(max_bytes=...)`. A dense univariate
  degree above 2^26, or one whose coefficient array would pass the active
  memory budget or the process's address-space headroom, is now refused with
  `E-POLY-004` before FLINT allocates. The same guard keeps
  `cancel`/`together` off the dense path for such degrees, and
  `gcd_sparse_modular` hands degrees above 2^20 to FLINT's sparse gcd instead
  of materialising them. The Python `UniPoly` `**` and `*` operators check the
  same ceiling (new `UniPoly::checked_pow` / `checked_mul`) and raise
  `ConversionError` instead of aborting.
- **`UniPoly.from_symbolic(x^(2^21) + 1)` took gigabytes and over a minute.**
  FLINT raises any length-2 polynomial through its binomial expansion, so
  `x^n` (the polynomial `[0, 1]`) computed all `n + 1` binomial coefficients
  before multiplying them by zero. A monomial `c·x^k` is now raised directly
  as `c^n·x^(k·n)`.
- **A genuine binomial to a large power went straight to FLINT.** The degree
  ceiling stopped `x^(2^31)`, but `(x+1)^(2^21)` — two million coefficients of
  up to two million bits, half a terabyte — reached `fmpz_poly_pow` and took
  the process down, and `MultiPoly` powers such as `(x+y+1)^(2^16)` did the
  same through `fmpz_mpoly_pow_ui`. A power's size (term count times
  `n·log₂‖p‖₁` coefficient bits) is now estimated first and a power that
  cannot fit physical memory or the active budget is refused with
  `E-POLY-004` (`UniPoly`/`MultiPoly`/`RationalFunction` conversion,
  `UniPoly ** n`, and the new `FlintPoly::checked_pow`; `FlintPoly::pow`
  panics instead of aborting).
- **`rsolve` killed the interpreter on a huge shift.** `f(n+10^12) − f(n)`
  sized its coefficient vector by the order and asked for 32 TB (an abort,
  even under `Budget(max_bytes=…)`), `f(n+10^18) − f(n)` overflowed the
  capacity computation, and `f(n+1) − f(n−2^70)` read the shift as `i64::MIN`
  and indexed out of bounds. Orders above `RSOLVE_MAX_ORDER` (4096) and shifts
  past `i64` are now refused with `E-RSOLVE-004` before anything is
  allocated; a large shift with a small spread (`f(n+10^12) − 2f(n+10^12−1)`)
  is still an order-1 recurrence.
- **`call_batch_raw([], 0, 2**40)` aborted on an 8 TiB output buffer.** With
  no inputs nothing bounded `n_points`; the output size is now checked against
  physical memory, the active memory budget and `RLIMIT_AS` first
  (`BudgetExceededError`), in `call_batch_raw_par` too.
- **`divisor_sigma(k, n)` with a large `k` killed the interpreter.**
  `divisor_sigma(10**12, 2)` died of `SIGFPE` (GMP's signal for an integer too
  large to represent) and `divisor_sigma(2**32 + 1, 2)` of a GMP out-of-memory
  abort. The size of σ_k(n), about `k·log2 n` bits, is now checked first and
  refused with `BudgetExceededError`.
- **`cyclotomic_polynomial_coeffs(10**12)` killed the interpreter** on a FLINT
  allocation of 4·10^11 coefficients. A degree `φ(n)` above 2^24 is now
  refused with `E-NT-006` (Rust: `try_cyclotomic_polynomial`).
- **A huge power of a number-field element killed the interpreter.**
  `(K.generator() + 1) ** 10**12` in `ℚ(√2)` (and negative exponents) aborted
  inside `nf_elem_pow`. Powers are now formed by repeated squaring with each
  product's size checked against the machine, GMP's integer limit and any
  memory budget before it is formed, raising `BudgetExceededError`; a root of
  unity, whose powers never grow, still takes any exponent. Rust:
  `NumberFieldElement::try_pow`.
- **`GfMatrix` shapes that fit the address check but not the machine killed
  the interpreter.** `GfMatrix.zeros(F, 65536, 65536)` under an 8 GB limit,
  `(30000, 30000)` over GF(7³), and derived results such as a
  `(65536×1)·(1×65536)` product or the `n×n` scratch of `nullspace` reached
  FLINT's allocator, which aborts. Every allocation is now estimated first and
  refused (`BudgetExceededError`, or `E-GFQ-012` from Rust) when it exceeds
  physical memory, `Budget(max_bytes=...)` or the process's address-space
  limit.
- **Rust API: FLINT wrappers that aborted or read out of bounds.**
  `FlintInteger / 0` and `% 0`, `FlintPoly::div_exact`, `pseudo_divrem` and
  `scalar_divexact_fmpz` by zero aborted the process; they now panic like
  Rust's own integer division, with new `checked_div`, `checked_rem` and
  `checked_div_exact`. `FlintPoly::get_coeff(usize::MAX)` read before the
  coefficient array and now returns 0; `set_coeff_flint(usize::MAX, …)`
  corrupted the heap and now panics. `FlintNmodPoly::get_coeff` with a negative
  index likewise returns 0.
- `modular::pow_mod(x, 0, 1)` returned 1, outside `[0, 1)`; it now starts
  from `1 % modulus`. Private, and its only caller (`is_prime`) never passes a
  modulus below 11, so no result changes. Found by Kani.
- **Every Cranelift compile leaked its code pages.** `cranelift_jit`'s
  `JITModule` deliberately leaks its memory on drop unless `free_memory` is
  called, and nothing called it: each compile-and-drop kept about 4 kB
  resident for the life of the process (20 000 compiles: +80 MB; now +28 kB).
  A compiled function now frees its module when it is dropped, and a compile
  that fails part-way frees it too.
- **Every thread that made a big integer leaked ~228 kB when it exited.**
  FLINT keeps a per-thread cache of `mpz_t` structs (a 16-page block, each
  entry with its own GMP allocation) that only `flint_cleanup` releases, and
  nothing called it: 5000 short-lived threads that each made one `3^200` grew
  the process by 1.14 GB. That is the shape of a thread-per-request server or
  any pool that retires its workers. The FLINT wrappers now register each
  thread on its first FLINT use, and `flint_cleanup` runs when the thread
  exits (400 threads: +91 MB before, +4 kB after). It releases only the
  exiting thread's caches; a big integer still alive elsewhere keeps its block,
  and Rayon's long-lived workers clean up once, when the pool shuts down.
- **`CompiledFn._batch_tier` stayed `None` after a large batch on a build
  with no JIT.** A batch of 4096 points or more fixes which backend batches
  run on, and records it; with no Cranelift/LLVM backend compiled in, that
  record was skipped. So the diagnostic kept reading "no large batch seen yet"
  instead of `"interpreter"`, and
  `test_large_batch_upgrades_the_interpreter_tier_once_and_agrees` failed on
  such builds. Values were never affected.
- **Release wheels failed to import (`undefined symbol: PyPyIndex_Check`).**
  The integer-coercion fast path called `pyo3::ffi::PyIndex_Check`, which
  pyo3-ffi 0.21 binds to the PyPy symbol name. Test builds never exercised
  it, but every CPython release wheel either failed to import (Linux, macOS)
  or failed to link (Windows). The check is now made on the Python type
  (`hasattr(type(ob), "__index__")`), with no raw FFI call.

### Added

- **`Expr` and `ExprPool` can be pickled.** `pickle.dumps(expr)` raised
  `TypeError: cannot pickle 'builtins.Expr'`, so expressions could not be
  sent to `multiprocessing` / `concurrent.futures` workers, deep-copied or
  cached. An expression now pickles as its own reachable DAG (not its pool's
  whole intern table) plus a reference to its pool; a pool pickles as a
  token, and unpickling it yields the live pool with that token in the
  current process, or a new pool that takes it. Expressions pickled together
  share one pool after loading, and results a worker process sends back
  land in the original pool. Rust: `kernel::pool_persist::dag_to_bytes` /
  `dag_from_bytes` (validated like a pool file). See *Pickling* in the kernel
  chapter.

- **Linear algebra over the finite fields GF(q).**
  `alkahest.experimental.FiniteField` and `GfMatrix` — GF(p) for a word-sized
  prime and GF(p^k) from FLINT's Conway polynomial or a caller-supplied
  irreducible (checked for irreducibility first, because a reducible modulus
  would make the quotient a ring with zero divisors and every reported rank a
  guess). Matrices of any shape: `add`, `sub`, `neg`, `scalar_mul`, `mul`,
  `transpose`, `rank`, `rref` (returning the transform `U` with `U·A = R`),
  `nullspace`, `solve`, `inverse`, `determinant`, `charpoly`. Backed by FLINT's
  `nmod_mat` and `fq_nmod_mat`.

  Built for linear codes, so rectangular shapes are first-class — a
  parity-check matrix is never square — and `nullspace` over GF(2) is the path
  everything else is arranged around. `E-GFQ-001` refuses a composite
  characteristic rather than caveating the answer; `E-GFQ-002` a prime past a
  machine word.

  The FLINT struct layout changed from row pointers to a stride in 3.1, and
  getting it wrong is silent memory corruption rather than a compile error. It
  was settled by disassembling FLINT's own entry points, not by inference —
  and then made moot: every entry access goes through FLINT's accessors and
  only `r`/`c` are read from the struct, which sit at the same offset in both
  layouts. AddressSanitizer runs over the module.

- **Computational group theory: permutation groups.**
  `alkahest.experimental.Permutation` and `PermutationGroup` — cycle
  decomposition, sign, order, orbits with Schreier vectors, a base and strong
  generating set from Schreier–Sims, exact arbitrary-precision group order,
  membership by sifting, and the stabilizer chain itself. Constructors for the
  symmetric, alternating, cyclic and dihedral families.

  Points are **0-based** and composition is **left-to-right** (`p.compose(&q)`
  applies `p` first), both pinned by tests rather than left to a doc comment.
  `from_cycles_one_based` exists so generators copied from GAP or the ATLAS
  transcribe unchanged.

  Correctness is anchored on the Mathieu groups — `|M11| = 7920`,
  `|M12| = 95040`, `|M24| = 244823040` from standard generators — because a
  stabilizer chain that is wrong in an interesting way still gets `|S_n| = n!`
  right. A group too large to list refuses with `E-GRP-004` while its order
  stays exact; the two facts are kept apart deliberately.

  Not attempted, and documented as such: finitely-presented groups and
  Todd–Coxeter, character tables, matrix groups over GF(q), group cohomology.

- **Computational group theory is now complete across all four pillars.**
  Permutation groups landed earlier in this cycle; this adds the other three.

  **Matrix groups over GF(q)** — `MatGroup` is a subgroup of `GL(d, q)` from
  **any** list of invertible generators, not only a classical family. Order,
  membership and sifting come from a base and strong generating set computed by
  Schreier–Sims **on the action on vectors**, with the base always inside the
  standard basis: a matrix fixing every `e_i` is the identity, so a base always
  exists inside the basis, the chain has at most `d` levels, and applying a
  generator to a base point is a row read rather than a multiply. The order is
  a computation, not a formula — `matgroup_gl_order`, `matgroup_sl_order` and
  `matgroup_sp_order` are the closed forms to check it against, and the tests
  assert the two agree on around thirty `(n, q)` pairs.

  This is a separate implementation from the permutation Schreier–Sims for a
  measured reason: `MAX_BSGS_DEGREE = 256` caps a faithful vector action at
  `q^d − 1 ≤ 256`, which stops at `GL(8,2)`, and a degree-`q^d` permutation
  costs `q^d` words where the matrix costs `d²`. `GL(4,3)`, of order
  24,261,120, takes 0.14 s in a debug build. The permutation action is still
  used as an **independent oracle**: `permutation_action_on_vectors().order()`
  must equal `MatGroup::order()`, which makes two unrelated Schreier–Sims
  implementations agree, in a unit test and a proptest.

  Also orbits on vectors and on projective points, product-replacement random
  elements (seeded, so reproducible), derived subgroup, centre and normal
  closure.

  **Finitely presented groups** — `FpGroup` from generator names and relator
  strings, with HLT Todd–Coxeter coset enumeration (lookahead and table
  compaction), the coset table, the index, `order()`, the permutation
  representation on cosets, abelian invariants from a Smith normal form, and
  Reidemeister–Schreier subgroup presentations.

  **The two refusals here are different facts and the subsystem is built to
  keep them apart.** `E-FPGRP-004` means the coset cap was reached and says
  **nothing** about whether the group is finite; `E-FPGRP-005` is a *proof* of
  infiniteness, from an infinite cyclic factor in `G/[G,G]`. `order()` asks the
  terminating question first, so `⟨a,b | [a,b]⟩` is proved infinite without
  enumerating anything, while the `(2,3,7)` triangle group — infinite, but with
  trivial abelianisation — correctly lands on the honest "did not complete".
  An `assert_ne!` on the two codes keeps them from silently converging. The
  word problem is undecidable, and conflating "I could not decide" with "no
  such value exists" is the shape of defect this whole subsystem is arranged
  to avoid.

  Every returned coset table is verified before it leaves — rows complete,
  every edge reversible, every relator closing at every coset — so a
  mishandled coincidence is `E-FPGRP-012` rather than a wrong index.

  Four ways this surface could have answered wrongly or died, found in review
  and closed before the merge. The first was a **silent wrong answer**:
  `Word::from_letters` rejected `0` but not `i32::MIN`, and free reduction
  decides cancellation by `last == -l`. `-i32::MIN` wraps back to `i32::MIN` in
  a release build, so that letter cancelled *itself* — `Word([i32::MIN] * 2)`
  freely reduced to the identity, which is a false statement about free-group
  equality rather than a refusal. It is now `E-FPGRP-001`. The others were
  unbounded allocations, in a crate whose one memory-abort issue cost an
  unattended loop its whole interpreter: `Word::pow` is capped on the length of
  its **result** (`E-FPGRP-013`), because the parser caps a *literal* exponent at
  100 000 but exponents nest and `(a^100000)^100000` asks for 10^10 letters;
  `multiplication_table` is capped at `MAX_MULTIPLICATION_TABLE_ORDER`
  (`E-FPGRP-014`), far below the coset cap, because the table is `|G|²` words
  *and* `|G|²` transversal traces of up to `|G|/2` letters — cubic in `|G|`, so
  the cap is set where the *time* becomes unreasonable rather than where the
  allocator gives up; and `matgroup_sl_order(1, n)` divided a
  `rug::Integer` by `q − 1 = 0`, which **panicked** — reaching Python as
  `PanicException`, a `BaseException` that `except Exception` does not catch, so
  it escaped every handler a caller could write. All three are typed refusals
  now. Reidemeister–Schreier also checks its Schreier rank *before* rewriting
  rather than after, and deduplicates with a `HashSet`: at index 20 000 it used
  to do ~1.8·10⁹ `Word` comparisons and then refuse anyway.

  Two smaller ones from the same review. `for c in ConjugacyClasses(g)` **raised**
  instead of stopping: with `__len__` and `__getitem__` but no `__iter__`, Python
  falls back to the sequence protocol, which ends only on `IndexError`, and an
  out-of-range index raised `E-CHAR-006` — so iterating raised past the last
  class. There is an `__iter__` now, `__getitem__` takes negative indices, and
  out of range is `IndexError`; every *named* accessor still carries the code.
  And `MatGroupError`'s remediation strings named two methods that do not exist
  and put the projective orbit factor at `(q^d − 1)/(q − 1)` instead of `q − 1`.

  The **capacity examples in the docs were wrong, and wrong again once**: the
  ceilings on degree, basic orbit and Schreier–Sims work are independent, and
  several docs named groups that one of the three refuses. `|Sp(12, 3)| ≈ 10^40`
  was cited as "fine" when its orbit is `3^12 − 1`; `Sp(12, 2)`, whose orbit does
  fit, turned out to exhaust the *work* budget instead. Every example is now one
  that was run, and a test pins them, because prose about a ceiling is exactly
  the kind of claim that drifts silently away from the constant beside it.

  **Group cohomology** — `H⁰`, `H¹` and `H²` of a finite group with
  coefficients in a finitely generated abelian module, from the bar resolution,
  with an arbitrary integer action that is **checked against the relators**
  before use (`E-FPGRP-011`). `H²` classifies extensions. `H¹` with trivial
  coefficients is additionally cross-checked against `abelian_invariants()`,
  which is a different computation.

  **Conjugacy classes and character tables** — `CharacterTable` via
  **Dixon–Schneider**: the class multiplication matrices commute and share the
  eigenvector `ω(χ)_i = |K_i|·χ(g_i)/χ(1)`, so choosing `p ≡ 1 (mod exp G)`
  with `p > |G|` puts every eigenvalue in `GF(p)` and reduces the whole
  eigen-decomposition to `r × r` work over a word-sized prime field.

  **Values are exact cyclotomic integers, with no floating-point path and no
  rationals-only fallback.** Every entry is a `NumberFieldElement` of
  `Q(ζ_{exp G})`. `A4`'s linear characters come out as exactly `ζ₃` and `ζ₃²`;
  `A5`'s degree-3 pair satisfies `u + v = 1 ∧ uv = −1 ∧ u² = u + 1`, which is
  the golden ratio checked algebraically rather than numerically; `D5`'s
  degree-2 characters carry the *other* √5 quadratic in a different field. The
  lift out of `GF(p)` is exact rather than a bounded heuristic: what is lifted
  is an eigenvalue *multiplicity* `n_k` with `0 ≤ n_k ≤ χ(1) ≤ √|G| < p`, so
  its residue **is** its value — no symmetric lift, no rational
  reconstruction, no bound to get wrong. `Σ_k n_k = χ(1)` is checked per entry,
  so every value carries its own checksum.

  The orthogonality relations are enforced *inside* the implementation, not
  only in tests: a table that fails row or column orthogonality is refused
  rather than returned.

  `D4` and `Q8` are the textbook pair of non-isomorphic groups with
  **identical** character tables, and the tests assert exactly that — the value
  matrices equal, the class data different (element orders `[1,2,2,2,4]`
  against `[1,2,4,4,4]`). A test demanding different tables would have been
  demanding a wrong answer.

  What is still absent across all four pillars is anything needing backtrack
  search: Sylow subgroups, element centralizers, subgroup lattices and
  normalisers. Conjugacy classes are found by enumeration, so the ceiling is
  `|G| ≤ 200_000` and no ATLAS group fits — enforced, and documented as a
  ceiling rather than an aspiration.

- **Algebraic number fields, and the classical arithmetic functions.**
  `NumberField` = `Q[x]/(f)` on FLINT's `nf`/`nf_elem`, with irreducibility
  **checked** (`E-NUMF-003` names a proper factor), element arithmetic, norm,
  trace, and minimal polynomial. `NumberField::cyclotomic(n)` is a first-class
  constructor and skips the factorisation (`Phi_n` irreducible is a theorem),
  which is what makes `Q(zeta_2048)` at degree 1024 cheap.

  `number_theory` gains `partition_number`, `bernoulli_number`,
  `euler_number`, `harmonic_number`, `stirling_first`/`_second`, `moebius_mu`,
  `divisor_sigma` and `sum_of_squares`, all FLINT-backed. **FLINT's Bernoulli
  convention is `B_1 = -1/2`** (DLMF); that is documented on every surface and
  pinned by a test whose only job is that one value, with the denominators
  additionally checked against von Staudt-Clausen.

- **A lattice toolkit, and LLL moved onto FLINT.**
  `lattice_reduce_rows` keeps its signature but now runs FLINT's `fmpz_lll`,
  followed by exact rational size-reduction sweeps and this repo's own
  `validate_lll_rows` — because FLINT's float Gram-Schmidt is parameterised by
  `eta > 1/2` strictly and cannot promise the exact `|mu_ij| <= 1/2` the
  validator checks. Rank-deficient input skips FLINT entirely (a float LLL
  divides by zero on a zero GS norm). The old exact loop survives as
  `lattice_reduce_rows_exact` and as the fallback.

  New: `Lattice` from a basis or a Gram matrix, determinant, dual, exact SVP
  and CVP, minimal vectors, kissing number, theta series, packing and centre
  density, Hermite invariant, and the `Z^n`, `A_n`, `D_n`, `E_8` and Leech
  constructors. Enumeration is exact integer Fincke-Pohst, never a float
  Cholesky — float pruning drops vectors exactly at the ball boundary, which
  is where every interesting count lives. `E_8` gives 240 minimal vectors and
  Leech gives **196560**, each verified rather than asserted by construction.

  The toolkit's refusals live on a new `#[non_exhaustive]`
  `LatticeGeometryError`, leaving the semver-stable `LatticeError` untouched;
  in Python the new class **subclasses** the old one, so a single
  `except LatticeError` still catches everything and `.code` still reads
  `E-LAT-*` across the range.

- **Classical linear codes and a certified Delsarte LP bound.**
  `LinearCode` over GF(q) from either a generator or parity-check matrix,
  duals, weight distributions in exact integers, the MacWilliams transform,
  and Krawtchouk polynomials implemented **twice** (closed form and three-term
  recurrence) and tested against each other.

  `delsarte_lp_bound` is the headline. The returned number is read off the
  **dual** programme, not the primal: any dual-feasible `y` proves
  `|C| <= 1 + sum_k y_k K_k(0)` without reference to the solver, so a simplex
  that stopped early or was outright wrong cannot produce an unsound bound.
  The certificate is re-checked entry by entry in exact rationals and
  `E-CODE-007` is returned rather than an unproved number; `certificate()`
  hands `y` back for independent audit. It reproduces `A_2(24,8) = 4096` and
  `A_2(23,7) = 4096` (the tight Golay cases) exactly, `A_2(7,3) = A_2(8,4) =
  16`, and Plotkin's `A_2(2d,d) = 4d`.

  This reuses the exact-rational simplex that was already in
  `real/sos/lp.rs`; that module gained documentation for a second consumer and
  **no behaviour change**.

- **Symplectic linear algebra and stabilizer codes.**
  `alkahest.experimental` gains `PauliOperator` (symplectic `(x|z)` with a
  `Z_4` phase), `StabilizerGroup`, `StabilizerCode` and `CssCode`, plus the
  symplectic form over GF(2), symplectic Gram-Schmidt, complements, and
  `Sp(2n,2)` membership. CSS construction **checks** `H_X · H_Z^T = 0` rather
  than assuming it (`E-STAB-005` names the offending entry). Logical operators
  come from Gram-Schmidt on the centralizer modulo the stabilizer, and the
  pairing is asserted, not assumed.

  Minimum distance is exhaustive and capped; above the cap it refuses rather
  than guessing, and where only a bound is available the result says so
  (`Distance::UpperBound`, never a number dressed as exact). Anchored on
  Steane `[[7,1,3]]`, Shor `[[9,1,3]]`, the five-qubit `[[5,1,3]]` perfect
  code (which exercises the non-CSS path) and quantum Hamming `[[15,7,3]]`
  (the only one with `k > 1`, so the multi-logical pairing is exercised).

  Also `GL(n,q)`, `SL(n,q)`, `Sp(2n,q)` with exact orders from the product
  formulas, cross-checked three ways: formula, enumeration, and Schreier-Sims
  on the induced permutation action.

- **Function fields of algebraic curves: divisors, Pic⁰ and Riemann–Roch.**
  `alkahest.experimental.FunctionField`, `Place`, `Divisor`, `DivisorClass`
  and `riemann_roch` — `dim L(D)` **and an explicit basis**, the canonical
  divisor, divisor class arithmetic via Cantor reduction, exact class
  equality, principality, and torsion order.

  This exposes machinery that already existed inside the Risch integrator
  rather than duplicating it: `integrate/algebraic/`'s Cantor arithmetic on
  Jacobians in Mumford representation was widened to `pub(crate)`, with no
  logic changes, so the class group and the integrator cannot drift apart.

  **Scope is narrow and enforced.** Genus is computed for any accepted model;
  everything else requires the imaginary (odd-degree) hyperelliptic model
  `y² = a(x)` with `a` squarefree and ℚ-rational places. Even-degree "real"
  models are refused (`E-FFLD-002`), as is `deg_y f > 2` (`E-FFLD-001`) and a
  place of degree ≥ 2 (`E-FFLD-003`). That last one is the boundary reached
  most often in practice: `div(y)` on `y² = x⁵ + 1` refuses, because four of
  the five branch points are irrational. The restriction is not arbitrary —
  on the odd-degree model the two candidate pole orders at infinity have
  opposite parity, which is what makes `v_∞(p + q·y)` an exact minimum with no
  cancellation, and the argument fails in even degree.

  `E-FFLD-011` is the withheld-answer code: `div(u)` cross-checks the pole
  order at infinity two ways and `riemann_roch` checks its dimension against
  both Riemann's inequality and the Riemann–Roch equality, refusing rather
  than returning on disagreement. `E-FFLD-007` (a non-torsion verdict) is
  deliberately a different code from `E-FFLD-006` (undecided).

- **Riemann theta, modular and Weierstrass functions, as rigorous balls.**
  Genus-1 `dedekind_eta`, `j_invariant`, `modular_lambda`,
  `modular_discriminant`, `eisenstein_series`, `jacobi_theta`, the Weierstrass
  family, and genus-`g` `riemann_theta` with characteristics and Siegel
  reduction. This adds the first real `arb`/`acb` FFI to the crate
  (`flint/arb.rs`, `flint/acb.rs`); `ball/mod.rs` keeps its existing
  MPFR-backed behaviour and is untouched.

  Every result is an enclosure. `Precision::AccurateTo(n)` refines and then
  **refuses** with `E-THETA-010` carrying the accuracy actually achieved, and
  `value_if_accurate` is the only route to an `f64`. `accuracy_bits` is one
  bit more conservative than FLINT's own, and every predicate rounds inward,
  so the API can say "not established" but never over-claim.

  Anchored on `j(i) = 1728`, `j(rho) = 0`, `Delta = eta^24`, and — more
  usefully — on structure the obvious tests cannot see: a genus-2 theta with a
  diagonal period matrix must factorise into genus-1 thetas, and the two
  independent FLINT paths (`acb_theta` and `acb_modular`) must agree through
  the documented sign dictionary, with the wrong sign asserted to fail.

- **`capabilities()["features"]` gains `arb_backend` and `riemann_theta`.**
  Neither is a Cargo feature; both are probed from `libflint`. They satisfy
  the same falsifiability rule the v3 contract applied when it *removed* two
  keys: `False` guarantees the entry points behind them refuse with
  `E-THETA-001` rather than computing. `contract_version` stays `3` — the row
  gained keys and lost none.

### Build and packaging

- **FLINT ≥ 3.3 is now required, and `build.rs` says so.** The bindings call
  `fq_nmod_mat_transpose` (new in FLINT 3.3) and the `nf_*`,
  `fq_nmod_ctx_init_ui` and `acb_mat_get_imag` entry points (3.1), so an older
  FLINT used to compile every file and then fail at link time with
  `undefined reference to fq_nmod_mat_transpose`. `build.rs` now reads the
  FLINT version (header, then pkg-config, then the symbol table) and stops
  with "alkahest-cas requires FLINT >= 3.3 (>= 3.4 for Riemann theta); found
  FLINT x.y" plus instructions for building FLINT into a prefix. Genus-g
  Riemann theta needs 3.4, because 3.3 has `acb_theta_all` / `acb_theta_one`
  only as header inlines; on 3.3 the theta backend is stubbed and reports
  `E-THETA-001`. Ubuntu 24.04's `libflint-dev` (3.0.1) and Debian 12's (2.9)
  are too old. README, the getting-started guide and the error text used to
  say "≥ 2.9". CI's `setup-flint` action and the manylinux wheel job now
  build FLINT 3.6.0 from its sha256-checked release tarball; `setup-flint`
  still caches the built prefix.

- **One GMP per process in the PyPI wheels: rug now links the system
  libgmp/libmpfr that FLINT uses.** The extension used to carry *two* GMPs — a
  static copy that `gmp-mpfr-sys` compiled from source for rug, and the shared
  libgmp FLINT links — and GMP's allocation hooks are per copy.
  `Budget(max_bytes=...)` and the address-space guard therefore counted only
  rug's limbs: a polynomial holding a megabyte-sized FLINT coefficient left
  `gmp_live_bytes()` flat. The new opt-in `system-gmp` Cargo feature (in both
  `alkahest-cas` and the Python extension) enables
  `gmp-mpfr-sys/use-system-libs`, so FLINT's `fmpz` bignums are counted too
  (`tests/test_resource_budgets.py` pins it, and skips on a build without the
  feature via `alkahest.alkahest.GMP_SHARED_WITH_FLINT`). It also drops the
  minutes-long GMP/MPFR compile and the statically linked LGPL GMP. Memory
  FLINT takes through `flint_malloc` (Arb/Acb mantissas, `nmod` buffers) is
  still not counted.

  **Every published wheel is built with `system-gmp`** (each wheel's smoke
  test asserts it), so `pip install alkahest` users get the accounting with no
  action. **Source builds are unchanged by default**: the feature is not a
  default, because it needs GMP ≥ 6.3 and MPFR ≥ 4.2 headers and libraries
  (`gmp-mpfr-sys` refuses anything older) and Ubuntu 22.04 / Debian 12 ship
  GMP 6.2. To opt in, pass `--features system-gmp` (Ubuntu 24.04, Debian 13,
  Fedora, Homebrew and MSYS2 qualify). Homebrew users must also export
  `CPATH`/`LIBRARY_PATH` for the `gmp` and `mpfr` kegs, because `gmp-mpfr-sys`
  probes with a bare `cc … -lgmp`. `*-windows-msvc` targets are not supported
  by the feature (the Windows wheel is MinGW, and needs `pkg-config`). rug's
  unused `complex` feature (and with it any need for MPC) is dropped.

  The manylinux wheel job now source-builds pinned GMP 6.3.0 / MPFR 4.2.2
  (sha256-checked) before FLINT, since AlmaLinux 8 ships 6.1 / 3.1. That also
  fixes the manylinux Release job, which had been failing since FLINT 3.5's
  configure started requiring GMP > 6.2.1. `setup-flint` does the same on any
  Ubuntu runner whose apt packages are too old (the 22.04 Lean job). A manual
  dispatch of the Release workflow from a branch other than `main` now builds
  and smoke-tests every wheel without publishing to TestPyPI, so changes to
  the wheel build can be checked before they merge.

- **CI and the manylinux wheels now build a pinned FLINT 3.5.0.** Ubuntu
  24.04's `libflint-dev` is 3.0.1, and the wheel job previously fell back to
  building **2.9.0**. FLINT absorbed Arb in 3.0 but rewrote the `acb_theta`
  API in 3.2, and `build.rs` probes the symbol table and silently stubs the
  `theta` module when those entry points are absent — so the old configuration
  would have shipped wheels with theta quietly missing, and passed a CI suite
  that executed no theta at all. New `.github/actions/setup-flint` builds and
  caches a pinned release, prints which probe symbols are present, and the
  wheel build now fails loudly if `acb_theta_ql_exact` is absent.
  Later in the cycle the pin moved to FLINT 3.6.0 (previous entry).

- **The manylinux wheels' GMP is built with `--enable-fat`.** Since the wheels
  started shipping a source-built GMP 6.3 (one GMP shared by rug and FLINT),
  that GMP was configured without `--enable-fat`, which tunes its assembly to
  the build runner's CPU; `auditwheel` then ships it to every user, and an
  older CPU would take SIGILL on the first bignum multiply. A fat build carries
  every x86_64 kernel and selects one at load time.

- **Rust 1.99's deprecation of `AtomicU64::fetch_update` is allowed, not
  followed.** CI builds with `-D warnings`, and Rust 1.99 (stable since
  2026-10-01) deprecates `fetch_update` in favour of `try_update`, which does
  not exist on older toolchains; the two call sites keep `fetch_update` and
  allow the lint, so the crate still builds on the toolchains it supported.

### Testing and tooling

- **The release wheels are built and smoke-tested on pull requests.** The
  Release workflow ran only after a merge, so a wheel-only break was invisible
  to PR CI — the `PyPyIndex_Check` import failure under *Fixed* shipped in
  every release wheel for 13 merges. A path-filtered `release-wheel-smoke.yml`
  now builds one manylinux and one Windows py3.12 wheel with the exact release
  steps on every PR that touches the build, and smoke-tests them (import, a
  `10**30` integer, the capability flags, `tests/smoke_readme.py`). The build
  and smoke jobs live in a read-only reusable `release-wheels.yml` with no
  upload step, so the PR check gets only `contents: read` and works for forks;
  `release-build.yml` keeps its triggers and its three publish jobs, so
  publishing is unchanged.
- **Kani bounded model checking** of the pure-Rust integer kernels. Harnesses
  live in `#[cfg(kani)] mod verification` blocks next to the code they check:
  `modular` (`mul_mod`, `pow_mod`, `mod_inverse_u64`, the machine-word half of
  `crt_combine`, `ModularValue` arithmetic, and panic freedom of `is_prime`
  for every `u64`), the `holonomic::modular` word arithmetic, the GF(p)
  helpers in `jacobian_torsion`, `puiseux`'s gcd/lcm, the two integer square
  roots, `expansion_products` and `boundary::ceil_div`. Each harness states
  the exact input range it covers; the ones named `*_full_width` cover every
  value the precondition allows and run on every PR (`.github/workflows/kani.yml`),
  the narrower functional-correctness ones run nightly. See TESTING.md § 7.
  `is_prime`'s Miller–Rabin round moved into a private helper so the two
  loops can be checked separately (behaviour unchanged); `crt_combine`'s
  `u64` step likewise.
- **Kani, second round.** Harnesses for the fixes above, plus the
  telescoping search's flat index, `holonomic::modular::prime_power`, the
  interpreter's flat program (any program that passes the new
  `is_well_formed` check — which `compile` now `debug_assert`s — runs in
  bounds) and the rug ⇄ FLINT limb buffer, checked with FLINT's
  `fmpz_bits`/`fmpz_get_ui_array` stubbed by Rust models of their contracts.
  Loops that cannot be unrolled at full width (Euclid in `gcd_u64`, trial
  division to `√n` in `elliptic_output`) carry `kani::loop_invariant`s,
  compiled in only with `ALKAHEST_KANI_LOOP_CONTRACTS=1`; their
  `*_inductive_full_width` harnesses run as a second Kani step on every PR.
  Harnesses whose runtime has not been measured run nightly only, and the
  ones that did not close on the CI runner were removed; TESTING.md § 7 lists
  both, and documents the loop-contract and FFI-stubbing patterns.
- The cancellation tests moved out of the `alkahest-cas` unit-test binary
  into `alkahest-core/tests/budget_cancel.rs`. The cancel flag is
  process-wide, and `simplify` stops rewriting while it is set. So any test
  that happened to be simplifying at that moment got an unsimplified answer.
  `algebra::quaternion_tests::the_hamilton_product_table` failed `k² = -1`
  that way, intermittently, in full `cargo test --workspace` runs: in about 1
  run in 4 when run next to the cancel tests alone, and in 0 of 500 after
  the move.
- Proptests pin the new rug ⇄ FLINT conversion against the old decimal-string
  one for integers from 0 to ~12 800 bits (plus `0`, `±1`, `i64::MIN/MAX`,
  `u64::MAX`, `±2^64` and FLINT's inline/heap boundary at `2^62`), through
  FLINT arithmetic, polynomial coefficients, and `fmpq` rationals.
- The nightly proptest job (`PROPTEST_CASES=50000`) no longer aborts on
  "Too many global rejects": nine properties whose `prop_assume!` rejected more
  than ~2% of draws now draw valid inputs directly or filter at the strategy.
  The kernel's `round_trip` property compares against the canonical form
  `intern` now stores (a denominator-1 rational reads back as an integer).
- 201 new Rust tests (46 `ffield`, 60 `group`, 95 `funcfield`) and a
  17-case `tests/silent_errors/corpus/function_fields.py`. The silent-error
  gate reports 0 silent errors across 558 cases.
- GF(2) is pinned end to end against the binary Hamming [7,4,3] code — rank,
  nullspace, rank-nullity, then all 16 codewords brute-forced to confirm the
  minimum distance is 3 — rather than only against matrix shapes.
- `dim L(n·∞)` on `y² = x⁵ + 1` is pinned by counting monomials of bounded
  pole order, which is independent of the Riemann–Roch equality and so covers
  `n ≤ 2g − 2`, where that equality determines nothing.

## 3.11.0 — 2026-09-15

### Silent errors fixed — do results you already computed need rechecking?

- **`E[f(X)]` over a bounded support integrated from `a` to `a`.**
  `prob/expect.rs`'s `map_bound` maps an `x`-bound through the distribution's
  reduction, and short-circuits when the bound *is* a support endpoint — where
  `ζ = ξ⁻¹` would be `log 0`. It chose which reduction endpoint to return by
  asking whether the support endpoint was `+∞`, which is right for every law
  unbounded above and wrong for every law that is not. `Uniform(a, b)` and
  `Beta(α, β)` have a finite upper endpoint, so the **upper** bound was mapped
  to the reduction's **lower** one and every integral collapsed: the claim was
  `0` for every `f`. The numeric gate caught it, so what a caller saw was a
  false `E-PROB-005` on `E[X]`, `E[X²]`, `E[e^X]` over any `Uniform` or `Beta` —
  and a plausible number wherever the wrong value coincided with the right one.
  `E[max(X−K,0)]` over `Uniform(0,2)` is the sharp case: only the outer bound is
  mis-mapped, so the upper piece came out as the mirror image
  `(K−a)²/(2(b−a))` instead of `(b−K)²/(2(b−a))`. The two are equal at exactly
  one strike, `K = (a+b)/2`, which is the strike a hand-picked example uses.
  `map_bound` now takes the corresponding reduction endpoint as an argument
  instead of inferring it. `mean`, `variance` and `moment` were never affected
  (they go through the moment table), and the unbounded routes — Black–Scholes,
  Bachelier — are unchanged. Against mpmath at 40 dps: `E[X²]` over
  `Uniform(0,2)` is `4/3`, over `Beta(2,3)` is `0.2`, `E[e^X]` over
  `Uniform(0,2)` is `3.194528049465325`.

- **A `RootSum` printed as a bare `Σ`, and `(Σ f)²` rendered as `Σ f²`.**
  `ExprData::RootSum` emitted `\sum_{v : p = 0} body` with the body unwrapped
  and the whole rendering reported at `PREC_ATOM`. A big operator's body extends
  to the right, so neither held. With `p = c²−2` and `f = c·ln(x+c)`,
  `latex((Σ_c f)²)` and `latex(Σ_c f²)` were character for character the same
  string — `\sum_{c \, : \, c^2 - 2 = 0} c \ln\!\left(x + c\right)^2` — for two
  expressions that differ by 34 % at `x = 3` (`2.09612497261837…` against
  `2.81728880292489…`). Unicode collided identically. This is reachable from
  `integrate`: a rational function with algebraic residues returns a `RootSum`
  as its logarithmic part. An `Add` body was the second half of it —
  `Σ_c (c+1)` printed `Σ_c c + 1`, which reads as `(Σ_c c) + 1`. The operator
  now sits at `PREC_ADD`, so `latex_wrap`/`unicode_wrap` bracket it under `^`,
  `*` and `/`, and the body is wrapped at `PREC_MUL`, so an `Add` is bracketed
  and a product is not (`Σ_c c·ln(x+c)` is unchanged).

- **The Unicode piecewise block never closed its brace.** `unicode_piecewise`
  opened with `{`, ended in its default branch, and claimed `PREC_ATOM`, so an
  exponent landed on the last branch: `piecewise([(x<0, x+1)], 2x)` squared
  rendered as `{ x + 1  if x < 0 / 2·x  otherwise²`, i.e.
  `{x+1 if x<0, (2x)² otherwise}` — a different function, which at `x = −3` is
  `−2` where the expression printed is `4`. The LaTeX side has
  always been self-delimiting (`\end{cases}`); the block now closes with ` }`,
  which is what makes it an atom.

  `tests/silent_errors/corpus/` gains seven cases across `probability` and
  `printing`, each with its control: a control that fails if the `RootSum` fix
  brackets every sum, one that fails if the piecewise fix hoists a branch's own
  exponent out of the block, and one that fails if the `expectation` fix
  disturbs an unbounded support.

- **An exact integer exponent survives numeric evaluation.**
  `ak.eval_expr(x ** (10**30 + 1), {x: -1})` returned **`1.0`**. The exponent
  is odd, so the answer is `-1`. Since #376 the *expression* holds the exponent
  exactly — `ExprPool::integer` is `rug`-backed and unbounded — but every `f64`
  evaluator reduced it to a double before computing, `10**30 + 1` rounds to
  `1e30`, and `1e30` is even. A clean, plausible, confidently-returned number
  with the wrong sign, which no numeric probe downstream can distinguish from
  the truth.

  What rounding an integer exponent to `f64` destroys is exactly one thing that
  changes the *answer* rather than its precision — the parity, and only for a
  negative base — so `kernel::pow_f64` corrects that and nothing else. Measured:

  | | before | after |
  |---|---|---|
  | `eval_expr(x**(10**30+1), {x: -1})` | `1.0` | `-1.0` |
  | `eval_expr(x**(2**53+1), {x: -1})` | `1.0` | `-1.0` |
  | `eval_expr(x**(10**30+1), {x: -0.5})` | `+0.0` | `-0.0` |
  | `evaluate(…, mode="complex")` at `-1` | `1+0j` | `-1+0j` |
  | `evaluate(…, mode="exact")` at `-1` | `E-EVAL-003` | `Fraction(-1, 1)` |
  | `evaluate(x**(10**12), {x: 2}, mode="exact")` | **`SIGABRT`** | `E-EVAL-012` |
  | `eval_expr(x**(10**30+1), {x: 2})` | `E-EVAL-009` | `E-EVAL-009` (unchanged) |
  | `x**3`, `x**(10**30)`, `x**(2**60)`, `x**1e30` | unchanged | unchanged |

  The boundary: where the *magnitude* is representable the answer is now
  correctly signed; where it is not, the overflow is `±inf` and every checked
  entry point turns it into `E-EVAL-009`. `(-1)` to a `10**30` power is a
  number; `2` is a refusal.

  Each path, and what it was:

  * `eval_expr` / `eval_interp` / `eval_interp_checked`, `eval_f64`, and the
    two snapshot interpreters behind `compile()`'s fallback tier — all
    `base.powf(exp)`, all wrong. Fixed through one shared `pow_f64`.
  * `eval_complex_f64` — worse: `n.to_i64().unwrap_or(0)`, so an exponent
    wider than `i64` silently became **zero** and every such power evaluated to
    `1 + 0i` whatever the base. A real base is now exact by parity; a base off
    the real axis is a refusal, because `n·θ mod 2π` past `2^63` has no correct
    bits left in a double.
  * `eval_exact_rational` — refused any exponent wider than `i64` as
    `E-EVAL-003` "only integer exponents are supported", for an exponent that
    is an integer; and for a *narrower* one it tried to build the result, so
    `evaluate(x**(10**12), {x: 2}, mode="exact")` **aborted the process**
    (GMP calls `abort()` on a failed allocation — no `except` catches that).
    Now `0`, `±1` are answered at any exponent, and anything whose exact result
    would exceed 2^24 bits is `E-EVAL-012`.
  * The Cranelift and LLVM backends lower the exponent to an `f64` constant and
    cannot see the node, so an expression carrying one is compiled at the
    interpreter tier — `compile_tier()` reports the downgrade.
  * `emit_c_expr` emitted `pow(x, 1e30)`, so the generated C disagreed with
    `eval_expr` on the same node. It now emits
    `copysign(pow(fabs(x), 1e30), x)` for an odd exponent and
    `pow(fabs(x), 1e30)` for an even one — the double carries the magnitude,
    which is all it was ever able to carry, and the sign comes off the exact
    node. Verified by compiling both forms with `cc`: the old one prints `1` at
    `x = -1`, the new one `-1`, and both still print `inf` at `x = 2`.
  * `eval_interval` / `ArbBall` — **already sound**, and unchanged. It declines
    (`E-EVAL-010`) or widens to an unbounded ball rather than narrowing wrongly.
  * **Not changed**: the StableHLO emitter (`stablehlo/mod.rs`, the
    `stablehlo.power` fall-through) and the PTX emitter (`jit/nvptx.rs`, the
    `__nv_pow` fall-through) have the same shape. Unlike the C emitter, neither
    emitted program can be executed here — MLIR needs `mlir-opt` and PTX needs
    the `cuda` feature and a GPU — so the fix is left to a change that can
    measure its own result.

  Cost, measured rather than assumed: the fast path is one `fabs` and one
  predictable compare, and the exponent node is never looked at below `2^53`.
  A `powf` call goes from 22.78 ns to 23.09 ns (+1.4%, min-of-40 batches),
  which against the ~190 ns a `Pow` node costs in the interpreter is under
  0.2%; `jit/interp_poly_deg19` shows no change outside run-to-run noise.

  Also: `evaluate(expr, {x: 0.1}, mode="exact")` reported `E-EVAL-001`,
  *unbound symbol*, for a symbol that was bound — exact mode ran against the
  partial binding map it had built before rejecting the float. It is now
  `E-EVAL-002`.

- **`matrix_exp` was wrong for every defective matrix, and `jordan_form`
  returned a `P` that was not a basis.** Both shipped in 3.10.0.
  `jordan_block_exp` wrote `e^λ·λᵏ/k!` where `e^J = e^λ·Σ Nᵏ/k!` requires
  `e^λ/k!` — it substituted the eigenvalue for the nilpotent power. A nilpotent
  block (`λ = 0`) lost its off-diagonal entirely and collapsed to the identity;
  `[[2,1],[0,2]]` picked up a spurious factor of 2; a block with `λ = 1` was
  correct *by luck*, because `λᵏ = 1` hides the defect. Independently,
  `jordan_matrix_exp` read the superdiagonal at `(i, i+sz)` instead of
  `(i+sz-1, i+sz)`, so a 3×3 Jordan block split into a 2×2 and a 1×1.

  `jordan_form` was wrong differently: for one eigenvalue owning two blocks of
  the same size, both chains were generated from the same `ker(M−λI)^s` and took
  the same basis vector, so `P` had duplicate columns. `J` was right, `P` was
  not a basis, `M = P·J·P⁻¹` was false and `P⁻¹` did not exist — and it was
  returned anyway with nothing to say so.

  `e^{At}` now routes diagonal → `diagonalize` → **Putzer**, with no Jordan form
  on the exponential path at all (`matrix/putzer.rs`, lifted out of the ODE
  module, which now shares it). The one undecidable question — whether
  `λᵢ − λⱼ` vanishes — is reported through the new
  `matrix_exp_side_conditions()` rather than assumed. An assembled `P` whose
  rank can be *proven* deficient is refused (`E-LINALG-008`); positive evidence
  only, so a symbolic `P` of undecidable rank is not newly refused.

- **Eight more wrong answers in `matrix/`, found by comparing against an outside
  oracle for the first time.** The corpus had 19 `linear_algebra` cases and not
  one of them compared a matrix function against anything external, which is how
  a 60%-wrong `matrix_exp` shipped. A sweep of 351 randomised matrices × 21
  operations against sympy found, with the rate on the then-current `main`:

  | operation | defect | wrong |
  |---|---|---|
  | `rational_canonical_form` | companion coefficients written down the last **row** instead of the last column; `rcf(diag(1,2))` gives `det C = 0` against `det M = 2` | 228 / 351 |
  | `lu` | `L`'s multipliers were not moved when a pivot swap moved their rows, so row 1 of `L·U` is not a row of `A` at all | 105 / 351 |
  | `qr` | Gram–Schmidt filled a dependent column with the zero vector, so `Q·R = A` held — which is why every existing check passed — while `QᵀQ = diag(1,0)` | 62 / 304 |
  | `row_space` | returned rows of `m` at echelon pivot indices; `row_space([[0,0],[1,0]])` returned the zero vector as a basis of a 1-D space | 58 / 351 |
  | `minimal_polynomial` | did not advance `Mᵏ` past a zero constant term — `minpoly(0₂ₓ₂) = λ²` | 7 / 351 |
  | `cholesky` | never checked symmetry: `cholesky([[1,5],[0,1]])` returned the identity, a factorisation of something other than its input | — |
  | `cholesky` | refused `2I` claiming "not symmetric positive definite" — a refusal stating a falsehood | — |
  | `diagonalize` | refused every matrix with an irrational spectrum, while `eigenvects` returned a complete eigenbasis for the same matrix and `jordan_form` returned a diagonal `J` — the library contradicted itself | 53 → 89 answered |

  The `qr` case is the argument for oracle comparison in one line: the
  factorisation identity `Q·R = A` was true, so every test that checked it
  passed while `Q` was not orthogonal.

- **A boundary face is not zero where the summand has no value.**
  `telescoping2d/boundary.rs` promised in its own header to check three
  defeaters of a face's vanishing. Two were present but limited to *identical*
  vanishing along the face; the third — another `Γ` factor with `e > 0` poling
  where the `1/Γ` zeroes — was not checked at all, because `face_vanishes`
  skipped every factor whose argument still moved with `n`. The module had also
  never inherited the interior-pole guard the single-sum engine gained in 3.10.
  `F(n,k) = C(10,k)·Γ(n−k+1)/Γ(n+1)` over `k = 0..10` reported `"vanishes"` and
  licensed `110·S(11) = 100·S(10)`, false by exactly `1/9!` — which is the value
  of the face the verdict called zero. Verified in exact rational arithmetic
  from the definition. The refusal is now shape-based and costs the
  `C(10,k)·(n+1)_k` family a verdict it used to get; that is documented in the
  module header rather than left to be discovered.

- **Every printed form now re-reads as the expression that was printed.** A
  printer that emits something which parses back as different mathematics is a
  wrong answer with extra steps. `2·3^n` printed as `2 3^n`, which typesets as
  `23^n` — **12167 against 54**. `x·(−1.5)` printed as `x -1.5`, which reads as
  `x − 1.5` — **0.5 against −3**. `Mul[x,x]` set as juxtaposed `x x`, and
  `unicode_str` emitted a spurious `(1 + x·x)¹`.

  `kernel/printer_roundtrip.rs` now prints, re-reads and compares — structurally
  where it can, numerically at five sample points otherwise — across 4000 plain,
  2028 LaTeX and 2028 Unicode forms, with **0 mismatches**. The typeset forms
  are read back the way a page reads them: math mode discards whitespace, so a
  fused `2 3` → `23` counts as a failure rather than being assumed away.

- **`zeilberger`'s boundary verdict no longer reads a zero off `0 · ∞`.** An
  endpoint of `G(n,k)` is evaluated by order counting in `k`, and a strictly
  positive order was taken to mean "exactly zero, for every `n`". The count is
  an expansion in `k`, so it leaves behind the factors that no longer move with
  `k` at the endpoint — a `Γ(a·n + c)^e` list — and a `Γ` there with `e > 0` is
  *infinite* wherever its argument is a non-positive integer.
  `F(n,k) = C(10,k)·Γ(n−k+1)/Γ(n+1)` over `k = 0..10` is the shape: at `k = 11`
  the `1/Γ(11−k) = 1/Γ(0)` zero is real and so is the `Γ(n−10)` pole beside it,
  `G(9,11)` is `1/9!`, and `cert.boundary_at(0, 10)` returned `"vanishes"`. The
  recurrence that licensed has coefficients `9−n`, `−(n+1)²`, `(n+1)(n+2)`,
  whose `n = 9` instance — leading coefficient zero — reads
  `110·S(11) = 100·S(10)` about two well-defined numbers. In exact rational
  arithmetic `S(10) = 9864101/3628800`, `S(11) = 4697191/1900800`, and
  `110·S(11) − 100·S(10) = 1/362880 = 1/9!`. It is now `"unknown"`.

  The refusal is on the pole's **location**, not on the factor's shape: `Γ` is
  infinite exactly at the non-positive integers and every coefficient is an
  integer, so a fractional constant term is out of reach, `a > 0` puts the last
  pole at `n = ⌊−c/a⌋`, and `a < 0` puts one at every large `n`. A binomial's
  `Γ(n+1)` has its poles at `n ≤ −1`, so every classical natural boundary is
  untouched — `C(n,k)`, `C(n,k)²`, Franel, Dixon, Apéry, `2^k·C(n,k)`,
  `C(n,k)·C(m,k)`, `C(2n,k)` still `"vanishes"`, `C(n,k)/(k+1)` still
  `"nonzero"` — including the Pochhammer family `C(10,k)·(n+1)_k`, which the
  `m`-index module's blunter shape-based test for the same defect gives up.

  The cost, measured rather than assumed: summands whose endpoint zero really
  is multiplied by something that blows up on the domain — `Γ(n−k+1+d)/Γ(n+1)`
  and `2^k·C(m,k)·Γ(n−k+1)/Γ(n+1)` against a fixed-length range, `C(n−m,k)` for
  `m > 0` — were `"vanishes"` and are now `"unknown"`. Some of those had a true
  recurrence on a smaller domain: `Σ_{k=0}^{n} C(n−3,k)` does satisfy
  `S(n+1) = 2·S(n)` from `n = 3` on. Reporting that as a narrowed
  `boundary_valid_from` instead of refusing would be strictly better and is not
  what this change does; a refusal is the honest answer until it exists.


- **`Expr.__pow__` and the arithmetic dunders keep an exact Python number
  exact.** pyo3's `extract::<f64>()` is not a test for "is a float" — it goes
  through `__float__` — and the coercion helpers took that arm before any exact
  one. So:

  | input | before | after |
  |---|---|---|
  | `x ** (10**30 + 1)` | `x^1e30` — the `+ 1` gone, an exact integer power turned into a float one | `x^1000000000000000000000000000001` |
  | `x ** Fraction(1, 3)` | `x^0.3333333333333333` | `x^(1/3)` |
  | `x ** Decimal("0.1")` | `x^0.1` (the double, which is not one tenth) | `x^(1/10)` |
  | `x * (10**30 + 1)`, `x + …`, `x - …`, `x / …`, `subs`, `Matrix` scalars | same loss | exact |

  The kernel never forced it: `ExprPool::integer` and `ExprPool::rational` are
  `rug`-backed and unbounded. What the loss destroyed was the *node* —
  `eval_expr` reduces every exponent to an `f64` anyway, so a numeric probe
  cannot see it, but `integrate`, `puiseux_series` and the polynomial converters
  all read an exponent structurally and none of them can recognise a float power
  as the exact one that was written.

  A Python `float` is still a float node, and a NumPy `float32`/`float64` still
  follows `float` — `0.1` means the double, not 3602879701896397/36028797018963968.
  `Fraction(4, 2)` interns as the integer `2`, not as `Rational(2, 1)`, which is
  a distinct node that structural matches on an integer exponent would miss.

  Two other `__pow__` defects fell out of routing it through the same
  `coerce_scalar` the other operators use: `pool_a.symbol("x") ** pool_b.symbol("y")`
  read the second pool's raw `ExprId` in the first pool and returned `x^x`
  instead of the pool-mismatch error every other operator raises, and
  `pow(x, 2, 5)` silently discarded the modulus. Both are now errors.

### Added

- **Probability distributions, expectations and moments.**
  `alkahest.experimental.Distribution` over nine laws — `Normal`, `LogNormal`,
  `Uniform`, `Exponential`, `Gamma` (shape–scale), `Beta`, `Bernoulli`,
  `Binomial`, `Poisson` — with `pdf`, `cdf`, `quantile`, `mean`, `variance`,
  `moment(n)`, `support`, `constraints`, and a free `expectation(f, var, dist)`.
  Every closed form is checked against quadrature of its own defining integral
  before it is returned; `E-PROB-006` when that integral diverges (decided
  *before* the symbolic work, so the answer is "no value exists" rather than
  "the integrator declined"), `E-PROB-005` when an assembled form could not be
  confirmed.

  `max(x − K, 0)` is handled by cutting the support at the kink, which is what
  makes `expectation(max(S − K, 0), S, LogNormal(μ, σ))` come out as
  Black–Scholes.

- **Characteristic and generating functions, with the region of convergence
  reported rather than assumed.** `characteristic_function(t)`,
  `moment_generating_function(t)`, `cumulant_generating_function(t)`,
  `probability_generating_function(z)`, `cumulant(n)`, `factorial_moment(n)`,
  `skewness()`, `excess_kurtosis()`.

  This is where a table lookup and a correct answer part company.
  `M_X(t) = λ/(λ−t)` for an `Exponential(λ)` holds **only on `t < λ`**; outside
  that strip the same expression is finite, clean and the value of no integral.
  A decidably out-of-strip argument refuses; an undecidable one publishes
  `λ − t > 0` on `prob_side_conditions()`. The log-normal MGF does not exist for
  any `t > 0` and refuses rather than completing the square anyway. A PGF is
  refused for a distribution not supported on the non-negative integers, naming
  the support, rather than manipulating `E[z^X]` formally.

- **Entropy, KL divergence and cross-entropy**, over the same nine laws:
  `Distribution.entropy(base=None)`, `kl_divergence`, `cross_entropy`,
  `mutual_information_independent`.

  Differential entropy is not Shannon entropy and the library does not pretend
  otherwise: the support decides which is computed, the derivation log says
  which, and `h` is not clamped non-negative — `Uniform(0, ½).entropy()` returns
  `log ½ = −0.693`. `h` is not invariant under a change of variables either;
  `h(LogNormal(μ,σ)) − h(Normal(μ,σ))` is `μ`, asserted on the expression rather
  than on two numbers. `D(P‖Q)` is gated on support containment **before** the
  closed form is applied: `D(Uniform(0,1)‖Uniform(0,½))` is `+∞`, where
  substituting into the formula gives `log ½` — a negative divergence.

- **Vector calculus over orthogonal charts, and Hamilton quaternions.**
  `gradient`, `divergence`, `curl`, `laplacian`, `vector_laplacian`, `dot`,
  `cross`, `norm`, `scale` and friends over `cartesian`, `cylindrical` and
  `spherical` charts, plus `from_embedding`, which *derives* the scale factors
  from a Cartesian parametrisation and checks orthogonality — there is
  deliberately no constructor taking scale factors directly, because that is the
  input you cannot validate. Fields are physical components in the local
  orthonormal frame.

  Quaternions get the Hamilton product, conjugate, norm, inverse, `normalize`,
  `rotate`, and conversions to and from rotation matrices and axis–angle form.

  Verified three ways at random *ugly* points, because scale-factor errors
  vanish at `θ = π/2`, `φ = 0`, `ρ = 1`: the vector identities in every chart,
  the published cylindrical and spherical forms from Arfken & Weber and
  Griffiths, and a Cartesian round trip with components rotated into the local
  frame — the last being the only check sensitive to handedness, and the one a
  self-consistent-but-wrong set of scale factors cannot pass.

### Fixed

- **The `erf` and Fresnel antiderivatives carry their constants exactly.**
  `integrate/special.rs` built `√π/2`, `√(π/2|A|)` and `√(2|A|/π)` in `f64` and
  dropped them into the pool as float literals, even when the integrand was
  exact. `√π/2` became `0.8862269254527579`, and once it did, nothing
  downstream could put it back:

  | | before | after |
  |---|---|---|
  | `∫exp(−x²) dx` | `0.8862269254527579·erf(x)` | `(√π/2)·erf(x)` |
  | `∫exp(−2x²) dx` | `0.6266570686577501·erf(1.4142…·x)` | `(√(π/2)/2)·erf(√2·x)` |
  | `∫x²·exp(−x²) dx` | `−x·e^{−x²}/2 + 0.886…·erf(x)/2` | `−x·e^{−x²}/2 + (√π/4)·erf(x)` |
  | `∫sin(x²) dx` | `1.2533141373155001·S(0.7978…·x)` | `√(2/π)⁻¹·S(√(2/π)·x)` |
  | `∫exp(−a·x²) dx`, `a > 0` | `0.886…·erf(√a·x)/√a` | `(1/2)·√(π/a)·erf(√a·x)` |

  The cost was not cosmetic. `√(π/2)/√(2π)` is exactly `1/2` and is nothing at
  all once one side is a float, so every closed form built on top of these
  stopped closing. `E[e^X]` for `X ~ Normal(μ, σ)` — the moment generating
  function, textbook `e^{μ+σ²/2}` — came back as
  `2·√(2π)⁻¹·e^{μ+σ²/2}·1.2533141373155001`, a product of constants that *is*
  `1` but was `1 + 2·10⁻¹⁶`; it is now `exp(μ + σ²/2)` as returned, with no
  simplification asked for. `E[max(S−K,0)]` under a `LogNormal` now expands to
  the Black–Scholes formula, `e^{μ+Σ²/2}Φ(d₁) − KΦ(d₂)`, where before the
  `1.2533141373155001/√(2π)` pairs survived every simplifier.

  The exact constant is spelled as a single radical, `√(π/(−A))/2` rather than
  `√π/(2√(−A))`, precisely so it cancels against the `√(2π)` of a Gaussian
  density by ordinary power arithmetic.

  **No false exactness.** A coefficient the caller wrote as a float stays a
  float — `∫exp(−0.5·x²) dx` keeps its `0.5` — and a coefficient whose sign is
  only decidable numerically (`1 − √2`) still goes through the `f64` route it
  always did. What changed is that an exact integrand now gets an exact answer.

  **Behaviour change to plan for.** These answers now name `pi`, which is an
  ordinary symbol in alkahest rather than a distinguished constant node, so a
  caller that evaluates one must bind it: `eval_expr(F, {x: 0.5, pi: math.pi})`.
  That was already true of every other answer in the library that names `π`
  (`∫_{-∞}^{∞} dx/(x⁴+1) = π/√2`, among others); it is newly true of the
  Gaussian and Fresnel antiderivatives.


- **`parse` no longer panics on a truncated exponent.** The Rust lexer
  (`alkahest-core/src/parse.rs`) consumed `e`/`E` and an optional sign
  unconditionally once it had seen a digit, so `"1e"` lexed as the number
  `"1e"`; `nud` then called `"1e".parse::<f64>().unwrap()` on an `Err` and the
  parser **aborted the process**. The same held for `"1E"`, `"1e+"`, `"1e-"`,
  `"2.5e"`, `".5e"` and `"1.e"` — a parser that panics on a two-character string
  is unusable on text the caller did not write, which is the only kind of text a
  parser is for. They are now `E-PARSE-001` with a span over the malformed
  literal, like every other piece of malformed input.

  Deliberately *not* a backtrack: `2e` is an error, not `2 * e`. Implicit
  multiplication is a separate grammar decision, and reading a typo'd exponent as
  a product with Euler's number is the kind of guess this parser should not make.

  `"1."`, `"1.e5"` and `"1e999"` were never affected — `f64::from_str` accepts
  all three — and still parse. Python's parser (`python/alkahest/_parse.py`) has
  always rejected these shapes by grammar, so nothing on the Python surface
  changed; the two hand-maintained parsers now agree, which they did not before.


- **The transform, ODE and series engines say *why* they declined.** Eight
  conversion functions in `alkahest-py/src/lib.rs` ended at
  `PyValueError::new_err(e.to_string())` — a bare `ValueError` with no `.code`,
  no `.remediation`, no `.span` — covering `laplace_transform`,
  `fourier_transform`, `z_transform` and their inverses, `dsolve`,
  `dsolve_system`, `series_solve`, `asymptotic_expand` and `Fps`. A caller
  could not tell "this Laplace transform's causality hypothesis is refuted"
  from "this integrand is not in the table yet" without matching English prose,
  and those two call for opposite next steps.

  All eight now go through `make_structured_err`, with three new exception
  classes: `TransformError` (`E-TRANSFORM-*`), `AsymptoticError`
  (`E-ASYMPT-*`) and `FpsError` (`E-FPS-*`). `dsolve`, `dsolve_system` and
  `series_solve` raise the existing `OdeError`, because they raise `E-ODE-*`
  codes and the library's rule is one Python class per code prefix. All of
  them subclass `AlkahestError`, which subclasses `ValueError`, so
  `except ValueError` around any of these calls is unaffected.

  Two codes are new, and they are the point of the exercise:

  | code | meaning |
  |---|---|
  | `E-TRANSFORM-004` | The unilateral hypothesis is **refuted**. `L{θ(t+1)}` is `1/s`, not the `e^{s}/s` the shift rule would emit, because the edge lies outside the range `∫₀^∞` sees; an advance factor `e^{+as}` on the inverse is the transform of no causal function. |
  | `E-TRANSFORM-013` | The Fourier entry's decay hypothesis is **refuted**. At a non-positive rate the defining integral diverges, and a negative Lorentzian amplitude transforms to the opposite sign *and* the opposite direction of growth from the tabulated form. |

  Both were previously folded into the same `NoRule`/`NotInvertible` code as an
  ordinary table miss. The distinction they draw is between a fact about this
  implementation, which a wider table would close, and a fact about the
  mathematics, which nothing will: a loop that retries the second retries
  forever. Neither is reported for a *symbolic* parameter — that cannot be
  decided, so it stays a side condition on `side_conditions` as before.

  `E-FPS-001` … `007` had codes but no `.remediation`; they have one now.


- **Fixed: `E-ODE-021` meant two incompatible things.**
  `ode::numeric::NumericOdeError::StepSizeTooSmall` and
  `ode::series_solve::SeriesError::IrregularSingular` both returned it, and the
  same collision ran across `E-ODE-020` … `025`. An agent told it can branch on
  stable codes would have read "the adaptive integrator gave up" as "this
  equation has no Frobenius series at this point". `REGISTRY`'s own
  `no_duplicate_codes` test could not see it — the registry listed each code
  once, and the second impl simply never appeared there.

  The `series_solve` block moved to `E-ODE-040` … `045`. That side moved
  because it had never surfaced: `series_solve` raised an uncoded `ValueError`,
  so nothing could have been reading it, while `NumericOdeError`'s codes have
  been on the wire with `.code` set. `scripts/check_error_codes.py` now fails
  on any code claimed by two `AlkahestError` impls, with an explicit
  `DELIBERATE_ALIASES` allowlist for the four that are genuinely the same fact
  (`PuiseuxError` reusing `E-SERIES-001..003`, and the two holonomic
  `InvalidInput`s sharing `E-HOLO-004`).


### Behaviour changes to plan for

- **Behaviour changes to plan for.** `x ** Fraction(1, 3)` now expands under
  `puiseux_series` (ramification 3) where it used to be refused `E-SERIES-005`,
  and `ak.series(x ** Fraction(3, 2), …)` refuses with `E-SERIES-004`
  (fractional valuation) rather than `E-SERIES-001` (`diff` has no rule for a
  float power) — the same refusal, for the right reason.


### Build and packaging

- **The LLVM JIT backend moves from LLVM 15 to LLVM 21.** This is a build-environment
  break, not an API break: no public Rust or Python signature changes, and
  `cargo semver-checks` reports no semver update required.

  - **inkwell was never the constraint.** inkwell 0.9 — already the pinned version —
    carries feature flags for LLVM 11 through 22. The version was one feature string,
    `llvm15-0-prefer-dynamic`. (inkwell 0.10 would gain nothing: it supports 12–22,
    i.e. it *drops* 11 rather than adding anything newer.)
  - **CI installs LLVM 21 from `apt.llvm.org`.** Ubuntu 24.04's universe stops at
    `llvm-19-dev`, so a new `.github/actions/setup-llvm` composite action adds the
    upstream repository and exports `LLVM_SYS_211_PREFIX`. It is an action rather than
    nine copies because nine jobs across five workflows build the `jit` feature. macOS
    pins `brew install llvm@21`, since Homebrew's unversioned `llvm` is already 22.
    LLVM 21 is also what RHEL 10 ships (`/usr/lib64/llvm21`), so a distro `llvm-devel`
    gives a contributor the right version with no extra repository.
  - **The NVPTX libdevice cleanup now uses the new pass manager.** LLVM 17 removed the
    legacy `PassManager`, so `--features cuda` did not merely warn on LLVM 21 — it
    failed to compile with four `no method named add_*_pass` errors.
    `run_libdevice_cleanup_passes` is rewritten onto `Module::run_passes` with the same
    four passes in the same order. **Verified on 2× RTX 3090 hardware:**
    `scripts/verify_cuda_on_gpu.sh` 9/9, `compute-sanitizer` memcheck / racecheck /
    initcheck / synccheck all `ERROR SUMMARY: 0`, and a 14-kernel PTX diff against an
    LLVM 15 build of the same tree gives **896/896 bit-for-bit identical device
    results**, the same set of out-of-line libdevice functions, zero `__nv_*` or
    `tanh` survivors, and 2–12 % *fewer* instructions. With the cleanup disabled, all
    14 kernels fail `ptxas` on LLVM 21 with the documented
    `llvm.nvvm.tanh.approx.f32` parse error — so the hazard is live on 21 and this
    pipeline is what removes it. Note nothing in CI builds `cuda`; that verification
    is a manual GPU-box step.
  - **The `+jit` and `+full` release wheels move from `ubuntu-22.04` to `ubuntu-24.04`.**
    This raises those two wheels' glibc floor from 2.35 to 2.39. They are
    `linux_x86_64`-tagged and attached to GitHub Releases only, never PyPI; the default
    PyPI wheel is unaffected and stays on 22.04. The `attach-optional-linux-wheels`
    artifact glob is updated to match, which would otherwise have silently stopped
    matching anything.
  - `AGENTS.md`'s headline build line no longer includes `jit`. It required LLVM dev
    headers that the line never mentioned, so a fresh contributor's first command failed
    on an LLVM error; `cranelift` already provides a JIT with no system dependencies.
    The `jit` invocation is documented beneath it with the prefix variable spelled out.

### Testing and tooling

- **The silent-error corpus is a package, not a 8,337-line file.**
  `tests/silent_errors/corpus/` holds one module per `Case.subsystem` (largest
  1,278 lines), `_shared.py` for the pool and the helpers more than one
  subsystem needs, and an `__init__.py` that discovers modules with `pkgutil`
  rather than listing them — so adding a subsystem is one new file and there is
  no shared registry to collide on.

  `corpus.validate()` runs at **import**, before any case executes: unique ids,
  callable `op` that binds with no arguments, non-empty `statement` and
  `verified_by`, a contract, and a `subsystem` matching the module the case was
  found in. The motivating failure was a merge that truncated a helper past its
  `return`, leaving `op` bound to `None`: the file still parsed, still formatted
  and still linted, and the only symptom was every case in the subsystem
  reporting `'NoneType' object is not callable` from inside the runner. It now
  fails collection naming the case. `test_corpus_structure.py` tests the guard,
  control case included.

- **The demo playground's recording pipeline filmed the wrong notebook.** Four
  defects, each of which failed quietly: cells were injected as plain base64 in
  a query string, where `URLSearchParams` decodes `+` as a space — so any
  payload containing a `+` failed to decode and the notebook silently fell back
  to the default starter cells; `atob` output was parsed as Latin-1, so every en
  dash and Greek letter became mojibake; `?autorun=1` ran exactly one cell,
  because the effect cleared a flag that was one of its own dependencies and
  React then ran its cleanup mid-loop; and the page opened two kernel sessions,
  so the import cell landed in one and the rest in the other. Printed tables
  were also being reflowed into prose by the markdown renderer.

  `demos/black_scholes.py` derives the Black–Scholes call price from a single
  `expectation(max(S-K, 0), S, LogNormal(μ, Σ))` call and checks it against the
  textbook formula built from `math.erf` (2.5e-15 over five parameter points),
  against `Φ(d₁)` for a delta obtained by symbolic differentiation, and against
  the Black–Scholes PDE, whose residual is ~1e-14.

## 3.10.0 — 2026-09-10

- **Series with a fractional valuation are expanded rather than refused.** New
  `alkahest.experimental.puiseux_series` /
  `alkahest_cas::experimental::puiseux_series`. `series` refused every
  expansion whose valuation is not an integer, because `Series` has no
  representation for one — honest, but the answers are standard:

  | input | before | after |
  |---|---|---|
  | `√x` | `E-SERIES-004` | `x^{1/2} + O(x⁵)`, ramification 2 |
  | `√(sin x)` | `E-SERIES-004` | `x^{1/2} − x^{5/2}/12 + x^{9/2}/1440` |
  | `(sin x)^{1/3}` | refused | `x^{1/3} − x^{7/3}/18 − x^{13/3}/3240` |
  | `sin(√x)` | refused | `x^{1/2} − x^{3/2}/6 + x^{5/2}/120 − x^{7/2}/5040` |
  | `√(x²+x³)` | refused | `x + x²/2 − x³/8 + x⁴/16`, ramification **1** |
  | `√(t⁻²+t⁻¹)` — `series`' own documented "unreachable" case | `E-SERIES-004` | order 8 in 48 ms |

  Ramification is the lcm of the exponents that come *out*, not read off the
  input, which is why `√(x²+x³)` reduces to 1. Every one of these agrees with
  `sympy.series` exactly.

  It is a sibling type, not a wider `Series`: `Series` is
  `pub struct Series(pub ExprId)` — publicly constructible, so a ramification
  field is a major semver break — and the internal `LocalExpansion` carries an
  `i32` valuation that `limit`, `gruntz`, `asymptotic` and `fps` all read, so a
  rational valuation there would have silently changed *limits*. `series.rs`
  gets no behaviour change at all, and an integer-exponent expansion returns
  the identical interned `ExprId` it did before, which is asserted rather than
  assumed.

  Verification is a **prefix ladder**: a single check against `O(h^order)` is
  vacuous for a good series — the residual falls under the `f64` floor before
  it can be measured — so every prefix is fitted against the first omitted
  term's exponent, with sample points derived from the claimed exponent. Where
  the shape allows, an exact `S^e` vs `f^e` comparison runs as well. Failure
  discards the expansion and returns `E-SERIES-006`. A test corrupts an
  expansion — scaling coefficients, shifting the valuation, dropping a term —
  and asserts each is rejected, so the ladder is known to be able to fail.

  `log x` and `√x·log x` still refuse with `E-SERIES-005`: those are
  Puiseux–*log* (transseries), and truncating `√x·log x` to `x^{1/2}` is
  opposite-sign and unboundedly wrong, not merely coarse.

- **An enclosure that could not bound a value reported that it *excluded* it.**
  `ArbBall` could return a NaN-radius ball whose `contains` answers `false` for
  every real number: `interval_eval((x^-3)^2, {x: ArbBall(-2.325, 1.0)})` gave
  `ArbBall(0.0 ± NaN)`, and `contains(0.006331864446927654)` was `false` even
  though `x^-6` on `|x| ∈ [1.325, 3.325]` ranges over
  `[7.400313e-4, 0.1848012]` and the queried value is the image of the box
  midpoint. The cause was `0 · ∞` in the radius of a product with an
  indeterminate operand. This is the failure the rigorous layer exists to
  prevent, and it is *directed*: `contains` is the documented way to
  cross-check a symbolic identity, so `false` reads as a refutation rather than
  as "no information". NaN can no longer escape; "no information" is
  canonically `[0 ± ∞]`, which `contains`/`lo`/`hi` read as the whole real line.

  Two lesser defects in the same layer: `powi` used repeated ball
  multiplication, so `[-1,1]²` gave `[-2,4]` instead of `[0,1]` and `[2,3]^-6`
  had no finite enclosure at all (sound, but unusable — now enclosed from the
  endpoints); and corner-built balls in `Div`/`pow_f`/`exp`/`log` were rounded
  to nearest with no outward bump, while `add_rounding_error` scaled its bump by
  `|mid|` alone, which covers nothing for a ball centred on zero. No runtime
  counterexample was constructed for the latter — it was found by inspection —
  and all such balls now round outward by 4 ulps of `|mid| + rad`.

  The rest of the layer was audited and held: ~8,000 randomised trials against
  mpmath at 40–60 dps, `mpmath.quad`, and exact sympy root isolation found no
  other containment violation. `budget_exhausted=True` still guarantees
  containment across 955 exhausted results; there is no `f64` fallback anywhere
  (`sign`, `round`, `arg`, the elliptic family and `atan2` all refuse rather
  than laundering a non-rigorous value); no false SOS certificate appeared in 15
  cases, and the Motzkin certificate is a real Reznick multiplier identity that
  expands to residual 0; and 500 polynomials checked against exact sympy
  produced no false root verdict and no false sign verdict in 2,000.

- **A certificate proved a recurrence for sums that do not exist.**
  `zeilberger` issued `boundary="vanishes"` — *"proved: the homogeneous
  recurrence holds for the sum"* — for `F(n,k) = C(n,k)/(k−3)` over `k = 0..n`.
  Computed term by term in exact rationals, `S(1) = −5/6` and `S(2) = −7/3`,
  while `S(3)` does not exist at all because the `k = 3` term divides by zero.
  At `n = 1` the licensed recurrence reads `4·S(1) − S(2) = 0`; it is `−1`, and
  solving it for `S(2)` gives `−10/3` against the true `−7/3`. Reproduced for
  `k−m` with m = 0..7, for `C(n,k)/(n−k)`, and for `C(n,k)/(k(k−2))`.

  The certificate is genuinely valid *as an identity in `Q(n)(k)`* — that is
  what makes it dangerous. The boundary analysis inspects `G` only at the two
  endpoints and the range-shift corrections, so a pole of `F` strictly inside
  the range is invisible to it and does not disturb the identity either; the
  defect is in the inference from certificate to sum. `summand_pole_inside` now
  counts orders exactly, with `Value::Pole` split out of `Value::Undecidable` so
  the refusal rests on positive evidence, and the verdict becomes `Unknown`
  naming the offending index. All 23 classical verdicts are unchanged.

  Also in this layer: `verify_wz_pair` refuted a true WZ pair (`F = n·k`,
  `G = k(k−1)/2`, both differences `k`) because `simplify` does not expand
  products and the comparison was structural — it now escalates to the exact
  `Q(n)(k)` normal form, which cannot turn a refutation into a spurious
  acceptance. `sum_definite(r**k, k, 0, n)` with symbolic `r` is now summed
  rather than refused, with `r ≠ 1` **recorded** as a side condition on the
  derivation step rather than assumed, and the expression raising `E-EVAL-009`
  at `r = 1` rather than producing a number.

  Every emitted `ZeilbergerCertificate` was checked against its own defining
  identity — 11 summands, 30 random non-integer points each at 60 dps, worst
  relative residual `5.4e-53`. None fails. 1,388 sums, products and recurrences
  checked against exact oracles produced no wrong answer.

- **A Fourier transform took the wrong square root, on fully literal input.**
  `try_lorentzian` set `a = numer/2` and verified `C₀ = a²` — a condition `a`
  and `−a` satisfy alike, while the true pair carries the sign:
  `F{2a/(a²+4π²x²)} = sgn(a)·e^{−|a||ξ|}`. So `F{−2/(1+4π²x²)}` at `ξ = 0.3`
  returned `e^{+|ξ|} = +1.3499` against a true `−e^{−|ξ|} =
  −0.7408182206817178660668738`, confirmed by `quadosc` and by the residue
  closed form to 25 digits.

  Three more in the same subsystem, each a value where a refusal was owed:
  `F{e^{+3|x|}}` and `F{θ(x)e^{+3x}}` returned finite answers for divergent
  integrals; forward Laplace applied the *unilateral* second-shift rule to
  negative shifts, so `L{θ(t+a)} = e^{as}/s` read `17.0084` at `a = 1.5, s =
  2.5` where the truth is `1/s = 0.4`, and `L{δ(t+a)}` read `42.52` for a
  quantity that is exactly `0`; and `L⁻¹{e^{+2s}/(s+1)}` returned
  `θ(t+2)e^{−2−t}` carrying the *unsatisfiable* condition `−2 ∈ NonNegative`.
  Relatedly, a symbol declared `Domain::Positive` **refuted** rather than
  discharged its hypothesis, and `π` was reported as a side condition
  (`L⁻¹{π/(s²+π²)}` → `π ≠ 0`), noise that hides the real ones.

  All six follow one rule: **a hypothesis and a refutation are different
  things.** An open condition is recorded and returned; a condition settled the
  wrong way is a refusal. `Genericity::refuted` now mirrors `holds`, and
  `Unknown` is never read as a refutation.

  The ℚ(params) decomposition added earlier in this cycle was audited
  adversarially and came through clean: 23 decompositions — degree caps,
  parameters in both numerator and denominator, nested parameters, a parameter
  making a factor vanish identically — all recombine exactly, and every side
  condition it reports (`ka ≠ ke`, `ω ≠ 0`, `ζ ≠ ±1`, `ω²(1−ζ²) > 0`,
  `a ≠ 0`, `a − b ≠ 0`) was verified complete by evaluating the answer inside
  *and* outside the region it claims.

- **Three code generators emitted a different function than the one they were
  given.** `horner` and `emit_c` both read `UniPoly::coefficients_i64`, whose
  own documentation says it overflows silently, so `horner((x+1)^80)` at `x = 1`
  returned `2.12e20` where the answer is `2^80 = 1.2089258196146292e24` —
  `C(80,40) = 1.0751e23` does not fit in an `i64` — and `(2^70+3)·x²` became
  `3·x²`, wrapped mod 2^64. `to_stablehlo` lowered any coefficient past `i64` to
  the constant `0`, emitting valid MLIR for `x·0 + 1` given `2^70·x + 1`, and
  separately emitted MLIR that does not parse (`dense<1e30>`; MLIR requires a
  decimal point — confirmed by running `mlir-opt` 15.0.4, which rejects `1e30`,
  `1e16` and `5e-324` while accepting `1.0e30`). The same class had already been
  fixed for `PyUniPoly.coefficients`; these callers were missed.

  Underneath them, every f64 evaluator read constants through `rug::to_f64`,
  which truncates toward zero: `10^30` evaluated to `9.999999999999999e29` and
  `2/5` to `0.39999999999999997`, where correct rounding gives `1e30` and `0.4`.
  The emitted C was *right* here — it writes the exact decimal and lets the C
  compiler round — which is precisely how the pair disagreed. A rational with
  numerator and denominator both past the f64 range became `NaN` in three paths
  (`(3·10^400+1)/(2·10^400)` is `1.5`, but `numer.to_f64()/denom.to_f64()` is
  `inf/inf`), and `emit_c_expr` emitted bare `inf`/`-inf`/`NaN`, none of which
  is a C identifier, so the output did not compile.

  Two more: `Γ` refused across thirty units of its own domain (`Γ(170) = 169!`
  is finite in f64, but the Lanczos `t^(x−0.5)·e^{−t}` overflows in the first
  factor at `x ≈ 142.3`) — an honest refusal, but a false one; and a unary
  `numeric_f64` kernel answered a binary call, `pool.func("sin",[x,y])`
  returning `sin(x)`, where the *ball* kernels already declined with a comment
  explaining why.

  The audit that found these compared **606 expressions × 17 points = 10,421
  evaluation points bit-exactly** across ten paths, compiled the emitted C with
  `cc -Wall -Werror` and ran it, and fed the StableHLO through a real MLIR
  parser. What it did *not* find matters as much: `numpy_eval_par` is
  bit-identical to `numpy_eval` up to 10⁶ points; Cranelift, the snapshot
  interpreter and `eval_interp` agree bit for bit; and in all 10,421 points the
  compiled paths never returned a wrong finite number where the interpreter
  refused — only `NaN`/`±inf`, a weak refusal. All 50 primitives match their
  advertised `numeric_f64`/`numeric_ball` flags, with zero wrong reals across 42
  out-of-domain probes. The LLVM and NVPTX paths were type-checked only; this
  build has neither.

- **The ODE verifier bound `π` to `1.7`.** `pi` is an ordinary `Symbol` in this
  crate, so `collect_symbols` picked it up as a free parameter and the numeric
  gate evaluated candidate solutions with `π = 1.7`, reporting "0 agreeing, 90
  disagreeing" for correct answers — `dsolve_system` on the companion matrix of
  `λ³ − 3λ + 1` failed exactly this way. It lived in two files, each with its
  own `collect_symbols`; the exclusion is now written once in
  `crate::eval::symbols` and shared by all three gates that need it.

  The same gate sampled symbolic parameters at **positive values only**, so a
  candidate right for `k > 0` and wrong for `k < 0` certified. Three rows with
  the `(−,+)`, `(+,−)`, `(−,−)` sign patterns are added, and `numeric_report`
  now takes the product of `PARAM_SETS × CONST_SETS` rather than pairing by
  index. The corpus is unchanged at 121/125 solved with an empty per-entry
  diff — and that is measured rather than assumed to be harmless: with the
  *negative* rows alone the corpus still solves 121/125, and for `y' = √(k²)·y`
  the wrong candidate `C1·e^{kx}` is certified by the positive rows alone and
  refused by all six.

- **The silent-error corpus grew from 261 to 361 cases**, and gained five
  subsystems that had no coverage at all: `codegen` (10), `ode` (21),
  `transform` (15), `validated` (18) and `ball` (7); `series` grew 12 → 27. The ODE cases score three
  distinct claims, because substituting an answer back cannot detect all three
  kinds of wrong: that the answer solves the equation, that it *spans* the
  solution space, and that it states the branch condition it depends on. The
  second is not hypothetical — for `y'' − 2y' + y = 0` the wrong family
  `C1eˣ + C2eˣ` has residual `8.9e-16`, indistinguishable from correct, and
  rank 1 instead of 2, which the library's own substitution-based gate is
  structurally blind to.


- **Two limits were outright wrong for a free parameter, and twenty-nine more
  returned values that were not values.** `expansion_to_limit` and gruntz's
  `sign_of_coeff_at_inf` each guessed a positive leading coefficient with
  `unwrap_or(1)`, so `lim_{x→∞} k·x` and `lim_{x→∞} −k·x` **both** returned
  `+∞`; `numeric_evidence_contradicts` declines to sample anything with a free
  parameter, so nothing downstream caught it. Separately,
  `lim_{s→0⁺} s·e^{1/s}` returned `0` against a true value of `+∞` — every
  derivative of `e^{1/s}` at `0` is a `0^{-n}` form that `simplify` folds to
  `0`, so the Taylor route read an identically-zero series and believed the
  valuation. Both are fixed: the sign is now read from the reciprocal where it
  is determinate and refused where it is not, and an expansion is declined at
  an essential singularity — for heads that outgrow every power (`exp`,
  `gamma`, `Ei`) applied to a blowing-up argument, with `sin`/`cos` excluded
  because they are bounded and `log` excluded because it is slower than every
  power, so `lim x·sin(1/x) = 0` and `lim log(x)/x = 0` are preserved.

  A 210-call audit found the wider class: `substitution_is_singular` was purely
  syntactic (it fired only on `Pow(0, −n)`), so every pole reached through a
  *function head* slipped past `try_direct_substitution` and was reported as a
  success carrying `sqrt(0)^-1`, `NaN` or `−inf`. Twenty-nine such results
  before, zero after; genuine successes went 42 → 65 on the same corpus.
  `is_usable_limit_value` now screens every answer at `limit_body`, the single
  point they all pass through. `±∞`, expressions mentioning a free parameter,
  and node kinds the module does not model are deliberately *no verdict* rather
  than failures.

- **`satisfiable` could not answer an ordinary propositional formula, and the
  solver underneath it would have answered wrong.** `Formula::Atom` carries a
  `PredicateKind` restricted to the six relations, so a bare Boolean symbol fell
  to the catch-all and became `Unknown`: `(A∨B) ∧ ¬A ∧ ¬B` returned `None`
  rather than `False`. The gap is now closed by a propositional path in front of
  the interval path — leaves lifted to a `Prop`, Tseitin-encoded with both
  directions of each gate definition.

  Wiring that in as the DPLL stood would have been worse than the gap. `dfs`
  undid only its own decision literal on backtracking and left the failed
  branch's unit-propagated literals on the trail, so the second branch started
  polluted: `dpll_sat([[1,2],[1,-2],[-1,-2]], 2)`, satisfied by `p1=⊤, p2=⊥`,
  reported unsatisfiable. Callers treat `False` as a *proof*, so that would have
  converted an honest `None` into a confident wrong answer. The trail is now
  snapshotted and restored around each branch. Every satisfying model is
  re-evaluated against the original formula before it leaves — in release as
  well as debug, degrading to `Unknown` rather than lying — and every verdict on
  ≤10 variables is cross-checked against exhaustive enumeration in debug builds.
  Mixed Boolean/arithmetic formulas still answer `None`, deliberately: the cheap
  abstraction is sound for `Unsat` only and calls `x>0 ∧ x<0` satisfiable.

- **Symbolic eigenvalues of an irreducible cubic were not roots of its
  characteristic polynomial.** `t = A + B` solves `t³ + pt + q` only for the
  pair with `A·B = −p/3`; two independent `Pow` nodes `(−q/2 ± √Δ)^(1/3)` do not
  record that, and it fails exactly when both radicands are negative, where each
  radical picks up its own `e^{iπ/3}` and the product is off by `e^{2iπ/3}`. On
  the companion matrix of `λ³+3λ²+2λ+1`, `|p(λ)|` at the three returned values
  was **2.2944788, 1.5048698, 1.5048698**; it is now **2.2e-16, 0, 0**. The real
  root also raised `E-EVAL-009` from `eval_expr` — a successful call handing back
  a value the library's own evaluator rejects — and now evaluates to
  `−2.324717957244746`.

  The fix pulls the sign out of the radical rather than asking a convention to
  carry it: for `w < 0`, `∛w = −∛|w|`, so every cube-root base sits on the
  positive real axis where the real and principal cube roots coincide, and the
  expression means the same thing to `eval_expr`, to `eval_complex_f64` and to
  Cardano. The sign is decided exactly, not numerically. A `cbrt` head was
  rejected because it would need every consumer to agree and a half-implemented
  convention is worse than a refusal; `RootSum` was rejected because it trades a
  wrong value for an unusable one. `matrix/spectrum.rs` is a new standing
  `Π(z−λ) = det(zI−A)` gate that refuses with `E-EIGEN-008` — placed beside the
  formula rather than inside it, since a gate may not be its own witness. Two
  bugs in the private copy of that check are fixed in the shared one: `pi` was
  collected as a free parameter and bound to `1.7`, turning the correct
  casus-irreducibilis form into a spurious refusal, and a near-singular probe
  reported `det = 0` instead of declining.

- **`series` returned `0⁻¹` and `0·0⁻¹` coefficients and called it success.**
  Coefficients are formed by repeated differentiation without re-simplifying, so
  the constant term of `sin(x)/x` at `0` is literally `0/0`:
  `series(sin(x)/x, x, 0, 4)` came back as a `Series` that could be neither
  evaluated nor simplified, on one of the most common expansions in applied
  mathematics. `local_expansion` now retries an indeterminate coefficient
  through power-series division — the expression over a common denominator,
  numerator and denominator expanded separately (both analytic, so ordinary
  substitutions), divided by `cₖ = (aₖ − Σⱼ bⱼcₖ₋ⱼ)/b₀` — so the vanishing
  factor cancels before anything is evaluated at the point. Limit-per-coefficient
  was rejected: `limit` calls `local_expansion`, so it risks recursion, and its
  success is unpredictable where series division is deterministic and exact.
  Going through a common denominator is also what makes a *sum* of cancelling
  poles (`1/x − 1/sin x`) work, which factor-splitting could not take apart.

  Twenty-two expansions are repaired (`sin(x)/x`, `tan(x)/x`, `cot(x)`,
  `1/sin(x)`, `(1−cos x)/x²`, `1/x − 1/(eˣ−1)`, …) and sixteen that have no
  Laurent expansion at all (`√x`, `e^{1/x}`, `x^x`, `gamma(x)`, …) now refuse
  with a new `E-SERIES-004` instead of returning a non-value. The detector looks
  *inside* each coefficient, because a free parameter otherwise hides the
  culprit, and fires only on positive evidence in both directions so a symbolic
  expansion point is never mistaken for one. Cost is 3–9% on well-behaved
  expansions, from the coefficient scan. `Series::truncated()` is added, since
  the type was otherwise a dead end: it kept its `O(·)` node, so `eval_expr`,
  `simplify` and `diff` all refused it and two test helpers carried hand-rolled
  copies of the same workaround.

- **Five operations that every one of the library's target fields runs
  constantly were coded refusals.** Each is now answered, and each answer that
  depends on a parameter branch says so rather than picking one quietly.

  *Definite Gaussians and special-function integrals.* The indefinite forms
  existed; the definite ones did not, because the fundamental theorem needs
  `lim_{x→±∞} F` and `limit` had no rule for `erf`. Limits at `±∞` are added for
  the ten heads the integrator emits (DLMF §6.2, §7.2(iii)), with `Ci`, `Chi`
  and `li` at `+∞` only — all three have a branch cut along the negative reals,
  so there is no real limit to report and inventing one would be inventing the
  real part of a complex number. A parametric gate binds each free parameter to
  three values drawn from its declared `Domain` and sweeps the full grid per
  combination, which is what lets `∫e^{-p·x²}` verify at all. So
  `∫_{-∞}^{∞}e^{-x²/2} dx` is `2.5066282746310002`, and `∫x²e^{-x²}`,
  `∫e^{-(x-b)²}`, `∫sin(x)/x²` and `∫e^x/x²` join the elementary cases.
  `∫e^{-a·x²}` with `a` merely `Domain::Real` still refuses, deliberately:
  `√π/(2√a)·erf(√a·x)` is `NaN` for every `a < 0`, which is a domain hole of
  exactly the shape 3.9.0 made a refusal.

  *Inverse Laplace and Z transforms with symbolic parameters.* `poly::apart`
  decomposed over ℚ only, so `1/(s²+ω²)` could not be inverted at all. A new
  `apart_param` works over **ℚ(params)** — every symbol other than the variable
  is a transcendental constant, so `K = ℚ(params)` is a field and `K[var]` an
  ordinary Euclidean domain, and the existing algorithm runs unchanged with
  Gauss's lemma supplying the factorisation. `L⁻¹{1/(s²+ω²)} = sin(ωt)/ω`, the
  second-order step response and the Bateman function all follow, and
  `Z⁻¹{z/(z−a)} = aⁿ` closes a round trip that was previously one-way. The ℚ
  path runs first and untouched, so nothing that decomposed before decomposes
  differently. Genericity is *reported*: every division by a parametric quantity
  tries to discharge its hypothesis against stated assumptions and records a
  side condition when it cannot, so the Bateman answer carries `ka ≠ ke` and the
  second-order response carries `ω ≠ 0`, `ζ ≠ ±1`, `ω²(1−ζ²) > 0`. Stating the
  fact discharges the condition and the answer is byte-identical.

  *The standard first-order ODE classes.* Seven are now reachable in a
  documented order — Clairaut, separable, linear, Bernoulli, exact plus the two
  integrating-factor rescues, homogeneous, Riccati — with a second rule on top:
  an explicit `y(x)` always beats an implicit relation, so the cascade stops at
  the first class that answers *explicitly* and keeps the first implicit answer
  as a fallback. Michaelis–Menten elimination and the logistic equation, the two
  most common nonlinear models in pharmacokinetics, are solved rather than
  declined. Implicit answers are carried in a distinct type, so a caller cannot
  read a relation as `y(x)`, and are verified by substituting `y' = −Gₓ/G_y` and
  requiring the residual to vanish identically in `(x, y)` — i.e. that *every*
  level set solves the equation — with the constant-free-slope-field
  precondition checked rather than assumed and vertical tangents skipped rather
  than counted as disagreements. Declines name the class and quote the integral
  that did not close (`E-ODE-013`) or the particular solution that is missing
  (`E-ODE-014`).

  *Constant-coefficient ODEs with symbolic coefficients, and linear systems.*
  `y'' + 2ζωy' + ω²y = 0` — the damped harmonic oscillator, and the single most
  common ODE in controls and structural dynamics — was refused for the sole
  reason that its coefficients were symbols. It now solves, and the repeated-root
  branch is never silently assumed away: the discriminant is proved zero where
  it can be, read from stated assumptions where those settle it, and otherwise
  carried as a side condition with a note saying in as many words that the
  two-parameter family does not span the confluent case. Linear systems are new
  entirely (`dsolve` was scalar-only), via Putzer rather than Jordan — `e^{At}`
  needs eigenvalues and nothing else, so a defective matrix needs no
  `jordan_form` refusal to route around and the one undecidable question,
  `λᵢ − λⱼ`, is isolated where it can be reported. The two-compartment
  pharmacokinetic model solves with `ke − ka ≠ 0` recorded and a note that the
  expression divides by zero there.

  *Improper integrals with a symbolic decay rate.* The assumptions system worked
  and the limit engine never consulted it: `is_positive(ke)` answered `True`
  while `∫₀^∞ e^{-ke·t} dt` failed. An ambient thread-local assumption scope,
  modelled on `budget`, now carries stated facts into `limit` and gruntz, with
  frames recording the pool's address so `ExprId`s cannot be read against the
  wrong pool. `∫₀^∞ e^{-ke·t} dt = 1/ke` under `ke > 0` — and with no assumption
  stated it still refuses, but now names the missing fact: *the sign of `ke` is
  unknown, and the limit depends on it; assume `ke > 0` or `ke < 0`*.

- **`solve` rejected every equation with a negative exponent**, which is the
  natural form of every admittance equation, so symbolic nodal and modified
  nodal analysis were impossible without clearing denominators by hand. Each
  equation is now put over a common denominator and the numerator system solved
  — with the roots that clearing invents removed again.

  The exclusion condition is the **domain**, not the denominator, and the
  distinction is not academic: a reciprocal swaps the halves, so an inner
  denominator becomes an outer numerator and drops out of any product of
  denominators. In `1/(1/x − 1)` the requirement `x ≠ 0` disappears exactly that
  way, leaving a condition that is non-zero at `x = 0` and making `x = 0` look
  like a root. The recursion now maintains the invariant that `dom(p) ≠ 0`
  implies the expression is defined at `p` and equals `num(p)/den(p)`, nothing
  is reduced to lowest terms (`x²/x` cancels to `x`, whose root is precisely the
  `0/0` point), and each candidate is classified by four escalating sources —
  exact rational arithmetic, the structural zero test, stated assumptions, then
  rigorous ball arithmetic. A proof of vanishing drops the root, so an empty
  result is a genuine "no solution"; an undecidable case returns under a
  recorded `≠ 0` hypothesis rather than silently; an indeterminate enclosure
  drops the root but, if that empties the result, the solver declines rather
  than claiming there are none. Survivors are substituted back into the
  equations *as written*, not the cleared form. `x/(x−1) = 1/(x−1)` yields no
  solution rather than `x = 1`, and the RC divider yields `Vin/(1 + R1·C·s)`.
  `solve_numerical` keeps the restriction deliberately: homotopy returns
  numerically certified points, so "this root is at a pole" can only ever be a
  non-separation result and never a proof.

- **The parametric Gröbner surface (M9) accepts its own output, checks a
  refusal before making it, and composes with differential elimination.**
  Five defects from the 2026-08-19 autoresearch run, plus two prolongation
  bugs found while wiring the fourth:

  - **`ParametricGroebnerBasis.contains` / `.reduce` accept input that is
    rational in the parameters.** The basis lives in `Q(params)[vars]`, so its
    generators carry `den**-1` factors by construction — and the membership
    entry points routed them through the denominator-free `Expr → GbPoly`
    conversion and refused with *"negative exponent -1 in polynomial"*. The
    trivially-true `gb.contains(gb.to_exprs()[i])` could not be run, and
    neither could the question a loop actually needs. A denominator in a *ring
    variable* is still refused. New `equals_ideal` / `contains_ideal` answer
    "do these two parametric bases generate the same ideal?" — exactly, over
    the fraction field, with neither basis's `conditions()` entering the
    answer.
  - **`specialize(values, verify=True)`** re-solves the specialised system
    over ℚ and compares, instead of refusing on the recorded conditions alone.
    `conditions()` is sufficient but not necessary — most of it is leading
    coefficients that were inverted inside the Buchberger loop and then
    cancelled — so **a quarter to a half of refusals on small-integer grids
    are unnecessary**, dominated by parameters equal to exactly 0 (`{-2..2}`
    52 %, `{-2,-1,1,2}` 25 %, `{-3..3}` 58 %). Over eight systems on
    `{-2..2}`: 646 refusals, 334 now returned, 239 genuine poles and 73
    necessary still refused. The refusals were separately verified *sound*
    (1,930 regular points, zero disagreements), so this closes a completeness
    gap, not a correctness one; the default stays `False` because verifying
    costs a second Gröbner basis over ℚ.
  - **`rosenfeld_groebner(dae, params=[...])`** runs the prolongation loop
    over `Q(params)` and returns a `ParametricRosenfeldGroebnerResult` whose
    `final_basis()` is a `ParametricGroebnerBasis`. It previously raised
    `TypeError`: the differential-elimination surface did not compose with M9
    at all, so every model had to be prolonged by hand.
  - **`eliminate=[...]` and `minimal=True`**, and a `UserWarning` when neither
    was used but an earlier round would have done. One prolongation too many
    is expensive out of all proportion — on SIR, stopping at the first
    informative round is 0.03 s and one 4-term relation, one round further
    does not finish in ten minutes — and the over-supplied answer is
    *correct*, so nothing else signalled it. `minimal_prolongation_rounds`
    reports the first informative round; its scope is documented, and it is
    **known to be wrong for multi-output models**, so it is a cost signal, not
    a certificate.
  - **Prolongation no longer emits relations the system does not imply.** Two
    causes, both reachable from `rosenfeld_groebner` on any system where one
    equation mentions another's derivative: a promoted derivative had its
    contribution counted twice (once from its own state pair, once from the
    pair the previous round added), and a jet that was never promoted had its
    contribution dropped entirely, because the next differentiation treated it
    as a constant. On `R' = I, I' = -I` the two together forced `I = 0`. The
    jet ranking is also append-only across rounds now: it was recomputed each
    round, so a jet reachable only through the previous round's equations
    could drop out and shift every later exponent slot under polynomials that
    had already been padded.
  - **The docs say which structural identifiability this decides.** An
    IO-elimination route answers **multi-experiment** identifiability, by
    Ovchinnikov–Pillay–Pogudin–Scanlon, *Computing all identifiable functions
    of parameters for ODE models* (arXiv:2004.07774), Theorem 19 — which is
    why it can call a model globally identifiable where a single-experiment
    tool such as SIAN reports "locally, not globally". Stated with the
    hypothesis it needs: Theorem 19 requires the IO equations to be the
    characteristic presentation of `I_Σ ∩ C(θ){y,u}`, and an algebraic lex
    elimination at a hand-picked finite jet order is not guaranteed to be one.

- **The M11 novelty filter reads more of what OEIS actually writes, pages its
  searches, can represent a `q`-recurrence, and cross-checks the terms it is
  given** (`alkahest.experimental.novelty`). Four false-red / coverage
  defects, all found by pointing the filter at the Fibonacci recurrence and
  watching it come back `not_found` against A000045:

  - **The recurrence in an entry's *name* is now read.** A000045's whole name
    is *"Fibonacci numbers: F(n) = F(n-1) + F(n-2) with F(0) = 0 and
    F(1) = 1"*, which the parser was never pointed at; the entry produced 25
    candidate lines, **0 usable**, and a `not_found` verdict for its own
    recurrence. `OeisEntry.candidate_lines()` now puts the name first, any
    single letter may name the sequence (`F`, `L`, `T`, `b`), an identifier
    passed as `RecurrenceClaim.from_text(..., names=…)` may too — the entry's
    own A-number is passed automatically — and juxtaposition is read as
    multiplication (`2a(n-2)`). One line may still name only **one** sequence,
    so `a(n) = a(n-1) + A002026(n-1)` is refused as before, and a parsed line
    is still only indexed once it reproduces the entry's own terms. Measured
    over a 377-entry live sample: **156 → 252** lines parsed, **121 → 195**
    usable statements, **114 → 174** entries with at least one.
  - **A `terms=` search is paged; a full first page is no longer reported as
    exhaustive.** `fmt=json` returns at most ten results and no total count,
    so `OeisWeb` claimed `exhaustive=True` after one page and every negative
    became a `not_found` — collapsing the `unavailable` half of the tri-state
    the module exists to provide. It now continues at `&start=` until a short
    page arrives (exhaustive, and recorded in the cache as a complete answer)
    or `max_results` is reached (`exhaustive=False`, **not** recorded, and
    `check_novelty` reports `unavailable`). `max_results` defaults to 50, five
    pages. An `id:A…` lookup is *not* paged and stays exhaustive after one
    request, which was always correct.
  - **`QRecurrenceClaim`** — normal form, `claim_hash` and equality for
    `Σ_i c_i(q, q^n)·u(n+i) = 0`, with coefficients in `ℚ(q, q^n)` cleared to
    Laurent polynomials. `RecurrenceClaim` refused these outright
    (*"coefficient mentions the symbol 'q'"*), so no `q_zeilberger` result had
    any route to the promotion gate. Scale, index shift — which acts on the
    coefficients, since `n → n+1` sends `q^n` to `q·q^n` — a common monomial
    or polynomial factor, and zero padding are quotiented out. The normal form
    is tagged `q-recurrence/1` against `recurrence/1`, so the hash spaces do
    not collide. No source here can *state* a `q`-recurrence, so
    `check_novelty` reports OEIS sources as `unavailable` for one rather than
    manufacturing a negative; sources may declare what they can state with a
    `CLAIM_KINDS` tuple.
  - **`terms=` is checked against the claim**, not only used to drive the
    search. `NoveltyVerdict.terms_check` reads `"holds"`, `"fails"` or
    `"not_checked"`, on the same lenient trailing-window rule a source's own
    formula line has to pass, and appears in `report()`. A `"fails"` means the
    lookup was about a different sequence from the claim. `check_novelty` takes
    `start=`, meaning exactly what `RecurrenceClaim.holds_for`'s `start` means;
    it is never sent to a source.
- **The PSLQ trust gate read the input's *type*, and four value-preserving
  conversions changed the type without changing the value** (2026-08-19
  autoresearch run, issue #4). 3.9.0 made `relation_confidence` tri-state and
  wired `E-PSLQ-004` into `guess_relation`, but `_supplied_bits` classified by
  type, so `guess_relation([float(pi), float(e), float(log 2)])` refused while
  `guess_relation([mpf(x) for x in the same floats])` returned the very relation
  the release was written to refuse — `[-60771139, 67263243, 11653676]`, true
  residual `3.8e8` — with `credible=True` and 277 "spare" digits. Three fixes:

  - **`mpmath.mpf` is now *unknown* precision, not its context's `prec`.** It
    reported `value.context.prec`, which is the *ambient* `mp.dps` at the moment
    of asking rather than a property of the value: the same objects judged before
    and after an unrelated `mp.dps = 300` got opposite verdicts. Nor is accuracy
    recoverable from the object — every `mpf` is exactly a dyadic rational — so
    the mantissa-bitcount fix is wrong (it reports 0.30 digits for `mpf(1),
    mpf(2), mpf(3)` and refutes the true relation `[1, 1, -1]`). An `mpf` is now
    treated exactly as a decimal string is: unjudged unless the caller declares
    `digits=`.
  - **Exact inputs are now *evaluated* rather than assumed.** `available_digits`
    is `inf` on the `exact` branch, so no affordability test could ever fire and
    `credible=True` was unfalsifiable there — `Fraction(str(x))`,
    `Fraction(Decimal(repr(x)))` and a 20-digit `nstr` truncation all reached it
    with a relation that is *false for the very numbers supplied*. For `int` and
    `Fraction` constants `Σ aᵢ·cᵢ` is now computed in exact `Fraction`
    arithmetic; a nonzero residual refutes the relation (new `exact_residual` key
    on `relation_confidence`'s dict) and `guess_relation` raises the new
    **`E-PSLQ-005`**, which is a refutation rather than a precision complaint.
  - **`guess_relation` gained the `digits=` escape hatch it was missing.**
    `digits=` rescued `relation_confidence`, but on `guess_relation`
    `precision_bits` means the width of the *search*, so the entry point that
    raises `E-PSLQ-004` had no way for a caller who genuinely knows their input
    precision to be judged at all. `guess_relation(constants, digits=…)` is
    keyword-only and additive.

  Also fixed (item 26n): the cost formula `n·log10(H)` collapses to 0 at `H = 1`,
  so a relation with unit coefficients was free however many constants it spanned.
  A relation with coefficients bounded by `H` selects one of `(2H+1)ⁿ` integer
  vectors, so the cost is `n·log10(2H+1)`; a 40-term ±1 relation now costs ~19
  digits instead of 0. `E-PSLQ-*` codes are documented in
  `docs/mdbook/src/errors.md` for the first time (item 26o).
- **`guess_holonomic` reports the leading coefficient's roots inside the data,
  and its verdict is three-valued.** A single wrong term in an otherwise
  order-2/degree-1 sequence was fitted, at the *default* `max_degree = 4`, by
  multiplying the true operator by the cubic that vanishes at exactly the three
  indices whose equations the typo breaks — and came back `confirmed=True` with
  `dimension` 1, 55 surplus equations and no untested candidates. The returned
  relation is not unsound: it satisfies every equation the terms supplied, and
  it holds on the *clean* sequence too, being a left multiple of the true
  operator, so no re-check can catch it. What it is not is the sequence's
  recurrence, and the tell is that its leading coefficient has roots inside the
  data, where every coefficient vanishes at once, the equation reads `0 = 0`
  and the fit was therefore unconstrained.

  `GuessedRecurrence.singular_indices` is now a first-class field carrying
  exactly those indices — the same name and meaning as
  `ModularEvaluation.singular_indices`, with the difference that a modular
  evaluation must refuse (`E-HOLO-007`) where a fit can be returned and
  flagged. `GuessedRecurrence.status` names the verdict from the closed
  vocabulary `GUESS_STATUSES` (`"confirmed"`, `"singular"`,
  `"underdetermined"`, `"unconfirmed"`), glossed by `GUESS_STATUS_MEANINGS` and
  by `.means`, in the shape `experimental.NoveltyVerdict.status` uses.
  `confirmed` is correspondingly `True` / `False` / `None` rather than a bare
  boolean, the discipline `relation_confidence`'s `credible` already had:
  `False` is *the data says nothing about this fit*, `None` is *the relation
  holds and is still not the sequence's recurrence*, and only `True` is a
  result. Two typos at `max_degree=8` produce six roots, so the field is a
  diagnostic rather than a flag. The guard is unchanged in the direction it was
  built for: ten non-P-recursive sequences (primes, partitions, Bell, `σ`, `τ`,
  `π` digits, pseudorandom, two Beatty sequences, digit sums) still answer
  `None` after a full sweep, and too few terms still raises `E-HOLO-005`.

- **`guess_holonomic` returns the solution space instead of refusing when
  `dimension > 1`.** A probe wider than the sequence's annihilator makes the
  terms admit several independent relations, which used to raise and make the
  whole `(order, degree)` cell unusable — it closed OEIS A277060 entirely,
  though `zeilberger` decides it immediately. `GuessedRecurrence.basis` now
  carries every independent relation (`basis[0]` is `coeffs`), the result comes
  back with `status == "underdetermined"` and `confirmed is None`, and only a
  fit that consumed its own evidence is still refused.

- **`supercongruence_sweep` records `E-HOLO-006` in `skipped()` instead of
  raising it out of the sweep.** `p**(k + extra_precision)` past the
  machine-word ceiling of `2**62` is a fact about one prime — the same "out of
  reach of this backend" that `E-HOLO-008` was already recorded for — and
  letting it propagate destroyed every residue already computed, leaving the
  caller to pre-filter the prime list by `int((2**62) ** (1 / (k + 1)))` by
  hand. The *other* `E-HOLO-006`, a composite in `primes`, is a fact about the
  call and still raises; it is now decided up front, before any evaluation, so
  that the two halves can be told apart.

- **`experimental.asymptotics_from_recurrence` derives its index symbol.** `n`
  is now optional: it is taken from `ZeilbergerCertificate.n` (a new getter)
  when *rec* is a certificate, and from a pool created on the spot when the
  coefficients are plain integers, as they are for a `GuessedRecurrence`.
  Passing a symbol from a foreign pool used to surface as an uncoded
  `PoolError` from several frames inside the coefficient walk; it is now
  `E-POOL-001` naming the argument and the fix.

- **`zeilberger(minimal=True)` is documented as minimal at certificate degree
  `<= max_degree`**, which is what it establishes, rather than "genuinely
  minimal". A lower-order relation whose certificate needs a higher degree than
  the bound is never probed, and order–degree trade-offs are real in creative
  telescoping. Documentation only — a sweep of seven families found no
  counterexample and the behaviour is unchanged.
- **A Zeilberger `boundary` verdict now carries the `n` it is a theorem on**
  (`ZeilbergerCertificate.boundary_valid_from`, `.certificate_poles`). The
  verdict was a bare tag with an implied "for every `n`" attached to it, and
  that quantifier was false in two ways.

  **Empty ranges.** `F = C(n,k)²` over `limits=(5, 3)` — an empty range, so
  every `S(n)` is `0` — returned `boundary="nonzero"`,
  `implies_sum_recurrence=True` and a degree-9 `b(n)` whose residual
  `Σ_i a_i(n)·S(n+i) − b(n)` ran `4, 107, 800, 2725, 2450, −23716, −162288` at
  `n = 3..9`: a valid certificate implying a false recurrence for the sum, the
  same class of defect the verdict was built to close. The cause is that
  `κ₁ < κ₀ − 1` makes the declared range run *backwards*, where a sum is `0`
  under the "empty sum" reading and a signed sum under the reversed-sum one,
  and every piece of the boundary analysis silently used the second. The
  realistic form is `n`-dependent and worse: `limits=(3, n−3)` is empty at
  `n = 3, 4` and a range afterwards, so the returned `b(n)` was wrong at
  exactly the `n` a loop reaches first. Such a verdict is now returned *with*
  its domain — `boundary_valid_from == 5` — and a range that is backwards at
  every `n` (or at every large `n`) is `"unknown"`. `κ₁ = κ₀ − 1` (`k = 0..−1`,
  `k = n+1..n`), the one empty range both readings agree is `0`, keeps its
  `"vanishes"`, which is what the two treatments disagreeing was.

  **Interior poles.** `C(n,k)/(n−2k+1)` over `k = 0..n` returned
  `"vanishes"` although `S(n)` is undefined for every odd `n` *and* the
  certificate itself has a pole at `k = (n+3)/2`, an integer strictly inside
  the range — so the telescoping `Σ_k (G(n,k+1) − G(n,k))` breaks in the middle
  of the sum, where neither boundary value can see it. Those points are now
  searched for, reported in `certificate_poles` as expressions in `n`, and the
  verdict is `"unknown"` when there are any. The same closes
  `C(n,k)/(k−3)` over `k = 0..n`, whose sum does not exist for `n ≥ 3`.

  The Rust `holonomic::boundary_status` keeps its signature and fails safe: a
  verdict that is false at some `n ≥ 0` comes back as `Unknown` naming the
  restriction, and the new `holonomic::boundary_verdict` returns the same
  verdict with `BoundaryVerdict::valid_from` and
  `BoundaryVerdict::certificate_poles`. Verdicts that were already right are
  unchanged, including the `0·∞` endpoint continuation `C(n,k)/(n−k+1)` over
  `k = 0..n` (a certificate pole exactly at `k = k_hi+1`, cancelled by a zero of
  the summand) and negative-slope lower limits.
- **Every printer emitted `(-1)^n` as `-1^n`, which re-reads as `-(1^n)`.** A
  negative power base was rendered without parentheses by all three exported
  forms — `str`/`repr`, `latex` and `unicode_str` — so `str((-1)**n)` was
  `'-1^n'`, which sympy, Python's own `eval`, LaTeX **and `alkahest.parse`**
  all correctly read as `-(1^n) = -1`, not `(-1)^n`. Nothing internal was
  wrong: `(-1)^4` evaluated to `1` all along; only the exported text lied, and
  it lied in exactly the place it does the most damage — an `M1` boundary
  result handed out for external checking. `b(n) = -16·(-2)^n` printed as
  `-16 * -2^n`, worth `-64` at `n = 2` inside alkahest and `+16` once
  re-parsed, which is enough to make an audit harness report a correct engine
  as unsound. The printers now parenthesise any base that does not bind
  tighter than `^`: a negative literal (unary minus binds looser than `^`,
  matching `BP_UNARY` in the parser) and, in the LaTeX and Unicode renderers,
  a fraction — `\left(\frac{1}{2}\right)^n`, `(3/7)^(n)`. Bases that were
  already unambiguous are untouched (`2^n`, `x^n`, `½^(n)`), as are negative
  *exponents* (`x^-1`), where a leading `-` cannot be misread because `^` is
  right-associative. `alkahest.parse` itself was **not** changed: it was
  applying standard precedence correctly to the bad string it was given.
- **`sos_decompose` now certifies the homogeneous ternary Motzkin form and
  Choi–Lam at multiplier power `N = 1`, via a half-Newton-polytope reduction
  — and retracts the claim that it could not.** The previous round recorded,
  as its closing M10 finding, that `(x²+y²+z²)·Motzkin_hom` is not SOS and
  that the classical fact needs `N = 2`, and pinned that with a *passing*
  test named `psd_search_does_not_yet_reach_…` whose comment said the `N = 1`
  refusal was "expected to stay `None` permanently". **The premise was
  false.** `(x²+y²+z²)(x⁴y²+x²y⁴−3x²y²z²+z⁶) = (½x³y+xy³−3⁄2xyz²)² +
  ¾(x³y−xyz²)² + (xy²z−xz³)² + (x²yz−yz³)² + (x²y²−z⁴)²` — this identity is
  the reason Motzkin is the standard example of a PSD non-SOS form that
  becomes SOS after one multiplication by `Σxᵢ²`. The claim had propagated
  into `docs/mdbook/src/positivity.md`, `alkahest-skill/alkahest.md` and this
  file; all are corrected, and the test is now stated in the positive
  direction (`psd_search_certifies_homogeneous_motzkin_times_sum_of_squares_at_n1`)
  so a regression is a failure rather than a confirmation.

  **What was actually missing was a dimension reduction, not iterations.**
  `psd_search` now restricts the Gram basis to the lattice points of
  `½·Newton(p)` (`psd::half_newton_reduce`) before searching. Reznick's
  theorem says the support of every square in every SOS decomposition of `p`
  already lies there, so the restriction is *complete*, not heuristic — and
  it cuts `σ·Motzkin_hom`'s degree-4 ternary basis from 15 monomials to 9,
  its affine family from 75 free parameters to 18. That is the difference
  between a numeric solution landing ≈ 0.96 away from the true certificate in
  parameter space (so no rounding recovers it) and landing on it exactly.
  Note what it is not: on both bases the certificate is the unique PSD point
  of the family, rank 5, minimum eigenvalue exactly 0, so `λ_min` is a
  misleading progress metric here and more Douglas–Rachford does not help
  (4× the budget on the unreduced family still fails to round). Robinson's
  form, whose Newton polytope is already full (15 → 15), is unaffected —
  asserted as a guard case in
  `psd::tests::half_newton_reduction_is_a_no_op_when_the_polytope_is_already_full`.
  Measured on one host, same load, `psd_search` alone: `σ·Motzkin_hom` at
  `N = 1` went from a 123.0 s refusal to a 3.7 s certificate, `σ·Choi–Lam`
  from a 549.6 s refusal to a 21.1 s certificate; `σ·Robinson` is unchanged
  at 54.0 s → 50.2 s, still a certificate.

- **`E-SOS-002` now reports what the search actually did, so a budget that
  fired is distinguishable from a search that came up empty.** Three separate
  ceilings could previously convert "we did not look" into a verdict that
  reads like "we looked and found nothing", all producing the same instant
  `E-SOS-002` with nothing logged:

  - `psd::MAX_FREE_PARAMETERS` (200) dropped whole affine families silently.
    For the Horn/C₅ copositivity form this meant *no multiplier power was
    ever searched at all* (its `N = 1` family has 420 free parameters), so
    its refusal was not a search result. The ceiling now logs a line marked
    `NOT SEARCHED` naming the family size and the ceiling, and the refusal
    message carries the whole trace. It is also applied *before*
    `solve_affine` rather than after, using `pack_len(n) − rows` as a lower
    bound on the family's dimension — C₇'s `N = 1` was paying for a
    924 × 3570 exact rational Gauss–Jordan whose result was thrown away.
    End to end, C₇'s refusal went from 1294.0 s to 783.6 s and from a bare
    message to a trace naming every power that ran and every one that did
    not; the Horn form's went from 37.7 s to 43.9 s, likewise with a trace.
  - `MAX_MULTIPLIER_BASIS_LEN` (90) was compared against the *unreduced*
    `monomial_basis` count, which is not the basis that gets searched. C₇'s
    `N = 1` was rejected at 120 > 90 though its real basis is 84. The
    comparison now uses `psd::searched_basis_len`, and the log reports both
    numbers.
  - The refusal text said "no Reznick multiplier … up to `N = 4` made `σ·p`
    SOS within the search budget", which reads as if four powers had been
    tried. It now says "that was actually searched", and the appended trace
    names each power and whether it ran.

- **`SosOpts::basis_degree` now reaches the multiplier search.**
  `multiplier_search` derived its basis degree from `deg(σ·p)` alone and
  never read the option, so the multiplier path was bit-identical at every
  setting — while `E-SOS-002`'s remediation told callers to raise it. The
  option is now a floor on that path (a basis below `⌈deg(σ·p)/2⌉` cannot
  reproduce `σ·p`'s top-degree terms, so it can only be raised, not lowered).

- **Fixed a doc comment on `psd::symmetry_reduced_search`** that claimed
  Douglas–Rachford "reliably closes the gap" on the homogeneous Motzkin
  family and cited `psd::tests::psd_search_certifies_homogeneous_motzkin_at_multiplier_power_2`,
  a test that has never existed.
- **`verified_integral` refused bounded, continuous integrands and called them
  "singular".** `asin` and `acos` on `[0, 1]`, `sqrt(1 - x²)` on `[0, 1]`,
  `sqrt(x)`, `xˣ`, `(1 - cos x)/x²` and `(x - 1)/log x` on `[0, 1]` all came
  back `E-VALIDATED-003` — "the integrand is singular at the right endpoint" —
  which for `asin`, whose value there is `π/2`, was not a conservative
  approximation but a false statement. The refusal was a hard cliff, identical
  across `order ∈ {2,…,24}` × `prec ∈ {64,…,512}` × `tol ∈ {1e-9,…,1}` ×
  `max_subdivisions ∈ {64,…,1e5}`, and one ulp wide: backing the endpoint off
  by `1e-8` succeeded in every case.

  The cause is that every Taylor-model rule needs a derivative bound, and
  `asin`, `sqrt`, `log` and the reciprocal have none at the end of their
  domain, so no model exists on the last panel however far it is bisected. A
  panel where the model fails but the integrand is *bounded* is now closed with
  a derivative-free `width × range` bound instead. The range comes from
  directed-rounding interval arithmetic over the extended reals
  (`validated::interval`): endpoints stay exact, so `1 - x²` on `[1-h, 1]`
  evaluates to `[0, …]` on the nose rather than dipping below `sqrt`'s domain,
  and `log([0, h]) = [-∞, log h]` composes with the factor that tames it so
  that `xˣ = exp(x·log x) ∈ [0, 1]` comes out bounded. Independently, the
  removable-singularity argument now **iterates** Cauchy's mean value theorem,
  which is what `(1 - cos x)/x²` needs (`D' = 2x` vanishes where `D = x²` does;
  only `D'' = 2` is bounded away from zero).

  Genuinely unbounded integrands have no bounded range and still refuse:
  `-log x`, `(log x)²`, `1/√x`, `1/√(1-x²)`, `log x · log(1-x)` on `[0, 1]`,
  and `1/x` and `sin(x)/x²` across zero. The refusal message no longer calls a
  finite integrand singular — it names the Taylor rule that stopped, says the
  range fallback found nothing bounded either, and keeps the existing
  distinction between "no enclosure of the integrand exists" and "the integral
  does not exist". A 1209-enclosure containment fuzz against mpmath found no
  soundness failure, and the classical-integral audit goes from 28 enclosed /
  12 refused to 33 enclosed / 7 refused with no enclosure missing its closed
  form.

- **`verified_sign` was not monotone in the box: a strictly smaller box could
  lose a verdict the larger one had.** The collar the endpoint-series argument
  plants is only strong when the box endpoint *is* the point the inequality is
  tight at. Backing off by `δ` makes the leading coefficient `g(δ)`, which for
  Cusa–Huygens (`g ~ x⁵/60`) cannot beat its own evaluation noise or the linear
  term of the tail bound. The measured effect was a dead band of left endpoints
  from about `1e-300` to `1e-9` answering `"undecided"`, sandwiched between
  `"true"` at `0` and `"true"` from `1e-6` up — so shrinking a box could lose a
  proof. An `"undecided"` one-dimensional box that stops short of `x = 0` is
  now retried with the collar planted at `0`; `"true"` on the larger box
  implies `"true"` on the box asked about, and only `"true"` is taken from the
  retry. Cusa–Huygens, Mitrinović–Adamović, Wilker and Huygens are now `"true"`
  across the whole band. Tightness at a point other than `0` still shows the
  effect, and `verified_sign`'s documentation now says so and says what to do
  about it.

- **`verified_sign`, `verified_no_roots`, `verified_integral` and
  `bound_on_box` were uninterruptible from Python.** A `verified_sign` on
  `tan` with large integer coefficients ran 109.9 s, and a `signal.setitimer`
  around it did not fire until the call had already returned (a 60 s timer
  fired at 182.8 s). Releasing the GIL is not enough on its own: CPython runs a
  Python-level signal handler only in the main thread and only between
  bytecodes. The four entry points now run the native call on a scoped worker
  thread while the calling thread polls `PyErr_CheckSignals` every 25 ms; a
  pending signal sets the cooperative cancellation flag, and the searches check
  it at every subdivision and wind down exactly as an exhausted
  `max_subdivisions` does — wider answer, sooner, never a wrong one. A 3 s
  timer now fires at 3 s. `alkahest_core::budget::request_cancel` and an
  active `Budget` reach the same checkpoint for direct Rust callers.

- **The validated-bounds docs still listed five functions as uncovered that
  3.9.0 had covered.** `bounds_supported`'s docstring example claimed
  `bessel_j0` answers `(False, ['bessel_j0'])`; the real answer is
  `(True, [])`, and `docs/mdbook/src/validated-bounds.md` likewise listed
  `bessel_j0`, `bessel_j1`, `digamma`, `lambert_w` and `gamma` as outside
  Taylor-model coverage. All five were verified against the build and both
  places corrected, with the example moved to `floor`, which really has no
  Taylor-model rule. A test now asserts the live answer for all seven covered
  functions so the prose cannot drift again unnoticed.


## 3.9.0 — 2026-09-02

- **A definite integral whose antiderivative is not defined on the interval of
  integration was answered rather than refused.** The FTC needs `F` continuous
  on `[a, b]`; `engine::antiderivative_jump` is the guard that looks at `F`
  rather than at the integrand, and it can only see a *jump*. Forming its
  `|ΔF| / (h·sup|f|)` ratio needs `F` at both ends of a cell, so a **hole** —
  `F` undefined across a whole sub-interval where the integrand is an ordinary
  finite real — makes every cell undecidable and the scan silent, and silence
  was read as "no evidence against the candidate".

  Nothing downstream caught it either. The last endpoint gate,
  `non_real_closed_form`, asks `eval::eval_f64`, which does not implement
  `tan`, `atan`, `asin`, `atanh` or `EllipticF`; for any answer containing one
  it reports "cannot decide" and correctly declines to reject. So
  `∫_{0.1}^{1.4} dx/(1 + tan x)` came back `Solved`, as
  `½·log(tan²(x/2) − 2·tan(x/2) − 1) − ½·log(tan²(x/2) + 1) + atan(tan(x/2))`,
  whose first logarithm is `log` of a negative number for every `x` in
  `(−π/4, 3π/4)` — the answer is undefined across the *entire* interval, while
  the integrand runs smoothly from `0.909` to `0.147` and the value is `0.677`.
  `∫_{-3}^{-2} dx/(x⁴−1)`, `∫_{-4}^{-2} dx/(1+x³)`, `∫_{-1/2}^{1/2} atanh x dx`
  and `∫_{1/5}^{4/5} asin(x)/x² dx` are the same shape.

  `antiderivative_domain_hole` now runs first, and classifies each sample of
  the same grid:

  | integrand | `F` | verdict |
  |---|---|---|
  | finite | finite | fine |
  | finite | non-finite | **hole** — refuse |
  | non-finite | either | no information |

  The third row is what keeps genuine improper integrals working: `∫_0^1 log x`
  and `∫_0^1 x^{-1/2}` have an integrand that is itself non-finite at an
  endpoint, which is not this defect and stays with the machinery that handles
  it today. A single non-finite sample is not enough — a candidate written with
  a *removable* singularity is `NaN` at one isolated point and is still a good
  antiderivative — so a hole must span a whole cell, `width/257`, confirmed at
  its midpoint. As in the indefinite gate, a sample the interpreter cannot
  evaluate at all (`RootSum`, an unregistered head) is a property of the
  expression, not of the point, and is no information.

  **What was actually being returned, stated precisely.** Evaluated on the
  *principal complex branch*, all 22 of those answers are numerically right:
  the `±iπ` the two endpoints pick up crossing the cut cancels in the
  difference, and `∫_{0.1}^{1.4} dx/(1+tan x)` comes to `0.6769275912524469`,
  matching `mpmath.quad` to 25 digits. They are not wrong values — they are
  right values in a form the library's own `eval_expr` rejects with
  `E-EVAL-009`, which the silent-error gate's vocabulary already classes as a
  (weak) refusal. Two reasons to make the refusal explicit rather than keep
  them:

  * The agreement is **unverified luck of the branch**. It holds because both
    endpoints land on the same side of every cut crossed between them; nothing
    in the engine establishes that, and an odd number of crossings would leave
    a wrong real part with no guard to notice. A `Solved` verdict has to mean
    the FTC's hypotheses were checked, and here they fail.
  * The value is unusable as returned: any caller that asks for a number gets
    `E-EVAL-009` from a call that reported success. A coded refusal that names
    the reason is strictly more information than an expression that blows up
    on use.

  Recovering these needs the real branch — `log|·|` rather than `log`,
  `acoth` rather than `atanh` off `(−1, 1)` — not a laxer gate.

  **Measured on a 152-case definite corpus** (symmetric intervals, interior
  poles, convergent improper integrals, Weierstrass answers that jump, and
  answers whose branch cut lies in the interval): 62 → 62 correct values, 68 →
  87 refusals, 22 → 3 answers that do not reduce to a real number, and **no
  wrong number before or after**. All 19 that moved are the hole class above;
  no case that produced a correct value stopped producing it. Every refusal is
  `E-INT-001`; no new `E-INT-004`. The extra pass costs nothing measurable —
  a ten-integral sweep is 187–195 ms either side, inside the run-to-run spread.

  The three that remain are elliptic, and leaving them is the right call:
  `PrimitiveRegistry::numeric_f64` answers `None`, not `NaN`, for an
  out-of-domain `EllipticF`, so a branch-limited elliptic answer evaluated off
  its branch (`∫_{-0.9}^{-0.1} dx/√(x³−x)`, whose `F` is real only for `x ≥ 1`)
  is indistinguishable here from a `RootSum`, and *unevaluable* is no
  information. All three are correct on the complex continuation —
  `1.5300082013845898` against `mpmath`'s `1.5300082013845897` — so the rule
  that would refuse them would be discarding right answers on the strength of
  an evaluator limitation. Making them usable is a registry question ("outside
  my domain" versus "not implemented") plus a real-valued reduction, not a
  stricter gate.
- **The nightly `tsan` shard spent two thirds of its wall clock instrumenting a
  simplex solver.** It ran the whole workspace under ThreadSanitizer. On the
  last green run the `alkahest-cas` unit-test binary took 7 977 s, and the last
  5 291 s of that — 88 minutes, 66% of the job — was three tests running alone
  on an otherwise idle runner: `psd_search_does_not_yet_reach_homogeneous_…`
  (~119 min), `psd_search_certifies_robinsons_form_with_a_reznick_multiplier`
  (~67 min) and `motzkin_certifies_via_a_reznick_multiplier` (~63 min).
  Everything else in the workspace was finished 45 minutes in. Those three are
  semidefinite-programming searches in `real::sos`, whose sources contain no
  occurrence of `thread`, `rayon`, `Mutex`, `Atomic` or `unsafe`. TSan reports
  data races, and a race needs two threads reaching one address, so
  instrumenting them could never report anything. It only made this the longest
  job in the matrix, and the last two nightlies were killed mid-step.

  `alkahest-cas`'s **unit** tests are now filtered to the modules where two
  threads actually meet — the Rayon simplifiers (`simplify::{parallel,redex,
  dispatch}`), the segmented-stack thread handoff (`simplify::{stack,engine}`,
  `parse`), the sharded `ExprPool` index (`kernel::pool`) and
  `CompiledFn::call_batch_par` (`jit`) — declared in `.github/tsan-scope.txt`.
  Nothing else is narrowed: every integration test target, `parallel_stress.rs`
  among them, and every other package's unit tests still run in full, because
  together they are ~70 s. 2 806 tests become 194; none of the 2 612 dropped
  lives in a module containing a thread-spawn or Rayon token, and none names a
  parallel entry point.

  A hand-maintained list of test names would rot, so the list is not the
  contract. `alkahest-core/tests/tsan_scope.rs` is an ordinary test — Tier 1, on
  every PR — that walks the module tree from `src/lib.rs` and fails when a
  module whose source spawns a thread or hands work to Rayon is not covered, and
  fails again when an entry names a module that no longer exists. The workflow
  additionally refuses any filter matching zero tests, so a rename cannot make
  the shard pass vacuously. `RUST_MIN_STACK` and the `TSAN_OPTIONS` symbolizer
  handling are unchanged.

  Not fixed here, but on the same path: the `lsan` shard also runs the whole
  workspace, has gone from ~30 min to 152 min over the same period, and hit the
  6 h job cap once (run 32209848511). Its exclusion argument is not the same one
  — a single-threaded solver allocates, so LeakSanitizer has something to say
  about it — so it needs a different fix.
- **A Lean certificate typechecked while proving a different statement than the
  one the API reported.** `expr_to_lean` rendered an integer literal with
  `to_i64().unwrap_or(0)`, so any value outside `i64` was silently printed as
  `0` (and a rational's numerator/denominator as `0`/`1`). `simplify(2**70 +
  2**70)` returns `2361183241434822606848` and handed out

  ```lean
  example : ((0 : ℝ) + (0 : ℝ)) = (0 : ℝ) := by ring
  ```

  — a file that Lean *accepts*. This is the failure mode the withhold-rather-
  than-lie discipline exists to prevent, and it is worse than the `#331`
  precedent fixed in `#334`, where the mismatch at least made Lean reject the
  file. An unrenderable literal (out of `i64`, or a non-finite float) now emits
  an admission marker, and every emitter's guard runs over its **complete**
  output rather than only over the tactic, so the certificate is withheld.

  Three emission paths were reachable without that guard and are now covered:
  `emit_tendsto_cert` checked only `plan.tactic` and never the printed goal;
  `emit_lean_expr_wrt`'s empty-log early return (`example : e = e := rfl`)
  returned before the guard; `PositivityCertificate::to_lean` had none at all.

- **Five certificates were emitted that Lean rejects.** Each is a goal that
  does not match the lemma cited to prove it — the same shape as `#334`, found
  by emitting outside the CI corpus and typechecking against Mathlib v4.9.0.

  | Call | What was printed | What was cited |
  |---|---|---|
  | `limit(x**2 * exp(-x), x, oo)` | `rexp (-x) * x ^ 2` | `tendsto_pow_mul_exp_neg_atTop_nhds_zero`, never applied to `n` |
  | `limit(exp(x) * exp(-3*x), x, oo)` | `rexp x * rexp (-3*x)` | a lemma about `rexp (-x)` |
  | `diff(exp(x)/cos(x), x)` | `(cos x)⁻¹ * rexp x` | `HasDerivAt.mul` assembled numerator-first |
  | `diff(x**2 * log(x), x)` | — | `field_simp`'s `True ∨ x = 1 ∨ x = -1` side goal, unclosed |
  | `integrate(1/(1+x**2), x, 0, 1)` | `(x ^ 2 + 1)⁻¹` | `Real.hasDerivAt_arctan'`, whose value is `(1 + x ^ 2)⁻¹` |

  The `xⁿ·exp(−x)`, quotient-chain, `xⁿ·log x` and `arctan` arms are fixed and
  are now in the CI-typechecked corpus, in **both** commutative intern orders
  where the order was what broke them. The exponential-quotient arm is
  **withheld**: it matched "a product with at least two `exp` factors",
  ignoring the variable and the exponents entirely, and never produced a proof
  of the goal it printed for any input it accepted.

  Two more of the same class, reachable but not from the nine commits audited:
  `simplify(x**2 * x**-1)` (net exponent 1 is spelled as the bare base, not
  `x^1`, so it escaped the `≠ 0` override and picked up `collect_mul_factors`'
  unconditional `by ring`), and `sin(x)**2 + cos(x)**2` (the tactic named
  `Real.sin_sq_add_cos_sq` only, but which addend prints first is decided by
  raw `ExprId` order — so the *same input* certified or not depending on what
  else the pool had interned).

  `certifiable()` answered `True` with reason `"emitted"` for every one of
  these. It still reports emission faithfully; what changed is that the shapes
  now emit something Lean accepts. The ledger is regenerated: 316 → 329
  observations, 109 → 115 certified classes, no class moved to withheld.

- **An antiderivative that is *undefined* on a whole component where the
  integrand is finite passed the verification gate.** The gate's numeric grid
  skipped every sample where either side came back non-finite, so a domain hole
  cleared a grid built to catch sign errors. Charlwood **#35**
  `∫x·asec(x)/√(x²−1) dx` was closed with `√(x²−1)·acos(1/x) − log(x + √(x²))`;
  `√(x²)` is `|x|`, so that logarithm is `log(0)` for every `x < −1`, where the
  integrand is an ordinary finite real (`−2.418…` at `x = −2`). Six positive
  samples agreed, the six negative ones were skipped, and the answer was
  reported `numerically_checked` with no domain caveat — behaviourally the
  one-sided grid the previous release removed for **#22**, in a different
  disguise.

  The claim the gate actually makes is `F′ = f` **wherever `f` is defined**, and
  each sample is now classified against it:

  | `f` | `F′` | verdict |
  |---|---|---|
  | finite | finite | compare, as before |
  | finite | non-finite | **disagreement** — refuse the candidate |
  | non-finite | either | no information — skip |

  The third row is deliberately not symmetric with the second, and that
  asymmetry is why the obvious "any non-finite is a disagreement" fix
  over-tightens. `F′` is `simplify(diff(F))` and is routinely defined on a
  strictly larger set than `f` is — `∫x·√(x−1)/√(x−1) dx` is `x²/2`, whose
  derivative is finite everywhere while the integrand is undefined below `1` —
  so counting samples outside `f`'s domain against a candidate would turn
  correct answers into declines. An *unevaluable* sample (unregistered head,
  `RootSum`, unbound symbol) still skips: that is a property of the expression,
  not evidence about the point.

  Three other places compare a candidate's derivative to an integrand over a
  numeric grid and had the identical skip. `risch::exp_algebraic`'s local check
  now follows the rule too. `algebraic::genus_zero` was left alone: it already
  refuses on *any* non-finite sample, stricter than this rule rather than laxer.
  The third, `integrate::gate::verify`, was changed and the change **reverted
  at first**, because its callers were sampling beyond the region their
  reduction claims: the elliptic route put points in every `P > 0` interval
  while its reduction is valid on only one of them, so for `∫dx/√(x³−x)` the
  integrand is finite on `(−1, 0)` where the candidate's derivative is not, and
  the stricter rule refused four correct, branch-limited elliptic answers. The
  sample set was the defect, not the rule; the next entry narrows it and adopts
  the rule there too.

  **Cost: Charlwood's Fifty goes 33 → 32, and #35 is the only problem that
  moves.** It was also the only one of the fifty whose answer had a domain
  hole. It declines with `E-INT-001`, never a certificate — the `NonElementary`
  verdict is a structural Liouville pre-check that runs before any gate, so a
  stricter gate cannot manufacture one. Off-suite the 40-case probe is
  unchanged at 35 solved / 4 `E-INT-004` / 1 `E-INT-001` with no per-case
  movement, and a 110-case Liouville corpus is unchanged at 84 solved. Decline
  latency does not rise — a refusal now returns at the offending sample instead
  of evaluating the rest of the grid: median 142 ms → 102–123 ms over three
  runs on Charlwood, 398 ms → 180–231 ms on the 110-case corpus.

  Recovering #35 needs a branch-correct answer, not a wider search. The
  two-branch antiderivative is `√(x²−1)·asec(x) − sgn(x)·log|x|`: `d/dx asec(x)`
  is `1/(|x|√(x²−1))`, so even the textbook `− log|x|` is right only on `x > 1`.
- **The rational-function route returned answers nothing had checked, and
  nothing *could* check.** `integrate`'s Rothstein–Trager fallback was the one
  route in the integrator that returned its result directly, with no
  verification step at all. Every other route gates on `d/dx F = f`; this one
  did not, so `∫dx/(x⁵−x−1)`, `∫x¹²/(x⁹+x+1) dx`, `∫dx/(x³−2)` and every other
  rational function with an algebraic residue came back as an unchecked
  assertion. On a 92-case rational corpus, 52 of the 92 answers were in that
  state.

  Simply wrapping the route in the gate would have deleted the capability
  rather than checked it. Those answers are `RootSum` nodes, and no
  verification tier could read one: `simplify` treats a `RootSum` as an opaque
  atom so the symbolic arm can never reduce the residual to zero, and neither
  `jit::eval_interp` nor the route-level `integrate::gate::eval_at` had a
  `RootSum` rule, so the numeric arm reported "unevaluable". Declaring the
  route trusted instead was not an option either — reading a method's soundness
  as a claim about a result nobody looked at is the shape of every false
  certificate that has had to be removed from this codebase.

  So the answers were made checkable. A `RootSum` now **evaluates
  numerically**, in `eval_expr` and everywhere else: the minimal polynomial's
  roots are found by a rescaled Durand–Kerner iteration and the body is summed
  over them in IEEE-754 complex arithmetic. The sum over a conjugate-closed
  root set is real, and a residual imaginary part above rounding noise is
  reported as "cannot evaluate" rather than rounded away. With that in place
  the existing gate works unmodified, and the route is gated like every other.

  Measured before → after: the 92-case rational corpus goes from 92 solved /
  40 verified to 92 / 92, with all 52 moves being UNVERIFIED → VERIFIED at
  42/42 sample points and zero disagreements; Charlwood's Fifty (33 solved / 32
  verified), the 40-case integration probe (35 solved, 4 `E-INT-004`) and the
  110-case Liouville corpus (84 solved / 84 verified) are unchanged case for
  case. No new `E-INT-004` anywhere. Against a 60-digit `mpmath` reference the
  answers that had never been checked are correct to about fifty places, so
  none of them turns out to be wrong.

  **Behaviour to plan for.** `eval_expr` on an expression containing a
  `RootSum` now returns a number where it previously raised "expression could
  not be evaluated"; code that used the exception to detect a `RootSum` should
  inspect the expression instead.

  **What is honestly declined.** `Σ_{m(c)=0} body(x, c)` is ill-conditioned in
  the roots — a one-ulp perturbation of a *correct* `f64` root set moves the
  value by `2e−8` at degree 15 and `1e−2` at degree 21, against the gate's
  `1e−7` tolerance. Above roughly degree 14 the answer is therefore correct and
  uncheckable, and `integrate` declines it with `E-INT-001` rather than ship
  it. `∫dx/(xⁿ−x−1)` is solved through `n = 14` and declined from `n = 15`; it
  was previously "solved" for every `n` the route could reach, unverified. A
  decline there is never upgraded to `E-INT-004` — every rational function is
  elementary, and nothing in this change decides otherwise. Raising the ceiling
  needs high-precision *roots*, not just a high-precision body; `eval`'s
  `root_sum` module carries the measurements.
- **`dsolve`'s verification gate could certify a wrong `y(x)`.** Every solution
  `dsolve` returns is checked by substituting the candidate back into the
  original equation and requiring the residual to vanish — symbolically, or
  numerically at 15 samples (5 values of `x` × 3 assignments of the integration
  constants). A sample where the residual did not evaluate to a finite number
  was **skipped** as "a pole here", and the candidate was then certified on the
  remaining samples alone, subject only to a floor of six of them.

  That floor is exactly six, and skipping is what makes it reachable. For
  `y' = 0` — regular at every `x`, general solution `y = C1` — the candidate

  ```
  y = C1 + √(x − ½)·(x − 0.61)²·(x − 0.79)²
  ```

  is NaN at the samples `0.11, 0.27, 0.43` (negative radicand) and has a double
  root at `0.61` and `0.79`, so the residual is exactly zero at the two samples
  that do evaluate. Nine skips, six agreements, gate cleared, wrong answer
  returned. The mistake is treating "did not evaluate" as "no information": a
  candidate that blows up where the ODE itself is perfectly well-defined is
  evidence that the candidate is wrong.

  The residual alone cannot draw that distinction, because it conflates the
  equation's coefficients and forcing term with the candidate's contribution
  into a single expression. The gate now keeps the two halves separately and
  **classifies** a non-finite sample instead of discarding it:

  1. Probe the equation at that `x` with finite dummy values for `y, y', …`. If
     nothing evaluates, the ODE is genuinely singular there — a `√(a − x)`
     coefficient past its branch point, a pole in the forcing term — and the
     sample really does carry no information. Skip.
  2. Otherwise evaluate the candidate and its derivatives on their own. Not
     finite, where the ODE is regular, is now a disagreement.
  3. If both sides are finite and only the *simplified residual* was not, the
     non-finiteness was an artefact of the residual's algebraic form; the
     verdict comes from the original equation at the candidate's own values,
     recovering a sample that used to be thrown away.

  `E-ODE-011` now states the tally: agreeing, disagreeing, blow-ups at a regular
  point, and each kind of skip.

  The direction of the trade is deliberate: a decline is acceptable, a wrong
  `y(x)` is not. For a *nonlinear* ODE a correct solution may have a movable
  singularity at a regular point (`y' = 1 + y²` has `y = tan(x + C)`), and a
  sample landing on one is now a decline rather than a skip.

  **No capability change.** The ODE corpus is unchanged at 89/101, case for
  case, and the classifier is never entered on it — all 15 samples of all 35
  numerically-certified solutions are finite — so no evaluation work is added
  and latency is unchanged. All 12 remaining declines are "no class produced a
  candidate"; none is the gate refusing a correct answer (`cargo test
  -p alkahest-cas ode::dsolve::corpus::decline_split_report -- --ignored
  --nocapture`).

  Two notes for anyone reasoning about this gate. The numeric fallback is not a
  rarity — it is what certifies 35 of the 89 solved corpus cases, the symbolic
  branch closing the other 54. And it is **not** blocked by a non-elementary
  answer: `verify::eval` has no `f64` kernel for `Ei`/`Si`/`Ci`, but those
  cancel out of the residual when the candidate is substituted, leaving
  elementary leftovers such as `x⁻¹·eˣ·e⁻ˣ − x⁻¹` that the sampler evaluates
  perfectly well. `y'' − y = 1/x`, `y'' − y = eˣ/x`, `y'' − 4y = 1/x` and
  `y''' − y' = 1/x` are all certified numerically, not symbolically, so the
  conflated residual is kept as the primary check — evaluating the split form
  instead would lose them.

- **`ak.simplify` refused expressions it could handle, and crashed on one it
  could not.** The `E-DEPTH-001` ceiling (`MAX_EXPR_DEPTH`, 2 048) is
  calibrated against the shallowest walker that recurses without a net —
  `symbolic_grad`, which segfaults at 4 687 — and was then applied uniformly at
  the PyO3 boundary. That has been costing capability since the simplification
  traversals stopped needing it: `simplify::engine` and `simplify::parallel`
  run under the segmented-stack trampoline, and `simplify::redex` schedules the
  DAG level by level and never recurses at all. Twelve entry points —
  `simplify`, `simplify_par`, `simplify_redex`, `simplify_auto`,
  `simplify_expanded`, `simplify_trig`, `simplify_trig_normal_form`,
  `simplify_with`, `simplify_strategy`, `collect_like_terms`, `simplify_pauli`,
  `simplify_clifford_orthogonal` — now accept input of any depth. Measured on
  the release build with the usual 8 MiB main-thread stack, a 100 000-level
  `sin` chain: `simplify` 0.09 s and 163 MiB, `simplify_par` 0.10 s,
  `simplify_redex` 0.09 s, `simplify_auto` 0.07 s. Previously all four raised
  at 2 049.

  The ceiling was not pure ceremony there, though, and this is not a removed
  check. Two plain recursions are still reachable from those entry points, both
  confirmed to kill the process rather than raise:

  - Every default simplification pass ends in the assumption-gated **colored
    e-graph**, which runs whenever the expression carries a `Domain.Positive`
    or `Domain.NonZero` symbol. `ColoredEgraph::from_expr` and `rebuild`
    descend one native frame per level: `SIGSEGV` between 60 000 and 100 000
    levels. It is also quadratic in node count (5 000 levels: 4.8 s; 20 000
    levels: 100 s), so putting it on the trampoline would have traded a crash
    for a hang.
  - `alkahest-py` renders a returned derivation log with the same recursive
    printer `str()` uses. A deep chain wrapped in a single redex — trampolined
    traversal, one very deep step in the log — segfaulted at 30 000.

  So the guard is now per *route* rather than per operation. A new
  `alkahest_cas::simplify::check_simplify_depth` applies `MAX_EXPR_DEPTH` only
  to inputs that would reach the colored pass, deciding by running the
  simplifier's own `collect_static_domain_facts` so that the guard and the
  thing it guards cannot drift apart. It is `O(1)` at or under the ceiling, so
  the hot path costs exactly what it did before; only an expression already
  past 2 048 levels pays the one extra iterative walk. `make_derived_result`
  records an over-deep step's *depth* in place of its text, which is visible in
  the `derivation` string rather than silent, and cannot affect any result
  shallow enough to print. `E-DEPTH-001` keeps its meaning wherever it still
  fires: same code, same `limit`, same reason.

  Two entry points that could already reach the colored recursion had **no
  depth guard at all** and would segfault on a deep input: `simplify_with`, and
  `AssumptionContext.simplify` (which is what `ak.simplify(expr,
  assumptions=…)` and `with ak.context(assumptions=…)` route through). Both are
  guarded now — the latter unconditionally, because explicit facts send every
  input through the e-graph whatever its symbols' domains are.

  **Behaviour to plan for.** `ak.simplify(deep)` no longer raises
  `DepthLimitError` for a deep expression over ordinary symbols, and
  `simplify_many` no longer reports one on the item; code branching on that
  refusal will now take the success path. Conversely, `ak.simplify(deep,
  assumptions=ctx)` now raises where it previously took the process out.

- **The elliptic route's verification gate sampled a wider set than its answer
  claimed, which is what blocked the rule above from being applied there.**
  `elliptic_output`'s `gate_samples` put points in **every** interval where the
  radicand `P` is positive, and said so in as many words — "points where the
  substitution is invalid simply evaluate non-finite and are skipped". But a
  Byrd–Friedman normal form is real on only one of those intervals. For
  `∫dx/√(x³−x)`, `P > 0` on `(−1, 0) ∪ (1, ∞)` while the three-real-root
  reduction `sin²φ = (e1−e3)/(x−e3)` needs `x ≥ e1 = 1`; on `(−1, 0)` the
  integrand is an ordinary finite real and the candidate's derivative is `NaN`.
  Under a gate that reads that as a disagreement — which is the reading the
  entry above establishes — a **correct** answer declines.

  Each reduction now returns the region it claims alongside its own constants,
  so the two cannot drift apart, and the gate's sample grid, in-domain
  predicate and enclosure boxes are all built from it:

  | root configuration | region claimed | `{P > 0}` |
  |---|---|---|
  | cubic, three real `e1>e2>e3` | `(e1, ∞)` | `(e3, e2) ∪ (e1, ∞)` |
  | cubic, one real `y1` + pair | `(y1, ∞)` | `(y1, ∞)` |
  | quartic, four real `a>b>c>d` | `(c, b)` | `(−∞, d) ∪ (c, b) ∪ (a, ∞)` |
  | quartic, two real `b1>b2` + pair | `(b2, b1)` | `(b2, b1)`, negative lead |
  | quartic, no real root | `ℝ` minus the `arctan` substitution's pole | `ℝ` |

  Each region is derived from where the substitution is real (`sin²φ ∈ [0,1]`,
  `|cos φ| ≤ 1`), not from where the answer happens to agree — the difference
  matters, because "wherever it verifies" would make the claim unfalsifiable.
  `P > 0` is still checked pointwise and deliberately **not** folded into the
  region: for the two-real-root quartic the two coincide only when the leading
  coefficient is negative, and where they are disjoint the gate declines for
  want of in-domain points rather than reporting anything.

  The second/third-kind path additionally cuts the isolated points its own
  fitted block set is *written* singular at — `log|x−t|` at a twin preimage,
  `√P/(x−p)` at a reduction pole, `EllipticPi`'s spurious twin pole. Those
  cancel in the sum, so the residual's limit there is finite, but the
  expression as written evaluates `∞ − ∞`. `∫dx/((x−2)√(x³+1))` has one at
  exactly `x = 0`, inside its claimed `(−1, ∞)`, and the old grid already
  contained that point.

  With the sample sets honest, `gate::verify` adopts the non-finite rule
  unweakened. **The 13 Rust and 4 Python tests that the reverted experiment
  broke pass because the points that used to come back `NaN` are no longer
  sampled**, not because anything was loosened — two new gate tests pin both
  directions of the rule so a future weakening shows up as a test change.

  **Cost: none measured.** Charlwood's Fifty is 32/50 before and after with no
  problem moving and all 32 verified; the 40-case probe is unchanged
  (35 solved / 4 `E-INT-004` / 1 `E-INT-001`, identical answers); the 110-case
  Liouville corpus is unchanged at 84 solved; and a 29-case sweep covering
  every handled root configuration across first, second and third kind returns
  byte-identical answers. **No `E-INT-004` appears anywhere it did not appear
  before.** One thing improved: all four first-kind reductions now reach a
  rigorous `EnclosureVerified` (was three), and the `∫dx/√(x⁴+1)` coverage gap
  is now a stated exclusion around the substitution's pole rather than a
  branch-and-bound budget failure.

- **Three declines on genus-1 curves reported themselves as "genus ≥ 2".**
  `integrate_b_sqrt_high_degree` is guarded by `deg P ≥ 3`, which for
  squarefree `P` is genus `⌊(deg P − 1)/2⌋` — genus **1** for `deg P ∈ {3, 4}`,
  and genus ≥ 2 only from `deg P = 5`. Its three "not decided" messages said
  "genus ≥ 2" regardless.

  That is not cosmetic. Charlwood **#19** (`y² = x³+1`), **#38** and **#39**
  (`y² = x⁴+1`) are all genus 1 and all reported "genus ≥ 2", which sends a
  reader to the research-level genus-≥2 Coates gap when the real answer is a
  genus-1 miss in an area the gap register calls complete — and it had already
  talked at least one reader out of working on these problems. The 2026-08-24
  benchmark flagged the wording; the 2026-08-30 re-measurement found it still
  there, with the cluster's membership changed underneath it (now #5, #38, #39).

  The messages now report the genus they **computed**, through the existing
  `find_order::genus` — the same function `find_order_placed` grades the
  decision with, so the number in the message is the number the decision used.
  Where `genus` declines (a non-squarefree `P`) the message says the genus was
  not determined rather than naming one; replacing one guess with another would
  be the same bug in a new coat. A genus-0/1 decline additionally says that it
  is *not* the Coates gap and that the curve only reached this fallback because
  the genus-0/1 routes upstream declined first. #38 and #39 now read
  `logarithmic part with algebraic residues on y² = P, deg P = 4 squarefree ⇒
  genus 1: …`.

- **`simplify` could not cancel `¾·sin x − ¾·sin x`, and that cost the
  verification gate its strongest verdict.** `collect_add_terms` split each
  summand into a coefficient and a base using an *integer*-only extractor, so
  the two terms above had different bases (`¾·sin x` and `−¾·sin x`) and never
  met in the coefficient map. Integer coefficients cancelled; every
  non-integer ratio did not. Coefficients are now `rug::Rational` throughout —
  exact arithmetic, no approximation — which also closes like terms over an
  irrational constant (`√3·(−1/32) + √3·(1/32) → 0`), the same root cause seen
  from a different angle. Merging works as well as cancelling: `x/2 + x/3`
  is now `(5/6)·x`. The guard that refuses to drop a zero-coefficient term
  containing `0^(−n)` is unchanged and still applies.

  Separately, `simplify` did not distribute a leading `−1` over an `Add`. The
  gate builds its residual as `d/dx F + (−1)·f`; when `f` is a sum, the
  negation stayed wrapped and the terms it was meant to cancel against sat at
  a different `Add` level where like-term collection could never see them. A
  new `distribute_neg_over_add` rule pushes the negation through. It is *not*
  `ExpandMul` in miniature and is not gated behind `SimplifyConfig::expand`:
  distributing a general factor grows the expression and fights factoring,
  whereas `−1` is absorbed into each term's existing numeric coefficient, so
  the term count is unchanged and the rewrite is a strict normal-form
  direction. Only the two-factor product `(−1)·S` fires; `(−1)·y·(a + b)` is
  real expansion and is still left to `ExpandMul`.

  Measured on a 65-integrand corpus spanning the families the integrator
  advertises (`alkahest-core/tests/gate_verdict_census.rs`), the gate's verdict
  distribution moves from **22 `Proven` / 33 `SampledOnly`** to **30 `Proven` /
  25 `SampledOnly`**, with no `Failed` and no new declines: eight
  antiderivatives that were only ever checked at sample points are now backed
  by a symbolic identity. `poly::cancel` no longer refuses a genuine fraction
  with `NonIntegerCoefficient` either — `MultiPoly` is a polynomial over ℤ, but
  a `RationalFunction` represents `p/q` exactly, and the literal now routes
  there.

  Downstream, one certificate shape class moves: `∫ x²·cos(x) dx` was withheld
  because the by-parts answer came back as `x²sin x + (−1)·(x·cos x·(−2) +
  2 sin x)`, an undistributed negation the Lean emitter could not close. It now
  comes back as `x²sin x + 2x cos x − 2 sin x` and certifies. The checked-in
  ledger is regenerated accordingly.

  **`simplify` is faster, not slower, for this.** The obvious implementation —
  collect every coefficient as a `rug::Rational` — costs about 9% of
  `simplify`'s wall time, because `mpq_add` canonicalizes through a GCD on
  every addition and carries a denominator limb that is almost always `1`. A
  small internal `Coeff` type keeps integer coefficients on `mpz` and escalates
  only for a genuine fraction; the reject paths of the two new rules allocate
  nothing. Measured with an interleaved, rotating-order, min-of-18 A/B (so a
  loaded machine moves both arms equally): a Jacobian-shaped corpus in which no
  rule fires is **−5.7%**, re-simplifying an already-normal expression is
  **−7.9%**. Expressions that the new rules actually rewrite cost more (+23%
  for rational coefficients, +43% for negated sums) because they now do the
  work that produces a cancelled answer.

- **`√(u^(2k))` is `|u|^k`, and is now reduced only where the absolute value is
  provably redundant.** The general identity is not `u^k`: a blanket rewrite
  makes `√((−3)²)` return `−3`. The new `sqrt_of_even_power` rule fires in
  exactly two cases — `u` structurally non-negative (a `Domain::Positive` /
  `Domain::NonNegative` symbol, a non-negative literal, `|·|`, `exp`, `cosh`,
  an even power of a real, or a sum/product of those), or `k` even and `u`
  structurally real, where `|u|^k = u^k` because an even power of a real is
  already non-negative. So `√(x⁴) → x²` for real `x` with no sign hypothesis,
  while `√(x²)` is left alone. Every complex-domain base declines: for complex
  `z`, `√(z²)` is `±z` depending on branch and `|z|` is not even the right kind
  of answer. Both spellings are handled (`sqrt(r)` and `r^(1/2)`).

  This is deliberately weaker than what an explicit assumption buys you: with
  an `AssumptionContext` carrying `x > 0`, the colored e-graph's
  `sqrt_of_square_positive` already fired on symbols this rule must refuse, and
  still does. Either way the hypothesis is *recorded*: the step carries
  `InDomain(u, NonNegative)` or `InDomain(u, Real)` as a `SideCondition`, so a
  reader of the derivation log is told what the rewrite rested on rather than
  having to infer it.

- **The spelling of a by-parts residual decided whether it integrated.**
  `∫x/((1−x²)·√(1−2x²))` — the residual Charlwood #49 reduces to — closes in
  milliseconds when written that way, and declines with `algebraic integrator
  requires exactly one sqrt(P(x)) generator` when written the way `diff`
  spells it. Composite arguments such as `asin(x/√(1−x²))` throw off several
  radical generators, so the residual almost never arrived in the one form the
  algebraic engine accepts. `by_parts` now normalises a residual's radicals
  before handing it on — seeing through `(a·b)^k` and `(b^m)^k`, combining
  radicals, splitting `√(N/D)` into `√N·√D⁻¹` with a numerically-ranked
  orientation, and pulling repeated polynomial factors out of a radicand via
  FLINT (`√(x + 2x² + x³) → (1+x)·√x`). These are offered to the existing
  engine as alternative *spellings*; no new integration rule is introduced and
  nothing new can be certified non-elementary. Charlwood's Fifty goes from 30
  to 33 (`asin(x/√(1−x²))`, `atan(√(1+x)−√x)`, `asin(x)/(1+x²)^(3/2)`), and a
  25-case composite-argument corpus from 12 to 17, every answer checked by
  differentiation. The pass is gated on a residual having two distinct
  variable-dependent radicals or one with a non-polynomial radicand, which
  keeps the cost off the common decline path: median decline latency over a
  110-case corpus moves 124 ms → 128 ms, worst case 2244 ms → 2203 ms.

- **A Lean certificate cited a theorem it had not stated.** The kernel folds
  `-e` into `Mul[e, -1]`, and the Lean printer rendered that literally, so the
  `Filter.Tendsto` certificate for `exp(-x) → 0` emitted the goal
  `Tendsto (fun x => rexp (x * -1)) atTop (𝓝 0)` while citing
  `tendsto_exp_neg_atTop_nhds_zero`, which proves the `rexp (-x)` form. Lean
  rejected it, so nothing unsound was ever handed out — but the emitter's
  contract is that what it emits typechecks, and `Verify Lean 4 proofs` has
  been red on `main` since the Tendsto certificates landed. The Tendsto
  emitter now renders a lone `-1` factor as a negation of the remaining
  product. That rendering is deliberately *not* the default: the `diff` and
  definite-integral emitters pair their printed goal with witness terms built
  as strings in the matching `c * f` shape (`.const_mul ((-1 : ℝ))`), and
  printing `-e` there leaves Lean unifying `-rexp x` against `-1 * rexp x` by
  defeq until it exhausts the `whnf` heartbeat budget. Their output is
  byte-identical to before. The existing test asserted only that the emitter
  *named* the theorem, never that the printed goal was the theorem's
  statement; it now checks both.

  `Tier 1a` was red on `main` for the same stretch and from the same commit,
  for an unrelated reason: `ruff format --check` failed on three of the test
  files added with the Tendsto work. Reformatted; the changes are whitespace
  only.

- **`limit()` now returns `DerivedResult`**, matching `diff` / `integrate`, so
  `.certificate` can carry a Lean `Filter.Tendsto` proof. Recognised `x → +∞`
  patterns (`exp(-x) → 0`, `xⁿ exp(-x) → 0`, `exp(x) → +∞`, a crude exp-ratio)
  emit Mathlib Tendsto source; unrecognised shapes — including finite and
  one-sided limits — withhold rather than emitting `sorry`. Use `.value` for
  the limit expression. Nested calls still work via `_coerce_expr`.
- **SOS positivity certificates are now in the Lean CI corpus.**
  `PositivityCertificate.to_lean()` already emitted sorry-free Lean (`ring` +
  `positivity` / `nlinarith`); those sketches are now generated from real
  `sos_decompose` / `prove_nonneg` results and typechecked against the pinned
  Lean 4.9 / Mathlib v4.9.0 toolchain, with the same withhold-rather-than-sorry
  discipline as the derivation corpus.
- **`dsolve` closes variation of parameters at every order, Euler–Cauchy with
  forcing, and second-order equations with variable coefficients — and the
  thing that was actually blocking it was not the integrator.**

  Measured first, on a 101-ODE corpus (`ode/dsolve/corpus.rs`, test-only) run
  at three revisions. The recent integration work — router fall-through,
  general by-parts, Risch–Norman, the residue-theorem route, ten new special
  functions — moved `dsolve` from **59 to 60**. One ODE.

  The reason: `dsolve` builds its own integrands and was handing them over in a
  spelling no integrator should have to recognise. `μ = exp(∫p dx)` was emitted
  as a literal `exp` node, so the linear class asked for `∫q·e^{−log x} dx`
  when it meant `∫q/x dx`; `μ·q` arrived as `x·e^{−x}·e^{x}` when it meant `x`;
  a Wronskian of `{cos, sin}` arrived as `cos²x + sin²x` instead of `1`. 14 of
  the 41 declines were elementary integrals, misspelled. Fixing that alone —
  folding `exp(c·log u + rest) → u^c·exp(rest)` when building an integrating
  factor, and trying each integrand in several equal-valued spellings — took
  the corpus to **68**.

  On top of that:

  - **Variation of parameters at arbitrary order**, by Cramer's rule on the
    Wronskian (`ode/dsolve/variation.rs`), replacing the second-order-only
    formula. `y''' + y' = sec x` and `y''' + y' = tan x` now solve; no
    undetermined-coefficients ansatz can express either forcing.
  - **Euler–Cauchy with a right-hand side.** It previously declined for every
    non-zero `r(x)`; it now builds the basis of powers of `x` (or the
    repeated/complex forms) and closes the forcing by variation of parameters.
  - **General variable-coefficient second order**, previously unreachable: one
    homogeneous solution from a short ansatz list, the second by reduction of
    order, the forcing by variation of parameters. This is what admits
    Legendre and other equations with a polynomial coefficient on the second
    derivative.

  **82 of 101**, from 59 before the integration work and 60 after it. Every
  solution is still gated on substitution back into the original equation, and
  the particular solution allocates no constants of its own — the general
  solution has exactly `order`-many, pinned by a test.

  **On the merged base that reads 89 of 101**, and the seven split cleanly.
  Four are `main` moving underneath the branch — the special-function emitters
  becoming reachable closes `y'' + y = log x`, `y'' − 4y = 1/x`,
  `y' + y = 1/x` and `y'' − 3y' + 2y = 1/(1 + e^{−x})`. The other three were
  never declines at all: `y'' − y = 1/x`, `y'' − y = eˣ/x` and
  `y''' − y' = 1/x` came back `VERIFY_FAIL`. `dsolve` had found the answer and
  its own gate threw it away, because the residual only cancels once
  `1/(2x) − 1/(2x)` is collected over ℚ — the `collect_add_terms` fix above.
  `y'' − y = 1/x` now returns

  ```text
  C₁·eˣ + C₂·e^{−x} + ½·eˣ·Ei(−x) − ½·e^{−x}·Ei(x)
  ```

  which is the general solution, checked here by re-substitution and
  independently by differentiating it at 30 digits.

  So the **special-function-quadrature class is closed**, and the test that
  asserted it was not has been split rather than weakened.
  `quadrature_over_the_special_function_basis_closes` pins the solved cases
  (`Ei` for `y'' − y = 1/x`, `Si`/`Ci` for `y'' + y = 1/x`); the decline path
  is kept on `y'' + y = x/(1+x²)`, which needs `∫x·sin(x)/(1+x²) dx`, and
  since `x/(1+x²) = ½[1/(x−i) + 1/(x+i)]` that is `Si`/`Ci` at the complex
  arguments `x ± i` — out of reach of the deliberately real-only `expint`
  kernels *and* of an emitter table that wants a linear denominator. The
  comment there names both conditions, so the next person to close one is
  told the test's premise has expired rather than finding out by mystery
  failure.

  Removed `integrate_pexp_trig`, the hand-rolled undetermined-coefficients
  fallback for polynomial × exponential × sinusoid antiderivatives. General
  by-parts covers that family: instrumented, it fired **0 times** across the
  whole corpus, and the ODE suite is green without it.

  **What `dsolve` still needs from `integrate`** (probe:
  `cargo test -p alkahest-cas ode::dsolve::corpus::integrator_gap_probe --
  --ignored --nocapture`). Re-run on the merged base, most of the list this
  entry originally carried has closed: `∫e^{ax}/x dx` is `Ei(ax)`,
  `∫sin(x)·log(x) dx` is `Ci(x) − log(x)·cos(x)`, and `∫e^{2x}/(1 + e^x) dx`
  no longer depends on whether it is spelled `exp(2x)` or `exp(x)^2` — both
  give `eˣ − log(1 + eˣ)`. Two remain:

  - `∫sin(x)/x² dx` is still answered with a `NonElementary` *certificate*.
    The certificate is correct — no *elementary* antiderivative exists — but
    `−sin(x)/x + Ci(x)` is over the registered basis and no matcher finds it.
    `integrate::special`'s module docs name this one as the standing
    counterexample to re-reading that verdict as the stronger claim.
  - `∫sin x·tan x dx` declines, while the same function multiplied by a
    redundant `1` spelled `cos²x + sin²x` closes. `dsolve` currently keeps the
    un-normalised spelling of every integrand alive precisely because of this.

  Two `simplify` gaps also had to be worked around from inside `ode/`: a
  one-element `Mul` is not collapsed (so a singleton `Mul` holding `−1` is not
  the same node as `−1`, and `x·x⁻¹` survives), and `x²·(−1·x²)⁻¹` does not
  cancel because the `Pow` wraps a whole `Mul`.
- **Pointwise derivative certificates for `sinh`, `cosh`, `atan`, and `asin`.**
  Hyperbolic sine/cosine are unconditional on ℝ (`Real.deriv_sinh` /
  `Real.deriv_cosh`) and join the everywhere-differentiable sum/product
  fragment, so `sinh x + cosh x` and `exp x · sinh x` certify too. `atan`
  is unconditional (`Real.hasDerivAt_arctan'`, reconciling Alkahest's
  `(1+x²)⁻¹` with Mathlib's `1/(1+x²)`). `asin` carries an explicit
  `(x : ℝ) (hx : -1 < x ∧ x < 1)` binder, closed by
  `Real.hasDerivAt_arcsin`. Composites (`asin(x²)`, …) stay withheld.

- **Pointwise `d/dx tanh x` now emits a Lean certificate.** Mathlib v4.9.0 has
  no `hasDerivAt_tanh` and no `1 - tanh² = 1/cosh²` analogue of
  `Real.inv_one_add_tan_sq`, so the earlier emitter withheld. The certificate
  constructs the derivative from `Real.hasDerivAt_sinh` / `Real.hasDerivAt_cosh`
  via `HasDerivAt.div`, using `Real.cosh_pos` (`cosh x ≠ 0` is free on ℝ, not a
  binder) and `Real.cosh_sq_sub_sinh_sq` to reconcile Alkahest's `1 - tanh(x)²`
  with the quotient-rule `1/cosh²`. Composites `tanh(x²)` stay withheld.
  This is pointwise only and does **not** join the everywhere-differentiable
  simp set.

- **More `Filter.Tendsto` certificates from `limit()`.** The emitter now
  matches sorry-free Mathlib v4.9.0 lemmas beyond the `x → +∞` exponential
  fragment: `sin x / x → 1` as `x → 0` (`hasDerivAt_iff_tendsto_slope` of
  `Real.hasDerivAt_sin`), `(1 + 1/x)^x → e` (`tendsto_one_plus_div_rpow_exp`),
  `x^n → +∞` (`tendsto_pow_atTop`), `1/x → 0` (`tendsto_inv_atTop_zero`), and
  `x → +∞` (`tendsto_id`). Leading-term polynomial *ratios* stay withheld —
  they share a ledger shape with extra-term rationals the emitter does not
  prove. The ledger's limit classifier now records the approach point
  (`atTop` / `zero` / `finite`) so those Tendsto domain filters do not mix
  certified and withheld observations. The Tendsto printer continues to use
  `expr_to_lean_neg` only; the default `expr_to_lean` is unchanged.

- **FTC for `∫ dx/(1+x²) = atan x`**, indefinite (via the reused
  differentiation certificate) and definite (`HasDerivAt` witness
  `hasDerivAt_arctan'`, `IntervalIntegrable` of the continuous integrand
  `(1+x²)⁻¹`). The definite certificate proves `arctan b − arctan a`, not
  `π/4`.
- **Pointwise Lean certificates for negative integer powers of the
  differentiation variable.** `d/dx x⁻ⁿ` needs `x ≠ 0`, which `deriv_pow`
  cannot discharge, so the emitter now binds `(x : ℝ) (hx : x ≠ 0)` and
  closes the pretty-printed `(x)⁻¹` / `(x)⁻¹ ^ (k : ℕ)` spelling via
  `hasDerivAt_inv` (and `HasDerivAt.pow` for `n ≤ -2`). No `sorry`.
  `∫ x⁻¹ dx = log x` certifies via the existing FTC reuse (`Real.deriv_log`).
  Combine steps (`product_rule` / `sum_rule`) on bodies built from
  `{wrt, constants, wrt⁻ⁿ}` now bind `(x : ℝ) (hx : x ≠ 0)` and close with
  `deriv_inv` / `differentiableAt_inv` (not the unconditional simp set), so
  `∫ x⁻² dx = -x⁻¹` certifies via FTC reuse of `d/dx (-x⁻¹)`.
- **`log` and `sqrt` now certify inside `product_rule` / `sum_rule`.** The
  combine tactic was unconditional-only (`deriv_sin`/`cos`/`exp` with no
  hyps), so `d/dx (x log x)` was withheld even though pointwise `d/dx log x`
  already certified. A second fragment threads `(hx : 0 < x)` and closes
  via `Real.hasDerivAt_log` / `Real.hasDerivAt_sqrt`; `sin·exp` stays on the
  old path with no extra binder. Composites (`log(x²)`, `log(sqrt(x²−1)+x)`)
  stay withheld — general `HasDerivAt.comp` is a different encoding. Do not
  dump `Real.deriv_log` into the unconditional simp set: `deriv_mul` still
  needs `DifferentiableAt log`, which requires `x ≠ 0`.

  Because `d/dx (x log x − x)` intern-equals `log x`, the existing FTC path
  now certifies the indefinite integral `∫ log x dx = x log x − x`.
  Definite `∫_a^b log x` certifies when both endpoints are strictly positive
  (`0 < a`, `0 < b` — numeric literals via `norm_num`, or explicit binders),
  via `intervalIntegral.integral_eq_sub_of_hasDerivAt` with
  `hasDerivAt_mul_log` and `intervalIntegrable_log` /
  `Set.not_mem_uIcc_of_lt`. `∫_0^1 log` (singular at 0) and negative
  endpoints stay withheld. `∫ x log x` and
  `d/dx` of its antiderivative stay withheld: differentiating
  `½ x² log x − x²/4` produces an n-ary inverse cancellation
  (`x² · x⁻¹ · ½ = x · ½`) that `ring` cannot close, and the two-factor
  `field_simp` encoding does not cover a spectator coefficient. A withheld
  certificate beats a `.lean` file that fails under `warningAsError`.
- **Chain-rule Lean certificates now cover linear and primitive inners**, not
  just `f(xⁿ)`. `d/dx sin(x²)` already closed via `hasDerivAt_pow` +
  `HasDerivAt.sin`; the same encoding now names an inner `HasDerivAt` for
  `c·x` / `x+c` / `a+bx` (`.const_mul` / `.mul_const` / `.add_const`) and for
  a pointwise `sin`/`cos`/`exp` of the variable (`Real.hasDerivAt_cos` and
  friends), then lifts through the outer `.sin`/`.cos`/`.exp`. That unlocks
  `cos(2x)`, `exp(-x)` (interned `x * -1`, not `hasDerivAt_neg'`),
  `sin(cos x)`, and `exp(-x²)` (`hasDerivAt_pow` scaled by `-1`). Nested
  two-deep composites (`sin(cos(x²))`) and `log`/`tan`/`sqrt` chain still
  withhold.

  The FTC fragment now reuses a combine tactic for `{const} * f(linear)`
  (`f ∈ {sin,cos,exp}`, binder-free linear/affine inner) via
  `HasDerivAt.const_mul` / `.mul_const` — the same scaling the definite
  constant-multiple arm already used — rather than widening
  `diff_body_unconditional` to all products. That closes `∫ cos(2x) dx`
  (indefinite, via `deriv F = f` with `F = (1/2) sin(2x)`) and
  `∫₀¹ cos(2x)` (interval FTC, `HasDerivAt.sin` of the linear inner then
  `.div_const 2`). `∫ x·exp(x²)` stays withheld: its antiderivative is
  `{const} * exp(x²)`, a power inner outside this arm.

- **Gosper sums now emit sorry-free Lean `Finset.sum` certificates.** The
  kernel already checks `G = R·F` in `ℚ(k)`; emitting the rewrite log as
  `F = G` would be false (e.g. `k = k(k−1)/2`). The new `emit_gosper_cert`
  states the discrete FTC `G(k+1) − G(k) = F(k)` and the telescope
  `∑_{k=a}^{b} F(k) = G(b+1) − G(a)` on `Finset.Icc`, discharged by Mathlib
  4.9 `sum_range_sub` / `sum_Ico_eq_sum_range` / `Nat.Ico_succ_right`.
  Polynomials (`Σ 5`, `Σ k`, `Σ k²`, `Σ (2k+1)`), the classic
  `Σ 1/(k(k+1))` telescope, and `Σ 2^k` certify; Basel / `gamma` / `n!`
  via gamma stay withheld. The identity product `∏_{k=1}^{n} k = n!` is
  certified separately via `Finset.prod_Ico_id_eq_factorial` (v4.9.0 has
  no `prod_Icc_id`).

- **A budget could be outrun by a single allocation, and was.**
  `alkahest.integrate` on `1/(x·log x·(1 + log²(log x)))` — the derivative of
  `atan(log(log x))`, an ordinary two-level log tower — ignored a
  `Budget(wall_ms=3000)` completely and died on a 4 GiB allocation, after
  reaching 26 GB of resident memory in ten minutes on the machine this was
  found on. `handle_alloc_error` aborts without unwinding, so the wall clock,
  `request_cancel` and `catch_unwind` were all equally powerless.
- **General integration by parts (`alkahest_cas::integrate::by_parts`), behind
  its own entry point.** `∫u·dv = u·v − ∫v·du` with a LIATE choice heuristic, a
  cycle detector that *solves the linear equation* rather than recursing, and a
  growth check that backs out of a wrong split. Before this there was no
  `by_parts` rule anywhere in `integrate/`: the three existing by-parts helpers
  in `engine.rs` are each pinned to one shape (inverse-trig with the argument
  *exactly* the variable, polynomial × trig with a linear argument, the
  `exp·sin` closed form), and everything else hit `Node::Mul`'s
  `irreducible product of var-dependent factors` decline.

  The module is **not yet wired into `integrate`** — it is reached through
  `integrate_by_parts(expr, var, pool)` / `try_by_parts(…)`, the same way a new
  route is characterised before it joins the default order.

  - **The outcome type has two variants, `Solved` and `Declined`, and there is
    no path from this module to `NonElementary`.** A by-parts failure means "my
    split did not work", never "no antiderivative exists". `Declined` converts
    to `E-INT-001` and to nothing else, pinned by a test.
  - **Every returned antiderivative has passed `d/dx F = f`**
    (`verify_antiderivative_status`) before it is returned, so a wrong LIATE
    guess costs CPU and nothing else.
  - **Cycles are closed, not just detected.** `I = acc + mult·c·I` is solved for
    `I`. `∫sin(log x) dx = (x·sin(log x) − x·cos(log x))/2` is closed this way
    and by nothing else in the codebase.
  - Measured on Charlwood's Fifty: closes **#21** `x³·asin(x)/√(1−x⁴)`,
    verified by differentiation. It also produced answers for **#22**
    `x³·asec(x)/√(x⁴−1)` and **#35** `x·asec(x)/√(x²−1)`, and both were
    withdrawn later in this same release cycle when the gate learned to see
    what was wrong with them: #22's is off by ≈1.1 for `x < −1` (caught by
    making the grid two-sided) and #35's is *undefined* there (caught by the
    non-finite-sample rule above). The other 14 of the 17 C1/C3 problems
    produce *correct* by-parts residuals that the downstream engine then
    declines; the binding constraint on that cluster is the algebraic engine,
    not the by-parts layer.
  - Cost on integrands it fails on — the price paid on every decline —
    **5.1 ms mean, 13.9 ms worst** in a release build over the 40-case probe's
    six `E-INT-001` cases plus eight controls. The 40-case probe is unchanged
    at 27 solved / 7 `E-INT-004` / 6 `E-INT-001`.
  - Three normalisers the module needs and `simplify` does not provide are
    local to it, each a *proposal* re-checked by the gate: merging radicals
    (`√(1−x⁴)/√(1−x²) → √(1+x²)`), rationalising radical denominators
    (which collapses the algebraic engine's Euler-substitution answers), and
    combining like terms over *rational* coefficients — `simplify` leaves
    `sin(x)·3/4 + sin(x)·(−3/4)` standing and `poly::cancel::cancel` refuses it
    with `NonIntegerCoefficient`.

- **`Add` and `Mul` are flat at construction, so associativity holds
  structurally.** `ExprPool::mul` / `ExprPool::add` now splice nested
  same-operator children before interning, so `(a·b)·c`, `a·(b·c)` and `a·b·c`
  are one expression rather than three. This is the last of the three
  dimensions of the form-robustness bug fixed in this release (after route
  fall-through and exponent spelling); previously `parse("x*y*z")` produced the
  left-associative `(z * (x * y))` while `pool.mul([x, y, z])` produced a flat
  three-child node, and the two compared unequal.

  The growth was not diffuse. Under an instrumented allocator every large
  request came from one place: `integrate::risch::tower::decompose_log_inner`,
  growing a single `Vec<ExprId>` of log-polynomial coefficients. It reads the
  exponent off each factor of a product and adds it to a running degree, and
  when the tower generator appears in a *denominator* (`log(x)^-1`, which is
  most of this integrand) that degree is **negative**; `deg = log_power as
  usize` then wraps it to ≈ 2⁶⁴ and `while coeffs.len() <= deg { push }` runs
  until the allocator gives up. One step, no loop back to any checkpoint —
  which is exactly the shape `budget::check` cannot bound, however short the
  deadline.

  `budget::check_growth(units)` is the size half of the mechanism. A step that
  is about to grow a structure says so *before* growing, and is refused if
  `units` is more work than the budget allows; it also performs every check
  `check` does, so one call covers both halves. It applies
  `budget::DEFAULT_MAX_GROWTH_UNITS` (2²⁶) **even when no `Budget` is active**,
  because the failure it prevents is an abort rather than a slow answer and a
  caller cannot opt into a limit for an allocation they did not know a call
  would make. `Budget { max_steps: Some(n), .. }` replaces that default, which
  is what makes `E-BUDGET-002`'s existing remediation ("raise
  `Budget(max_steps=...)`") true of a growth refusal and not merely plausible
  — and why this needed no new error code and no new variant on the exhaustive
  public `BudgetError` (compare the `[[budget]]` carrier `IntegrationError`
  already uses to avoid the same break).

  The checkpoint sits at the three places `decompose_log_inner` grows its
  coefficient list. Because that function reports failure as a bare `None`,
  which also means "this is not a polynomial in log(h)", the refusal travels
  out of band (`tower::take_decompose_budget_trip`, the same pattern
  `calculus::series::take_series_refusal` uses) so both of its callers can
  re-raise it as `E-BUDGET-*` instead of reporting a resource limit as a
  mathematical verdict.

  The reproducer now returns in **47 µs** with `E-BUDGET-002`, having interned
  19 pool nodes. Making that integral *work* is a separate question — the
  negative-degree wrap above is a real defect in the decomposition and is left
  for the Risch owner — but it now stops when asked. Ordinary declines are
  unaffected: `∫ exp(x)/x dx` still returns `E-INT-*`, asserted alongside.

- **`simplify` could abort the process on a deep enough expression.** The
  sequential bottom-up traversal (`simplify::engine`'s `simplify_node`, and its
  discrimination-net twin `simplify_node_indexed`) recursed once per level of
  the expression with nothing bounding the descent. At a measured 10 832 bytes
  of stack per level in the fattest configuration this crate is built in, an
  8 MiB stack ran out around 750 levels; in release, a few hundred bytes a
  frame put the cliff at order 10⁴–10⁵. A stack overflow is not an error: it
  aborts the process without unwinding, so no `Result`, no `catch_unwind` and
  no `Budget` could have intervened. `simplify::parallel` had carried a
  segmented-stack governor since the previous entry below; the sequential
  path, which every `simplify` call goes through, had nothing — and that
  path's own test comment conceded it.

  That governor is now `simplify::stack`, shared by both traversals and no
  longer behind `--features parallel`. When the current thread's segment has
  spent either of its budgets — a count of recursion levels entered, or a
  measurement of stack bytes consumed — the next level continues on a freshly
  spawned 16 MiB thread. Depth is therefore bounded by how many threads the OS
  will hand out rather than by any one stack.

  **A depth *limit* was considered and rejected.** `simplify` has no `Result`
  return type, so a limit would have had to either change a widely used public
  signature or follow the existing budget-trip precedent and return the
  best-effort value simplified so far. The second is honest for a budget trip
  (the caller asked to stop) and misleading for a depth abort (the caller
  asked for a simplified expression and would silently receive a partly
  unsimplified one, indistinguishable from a fixed point). The trampoline
  truncates nothing, so the question does not arise and no new `E-*` code was
  needed.

  Two details the sequential path needed that the parallel one did not.
  `ExpandPow`'s declined-expansion record is thread-local and drained once per
  pass by the caller, so a traversal deep enough to spill onto a segment
  thread recorded declines where that drain would never see them — the segment
  root now drains its own and carries them home in the returned log.  And
  `simplify::assumptions::collect_static_domain_facts`, which `simplify_with`
  runs on the *result* of every simplification (so it sees whatever the rules
  could not shrink), was a second unbounded recursion one function further
  along the same path and put the abort straight back. It is now an explicit
  worklist: a walk that only collects has nothing to compose on the way back
  up, so depth costs heap instead of stack and no thread is spawned at all.

  Regression tests drive a 3 000-level chain (four times past the old cliff)
  through both traversals on a deliberately small 1 MiB thread, so they do not
  depend on the harness's stack size. Measured cost on the hot path: none
  detectable — interleaved runs of `perf_simplify_hot_path` give a median
  81.4 ms before and 81.8 ms after, and the 608 `integrate::` unit tests run in
  the same time to within run-to-run noise.

- **The nightly `asan` shard's stack overflow: `simplify_par`'s stack governor
  read `0` under AddressSanitizer, however deep it went.** Every scheduled CI
  run since 2026-08-19 died ~16 minutes in with `AddressSanitizer:
  stack-overflow`, in `simplify::parallel`'s
  `par_survives_deep_chain_on_worker_thread`.

  `simplify_par` recurses (`simplify_node_par` → `simplify_children_par` →
  `seq_children` → `simplify_node_par`), and rayon workers get a 2 MiB stack,
  so the traversal carries a governor that continues on a freshly spawned
  16 MiB thread before running out. The governor's trigger was
  `stack_used()`, which takes the address of a local and subtracts it from a
  per-thread baseline. Under ASan that local does not live on the stack:
  stack-use-after-return detection moves locals whose address escapes into a
  per-thread *fake stack* ring, whose addresses **ascend** with recursion
  depth and then wrap. Ascending addresses take `stack_used`'s re-baseline
  branch on every call, so it returned `0` at every depth; after a wrap it
  returned a bounded value that never approached the 12 MiB budget. The
  governor never fired, and the real stack — which had been filling up all
  along at a measured 10 832 bytes per level — ran out.

  The previous mitigation, `RUST_MIN_STACK=33554432` on the shard, could not
  have worked: a probe that reports `0` reports `0` at any stack size.

  `with_stack_segment` now refills on **either** of two conditions: an exact
  count of recursion levels entered since the current segment began
  (`SEGMENT_DEPTH` against a budget derived from the byte budgets by
  `WORST_CASE_LEVEL_BYTES = 16 KiB`, ~50% headroom over the fattest measured
  configuration), or the old byte measurement. The count is what bounds the
  recursion, because it cannot under-read; the byte probe is kept as a
  backstop for frames fatter than the count was calibrated for, and is now
  documented as advisory — it can only make the governor refill *earlier*,
  never later. A tight foreign-thread level budget costs at most one extra
  thread spawn per top-level call, since every deeper refill uses the much
  larger owned-segment budget.

  Two regression tests, neither of which can abort the test process the way
  the bug did: `stack_segments_are_bounded_by_level_count_alone` drives 2 000
  levels of a deliberately thin recursion (frames far too small for the byte
  budget ever to fire) through `with_stack_segment` and asserts no thread ran
  more consecutive levels than its budget, and
  `stack_probe_rebaselines_after_unwinding` now asserts the re-baselining
  decision on synthetic addresses via the extracted `probe_against_base`,
  because real addresses are not a usable oracle under instrumentation that
  relocates locals — the old version of that test asserted the ASan
  under-read was impossible, and would have started failing as soon as the
  overflow stopped masking it.

  Release builds run the same recursion but not the same failure:
  uninstrumented, the byte probe reads honestly, so the governor was already
  firing and deep expressions were already safe. The nightly `tsan` and
  `lsan` shards failed for an unrelated reason — the wall-clock assertion in
  `holonomic::telescoping2d`, replaced with counter-based instrumentation in
  this same release.

- **The PR AddressSanitizer job no longer spends an hour inside one Gaussian
  elimination.** Removing the ASan carve-out from
  `chained_product_at_original_bounds_refuses_fast_via_resource_ceiling` (now
  that it asserts on `SearchStats` counters rather than elapsed seconds) made
  that one test genuinely run under ASan, where it measured 3550 s — ~59 min
  against a 90-minute job ceiling that the rest of the suite already fills to
  ~60 min.

  The cost was never what the test asserts. The ceilings are calibrated in
  *unknowns*, and `rational_nullspace` is `O(rows · cols²)` over
  unbounded-precision rationals, so letting the cumulative budget through to
  the 245-unknown rung of this input's probe ladder buys an hour of
  arithmetic to arrive at counters the skip logic had already decided before
  any polynomial was built. `search::Ceilings` makes the three numbers data
  rather than constants read directly by the search loop; the search always
  runs on `Ceilings::PRODUCTION`, and nothing outside the module's own tests
  can supply anything else. The regression test now runs the identical input,
  identical degree bounds and identical code path with the ceilings scaled by
  ~1/5, so the affordable large probe is the 50-unknown rung instead — same
  four verdicts on the same four rungs, same assertions, **143 s under ASan
  and 20 s uninstrumented** against 3550 s and ≈450 s. (A 25x cut rather than
  to nothing, because every probe assembles a system of the same ~10 000 rows
  whatever its column count; it is the `cols²` in `rows · cols²` that scales
  away.) `production_ceilings_classify_the_chained_product_probe_ladder`
  pins the shipped `(400, 150, 300)` against the real 5/50/245/770 ladder by
  arithmetic, so the calibration claims in `search`'s docs cannot drift
  unnoticed. Both ceilings were verified still to be caught by the test:
  disabling the cumulative one takes `large_attempted` from 1 to 6 (and the
  test from under a second to 131 s) and fails it; disabling the per-probe
  one fails it too.
- **Risch–Norman ("parallel Risch") heuristic integration**, new in
  `alkahest_cas::integrate::norman` and, on the experimental Python surface, as
  `alkahest.experimental.integrate_parallel_risch`. Instead of building a
  differential-field tower and recursing on it, the heuristic posits
  `F = P/Q + Σ dⱼ·log(pⱼ)` over the monomial basis of `ℚ(x, exp …, log …)`,
  differentiates that ansatz, and solves **one linear system over ℚ**. It is
  the mechanism that is the default integrator in Maple, FriCAS and Reduce.

  **This does not change `integrate`'s routing.** It is a separate entry point
  so its coverage can be measured before any dispatch change is proposed.
  Measured on a 103-case suite (the 40-case coverage probe plus 63 textbook
  integrands): 50 solved by both, **8 solved only by Risch–Norman** — the
  `exp(k·x)/(exp(x)+1)` family, `1/(x·log x·log log x)`, `log(x²)`,
  `(exp(x)+x)/(x·exp(x))` — 23 solved only by the existing engine (trigonometric,
  algebraic, `RootSum` and `arctan` answers, none of which this ring can
  express), 22 by neither.

  **A decline is not a verdict.** The result type is
  `Solved { antiderivative, verification }` / `Declined(reason)`; there is no
  variant a caller can read as a proof of non-elementarity, and
  `DeclineReason::into_integration_error` maps *every* decline to
  `NotImplemented`. `exp(x²)` (no elementary antiderivative) and `1/(x²+1)`
  (which is `atan x`, but needs a constant field bigger than `ℚ`) both come back
  declined, and the API deliberately cannot tell them apart.

  Soundness rests on two independent guards. Before the system is built, the
  algebraic-independence precondition of Bronstein's structure theorems
  (*Structure theorems for parallel integration*, JSC 42(7), 2007) is checked —
  exponential arguments are reduced to a `ℤ`-lattice basis, logarithm arguments
  are tested for multiplicative independence modulo constants — and a tower that
  cannot be certified independent is declined rather than attempted. After the
  system is solved, the rebuilt candidate is differentiated with the
  general-purpose `diff` (not the ring's own derivation table), read back into
  `ℚ(x, θ)` and required to equal the integrand exactly; anything that cannot be
  re-read falls through to `verify_antiderivative_status`, and a candidate that
  passes neither gate is discarded.
- **`∫_{-∞}^{∞} P(x)/Q(x) dx` now takes the residue theorem**, in a new
  `integrate::residue_theorem` module reached from `integrate_definite` before
  the fundamental-theorem path. `∫_{-∞}^{∞} dx/(x⁴+1)` is `π/√2`,
  `∫_{-∞}^{∞} dx/(x⁶+1)` is `2π/3` (it used to *hang*), `∫_{-∞}^{∞} dx/(x²+1)²`
  is `π/2`.

  **Convergence is checked, not assumed.** `deg Q ≥ deg P + 2` on the reduced
  fraction, and `Q` with no real root — the latter by complete VAS real-root
  isolation over ℤ. A failure of either is reported as *divergent*, never given
  a value: `∫ x dx/(x²+1)` has Cauchy principal value `0`, and returning `0`
  would be wrong.

  **How the upper half-plane is selected.** Choosing the poles with `Im α > 0`
  is semi-algebraic, so no rational symmetric-function identity gives the sum,
  and this crate has no certified complex root isolation to build one from. The
  half-plane split is instead pushed into a *spectral (Hurwitz) factorisation*,
  where it becomes an ordinary polynomial factorisation: normalise to an even
  denominator (`D = Q(x)Q(-x)` when `Q` is not already even), rotate
  `Ď(s) = D(s/i)` so "upper half `x`-plane" becomes "left half `s`-plane", and
  split `Ď = A(s)·A(-s)` with `A` Hurwitz. `A` is found by factoring `Ď` over ℚ
  and sorting the irreducible factors with an exact Routh array; a small
  rational linear system then gives the answer as `2π·(leading coeff of G)`.
  For `deg D ≤ 4` — where `A` is typically irrational, as `x⁴+1` needs
  `s²+√2s+1` — a closed form in radicals derived from the substitution `u = x²`
  covers the gap and reaches `ℚ(√·)·π`.

  **Covered:** every denominator whose Hurwitz spectral factor is rational
  (`x²+1`, `x²+4`, `x²+2x+2`, `(x²+1)ⁿ`, `x⁶+1`, …) and, in radicals, every
  denominator of degree ≤ 4 after even-normalisation (`x⁴+1`, `x⁴+x²+1`,
  `x²/(x⁴+1)`). **Declined, explicitly:** anything else — `x⁸+1` is the smallest
  example, being ℚ-irreducible with roots in both half-planes and too large for
  the radical case.

  **Nothing is returned unverified.** Every value is bracketed by a *rigorous
  enclosure of the same integral* before it leaves the module. The whole real
  line is covered with no truncation error: `[-1, 1]` directly, and each tail
  through the exact change of variable `x = ±1/t`, which maps it to `[0, 1]` and
  keeps the integrand rational and regular. All three pieces go through
  `validated::bounds::verified_integral` (adaptive Taylor models in
  outward-rounded ball arithmetic). A candidate outside the enclosure is treated
  as a bug and declined, not returned.

- **`integrate_definite` no longer turns an unevaluated endpoint value into a
  number.** `∫_{-∞}^{∞} dx/(x⁴+1)` returned `0` (true value `π/√2 ≈ 2.2214`),
  and so did `∫_{-∞}^{∞} x²dx/(x⁴+1)`. Both are worse than a decline: a wrong
  number arrived with no warning.

  The mechanism was cancellation of two *unevaluated* expressions. Those
  integrands get a `RootSum` antiderivative from Lazard–Rioboo–Trager, and
  neither of the two ways of evaluating one at a bound actually evaluates it:

  * `calculus::limit` has no `RootSum` rule and, rather than erroring, returns
    the input **unchanged** — so `lim_{x→+∞} F` and `lim_{x→−∞} F` were the same
    expression, still containing `x`, and `F(+∞) − F(−∞)` cancelled to `0`.
  * `kernel::subs` does not descend into a `RootSum` node either, so
    substituting a *finite* bound is a silent no-op and the same cancellation
    happens on a bounded interval: `∫_0^1 dx/(x⁴+1)` "=" `0`, true value
    `≈ 0.8669`.

  `eval_bound` now requires the endpoint value to be free of the integration
  variable, whichever route produced it, and declines (`E-INT-001`) otherwise.
  Both underlying gaps — `limit` returning its input for a shape it has no rule
  for, and `subs` not traversing `RootSum` — are still there; this is the guard
  that stops them reaching an answer.

  Two further wrong answers on the same path are fixed:

  * **`∫_0^∞ dx/(x−3)² = −1/3`** — divergent (double pole at `x = 3`, strictly
    inside). The exact pole check read an infinite bound as "no numeric bound"
    and switched itself off for *every* improper integral; it now compares
    isolating intervals against `±∞` directly.
  * **`∫_0^∞ x^{−2} dx` returned the expression `0^{−1}`** — a successful result
    the evaluator itself rejects. The "must denote a finite real" gate only ran
    when both bounds were finite; a value containing `∞` or an unresolved
    `0^{negative}` is now refused whatever the bounds look like.
- **The last three sites that turned a solver's silence into a theorem now have
  to prove it.** `∫ (√x + 1/√(4x))·eˣ dx` is `√x·eˣ` — elementary, checked by
  differentiation — and was certified `E-INT-004`, "no elementary antiderivative
  exists". The integrand mentions `√x` and `√(4x)`, so the compositum route built
  a degree-4 extension `ℚ(x)[y]/(α⁴ − 10x·α² + 9x²)` for what is really the
  quadratic `ℚ(x)(√x)`. That quartic is *reducible*, so the coefficient ring is a
  product of two fields; the true antiderivative lives in one factor and does not
  lift to the product. The ansatz found nothing and the site published that as a
  proof.

  The three algebraic-RDE call sites — `exp_case.rs`'s nested-radical and
  compositum paths and `exp_algebraic.rs` — now consume a three-valued
  `AlgRdeOutcome` (`Solved` / `NoRationalSolution` / `Declined(reason)`) matching
  the `RdeOutcome` contract the rational solvers already use. Only a **proved**
  non-existence may certify; a decline reports `E-INT-001` naming the premise it
  could not discharge. `alg_rde`'s own module documentation had said the return
  was incomplete ("a denominator/degree bound too small to contain the true
  solution yields `None`") while its callers read it as a proof.

  Proving non-existence for a *coupled* system needed three new complete bounds,
  all of them in `alg_rde.rs`:

  - **The extension must be a field.** A shape-specific irreducibility witness
    for each of the three reachable minimal polynomials (pure radical `yⁿ − p`,
    compositum `√p + √q`, nesting `√(a + √b)`). Without one the solver declines —
    which is what removes the false certificate above.
  - **A complete denominator bound at the finite poles**, the matrix form of the
    scalar resonance already in `rational_rde`: a pole of `b` must be a pole of
    `M` or of `c`, and its order is bounded by the largest positive-integer
    eigenvalue of the residue matrix. The eigenvalue search terminates against a
    spectral-radius bound on the rational matrix representing that residue on
    `ℚ[x]/(Dm)`, so no algebraic pole is ever named.
  - **A complete degree bound at infinity**, by two independent arguments: an
    integer *shearing* (gauge) search that restaggers the power-basis weights
    until the leading matrix is invertible, and — for a radical totally ramified
    at infinity, where no integer shearing can work because `α` has fractional
    degree — a valuation bound on the single place above `∞`.

  Together these keep every verdict that was correct. Across a 42-case sweep of
  the three families, 39 verdicts are unchanged (including `∫ exp(√x)/x dx`,
  `∫ (√x+√(x+1))·eˣ dx`, `∫ √(x+√x)·eˣ dx` and `∫ exp(√(x²+1)) dx`, which the
  ramified-place and shearing bounds respectively rescue), nothing that solved
  stopped solving, and the three that moved `E-INT-004 → E-INT-001` are exactly
  the degenerate-compositum family whose premise was never established. The
  40-case integration probe is unchanged at 27 solved / 7 `E-INT-004` /
  6 `E-INT-001`.

  Still open, and reported rather than fixed here: `detect_two_sqrt_compositum`
  treats `√x` and `√(4x)` as independent radicals. Normalising a radicand by its
  rational square content would let that integral *solve* instead of decline.

- **`integrate` could emit a false `E-INT-004` ("no elementary antiderivative
  exists") for an integrand that has one.** `∫ exp(x + log x) dx` — which is
  just `∫ x·eˣ dx = (x−1)·eˣ` — was certified non-elementary. So were
  `exp(x + 2·log x)`, `exp(x + log(x²+1))`, and `exp(x + log x)/x`, whose
  antiderivative is plain `eˣ`.

  The rational Risch DE solver bounds the denominator of a solution `v` of
  `v' + f·v = c` by `E = gcd(D, D')`, `D` the denominator of `c` (Bronstein
  §6.1). That bound is exact **only when `f` is a polynomial**. When `f` has a
  *simple pole with a positive integer residue* `ρ`, the leading terms of `v'`
  and `f·v` cancel and `v` acquires a pole of order `ρ` at a point `c` is
  regular at — a pole the ansatz `v = N/E` cannot represent. `v' + (2/x+1)·v = 1`
  has `c = 1`, hence `E = 1`, yet its solution is `(x²−2x+2)/x²`. The solver
  returned "no rational solution", and the exp-tower caller turned that into a
  certificate. An exponent with a logarithmic part (`η = x + log x` ⇒
  `f = η' = 1 + 1/x`) is exactly how a user reaches it.

  Two independent fixes:

  1. **The denominator bound now accounts for `f`'s poles.**
     `rational_rde::resonant_denominator` computes `∏_k gcd(d₁, A − k·d₁'·W)^k`
     over the positive integers `k` — Bronstein §6.1's `WeakNormalizer`, with
     the Rothstein–Trager resultant replaced by an eigenvalue bound on the
     residue element of `ℚ[x]/(d₁)` plus a direct GCD test, so resonant poles at
     *irrational* points (e.g. residue 1 at `±i` for `f = 2x/(x²+1)`) are found
     too. The degree bound is likewise now derived from the valuation argument
     at infinity rather than a generous estimate.

  2. **The solvers' return type no longer conflates a decline with a proof.**
     `RdeOutcome` is three-valued — `Solved`, `NoRationalSolution` (*proved*, and
     the only outcome that may license `NonElementary`) and `Declined` (nothing
     may be concluded, mapped to `E-INT-001`). The two-valued
     `solve_rational_rde` / `solve_rational_rde_generalized` remain as shims for
     source compatibility and are documented as unsafe to conclude from; new
     code should use `solve_rational_rde_checked` /
     `solve_rational_rde_generalized_checked`. Every call site in
     `risch::exp_case` and `risch::simple_radical` was rewired so only a
     *proved* non-existence can produce `E-INT-004`.

  A residue past the internal resonance-search cap now **declines** rather than
  certifying: `∫ x⁴⁰⁰⁰·eˣ dx` written as `∫ exp(x + 4000·log x) dx` reports
  `E-INT-001`, which is the honest weaker verdict. No verdict on the 40-case
  integration probe moved between `E-INT-004` and `E-INT-001` (27 solved / 7 /
  6, unchanged).
- **`integrate` no longer certifies elementary nested-exponential integrands as
  non-elementary.** `∫ eˣ·e^(eˣ)/(e^(eˣ)+1) dx` — whose antiderivative is
  `log(e^(eˣ)+1)` — came back as a *certified* `E-INT-004`, "no elementary
  antiderivative exists". The trigger was `simplify`: the raw parse fell through
  to u-substitution and solved, while the simplified spelling entered the exp
  tower and got a false proof, so any pipeline that normalised before
  integrating hit it.

  Three premises in `integrate/risch/` were being used as proofs without being
  established.

  1. **The Laurent decomposition was never validated.** `extract_exp_factor`
     peels integer powers of the generator `t` off a product and puts every
     other factor into the coefficient, without checking that what is left is
     free of `t` — so `t/(t+1)` arrived as the monomial `(t+1)⁻¹·t¹`, a
     "coefficient" that is not in the base field at all. Every certificate in
     the exp case rests on the Laurent theorem ("for `k ≠ 0`, `∫cₖtᵏ` is
     elementary iff the Risch DE `v' + kη'v = cₖ` has a solution in `K`",
     Bronstein §5.3), which does not apply to a genuine rational function of
     `t`: that needs Hermite reduction plus a Rothstein–Trager residue reduction
     over `K[t]` (§5.6), and *those* can contribute **new logarithms** the RDE
     never sees. `integrate_exp_tower` now validates the decomposition and
     declines with `E-INT-001` instead of certifying.

  2. **"the coefficient is rational in the inner generator" was not a proof.**
     The old predicate certified on *any* denominator in the inner generator,
     and tested for one with `contains_subexpr` — which answers `true` for a
     coefficient mentioning the **outer** generator, since `exp(exp(x))`
     syntactically contains `exp(x)`. It is replaced by a test that parses the
     coefficient into `ℚ(x)(θ)` and certifies only when the denominator is
     squarefree, i.e. every pole is simple: there a solution would have to be
     regular at the pole while `c` is not (Bronstein §6.1). Higher-order poles
     are now undecided rather than certified.

  3. **The lower-tower cascade only covered non-negative degrees.** It is now a
     Laurent cascade over `j ∈ ℤ` and therefore a *complete decision* for
     Laurent coefficients: the recursion `vⱼ₋₁ = (cⱼ − vⱼ′ − j·vⱼ)/k` is forced
     from the top degree down to `min(L, 0)`, and the integral is elementary iff
     the last value produced vanishes. Residuals are certified non-zero only by
     an exact test — a rational-function numerator, or a **ball enclosure that
     excludes zero** — never by "the simplifier did not reach `0`".

  A fourth false certificate, found while auditing, is fixed in the same pass:
  `known_nonelementary` returned the logarithmic-integral (`li`) diagnostic for
  *any* product containing a `log(linear)^(-n)` factor, so
  `∫ −dx/(x·log²x) = 1/log x` was certified non-elementary. That family is
  elementary exactly when the polynomial denominator is a constant multiple of
  the log's argument, and the certificate now declines there;
  `try_log_derivative` also accepts a constant multiple of `h'/h` rather than
  demanding equality, so those integrals are answered instead of declined.

  Measured over a 138-verdict corpus: **9 false `E-INT-004`s became answers**
  (the four reported reproducers plus `log(e^(eˣ)+2)`, `1/(e^(eˣ)+1)ⁿ`,
  `atan(e^(eˣ))`, `½log(e^(2eˣ)+1)`), **4 `E-INT-001`s became answers** (the
  `c·h'/h·log(h)^(-n)` family), and **3 integrands moved `E-INT-004` →
  `E-INT-001`** — `∫ e^(eˣ)/(e^(eˣ)+1) dx`, `∫ eˣ/(eˣ+1)²·e^(eˣ) dx` and
  `∫ x·eˣ·e^(eˣ)/(e^(eˣ)+1) dx`. Those three are probably non-elementary, but
  the implementation cannot prove it, and a weaker honest verdict beats a
  stronger false one. The 40-case integration probe is unchanged at 27 solved /
  7 `E-INT-004` / 6 `E-INT-001`.

  **Still not done:** Hermite reduction plus Rothstein–Trager over `K[t]` for a
  rational function of the *outer* generator, and `RdeNormalDenominator` for a
  higher-order pole in the inner generator. Both are now declined rather than
  guessed, and the `risch` module docs say so.
- **`integrate` was emitting false non-elementarity certificates.**
  `∫x dx/√(1−x⁴)` is `½asin(x²)`; Alkahest answered `E-INT-004`, *"no elementary
  antiderivative exists"*. So did a whole family — `∫x√(1−x⁴) dx`,
  `∫x² dx/√(1−x⁶)`, `∫x dx/√(9−x⁴)`, … — 23 of the 30 `E-INT-004` verdicts in an
  algebraic-integrand probe. A certificate is a theorem, so a wrong one is
  strictly worse than declining.

  Both premises of the inference in `algebraic::genus_zero` were unsound.

  1. **"The residue divisor is empty."** It came from `residue_divisor_placed`,
     sanity-checked with `residue_sum_complete != 0`. Neither is a completeness
     argument. On `y² = 1−x⁴` the two places over `x = ∞` carry residues `±i`;
     the places-at-infinity routine reads them off a *rational* Puiseux
     expansion, and since those branches have leading coefficient `±i ∉ ℚ` it
     finds no branches at all and reports nothing. The residue theorem then
     holds vacuously — an empty list sums to zero, and so does an omitted
     conjugate pair — so the check could not catch it, and the code read "found
     nothing" as "there is nothing". `residues::residues_at_infinity_exact` now
     computes those residues in closed form over `ℚ(√lc)` instead of searching
     for them over `ℚ`, and `residues::certified_residue_divisor` supplies the
     predicate that was missing: every place enumerated, every nonzero residue
     representable, or else a refusal. It also closes a second hole in the same
     routine — for odd `deg a` with a non-square leading coefficient the residue
     at `∞` is rational, but the Puiseux search still misses it.

  2. **"There is no algebraic primitive."** This came from
     `solve_rational_rde_generalized` returning `None`, which conflates "no
     rational solution exists" with "my denominator bound was too weak" — it
     returns `None` for solvable equations. A *decline* was being used as a
     proof step. `algebraic::sqrt_rde::decide` now answers the same question
     three-valued (`Solved` / `NoRationalSolution` / `Undecided`), deriving the
     denominator bound from that equation's own pole structure rather than
     generically, so `NoRationalSolution` is a proof. Only that verdict licenses
     a certificate; its `Solved` also recovers antiderivatives the generic
     solver's bound missed.

  Where a premise is unavailable the answer is now `E-INT-001`, an honest
  decline. **Genuine certificates are unaffected** — `∫dx/√(x⁵+1)`,
  `∫x dx/√(1−x⁶)` and the rest keep `E-INT-004`, now with both premises
  established.

- **Two more false-certificate mechanisms in the same area, found while
  sweeping for the one above.**

  * **A pole at `x = 0` was invisible.** `residues::finite_residues_algebraic`
    factors the pole denominator with `poly::puiseux::factor_over_q`, which
    deliberately divides out the largest power of `x` first — for its Puiseux
    callers the root `c = 0` is not a branch and must not appear. Here it is an
    ordinary place, and dropping it meant `∫√(x⁴−1)/x dx` had *no* enumerated
    residues: the pole at `0` sits on an irrational sheet (`a(0) = −1`), so the
    rational-Puiseux routine could not see it either. The integral is
    elementary; it was certified non-elementary. `factor_over_q` is unchanged
    (its other callers want the current behaviour); the residue routines now go
    through a wrapper that keeps the factor.

  * **The simple-radical route certifies without a logarithmic part at all.**
    `risch::simple_radical` solves the component Risch DE `vⱼ′ + (j·p′/(n·p))vⱼ
    = bⱼ` of the Liouville decomposition `∫bⱼyʲ dx = vⱼyʲ + Σcₖlog uₖ`, and
    reports `NonElementary` when the solver returns `None` — ignoring the log
    part entirely, and treating a *decline* as a disproof. But every
    `∫R(x, x^{1/n}) dx` with `R` rational is elementary, since `x = uⁿ` makes
    the integrand rational. `∫∛x/(x²+1) dx` equals
    `−½log(u²+1) + ¼log(u⁴−u²+1) + (√3/2)·atan((2√3u²−√3)/3)` at `u = x^{1/3}`,
    and was certified non-elementary; so were `∫∛x/(x³−1) dx` and
    `∫x^{2/5}/(x−1) dx`. Pending a log-part analysis in that route, the
    algebraic engine's call site downgrades its `NonElementary` to
    `NotImplemented` — containment, documented as such, and reversible in one
    place.

- **New: the power pullback `u = x^k`** (`algebraic::pullback`). An integrand of
  the shape `x^{k−1}·g(x^k)` satisfies `∫f dx = (1/k)·∫g(u) du`, which drops the
  curve's genus by a factor of `k` — `∫x dx/√(1−x⁴)` becomes `½∫du/√(1−u²)` on a
  genus-0 curve and closes as `½asin(x²)`. Recognition is exact structural
  matching, not a numeric fit, and every emission is gated on a numeric
  `d/dx F = f` check against the original integrand. It runs **last** and only
  against an `E-INT-001`, so no integral that already solves changes shape and no
  `E-INT-004` verdict can be talked down by it. Beyond the family above this also
  closes the `asinh` half (`∫x dx/√(1+x⁴)`), previously an honest decline.
- **`Add` and `Mul` are flat at construction, so associativity holds
  structurally.** `ExprPool::mul` / `ExprPool::add` now splice nested
  same-operator children before interning, so `(a·b)·c`, `a·(b·c)` and `a·b·c`
  are one expression rather than three. This is the last of the three
  dimensions of the form-robustness bug fixed in this release (after route
  fall-through and exponent spelling); previously `parse("x*y*z")` produced the
  left-associative `(z * (x * y))` while `pool.mul([x, y, z])` produced a flat
  three-child node, and the two compared unequal.

  ```text
  parse("x*y*z") == pool.mul([x, y, z])        # was False, now True
  pool.mul([pool.mul([x, y]), z]) == pool.mul([x, y, z])   # was False, now True
  ```

  It is **associativity and nothing else** — no reordering beyond the canonical
  sort the pool already applied, no constant folding, no identity elimination —
  so no value changes anywhere. `simplify` already performed exactly this
  transformation (`flatten_mul` / `flatten_add`); doing it at construction just
  means everything that inspects structure *before* `simplify` runs now sees the
  shape the user wrote. Every matcher that scans the top-level arguments of a
  product or a sum used to see two children where the user wrote three.

  The fix is in the two kernel constructors rather than in the parsers, which
  is what makes it reach every construction path at once: both parsers (the
  Rust one *and* the separate pure-Python Pratt parser in `alkahest/_parse.py`,
  which has no binding to the Rust one and would otherwise have needed the same
  fix twice), the builder API, the Python operator overloads, and every internal
  `pool.mul(vec![…])` call site. Splicing preserves argument order, so it is
  sound for the V3-2 non-commutative generators as well. `pool_persist` restores
  nodes through `intern`, not through `mul`/`add`, so a `.pool` file written by
  an older build still round-trips byte-for-byte with its `ExprId`s intact; the
  splice is a fixpoint on an explicit worklist precisely so that such a restored
  nested node still flattens the next time it reaches a constructor.

  **Behaviour changes to plan for.**

  - **Depth.** Flattening *reduces* depth, so a left-associated chain of `+` or
    `*` no longer approaches the `E-DEPTH-001` ceiling: 100 000 terms
    accumulated one at a time are now the same depth-2 node as adding them all
    at once. Expressions previously refused as too deep are now accepted.
    `Pow` towers and `Func` chains are unaffected.
  - **Sharing.** Distinct spellings of one product now intern to one node, which
    *improves* sharing. The reverse case is `e = e + e` in a loop: that used to
    build a depth-*n* DAG of *n* nodes and now builds a flat node of 2ⁿ children
    (measured: 20 iterations → 2 097 152 children, 203 MB). Combining an
    expression with itself under the same operator many times is now
    proportionally expensive.
  - **`subs` with a compound key.** A key is matched as a whole node, never as a
    sub-multiset of a wider sum or product, so `x + y → z` no longer rewrites
    `x + y + 1`. This used to depend on spelling — `x + y + 1` parsed to
    `Add([Add([x, y]), 1])` and *was* rewritten, `1 + x + y` parsed to
    `Add([Add([1, x]), y])` and was *not*. Both are now the same node and
    neither is. AC matching against part of a sum is the pattern API's job.
  - **Certificate ledger.** Four `simplify_trig` shape classes move from
    `certified` to `withheld` (66 → 62 of 156). No mathematics changed: their
    only recorded rewrite step was `flatten_mul`/`flatten_add`, which can no
    longer fire because the expression is never in the unflattened form. The
    simplified *values* are identical.
  - **Provenance.** `alkahest.research`'s dependency inference walks
    subexpressions to decide which earlier claim a value came from; a result
    buried in a wider product is no longer a subexpression of it. The walker now
    also enumerates the proper sub-sums and sub-products of flat `Add`/`Mul`
    nodes (bounded to arity ≤ 6), which restores the edges and finds ones the
    old binary chains missed.

  **Measured.** The 40-case integration probe holds at 27 solved / 7
  `E-INT-004` / 6 `E-INT-001`, with all 40 verdicts identical and no regression;
  five results print with one fewer nesting level (the same terms, re-associated).
  Charlwood's Fifty goes from **12/50 to 14/50** solved-and-verified, with zero
  regressions and zero false certificates. The two new solves — both `E-INT-001
  irreducible product of var-dependent factors` before, both verified by
  differentiating the answer back at every usable sample point with no
  disagreement — are

  ```text
  ∫ x·asin(x)/√(1−x²) dx  =  x − asin(x)·√(1−x²)          (18 points, 0 mismatches)
  ∫ x·atan(x)/√(1+x²) dx                                  (42 points, 0 mismatches)
  ```

  Both are exactly the failure this fixes: the integrand parsed as a two-child
  `Mul` with the inverse-trig factor buried in a nested `Mul`, so the top-level
  factor scan never saw it. Seven further Charlwood answers changed term order
  only, and stayed verified.

  **Cost.** `intern/build_add3` — the microbenchmark that builds a three-argument
  `Add`, i.e. the most directly affected hot path — moves 72.2 ns → 73.6 ns
  (+2.0%), which is the "does any child need splicing?" scan. Every other
  `intern`/`simplify` microbenchmark moves within ±10% with no consistent sign,
  and the 618-test `integrate::` suite runs 12.44 s → 13.02 s. The Rust suite as
  a whole is 91.6 s → 103.7 s, most of which is the new 50 000-node splice
  regression test.

- **The parsers fold `-<numeric literal>`, so `x^(-1)` and `1/x` no longer
  disagree about what a `-1` exponent is.** Prefix `-` built `(-1) · operand`
  unconditionally, which for a literal operand left an unevaluated product in
  the pool: `x^(-1)` interned as `x^(1 · -1)` where `1/x` interned as `x^(-1)`.
  The two are the same function, but every structural detector that reads an
  exponent by matching an integer node saw only the second, which is the root
  cause behind the spelling-sensitivity fixed below. Unary minus applied to an
  `Integer` or `Rational` literal now emits the negated literal directly, in
  both `alkahest-core/src/parse.rs` and its Python mirror
  `alkahest/_parse.py` (`alkahest.parse`). **Nothing else folds**: `-x` is still
  `(-1) · x`, `-(2+3)` keeps its tree, `-2^2` is still `-(2^2) = -4`, and float
  literals are deliberately left alone. Mathematical values are unchanged
  throughout — this is a representation fix.

  The `(-1) · literal` shape stays reachable through the public builder API
  (`Expr.__neg__`, `pool.mul([pool.integer(-1), …])`), so the detectors keep
  their own normalising view of an integer exponent
  (`risch::tower::literal_integer`) as a second layer. Both layers are pinned
  by tests.

  Measured over a 56-integrand probe restricted to inputs that contain a unary
  minus on a literal — the only ones the fold can reach: **5 newly solved, 0
  regressions, 0 changed answers**, and one verdict *upgrade*. Newly solved (all
  verified by differentiating the answer back): `∫ dx/cos²x`, `∫ dx/sin x`,
  `∫ dx/(1+sin x)`, `∫ dx/(2+cos x)` and `∫ dx/(1+e⁻ˣ)`, each written with a
  `^(-n)` exponent rather than `/`. The upgrade is `∫ log(x)^(-1) dx`, which now
  certifies `E-INT-004` (li is non-elementary) instead of the weaker
  `E-INT-001` — the same verdict the identical `1/log(x)` spelling already had.
  The `∫ eˣe^(eˣ)/(e^(eˣ)+1) dx` family, including its `-3·`/`-4·` and `^(-n)`
  variants, is solved identically before and after.

- **`integrate` no longer lets the *spelling* of an integrand decide the
  answer.** Three separate defects combined into one user-visible failure mode:
  the same mathematical object, written differently, got different verdicts.

  ```text
  x^(-1)*log(x)^(-1)      ->  log(log(x))
  1/(x*log(x))            ->  E-INT-001        # the same function
  exp(x)*(1+exp(x))^(-1)  ->  log(exp(x)+1)
  exp(x)/(exp(x)+1)       ->  E-INT-001        # the same function
  x^(-2)                  ->  E-INT-001        # while 1/x^2 integrated fine
  ```

  1. **The router's sub-engine dispatch was unconditional.** A structural
     pre-check (`contains_algebraic_subterm` / `contains_risch_form`) sent the
     integrand to the algebraic or Risch engine and `return`ed whatever came
     back — so an `IntegrationError::NotImplemented`, which is a *decline* and
     not a verdict, was handed to the caller and made everything below the
     dispatch unreachable for any integrand carrying an exp/log/radical
     generator: `try_log_derivative`, the rule engine, Rothstein–Trager and the
     derivative-divides u-substitution. `try_log_derivative`'s own doc comment
     advertised `∫ 1/(x·log x) dx`, a case that by construction always carries a
     log generator and so could never reach it from a top-level call. A
     sub-engine decline now falls through, carrying its diagnostic with it (so a
     specific Risch message is never degraded into a generic one if nothing
     downstream succeeds). **A budget trip and a `NonElementary` verdict still
     short-circuit** — the first because it travels *as* a `NotImplemented` and
     reading it as a decline would turn "stop spending" into "keep spending",
     the second because it is a proof and no fallback can overturn it. Nothing
     downstream can produce a wrong antiderivative: `try_u_substitution` verifies
     `d/dx F = f`, `try_log_derivative` fires only on an exact `h'/h` match, and
     Rothstein–Trager is exact.

  2. **The detectors read tree shape, and `/` and `^(-1)` did not give the same
     tree.** Prefix negation is `(-1) · operand`, so `x^(-1)` produced the
     unevaluated exponent `1 · -1` while `1/x` gave the literal `-1`, and
     `(a·b)^n` was never read as `a^n·b^n`. Two helpers in `risch::tower` —
     `literal_integer` (folds a var-free integer exponent without invoking the
     simplifier) and
     `distribute_integer_pow_over_mul` (`(a·b)^n = a^n·b^n`, an identity for
     *integer* `n`, which is why `(a·b)^(1/2)` stays out) — now give every
     detector and matcher a spelling-independent reading: `needs_log_risch`,
     `needs_exp_risch`, `is_var_dependent_denominator`, `extract_exp_factor`,
     `expr_to_qpoly`, `expr_to_qrational`, `extract_log_power`, and the
     algebraic engine's own `poly_utils::as_integer`. The user's expression
     itself is untouched, so error messages and derivation logs still echo what
     was written.

  3. **`exp(η)` was never offered to the u-substitution search.**
     `collect_usub_candidates` offers `Func` *arguments* and `Pow` *bases*, so
     `∫ exp(x)/(exp(x)+1) dx` (where `exp(x)` happens to be a top-level factor,
     hence offered) and the equal `∫ dx/(1+e⁻ˣ)` (where it is not) behaved
     differently. Each hyperexponential generator is now a candidate, appended
     after the structural ones so the existing search order — and every answer it
     already found — is unchanged. Substituting `t = exp(η)` is the change of
     variable of Bronstein §5.2; this closes the sub-case where the reduced
     integrand `R(x,t)/(η'·t)` is free of `x`.

  Measured over a 164-integrand textbook probe: **16 newly solved, 0
  regressions, 0 changed answers**, plus one verdict *upgrade* (`exp(x)*x^(-1)`
  now certifies `E-INT-004`/Ei like the identical `exp(x)/x`, instead of the
  weaker `E-INT-001`). New: `∫ dx/(x·log x)` and `∫ dx/(x·log(x)^n)` in every
  spelling, `∫ eˣ/(eˣ±1) dx`, `∫ eˣ/(eˣ+1)² dx`, `∫ dx/(1+eˣ)`, `∫ dx/(1+e⁻ˣ)`,
  `∫ dx/(eˣ−1)`, `∫ 2x/((x²+1)·log(x²+1)) dx`, and — embarrassingly —
  `∫ x^(-2) dx` and `∫ (x²+1)^(-1) dx`, which had failed outright while `1/x^2`
  and `1/(x^2+1)` worked.

  **Not done, and now written up in the `risch::exp_case` module docs:** Hermite
  reduction in `K[t]` (Bronstein §5.2–5.3) for genuinely rational functions of a
  hyperexponential generator. `decompose_wrt_exp` requires a Laurent polynomial
  `Σ cₖ(x)·tᵏ` with `cₖ ∈ ℚ(x)`, so a denominator in `t` has no representation
  at all. The `K(t)` arithmetic and tower derivation it would build on already
  exist (`tower_field::TExpr`); the squarefree factorisation and gcd chain over
  `K[t]`, and the resultant/factorisation over `K[t][z]` that Rothstein–Trager
  needs there, do not. `∫ e²ˣ/(eˣ+1) dx` and `∫ dx/(eˣ+e⁻ˣ)` additionally need
  the tower normalised onto a single generator (`exp(2x) = t²`, `exp(-x) = t⁻¹`)
  and are still declined.
- **RL integration environment: tiers 3 and 4 implemented via the LIOUVILLE
  generator, and every generated pair is now verified before it is emitted.**
  `alkahest.rl.envs.integration.grammar.random_elementary` raised
  `NotImplementedError` for tiers 3 and 4. Both now use the LIOUVILLE
  construction of Barket, England & Gerhard ([arXiv:2406.11631]), which samples
  `F = v0 + sum ci*log(vi)` — the shape Liouville's theorem guarantees — over a
  deliberately non-square-free denominator and differentiates it, so the
  integrand is elementary-integrable by construction. Tier 3 is `Q(x)(theta)`
  rational in one exp/log monomial (Hermite reduction + Rothstein-Trager
  residue/log part); tier 4 is a two-generator tower `Q(x)(theta1)(theta2)`
  covering nested exp/log, an algebraically independent second monomial, a
  `sqrt` layer over a transcendental, and `Q(sqrt d)` coefficients. A new
  `alkahest.rl.envs.integration.corpus` module gates every pair — symbolically
  (`simplify(diff(F) - f) == 0`) *and*, independently of `diff`, by a
  Richardson-extrapolated finite difference at points where every `log`
  argument is positive, every `sqrt` radicand is positive and every denominator
  is bounded away from zero — and exposes a CLI
  (`python -m alkahest.rl.envs.integration.corpus`) that writes a verified
  `(integrand, integral)` corpus to JSON with length-balance, uniqueness and
  `integrate`-solvability statistics. `env._make_row` routes tiers 3-4 through
  that gate and resamples on failure, so no unverified pair can reach a training
  set; elementary rows also gained an `F_str` field carrying the reference
  antiderivative. Measured over 5,000 draws: the BWD integrand/integral length
  bias is gone (BWD's ratio *grows* with size, 1.67 -> 2.37 -> 3.13 by
  integral-size bin; LIOUVILLE's is flat or falling, tier 3 ending at 1.16),
  uniqueness after replacing integer coefficients with `CONST` is 97.9% (tier 4)
  / 90.2% (tier 3) against 74.9% for a BWD baseline, and 3.6-4.3% of draws are
  discarded — every one of them domain-restricted rather than wrong, with zero
  numeric mismatches. **Fixes** a pre-existing bug in tier 2, which built
  `sqrt(d)` as `d ** (1/2)` — a `pow` with a non-integer exponent, which
  `diff` rejects with `E-DIFF-002`, so every tier-2 row raised.

  [arXiv:2406.11631]: https://arxiv.org/abs/2406.11631
- **Continuous creative telescoping — Almkvist–Zeilberger, the differential
  twin of Zeilberger's algorithm** (`alkahest_cas::experimental::almkvist_zeilberger`,
  `dgosper`, `integral_boundary_status`; Rust-only, no PyO3 binding yet). The
  holonomic subsystem had a complete discrete stack — proper hypergeometric
  recognition, Zeilberger, the q-analogue, multi-sum Apagodu–Zeilberger, a
  three-valued boundary verdict — and nothing on the `∫ F(n,x) dx` side.
  `holonomic::azeil` is that side: given `F(n,x)` hyperexponential in `x` and
  hypergeometric in `n`, it finds an order `J`, polynomial coefficients
  `a_0(n) … a_J(n)` and an exact rational certificate `R ∈ Q(n)(x)` with

  ```
  Σ_i a_i(n)·F(n+i,x) = D_x( R(n,x)·F(n,x) ),
  ```

  which is a recurrence for `f(n) = ∫_a^b F(n,x) dx` **once the boundary term
  `[R·F]_a^b` is discharged** — a separate question the certificate says
  nothing about, decided three-valued by `integral_boundary_status`. This is
  the principled replacement for a Meijer-G engine on definite integrals of
  special functions: more general, and it produces a certificate.

  Worked end to end, with the certificate checked against the classical
  recurrence rather than against the machinery that produced it:
  `∫_0^∞ xⁿe^{−x} dx = n!` (order 1, `R = x`), `∫_0^1 xⁿ(1−x)^{1/2} dx` and
  `∫_0^1 xⁿ(1−x)ⁿ dx` (order 1), `∫_{−∞}^{∞} x^{2n}e^{−x²} dx` (order 1,
  `R = x`), `∫_0^∞ xⁿe^{−x²} dx` (order **2**, middle coefficient zero),
  Bessel `J_n(2)` via the Schläfli contour (order 2, `R = 1`, recovering
  `J_n + J_{n+2} = (n+1)J_{n+1}`) and Legendre `P_n(3)` likewise (order 2,
  recovering `(n+1)P_n − 3(2n+3)P_{n+1} + (n+2)P_{n+2} = 0`).

  **One solver, not two.** Dividing the identity through by `F` turns it into
  the parametric Risch differential equation `R′ + θ·R = Σ_i a_i·r_i` with
  `θ = ∂_xF/F`; indefinite integration (`dgosper`, the differential mirror of
  Gosper's algorithm) is the same equation at `J = 0`, `a_0 = 1`.
  `integrate::risch::rational_rde::solve_rational_rde_generalized` is
  deliberately **not** reused for that, and the reason is correctness rather
  than style: its denominator bound `E = gcd(D, D′)` is taken from the
  right-hand side alone, which is Bronstein-exact only when `f` is a
  polynomial. Probed directly, it returns `None` for `R′ + (1/x+1)R = 1` and
  `R′ + (2/x+1)R = 1` — the equations behind `∫x·eˣ dx` and `∫x²·eˣ dx`, both
  of which do have rational solutions. Both are regression tests here. (That
  gap is in the generalized entry point, not in the exponential tower that is
  its main caller, where `f = k·η′` is a polynomial; it is worth its own
  investigation for the callers in `simple_radical`, `genus_zero` and the
  fractional-exponent `exp_case` paths, which do pass rational `f`.) The `Q(n)`
  Gaussian elimination *is* shared with `zeilberger`.

  **Honest limitations.** The certificate ansatz is `R = P(x)/(D(x)^κ·B(x))`
  with `D` the denominator of `θ` and `B` a common denominator of the shift
  ratios. That denominator's *support* is derived, not guessed — a pole of `R`
  must lie over a pole of `θ` or of the right-hand side — but its
  *multiplicity* `κ` is a bounded search, because at a simple pole of `θ` with
  residue `ρ` the certificate may have a pole of order `ρ` whenever `ρ` is a
  positive integer, and with `ρ ∈ Q(n)` symbolic (the usual case, `θ = n/x + …`)
  that is not decidable at all. The search is order-major ascending, so a
  returned order is the least one reachable within the degree bounds — the
  claim `zeilberger`'s cost-ordered plan trades away. `B(x)^β` for non-integer
  `β` is treated formally, so reading a certificate as an identity of
  *functions* needs a consistent branch on the interval. Only `n`-independent
  integration limits are analysed; an `n`-dependent one is not representable
  rather than mishandled. Out-of-class inputs get typed refusals under a new
  `E-HOLO-06x` sub-block — with `NotHypergeometricInN` (`E-HOLO-061`)
  deliberately distinct from a shape failure, because `exp(n·x)` closes the
  branch for every algorithm in this family and raising search bounds cannot
  help.

- **`telescope2d` generalizes from two bound indices to an arbitrary `m ≥ 1`:
  `experimental.telescope_md`** (M4 extension). `telescope2d(term, n, j, k)`
  only ever reached exactly two bound indices; the underlying ansatz search
  and boundary/face analysis are now implemented for general `m`, with
  `telescope2d` itself unchanged in behavior (it is now a thin `m = 2`
  wrapper over the general engine, not a separate implementation) and a new
  `telescope_md(term, n, [x_1, …, x_m])` for `m ≠ 2` — including `m = 1`,
  which degenerates cleanly to a single-sum-shaped search, and `m ≥ 3`,
  genuinely new. Same scope as before, generalized: proper hypergeometric
  summands only (no broader rational-summand class, no sum of several
  hypergeometric terms), a fixed (non-minimal) certificate denominator built
  from `F`'s own shift-ratio denominators rather than a minimal multivariate
  Gosper normal form, and constant-box-only boundary analysis. **Not
  attempted**: a genuine minimal Gosper-style certificate denominator (the
  roadmap's stated remaining-gap item 3) — real algorithm-design work, not an
  engineering extension of what already exists here.

  **The boundary is `2m` face sums, not `2^m` corner evaluations** — the
  `m = 2` module's "four strip sums, not four corners" result, generalized:
  summing the telescoping identity over an `m`-dimensional box gives `2m`
  sums, each over an `(m − 1)`-dimensional face where one bound index is
  fixed to a boundary value, not `2^m` point evaluations at the box's
  corners. The same sufficient (not necessary) "face vanishes pointwise"
  criterion the `m = 2` module used — a dominant `1/Γ` zero among `F`'s own
  gamma factors, or the certificate's own numerator vanishing there — carries
  over unchanged in kind: fix one axis to a constant and check that a gamma
  factor's argument no longer depends on `n` or any *other* bound index.

  **Resource ceilings, added after this generalization surfaced a real
  scaling cliff.** The linear system a probe builds has one equation per
  distinct monomial and one unknown per certificate-numerator box
  coefficient; both dimensions grow with `m` and the certificate degree
  bound far faster than the degree numbers suggest, and `rational_nullspace`
  is a plain dense `O(rows · cols²)` exact-rational Gaussian elimination.
  Profiling a genuinely coupled `m = 3` example
  (`C(n,x)·C(x,y)·C(y,z)`) at degree bounds that work fine at `m = 2` found a
  ≈10 000-row, 245-unknown system whose elimination step alone took ≈47
  seconds *per probe*, and the next certificate-degree step up (770 unknowns)
  was still running after several minutes — genuine `O(rows·cols²)`
  arithmetic cost on a correctly-posed system, not a bug or an infinite loop,
  but exactly the kind of resource cliff a caller needs protecting from.
  `holonomic::telescoping2d::search::MAX_ANSATZ_UNKNOWNS` now refuses any
  single probe above 400 unknowns outright, and
  `MAX_CUMULATIVE_LARGE_PROBE_UNKNOWNS` caps the total work spent on probes
  at or above 150 unknowns to 300 across one whole search call — so a search
  with no certificate in reach cannot be made to pay the same expensive
  elimination over and over across every `(order, a_degree)` combination
  tried. Neither ceiling touches the `m = 2` search, whose default probes
  never exceed ≈140 unknowns. A search that hits a ceiling reports
  `SearchExhausted` naming the ceiling explicitly, never a false certificate
  and never a silent hang.

  Verified on the 4-category multinomial coefficient
  `F(n,x,y,z) = n!/(x!y!z!(n−x−y−z)!)` (via `factorial`, not a
  product-of-binomials encoding, to avoid the redundant cancelling-gamma-
  factor pairs a naive `C(n,x)·C(n−x,y)·C(n−x−y,z)` encoding would carry) — a
  genuinely non-separable `m = 3` sum (all three bound indices interact
  through the shared `n − x − y − z` term) whose closed form,
  `Σ_{x,y,z} F = 4ⁿ` (the multinomial theorem), is checked by direct exact
  summation (`rug::Rational`, never floats) against the returned recurrence,
  plus the `4ⁿ`-decoupled fixed-support variant where the boundary genuinely
  is `n`-independent and `Vanishes` is provided rather than refused. A
  regression test pins the original scaling-cliff example
  (`C(n,x)·C(x,y)·C(y,z)` at `order ≤ 2`, `cert_degree ≤ 3`) to now return a
  bounded, ceiling-cited refusal rather than run unboundedly.

  New: `alkahest.experimental.telescope_md`,
  `alkahest.experimental.TelescopingMdCertificate`. Experimental, same
  refusal codes as `telescope2d` (`E-HOLO-040`/`041`/`042`).

- **The elliptic route's soundness gate becomes a reusable, graded facility:
  `integrate::gate`.** The *propose an ansatz → fit the coefficients
  numerically → snap to rationals → verify symbolically → emit only if the
  gate passes* pattern lived in one module
  (`integrate/algebraic/elliptic_output.rs`) as a private boolean check. It is
  now `alkahest-core/src/integrate/gate.rs`, with a **graded** verdict in
  place of a boolean: `Proven` (the simplified residual `d/dx F − f` is a
  syntactic zero), `EnclosureVerified { boxes, residual_bound }` (a *rigorous*
  bound on `|d/dx F − f|` over stated closed boxes, via Taylor models in
  outward-rounded ball arithmetic — a statement about a whole interval, not
  about finitely many points), `SampledOnly { points, tolerance }` (the
  historical `f64` screen, now named rather than implied), `Failed` (refuted
  at a specific point) and `Declined` (the gate could not run, and says
  nothing). `GateOptions::min_strength` is the caller's floor, so a route can
  demand a rigorous enclosure and decline anything weaker.

  The module documents what each verdict does *and does not* prove. No verdict
  is a proof of the integral; the rigorous tier can never cover branch points,
  poles or the unbounded tails, and it refuses anything it cannot
  Taylor-model rather than passing it silently. Domain-awareness is
  caller-supplied (samples + predicate + boxes) instead of hardcoded to
  "radicand positive", and the private numeric evaluator is replaced by one
  that dispatches through the shared `PrimitiveRegistry`.

  `elliptic_output.rs` is refactored onto it with **no behavioural change** —
  same acceptance rule, same tolerance, same sample grid, all pre-existing
  tests unchanged. Cost, measured on a release build: the default gate is
  ~0.38 ms per candidate, while the rigorous tier costs 1.3 s – 9.9 s, so it
  is tiered (cheap symbolic check → `f64` screen → enclosure only on
  survivors) and off by default on that hot path; `try_elliptic_output_with`
  takes an explicit `GateOptions` for callers who want it. A test certifies
  all four first-kind reductions to a residual bound of 3e-9 – 8e-9 over boxes
  strictly inside the radicand-positive region.

- **`∫√(tan x) dx` and the rationalizing-substitution family.** Radicals with
  a *non-polynomial* radicand previously declined with "radicand P is not a
  polynomial in the variable". For radicands whose derivative is a rational
  function of themselves — `tan`, `cot`, `tanh`, `exp` of a linear argument —
  `uⁿ = g(x)` now rationalizes the integrand, and the `u`-integral is closed
  either by the existing engine or, where Rothstein–Trager would return an
  unevaluable `RootSum`, by a fitted **real partial-fraction ansatz**
  (`log(u − r)`, `log(u² − 2αu + α²+β²)`, `atan((u − α)/β)`, polynomial
  ladder). The back-substituted result is gate-verified against the original
  integrand in `x`; `∫√(tan x) dx` comes out in the classical closed form and
  reaches `EnclosureVerified` with a residual bound of 9.8e-9. A bare `x`
  outside the radical, a polynomial radicand, and `√(sin x)` all decline.
- **`gamma`, `digamma` and `EllipticPi` can be differentiated — and
  `trigamma` is new.** All three parsed and evaluated but could not be
  differentiated in every argument, and an antiderivative carrying one of them
  is *unverifiable*: the integrator's gate checks `d/dx F = f` and cannot
  check what it cannot differentiate. Now `d/dx Γ(x) = Γ(x)·ψ(x)` (DLMF
  5.2.2), `d/dx ψ(x) = ψ₁(x)`, and `Π(n; φ | m)` differentiates in **all
  three** of its arguments. Previously only `∂Π/∂φ` existed, and even that
  rule bailed out entirely as soon as `n` or `m` depended on the
  differentiation variable — so `diff(Π(n(x), φ, m), x)` failed with
  `E-DIFF-001`. The `∂/∂n` and `∂/∂m` reductions (DLMF 19.4.7 rewritten for
  the parameter convention `m = k²`; Byrd & Friedman 710 for `∂/∂n`) were
  checked against central differences of the quadrature evaluator before being
  written down.

  `trigamma(x)` = `ψ₁ = ψ′` is a new primitive with the full bundle
  (`numeric_f64`, `numeric_ball`, a rigorous Taylor-model rule so
  `bound_on_box` reaches it, unicode `ψ₁` + LaTeX `\psi_1`, PyO3 binding).
  It is the one deliberate exception to "every primitive differentiates":
  `ψ₁′ = ψ₂` and the polygamma ladder has no closed-form terminator short of a
  binary `polygamma(n, x)`, so `diff(trigamma(x), x)` **declines** with
  `E-DIFF-001` rather than returning a placeholder. Moving the boundary from
  `ψ₀` to `ψ₁` is what makes `Γ′ = Γψ` and `Γ″ = Γ(ψ² + ψ₁)` both land on
  functions the gate can evaluate and bound.

  New: `alkahest.trigamma` (additive to `__all__`).

- **Fresnel integrals `fresnels`/`fresnelc`**, in the **normalised (π/2)
  convention** — DLMF §7.2(iii), A&S §7.3, SymPy, SciPy, Mathematica — with
  `S(∞) = C(∞) = 1/2`, `S′ = sin(πx²/2)` and `C′ = cos(πx²/2)`. The
  unnormalised `∫₀ˣ sin(t²)dt` is a *different* function (limit `√(π/8)`);
  mixing the two is a silent `√(π/2)` error, so the convention is pinned by a
  test rather than left implicit. Maclaurin series below `|x| = 6`, summed in
  MPFR at a working precision raised by the series' own `≈ 2.27x²` bits of
  cancellation (in plain `f64` it loses ~10 digits at `x = 4`); DLMF
  7.12.1–7.12.3 asymptotics above it, where DLMF §7.12(ii)'s
  first-neglected-term remainder bound makes the truncation rigorous rather
  than merely plausible. Worst relative error `3.3·10⁻¹⁵` against
  `scipy.special.fresnel` over `[0, 40]` plus spot checks to `10⁸`. Full
  bundle including a Taylor-model rule, so `bound_on_box` reaches them.

  New: `alkahest.fresnels`, `alkahest.fresnelc`.

- **Dilogarithm `dilog`** — `Li₂` on the **principal branch, cut along
  `[1, ∞)`** (DLMF §25.12(i), Lewin §1.1, Mathematica `PolyLog[2, z]`): real
  on `(−∞, 1]` with `Li₂(1) = π²/6`, and declining for `x > 1` where the
  principal value is complex, rather than silently returning its real part.
  `Li₂′ = −log(1−x)/x`. Bernoulli series on `[−1, ½]`, reached by the
  inversion (`x < −1`) and reflection (`x > ½`) identities; worst relative
  error `5.0·10⁻¹⁶` over a 34 000-point sweep of `[−10⁶, 1]` against MPFR's
  correctly-rounded `mpfr_li2`, an independent implementation. Full bundle
  including a Taylor-model rule whose coefficient recurrence runs forwards
  above `m₀ = 0.4` and backwards (Miller) below it, because each direction is
  stable exactly where the other is not.

  Shipped as `dilog` rather than a general `polylog(s, x)`: `∂Li_s/∂s` has no
  closed form, so a binary `polylog` would ship with a *permanently* declined
  partial, and every `Func` rule in the validated Taylor tier is unary, so it
  would also be invisible to `bound_on_box`. `Li₁` needs no primitive — it is
  `-log(1 - x)`.

  New: `alkahest.dilog`. None of the four new names is wired into either
  parser — like `digamma` and `bessel_j0`, they are constructor-only for now.
  Nothing in `integrate/` was touched: emitting Fresnel or `Li₂` forms from
  `∫sin(x²)dx`, `∫log(x)/(1+x)dx` and friends is a separate change.


Everything in this section landed **after `v3.8.0` was tagged and published**,
so none of it is in the released 3.8.0 wheel. It is the result of acting on a
trial autoresearch run: fifteen logged issues, of which this release fixes
fourteen (issue #6 was expectation-setting, not a defect, and issue #10 is
reduced but not closed — see below).

**Upgrading from 3.8.0 is not transparent.** Two changes need a read before you
upgrade: `relation_confidence` now returns a *tri-state* verdict, and seventeen
zero-argument accessors became properties, which is a hard break with no alias.
Both are detailed under *Behaviour changes to plan for*.

### Behaviour changes to plan for

- **`relation_confidence` returns `credible: None` — *unknown* — for inputs
  whose precision it cannot establish, where it used to return `True`.** It
  judged only `float` inputs, on the premise that "decimal strings and ints are
  exactly the values they spell, so a relation among them holds exactly". That
  premise is false for the one way PSLQ is actually driven: a high-precision
  decimal string standing for a **truncated** numerical value. So on the input
  an experimental-mathematics loop produces, the gate passed everything —
  including three relations found during the 2026-08-13 autoresearch run that
  re-evaluation at 60 digits refutes. A gate that cannot fail is worse than no
  gate, because loop authors wire it into promotion logic. Now: `float` is 53
  bits as before, `mpmath.mpf` reports its working precision, `int` and
  `Fraction` are exact, and everything else — decimal strings included — is
  `None` until the caller declares `digits=` or `precision_bits=` (a cap, not an
  override: declaring 200 digits for a `float` still yields ~16). A relation must
  also clear the available precision by `margin_digits` (default 10) rather than
  merely fitting inside it, because PSLQ returns the *smallest* relation the
  precision can buy, so a purchased one lands just under the old bound rather
  than over it; all three of the run's spurious relations were 5–8 digits under
  it. The verdict dict gains `margin_digits` and `precision_source`, and
  `available_digits` / `spare_digits` are `None` when the verdict is. **If you
  branch on `credible`, treat `None` as "not checked" — `if verdict["credible"]`
  is the correct polarity, `is not False` is not.** `guess_relation` is
  unchanged for decimal strings: an unjudgeable input is returned unjudged, never
  refused, and `E-PSLQ-004` still fires on float inputs. Unknown precision does
  not disable the gate, either: available precision is a `min` over the inputs,
  so one input whose precision *is* known bounds the whole set, and a relation
  already too expensive for that bound comes back `False` even while
  `available_digits` stays `None` — a single `float` among decimal strings caps
  the search at ~16 digits however many digits the strings carry.
- **`pool.symbol("x")` now takes its domain from the ambient
  `alkahest.context(domain=...)`**, falling back to `Domain.Real` only outside a
  context block; an explicit `domain=` argument still wins. It previously
  ignored the context entirely, while the documented `alkahest.symbol("x")` —
  which is a thin wrapper that resolves the context and forwards it — did not.
  The two constructors sit side by side and only one consulted the domain, so
  building an integer problem through the pool silently emitted
  `(set-logic QF_NRA)` and `Real` sorts, and `solve()` answered the *real
  relaxation*: an Erdős–Straus instance came back `sat` with `z = 252/13` while
  `status`, `verification.status` (`exactly_verified`) and `supported().reason`
  (`ok`) all stayed green, because the model does satisfy the formula as
  emitted. Nothing was unsound; the question being answered had changed. Code
  that relied on pool symbols being `Real` inside an integer context should pass
  `domain="real"` explicitly.
- **Seventeen zero-argument scalar accessors became properties — drop the
  `()`.** There was no rule a caller could predict: `Enclosure.width` and
  `RegularChain.n_vars` were properties while `DAE.n_equations()` and
  `MultiPoly.total_degree()` were methods, so the same shape of question was
  asked two different ways depending on the class. The convention now is: **a
  zero-argument, O(1), non-allocating accessor returning a scalar or a flag is a
  property; anything that returns a collection, allocates, or does real work is
  a method.** No compatibility alias is provided, deliberately — an accessor
  that answers to both forms leaves the ambiguity in place. Migration is
  mechanical:

  | Before | After |
  |---|---|
  | `UniPoly.degree()` | `UniPoly.degree` |
  | `UniPoly.is_zero()` | `UniPoly.is_zero` |
  | `MultiPoly.is_zero()` | `MultiPoly.is_zero` |
  | `MultiPoly.total_degree()` | `MultiPoly.total_degree` |
  | `MultiPolyFp.is_zero()` | `MultiPolyFp.is_zero` |
  | `MultiPolyFp.total_degree()` | `MultiPolyFp.total_degree` |
  | `RationalFunction.is_zero()` | `RationalFunction.is_zero` |
  | `GbPoly.is_zero()` | `GbPoly.is_zero` |
  | `GbPoly.n_vars()` | `GbPoly.n_vars` |
  | `ODE.order()` | `ODE.order` |
  | `DAE.n_equations()` | `DAE.n_equations` |
  | `DAE.n_variables()` | `DAE.n_variables` |
  | `HybridODE.n_events()` | `HybridODE.n_events` |
  | `Component.n_equations()` | `Component.n_equations` |
  | `Component.n_ports()` | `Component.n_ports` |
  | `OdeTrajectory.t_final()` | `OdeTrajectory.t_final` |
  | `ArbBall.is_exact()` | `ArbBall.is_exact` |

  **Calling the old form now raises `TypeError: 'int' object is not callable`
  (or `'bool'`, `'float'`), which is loud. The reverse mistake is not.**
  Writing `if dae.n_equations:` against a *pre*-3.8.0 build silently reads a
  bound method, which is always truthy, and `f"{dae.n_equations}"` formats as
  `<built-in method ...>`; so grep for these names rather than waiting for a
  traceback. Accessors that were *already* properties (`Enclosure.lower`,
  `.upper`, `.width`, `.subdivisions`, `Matrix.rows`, `.cols`,
  `RegularChain.n_vars`, `RosenfeldGroebnerResult.consistent`, `.truncated`,
  `ArbBall.mid`, `.rad`, `.lo`, `.hi`, …) are unchanged; they were already
  correct under the rule, as were the collection-returning methods that sit
  beside them (`RegularChain.polys()`, `RosenfeldGroebnerResult.final_basis()`).
  Three zero-argument scalar calls stay methods because they do real work rather
  than read a field: `Matrix.rank()` (Gaussian elimination), `ODE.is_autonomous()`
  (walks every RHS expression) and `PositivityCertificate.verify()` (re-runs the
  exact SOS identity check). `tests/test_accessor_convention.py` pins the
  converted set and scans `alkahest-py/src/lib.rs` for new offenders, so the
  inconsistency cannot creep back.

### Fixed

- **A verified Zeilberger certificate could imply a *false* recurrence for the
  sum, and nothing in the result distinguished that case from a correct one.**
  This is the only defect logged in the 2026-08-13 autoresearch run that could
  make a loop report a theorem that is not one; everything else was a refusal, a
  slowdown or a discoverability gap. Zeilberger's algorithm proves
  `Σ_i a_i(n)·F(n+i,k) = ΔG`, an identity about the **summand**; a recurrence
  for `S(n) = Σ_k F(n,k)` needs a boundary term to vanish, which is a separate
  statement. On OEIS A279013, `a(n) = Σ_{k=0}^{n} C(2k,k)/(k+1)·C(2n−1,n−k)`,
  `zeilberger` returned a verified order-2 certificate in 0.1 s whose
  homogeneous recurrence fails against the real sequence (2, 8, 35, 161, 768,
  3773) at the very first term. It was caught only by a harness that carried an
  independent numeric check against OEIS data — every signal reachable through
  the API said "proved".

  The information was not missing: `side_conditions` already named the exact
  condition and even gave a counterexample. It was **invariant** — the same
  string for a correct and an incorrect case — so nothing a loop reads could
  tell them apart. `zeilberger` now computes a verdict.
  `ZeilbergerCertificate.boundary` is `"vanishes"` (proved; the homogeneous
  recurrence holds for the sum), `"nonzero"` (proved; the **inhomogeneous**
  `Σ_i a_i(n)·S(n+i) = b(n)` holds, with `b(n)` in `boundary_rhs`) or
  `"unknown"` (neither; nothing may be claimed about the sum).
  `boundary_reason`, `implies_sum_recurrence`, `limits` and `boundary_at(k_lo,
  k_hi)` come with it, and `side_conditions` now varies with the verdict.
  A279013 comes back `"nonzero"` with a `b(n)` that reproduces the sequence
  exactly; Franel, Dixon, Apéry and the binomial row sum come back `"vanishes"`.

  **`"vanishes"` is a proof, not a numeric check.** Each endpoint of `G` is
  evaluated by exact order counting in `Q(n)` — the multiplicity of the endpoint
  as a root of the certificate's numerator and denominator, deflated exactly,
  plus `−e` for every `Γ(a·n+b·k+c)^e` factor whose argument lands on a
  non-positive integer there, with the `(−1)^m/(m!·b)` residue carried exactly so
  that a pole cancelling a zero still gives the right finite value. A strictly
  positive total order *is* an exact zero; a negative one means `G` is unbounded
  at the endpoint and is reported `"unknown"`. Terms are then collected into
  hypergeometric similarity classes (`Γ(x+1) = x·Γ(x)` worked off until every
  argument is `a·n + c` with `c ∈ [0,1)`) and `"vanishes"` requires every
  collected coefficient to be the zero element of `Q(n)`. No floating point,
  interval or sampled value can produce it. Symmetrically `"nonzero"` requires a
  *witness* — an integer `n₀` with `b(n₀) ≠ 0` in exact rational arithmetic —
  so sampling that finds only zeros yields `"unknown"`, never `"vanishes"`.

  **The summation range is now part of the call**, because getting it wrong
  silently is the whole bug. `zeilberger(..., limits=(k_lo, k_hi))` takes it,
  each endpoint an `Expr` or an `int`; it defaults to `(0, n)` — the `Σ_{k=0}^n`
  convention the classical identities and the OEIS formula field use — and the
  range actually used is echoed back on `cert.limits`, so the assumption is on
  the record rather than inferred from the summand. The verdict is about that
  range and changes with it: A361712's certificate is `"vanishes"` over
  `k = 0..n` and `"nonzero"` over the `k = 0..n-1` that OEIS truncates to.
  A range the analysis cannot place — endpoints that are not integer-affine in
  `n` — is `"unknown"`, never `"vanishes"`. `boundary_at(k_lo, k_hi)` re-decides
  for another range without re-running the search.

  Getting this right needed one piece the issue report did not mention: when the
  limits move with `n`, `Σ_{k=0}^{n} F(n+i,k)` is **not** `S(n+i)`. For
  `Σ_{k=0}^{n} C(n,k) = 2ⁿ` the telescoped difference alone is `−1`, and it is
  the missing term `C(n+1,n+1) = 1` that cancels it — a verdict computed from the
  endpoints alone reports `"nonzero"` on a textbook identity. The full
  `b(n) = G(n,k_hi+1) − G(n,k_lo) + Σ_i a_i(n)·D_i(n)`, with `D_i` the finitely
  many values of `F` between the range at `n` and the range at `n+i`, is what is
  decided. New core module `holonomic::boundary` (`BoundaryStatus`,
  `boundary_status`, `natural_limits`); `zeilberger()`'s own signature is
  unchanged and the core function returns `Unknown` rather than guessing when no
  limits are supplied.

- **Interval evaluation refused `bessel_j0` / `bessel_j1`, and its Bessel ball
  kernel was not an enclosure.** `evaluate(bessel_j0(x), {x: ArbBall(...)},
  mode="interval")` came back `status="unsupported"` with `E-EVAL-010` even
  though both functions have rigorous ball kernels and `capabilities()` reported
  `numeric_ball: True` for both. The evaluator carried its own hand-written
  match over function names — the third such list in this area — and these two
  had simply never been added to it. It no longer has one: every `Func` node is
  now dispatched through the primitive registry, so the set of functions
  interval evaluation accepts **is** the set the registry advertises a
  `numeric_ball` kernel for, by construction rather than by agreement. Auditing
  the two sets against each other also turned up the gap in the other direction:
  `atanh` had a ball kernel and did *not* advertise it, because the capability
  probe tested ball kernels at `1.0` only and `atanh`'s domain is the open
  interval `(-1, 1)` — it declined the sole probe point and lost a bit it had
  earned, while keeping `numeric_f64` because that probe already tried `0.5`.
  Ball kernels are now probed at the same points as `f64` ones. Wrong-arity
  calls are declined rather than silently bounding the first argument
  (`sin(x, y)` was `sin(x)`), which the generic dispatch made reachable.

  **`ArbBall::bessel_jn` was separately unsound and is rewritten.** It hulled
  `Jₙ(lo)` and `Jₙ(hi)`, which is only an enclosure for a *monotone* function —
  `J₀` on `[-1, 1]` has equal endpoints (`≈ 0.7652`), so the hull collapsed to a
  point that excluded `J₀(0) = 1`, the function's own maximum. It is now a
  midpoint evaluation plus a mean-value bound with `L = 1`, which is rigorous at
  every order: `|Jₙ| ≤ 1` for all real `x`, and `J₀′ = −J₁`,
  `Jₙ′ = (Jₙ₋₁ − Jₙ₊₁)/2`, so `|Jₙ′| ≤ 1`. A randomised sweep samples the true
  function inside 200 random intervals and checks nothing escapes the enclosure.
- **`verified_no_roots` could not prove a root *exists* past an even root
  count.** The `"false"` direction fired only when a sign change was visible at
  the box's own endpoints, so any even number of roots defeated it however
  obvious they were: `x²−2` on `[-2, 0]` was `"false"`, but the same expression
  on `[-2, 2]` — which contains *both* roots — was `"undecided"`, as were
  `[-10, 10]` and `(x²−2)(x²+1)` on `[-2, 2]`. The machinery to settle it was
  already running; one bisection of `[-2, 2]` makes each half answer
  immediately. The `"false"` direction now searches for its two witness points
  by subdividing the box, and the intermediate-value argument is stated over the
  box rather than over an interval: a box is convex, so two points at which the
  expression is *rigorously proven* to have opposite signs certify a root on the
  segment joining them, which stays inside the box. That also lifts the test to
  several variables — `x − y` on `[-1, 1]²` is now `"false"` where it used to be
  `"undecided"`. Continuity, which the argument needs, is exactly what the
  full-box enclosure succeeding already certifies. **Nothing was weakened to buy
  this**: a root that never produces a sign change and never lands on a point the
  search can *prove* is a root — a double root like `(x−1/3)²` on `[0, 2]`, or
  `(x²−1)²` on `[-2, 2]` — still answers `"undecided"`, because no witness pair
  exists and none is invented.
- **`verified_no_roots` could not see a root sitting exactly on a box
  endpoint.** `x` on `[0, 1]` and `x−1` on `[0, 1]` both came back
  `"undecided"`, as did `sin(x)` on `[0, 1]` and `log(x)` on `[1, 2]`. The
  sign-change search above provably cannot settle them — `x` is non-negative
  everywhere on `[0, 1]`, so the negative witness it looks for does not exist to
  be found, however long it runs. But no search is needed: the box is **closed**,
  so a point of it at which the expression is *proven* to be zero is a root in
  the box, full stop. `"false"` is now returned when either of two independent
  proofs is in hand — the existing sign change, or a point whose value is pinned
  to zero. That also settles a root of even multiplicity that lands on a point
  the search visits (`(x−1)²` on `[0, 1]` and on `[0, 2]`, and the multivariate
  `(x−½)² + (y−½)²` on `[0, 1]²`), which a sign change can never reach.
  **The certificate is not weakened**: a value is pinned to zero only by a
  degenerate `[0, 0]` enclosure — an enclosure is a superset of the value, so
  `[0, 0]` forces it — or by substituting the point's exact rational coordinates
  and simplifying to the literal `0`, cross-checked against the enclosure exactly
  as the removable-singularity path already is. An enclosure that merely
  *contains* zero proves nothing and is not used: `exp(x) − 1 + 10⁻⁴⁰` on
  `[0, 1]` has no root at all, but its value at `x = 0` is far below the width of
  any enclosure computable there, and it stays `"undecided"` rather than being
  claimed either way.
- **`verified_sign` could hang on a rational constant with enough digits.**
  `sin(x)·D − N·x ≥ 0` on `[0, 3/2]` took 0.05 s at `N/D = 636/1000`, 0.08 s at
  nine digits, and **over 300 s at twelve** — three extra digits turned
  milliseconds into a hang. The cause was neither exact rational arithmetic nor
  repeated conversion but a **non-terminating loop** in the branch-and-bound:
  a sub-box bisected down to the width floor was pushed back onto the active
  list, immediately re-selected as the smallest key with nothing changed, and
  the loop spun *without ever consuming its subdivision budget* — which is why
  capping `max_subdivisions` at 64 did not help. It only triggered once `tol`
  became unreachable, and `tol` is an **absolute** width: at `D = 10¹²` the
  function is of order `10¹¹`, so the default `1e-9` asks for twenty digits and
  the floor arrives first. Nine digits happened to converge just above the
  floor, twelve just below. Boxes that reach the floor are now retired out of
  the active list, their keys still folded into the final bound, so the search
  always makes progress. Cost is now flat in the size of the constant: 0.33 s at
  three digits through 0.47 s at sixteen.
- **Inequalities that are tight at an endpoint no longer stay `"undecided"`.**
  Cusa–Huygens, Mitrinović–Adamović, Wilker and Huygens were `"true"` on
  `[0.1, 1.5]` but `"undecided"` on `[0.01, 1.5]` and at `x = 0` — precisely the
  point that makes them worth stating. Two independent things were in the way.
  First, `tol` was also the wrong *stopping rule* for a sign question: on
  `[0.01, 1.5]` the true minimum of the Cusa–Huygens form is `1.7·10⁻¹³`, so the
  search met the `1e-9` tolerance and stopped with an enclosure that still
  straddled zero. `verified_sign` now re-runs the search with the sign itself as
  the goal, refining while the running bound straddles zero instead of to an
  absolute width. Second, where the margin genuinely *vanishes* no subdivision
  can ever help, so the box is split: a collar `[a, a+δ]` at the endpoint is
  handled by a truncated Taylor expansion there, and the rest by the usual
  branch-and-bound. The two pieces are closed and share the join point `δ`, so
  their union is the original box with no gap. All four are now `"true"` on
  `[0, 1.5]`, as is Jordan's inequality stated exactly as
  `10¹²·sin x − 636619772368·x ≥ 0`.
  **The remainder is proven, not assumed.** Coefficients `c_k = g⁽ᵏ⁾(a)/k!` are
  accepted as *zero* only when substitution followed by `simplify` lands on the
  literal integer `0` — no numeric enclosure can prove a value is zero, and none
  is asked to — cross-checked against ball arithmetic, and the tail is a
  Lagrange remainder `|R(t)| ≤ t^m·sup|g⁽ᵐ⁾|/m!` whose sup is a rigorous
  enclosure over the whole collar. Analyticity, which Taylor's theorem needs, is
  certified by requiring every derivative `g … g⁽ᵐ⁾` to enclose successfully
  there. With `c_0 … c_{j−1}` proven zero, `g(a+t) ≥ t^j·[c_j − T(δ)]` and
  `t^j ≥ 0` finishes it. **Nothing was traded for the extra reach**: a margin
  that vanishes in the *interior* — `(x − 7/10)²(x + 1)` on `[0, 3/2]` — is
  still `"undecided"`, because the expansion does not apply there. A leading
  coefficient proven *negative* now returns `"false"` rather than `"undecided"`,
  which settles cases no sampling could see: `x³ − x²/1000` is negative only on
  `(0, 1/1000)`, and each of the four inequalities reversed is refuted at the
  same endpoint where the original is certified. A strict `"positive"` query is
  `"false"` where the expression is proven to vanish exactly, so `x² > 0` on
  `[0, 1]` is `"false"` while `x² ≥ 0` is `"true"`.
- **`verified_integral` refused removable singularities.** Taylor-model
  quadrature raised `E-VALIDATED-003` on any sub-interval where the reciprocal's
  enclosure contained zero, which put `∫₀¹ ln(1+x)/x dx = π²/12` out of reach
  even though nothing about that integral is singular — only the expression as
  written is, and the integrand extends continuously to 1 at `x = 0`. An
  integrand that splits as `N(x)/D(x)` with `N(p) = D(p) = 0` at a point `p` of
  the offending sub-interval is now enclosed through **Cauchy's mean value
  theorem** instead: `N(x)/D(x) = N′(ξ)/D′(ξ)` for some `ξ` in the sub-interval,
  so the piece is bounded by an enclosure of `N′/D′`, which is regular. The
  value returned is the integral of the continuous extension.
  `∫₀¹ ln(1+x)/x`, `∫_{-1}^{1} sin(x)/x`, `∫₀¹ (eˣ−1)/x` and
  `∫₀¹ (1−cos x)/x` now come back as enclosures that bracket `π²/12`,
  `2·Si(1)`, `Σ 1/(n·n!)` and `Cin(1)` to better than `10⁻⁹` wide.
  Three guards keep a genuine pole out: the two zeros are established
  **symbolically** (substitute the exact rational `p`, simplify, require a
  literal zero — no numeric enclosure can prove a value is exactly zero, so none
  is asked to), `D′` must be certified non-vanishing on the sub-interval, and
  `N` and `D` must each enclose successfully over it, which is what certifies
  they are analytic and hence that the symbolic derivatives are the real ones.
  `1/x`, `sin(x)/x²` and `(x−p)²/(x−p)³` on boxes containing the pole are all
  still refused.
- **A `verified_integral` refusal now says whether the *integral* fails to exist
  or only the enclosure of the *integrand* does.** An integrable singularity
  that is not removable — `∫₀¹ −ln x dx = 1`, `∫₀¹ (ln x)² dx = 2`,
  `∫₀¹ dx/√(1−x²) = π/2`, `∫₀¹ xˣ dx`, `∫₀¹ ln(x)·ln(1−x) dx` — is still
  refused, because no rigorous bound on the singular tail can be derived from
  the expression alone today. But the `E-VALIDATED-003` message now names the
  location (left endpoint, right endpoint or interior, with the approximate
  coordinate), reports the underlying cause, and states explicitly that an
  integrable singularity still has a finite integral that this routine cannot
  certify. Widening an enclosure to make those cases "pass" would have broken
  the contract that makes the module worth using, so they refuse honestly
  instead.
- **The ODE/DAE guide documented an API that does not exist.**
  [`docs/mdbook/src/ode-dae.md`](docs/mdbook/src/ode-dae.md) showed keyword
  constructors — `ODE(state=…, derivatives=…, independent=…)`,
  `DAE(equations=…, variables=…, independent=…)` — and a one-argument
  `lower_to_first_order(higher_order_ode)`, none of which were ever real: the
  actual calls are `DAE.new(equations, variables, derivatives, time_var)` with
  derivatives as *separate symbols* like `pool.symbol("dx/dt")`, and
  `lower_to_first_order(var, rhs, order, time_var)`. It also printed
  `reduced.differentiated` on the `pantelides` result, which the returned `DAE`
  does not have. Following the page failed on its first line, and it was the
  only documentation there was, because `DAE.new`, `ODE.new`,
  `rosenfeld_groebner` and the `RosenfeldGroebnerResult` accessors had no
  docstrings at all. The page is rewritten around calls that run — every block
  is executed by `tests/test_docs_ode_dae.py` — those docstrings now exist,
  `reduced.index` works as documented (`DAE.index` is exposed), and
  `.differentiated` is gone rather than faked.
- **`zeilberger` no longer refuses a constant base just because it is not
  already a literal.** `(-one)**(n+k)`, with `one = pool.integer(1)`, builds the
  node `Mul(1, -1)` — the pool does no arithmetic at construction — and the
  proper-hypergeometric parser demanded a *literal* rational base, so it raised
  `E-HOLO-001` *"not a proper hypergeometric term: power with symbolic exponent
  needs a rational base, got (1 * -1)"*. `1 * -1` **is** the rational −1, and
  the same summand written `pool.integer(-1)**(n+k)` was decided in 0.4 s. That
  made a spelling look like a capability limit: an autoresearch run recorded the
  OEIS targets A357558 and A357559 (`Σ (−1)^(n+k)·k·C(n,k)·C(n+k,k)²` and its
  `k³` sibling) as outside Alkahest's reach when both in fact yield an order-2
  recurrence. The base is now constant-folded first — `Mul`/`Add`/integer-`Pow`
  towers over integer and rational literals, e.g. `1 * -1`, `2/4`, `(-2)^3`,
  `3 - 4` — under the parser's existing depth bound and a new bit-width budget
  on folded values, so a nest like `((2^32)^32)^32` is refused rather than
  evaluated. What counts as a proper hypergeometric term is otherwise unchanged:
  a genuinely symbolic base is still refused, and a base that folds to `0` still
  refuses as `0` raised to a symbolic power.
- **`SmtResult.verification` now carries the emitted sorts alongside the
  status.** The logic and the sorts decide *which question was solved* — `Int`
  versus `Real` is `QF_NIA` versus `QF_NRA` and hence an integer problem versus
  its real relaxation — but they were reachable only via `SmtResult.logic` and a
  separately-called `supported()`, neither of which a loop recording `status`
  will look at. `verification` gains `sorts` (`{"x": "Int", ...}`) next to
  `logic` and `status` on all three statuses, with a new `SmtResult.sorts`
  property to read it back, so the sorts survive being recorded into a claim
  graph rather than having to be re-derived.
- **`E-SMT-002` now says how to fix a quantified formula.** `solve()` correctly
  refuses explicitly quantified input, but "does there exist x, y, z such that…"
  is the natural way to write a satisfiability question and `Exists` is exported
  at top level, so the refusal was landing on the obvious spelling without
  saying that free variables in a sat query are already implicitly existential.
  When the formula is a prefix of `Exists` over a quantifier-free body, the
  message now leads with dropping the quantifiers and passing the body, and
  names the bound variables; under a `Forall`, where that rewrite is invalid, it
  says so instead. `supported()` gives the same guidance. The quantifiers are
  **not** stripped automatically: `solve()` back-substitutes its model against
  the formula it was given, and rewriting it silently would answer about a
  different expression.
- **A source build without FLINT now fails immediately, with an install hint,
  instead of at link time.** `alkahest-core/build.rs` probes for a linkable
  FLINT (library file in any search directory, `cc -print-file-name`, headers /
  pkg-config, `ldconfig`) and, finding none, stops with the package name for
  every common platform rather than letting the build run to completion and die
  in `rust-lld: error: unable to find library -lflint`. **FLINT remains a hard
  requirement and `cargo:rustc-link-lib=flint` remains unconditional** — that is
  now documented at the emit site, in `flint/mod.rs` and in the `flint3` feature
  comment, because it looks gateable and is not: `src/flint/` is compiled
  unconditionally, `UniPoly` *is* a `FlintPoly`, and factorization, resultants,
  normal forms and `number_theory` call FLINT with no pure-Rust fallback.
  Gating the link behind `cfg(flint3)` was measured: it produces a `cdylib` with
  68 undefined FLINT symbols that links cleanly and then fails at
  `import alkahest` with `undefined symbol: nmod_poly_init` — a worse failure,
  later.
- **New `FLINT_LIB_DIR` / `FLINT_INCLUDE_DIR` build-time overrides.** They add a
  link search path and feed FLINT version detection, so a FLINT built into a
  user-local prefix — no root, no system package — is both linkable and
  correctly identified as FLINT 3. Verified end to end on a host with no system
  FLINT: `FLINT_LIB_DIR=$PREFIX/lib FLINT_INCLUDE_DIR=$PREFIX/include cargo
  build -p alkahest-py --release --features "parallel egraph cranelift groebner"`
  succeeds against a locally built FLINT 3.2.2. `ALKAHEST_SKIP_FLINT_CHECK=1`
  bypasses the probe; `DOCS_RS` skips it automatically, since rustdoc never
  links.
- **`fmpz_mat_struct` layout detection read the wrong header.** The probe looked
  for a `stride` field in `flint/fmpz_mat.h`, but FLINT 3 declares the struct in
  `flint/fmpz_types.h` — so *every* FLINT 3 was reported as the older
  `rows: **fmpz` layout, whatever it actually used. Both fields are
  pointer-sized, so this is not a size mismatch: on a FLINT that uses `stride` it
  would have made `FlintMat` dereference an integer as a pointer. The probe now
  extracts the `fmpz_mat_struct` typedef body from either header and skips a
  header that does not contain the declaration, rather than reading its absence
  as "no stride field". The version fallback (used only when no header is found)
  moved from "3.1+ is stride" to "3.5+ is stride"; FLINT 3.2.2 is confirmed to
  still use `rows`.
- **`E-SOS-002` now says "undecided, not a refutation" in the message itself.**
  The text was accurate and specific but could be read as "not SOS", which for a
  search loop is a wrongly closed branch — and a wrongly closed branch is
  invisible, since nothing downstream ever contradicts it. The message and the
  registered remediation now say to record it as `unknown`, and state that the
  diagonally dominant cone is a *strict subset* of the SOS cone, so refusal is
  compatible with `p` being SOS. All the original specifics (the basis degree,
  `raise basis_degree`, the Motzkin caveat, `decide` as the fallback) are kept.
  The corresponding sections of `positivity.md`, `errors.md` and the agent skill
  spell out the three worlds that produce `E-SOS-002` and note that `E-SOS-003`,
  which carries a witness point, is the only SOS *refutation*.
- **`parallel` now ships in the default PyPI wheel, on every platform.** It was
  the one feature whose absence was *silent*: `numpy_eval_par` and
  `simplify_par` exist in every build and quietly fall back to their sequential
  counterparts, so benchmarking `numpy_eval_par` against `numpy_eval` on a PyPI
  wheel timed one code path twice — and the only build that had threads was a
  Linux-only `+full` wheel from GitHub Releases, so no macOS or Windows user
  could obtain them from any wheel at all. `release-build.yml` now builds the
  default wheel with `egraph groebner cranelift parallel` on Linux
  (manylinux_2_28), macOS arm64 and Windows (MinGW); `+jit` gains `parallel`
  too, so no opt-in wheel is a silent downgrade from the default one. rayon and
  dashmap are pure Rust with no system dependency, and `ci-cross.yml` was
  already building `parallel` on both macos-14 and windows-2022, so this adds
  no toolchain requirement. `ci.yml`'s "PyPI-parity" `maturin develop` and the
  `wheel-smoke` job build it too, so the binary PR CI tests is once again the
  binary users install.

  `capabilities()["features"]["parallel"]` remains the way to check, because
  `parallel` is still not a Cargo *default*: a source build that does not ask
  for it gets the silent single-threaded aliases. `README.md`,
  `getting-started.md`, `codegen.md`, `interop.md`, `features.md` and the agent
  skill say so at each `*_par` entry point.

  **`+full` gains `cranelift`, making it the only wheel with both JIT
  backends.** Moving `parallel` into the default wheel briefly left `+full` with
  a feature set identical to `+jit`'s — `parallel` had been the entire
  distinction, and `groebner`/`egraph` are Cargo defaults, so naming them added
  nothing — which would have shipped two byte-identical wheels under different
  names. `+full` is now a strict superset of the default wheel, which is what
  its name promises, and its smoke test asserts both backends so the variants
  cannot silently converge again.

- **ThreadSanitizer was never given the parallel code to sanitize.** The nightly
  `tsan` shard ran `cargo +nightly test --workspace` with *default* features, so
  rayon and dashmap were not compiled in at all: `ExprPool`'s index was a plain
  `Mutex<HashMap>`, `simplify_par` / `simplify_redex` / `simplify_auto` and
  `CompiledFn::call_batch_par` did not exist, and F4 reduced sequentially. The
  shard was reporting a clean bill for code it had never seen — and per
  `CONTRIBUTING.md` no sanitizer runs `pytest`, so nothing covered the PyO3
  boundary either. It now builds with `--features parallel`.

  **The nightly `asan` shard had the same blind spot and is fixed the same
  way.** AddressSanitizer was checking memory safety on a build with no
  concurrent code compiled into it — precisely the code whose memory safety is
  hardest to get right. It now runs `--features parallel` too. Only the nightly
  shard: Tier 1a's ASan job stays as it is, so the PR critical path does not
  grow.

  New `alkahest-core/tests/parallel_stress.rs` gives that shard something to
  sanitize, from real OS threads rather than Rayon's own pool: concurrent
  interning checked against a single-threaded node-count baseline (a lost
  `DashMap::entry` race would show up as duplicate nodes, i.e. structural
  equality quietly ceasing to imply id equality), lock-free `ExprPool::with`
  reads against a growing `boxcar::Vec`, concurrent `simplify_par` /
  `simplify_redex` on one shared pool, interning *while* a GIL-free
  `simplify_par` walks the same pool, and nested `call_batch_par`. New
  `tests/test_parallel_threadsafety.py` covers the same shapes above the FFI
  boundary, where `ExprPool` is a plain sendable `#[pyclass]` and
  `py_simplify_par` holds a `PyRef` borrow across `Python::allow_threads`.

  Both suites are clean, under TSan and without. Two TSan findings, neither a
  defect in the parallel paths: a reported data race whose two stacks are
  entirely inside `crossbeam_epoch`/`crossbeam_deque` (epoch-based reclamation
  uses an asymmetric `membarrier` barrier that TSan cannot model) — suppressed
  by name in a new `tsan.supp`, deliberately narrow so a genuine race in one of
  our Rayon closures still fails the shard; and a SIGSEGV that is a stack
  overflow, not memory corruption, because `with_stack_segment`'s governor
  refills at 512 KiB against Rayon's default 2 MiB worker stack and TSan's
  instrumented frames do not fit that margin. The shard sets
  `RUST_MIN_STACK=33554432`; it does not reproduce in an uninstrumented build.

- **Documented that a `CompiledFn` is pinned to the thread that compiled it.**
  Surfaced while writing the tests above: `PyCompiledFn` is
  `#[pyclass(unsendable)]`, so using a `compile_expr` result from another
  `threading.Thread` raises
  `pyo3_runtime.PanicException: alkahest::PyCompiledFn is unsendable, but sent
  to another thread`. Behaviour is unchanged and the check is a safety net — it
  fires before anything unsound happens — but it becomes much easier to hit now
  that `parallel` ships by default and the obvious misuse is to compile once and
  fan the handle out over a thread pool. Two details make it sharper than an
  ordinary error, and both are now in `codegen.md` and the agent skill: it has
  nothing to do with `parallel` (plain `numpy_eval` is refused identically), and
  `PanicException` derives from `BaseException`, not `Exception`, so a worker
  wrapped in a bare `except Exception:` will not catch it. Compile per thread;
  `ExprPool` and `Expr` are shareable.

- **`unsafe impl Send for ExprPool` / `unsafe impl Sync for ExprPool` removed.**
  They were unnecessary in both builds — every field already derives the traits
  (`boxcar::Vec<Node>`, `DashMap` under `parallel`, `Mutex<PoolIndex>` without
  it) — and an unconditional `unsafe impl` on a type that qualifies anyway is
  worse than nothing, because it also silences the check *for the future*: add
  an `Rc`, a `Cell` or a raw pointer to `ExprPool`, `Node` or `ExprData` and the
  compiler would have gone on certifying the pool as shareable across Rayon
  workers and across `Python::allow_threads`. Replaced with a `const _` static
  assertion that the three types are `Send + Sync`, which costs nothing at run
  time and now fails the build instead.
- **`numpy_eval` now explains its calling convention instead of describing the
  symptom.** Passing the `Expr` rather than the `CompiledFn` raised
  `AttributeError: 'builtins.Expr' object has no attribute 'n_inputs'`, which
  names an implementation detail; it is now a `TypeError` saying to compile the
  expression first. Passing the arrays packed in one list — `numpy_eval(f, [a,
  b])` — raised `ValueError: expected 2 input array(s), got 1`, true but not
  actionable; the `ValueError` now says that arrays are separate positional
  arguments and to unpack with `numpy_eval(f, *arrays)`, and recognises a 2-D
  array whose first axis matches the arity as the same mistake. `numpy_eval_par`
  validates identically, and against its own name rather than the name of the
  function it falls back to. `CompiledFn.__call__` — which goes the *other* way,
  taking one point as a single sequence — answers `f(1.0, 2.0)` and `f(1.0)`
  with that convention and a pointer to `numpy_eval` for batches. Exception
  types are unchanged.
- **The Cranelift backend was never linted, and had stopped being clean.**
  `ci.yml` ran `cargo clippy -- -D warnings` for default / `egraph` /
  `parallel` / `jit` / `groebner-cuda` but not for `cranelift`, so three
  warnings accumulated in code that ships in the **default PyPI wheel** — and
  `CONTRIBUTING.md` tells contributors to run `--all-features`, which therefore
  failed on a clean checkout. A `cargo clippy (cranelift feature)` step now runs
  alongside the others; it needs no system LLVM, because the backend is pure
  Rust. The three lints are fixed rather than suppressed: `emit_eval_body` took
  nine positional arguments and now takes an `EvalTarget` (root node, inputs,
  pool) and an `InputLayout` enum (`Scalar { ptr }` / `Batch { ptr, point_idx,
  n_points }`) — which also makes the half-specified batch layout a point index
  with no point count, previously two independent `Option`s — unrepresentable;
  and the two `return`s in `compile_jit_only`'s cranelift arm collapse to the
  one-line `return` the other backends' arms already use.
- **`docs/mdbook/src/representations.md` documented a method that does not
  exist, and five outputs that are not what the code prints.** The page showed
  `p.leading_coeff()` on `UniPoly`, which had no leading-coefficient accessor at
  all (it now has one — see *Added*); `sparse_interp_univariate(..., T=3)` and
  `sparse_interp(..., T=2, D=5)`, whose parameters are `term_bound` and
  `degree_bound`; and `p.to_symbolic(pool)`, under the claim that "all
  specialized types can be converted back to a generic `Expr`" — no polynomial
  type exposes a symbolic conversion to Python, so that whole section was
  fiction. Every code block on the page is now executed against the built
  extension, and the `# output` comments match what `print` actually emits
  (`MultiPoly` prints in ascending exponent-vector order, an `ArbBall` prints as
  `midpoint ± radius` rather than as an interval, and
  `sparse_interp_univariate` returns a list of `(coefficient, exponent)` pairs
  rather than a `MultiPolyFp`). The round-trip section now shows the conversion
  that does exist, `GbPoly.to_expr()`, and says plainly that `UniPoly`,
  `MultiPoly` and `RationalFunction` have none.
- **Four `examples/` scripts had rotted against the 3.9.0 API**, two of them
  *silently* — they exited 0 while printing the wrong thing.
  `phase3_polynomials.py` died at line 30 on `ExprPool.pow`, which no longer
  exists on the Python side (use `a ** b`), and then on the trailing `pool`
  argument that `UniPoly` / `MultiPoly` / `RationalFunction.from_symbolic` no
  longer take, and on `UniPoly.pow(3)`. `agent_workflow.py` called `round()` on
  the exact symbolic solutions `solve` now returns, and passes `numeric=True`.
  The two silent ones: `risch_integration.py` claimed a non-elementary refusal
  for `∫√(x³+1)dx`, which is genus 1 and now returns `EllipticF`, so the guard
  moved to a genus-2 integrand that still raises `E-INT-004`; and
  `lean_certificates.py` printed an empty Lean export, because `to_lean` withholds
  a vacuous `e = e := rfl` when the simplifier found no rewrite. All 17 example
  scripts now run end to end. `examples/` is not covered by CI's ruff or pytest,
  which is why this went unnoticed.

### Added

- **Modular / `p`-adic evaluation of holonomic sequences: `ModularRecurrence`,
  `binomial_mod`, `supercongruence_sweep`** (M6). A supercongruence claim such
  as `A(p−1) ≡ 1 (mod p³)` is checked by evaluating a P-recursive sequence at
  one index per prime, over a range of primes. Alkahest had the *proving* half
  of that workload (`zeilberger`, `guess_holonomic`, the boundary verdict) and
  none of the evidence half: there was no way to evaluate a holonomic sequence
  modulo `p^k`, so every sweep ran outside the library in Python big-integer
  arithmetic, where `A(p−1)` is an integer with `Θ(p)` digits that gets touched
  `Θ(p)` times. Now:

  - `ModularRecurrence(coeffs, initial, *, rhs=None, start=0)` runs
    `Σ_i a_i(n)·S(n+i) = b(n)` forward in `Z/p^K` — `O(N)` machine-word
    multiplications and `O(1)` memory, whatever the size of `S(N)` over `Z`.
    `coeffs[i]` is lowest-degree-first, the same convention
    `GuessedRecurrence.coeffs` already uses, so a fitted recurrence is handed
    straight over. `value_mod(n, p, k)`, `values_mod(indices, p, k)` (one
    forward pass for a scattered index set) and `evaluate(...)`, which returns
    a `ModularEvaluation` carrying the precision accounting. Coefficients and
    initial values are arbitrary-precision, and initial values may be
    `fractions.Fraction`, so harmonic-number-style sequences work.
  - `binomial_mod(a, b, p, k)` — the Andrew Granville / Davis–Webb
    factorisation of `n!` into its `p`-free part, which at `k = 1` *is* Lucas'
    theorem. `O(p·k³ + log_p(a)·p·k)`, so `a` far larger than `p` is the
    ordinary case rather than the hard one; the `p`-free factorial is taken by
    a product tree over blocks of `p` consecutive integers rather than term by
    term, which is what keeps `p^k` out of the cost.
  - `supercongruence_sweep(recurrence, primes, k, *, index=…, expect=…)` →
    `CongruenceSweep`, with `holds`, `counterexamples()`, the histogram of
    `v_p(LHS − RHS)` in `valuations()`, and `sharp` — `True` when some prime
    achieves exactly `v_p = k`, i.e. when the modulus in the conjecture is best
    possible and `p^(k+1)` is false.

  **Singular indices are the part that had to be got right.** Stepping forward
  means dividing by the leading coefficient `a_J(n)`, which need not be a unit
  mod `p`: for the Apéry recurrence `a_2(n) = (n+2)³`, the index `n = p−2` is
  exactly the one a sweep crosses when it asks for `A(p)` instead of `A(p−1)`.
  A first pass computes `v_p(a_J(n))` at every step — falling back to exact
  integer arithmetic at the rare index a residue cannot decide — so the total
  precision loss `L` is known *before* the first sequence value exists, and the
  forward pass runs at working precision `k + L`. The division by `p^v` is
  checked, not assumed. Three new codes, and no path that returns a residue it
  cannot justify: `E-HOLO-006` (the modulus is not a prime power the
  machine-word backend supports), `E-HOLO-007` (a step does not determine its
  next term as a `p`-adic integer — the leading coefficient vanishes
  identically there, or the sequence leaves `Z_p`, as `H_p = H_{p−1} + 1/p`
  does), `E-HOLO-008` (`k + L` needs a modulus past `2^62`). The last is a
  real limit rather than a formality: reaching `A(199)` at `p = 5` crosses 40
  singular steps costing three digits each, and 120 digits of `5` is past any
  64-bit modulus, so that call refuses instead of answering.

  Measured on Apéry `A(p−1) mod p⁴` for the 237 primes below 1500: 95 ms,
  against 632 ms for iterating the recurrence exactly and reducing, and 3.47 s
  for the incremental-binomial sum the research harness uses today. The gap
  widens with the range, both exact routes being quadratic in `p` — at the 428
  primes below 3000 it is 270 ms against 4.7 s and 50 s.

- **`q`-analogue creative telescoping: `experimental.q_zeilberger`** (M4b).
  `q`-hypergeometric sums — Gaussian binomials `[n;k]_q`, `q`-Pochhammer
  symbols — are not proper hypergeometric terms in `(n,k)`, so `zeilberger`
  refused every one of them with `E-HOLO-001` and the whole `q`-literature was
  out of reach. `q_zeilberger` is the same algorithm read in the `q`-shift: with
  `x = qⁿ`, `y = q^k`, `k ↦ k+1` is `y ↦ q·y`, which is an automorphism of
  `Q(q)(x)(y)` exactly as `k ↦ k+1` is one of `Q(n)(k)`, so the Gosper normal
  form, the key equation `A(y)·X(q·y) − B(y/q)·X(y) = C(y)·N(y)` and the
  coefficient-comparison linear system all carry over. The bottom two levels of
  the coefficient tower are the *existing* `qfield` code re-read (`Q(v)` and
  `Q(v)(w)` naming their variables `q` and `x`), so only the third level, `y`,
  is new arithmetic.

  The discipline is unchanged: the pair `(a_i, R)` is substituted back and
  checked as an exact identity in `Q(q)(qⁿ)(q^k)` before it is returned, and a
  candidate that fails is discarded rather than returned with a caveat.
  Verified end to end on `Σ_k [n;k]_q²·q^{k²} = [2n;n]_q` (the `q`-Vandermonde
  convolution at `m = r = n`, i.e. the `q`-analogue of `Σ_k C(n,k)² = C(2n,n)`),
  which comes out as the order-1 relation
  `(1 − q^{n+1})·S(n+1) = (1 + q^{n+1})(1 − q^{2n+1})·S(n)` in ~0.2 s; also on
  the Galois numbers `Σ_k [n;k]_q` (order 2) and the alternating
  `Σ_k (−1)^k q^{k(k−1)/2}[n;k]_q = 0`.

  `QZeilbergerCertificate.sum_term(n0)` returns `S(n0)` as an exact polynomial
  in `q`, computed from the *definition* of the `q`-Pochhammer symbol and never
  through the shift quotients the search used. That is what the tests check the
  returned recurrence against, and it is the check that matters: the A279013
  failure this release's boundary work came from was a certificate that
  re-verified perfectly while implying a false recurrence for the sum, and only
  an independent look at the actual terms catches that.

  **The boundary verdict is two-valued here — `"vanishes"` or `"unknown"`, with
  no `"nonzero"` arm — and the sum it is about is `S(n) = Σ_{k ∈ Z} F(n,k)`.**
  Fixing the range at all of `Z` is what makes the proof short: the range does
  not move with `n`, so the `D_i` correction terms the classical
  `boundary_status` needs do not arise, and `"vanishes"` follows from two
  structural facts about the summand alone — that it vanishes outside an affine
  window in `k`, and that it is finite at every integer `k`. Both are decided by
  reading off when a `q`-Pochhammer factor is `1 − q⁰` (exactly zero) or has one
  inside the reciprocal product a negative length denotes (exactly infinite),
  which is a linear condition on `(n,k)` plus a divisibility, settled by
  Fourier–Motzkin over the rationals; rational-empty implies integer-empty, so a
  region proved empty is a proof and not a sample. What it does *not* do is
  evaluate the certificate at an endpoint, and that is the load-bearing part:
  `R` really does have poles at integer `k` — on the `q`-Vandermonde summand a
  double pole exactly where the summand has a double zero, making `G(n,n+1)` a
  finite *non-zero* limit of `0·∞` — so a proof that multiplied the two values
  there would be wrong. Instead it takes one `k` past both the window and the
  finitely many poles, where `G = R·0 = 0` unambiguously, and inducts downwards
  through `G(n,k) = G(n,k+1) − Σ_i a_i(qⁿ)·F(n+i,k)`, whose right-hand side the
  support analysis has already shown finite everywhere. The window is reported on
  `.support` so the caller knows which finite sum the verdict is about
  (`("0", "n")` for the `q`-Vandermonde summand). An inhomogeneous `b(n)` is
  *not* computed: it needs endpoint values of `G` that are not rational in `qⁿ`,
  so a summand whose support cannot be bounded gets `"unknown"` and no claim
  about its sum at all — `1/(q;q)_{n−k}` telescopes perfectly well and has no
  `Z`-sum, and the verdict says exactly that.

  **`q` is treated as transcendental**, and every verdict says so in
  `side_conditions`. These are identities in `Q(q)`; specialising `q` to a root
  of unity — which is what `q`-supercongruence work does — is a separate step
  with its own hypotheses that this engine does not take.

  Refusals are coded and disjoint from the classical engine's, so a caller can
  tell which one declined: `E-HOLO-020` outside the class (a bare `n` or `k`, a
  `gamma`, a `sin`), `E-HOLO-021` bounds exhausted, `E-HOLO-022` a candidate
  that failed verification, `E-HOLO-023` a malformed call, and `E-HOLO-024` for
  an input in the *shape* of the class whose shift quotient is not rational —
  the canonical case being `(q^k; q²)_n` under `k ↦ k+1`, where the first
  argument moves by `1` and the base `q²` does not divide it, making the
  quotient an infinite product. Like `E-HOLO-020` and unlike `E-HOLO-021`, that
  is a permanent answer about the input.

  New: `alkahest.experimental.q_zeilberger`,
  `alkahest.experimental.QZeilbergerCertificate`, and the two term builders
  `qbinomial(pool, N, K)` and `qpochhammer(pool, u, d, v)`. Experimental, so
  the surface may change; the mathematics it refuses to guess at will not.

- **Root-of-unity specialisation for `q_zeilberger`:
  `QZeilbergerCertificate.specialize_at_root_of_unity`** (M4). `q_zeilberger`
  proves identities in `Q(q)` with `q` transcendental and said, in every
  verdict's `side_conditions`, that specialising `q` to a root of unity — the
  step the `q`-supercongruence literature actually needs — was a separate step
  this engine did not take. It now does, and takes it as a three-valued
  **decision** rather than an assumption, because doing it unconditionally is
  the `q`-analogue of the A279013 failure mode transplanted to a new
  subsystem: a certificate that is perfectly valid in `Q(q)` and would
  silently produce a false statement if evaluated at a point where a
  coefficient or a sum value has a pole.

  The arithmetic underneath (`alkahest_core::holonomic::qzeil::cyclotomic`) is
  exact throughout: `Φ_d(q)`, the `d`-th cyclotomic polynomial, is built from
  `q^d − 1 = ∏_{e∣d} Φ_e(q)` by exact polynomial division over `Q`; `Q(ζ_d) =
  Q[q]/(Φ_d(q))` is the residue field, with inversion by the extended
  Euclidean algorithm (total on non-zero elements because `Φ_d` is irreducible
  over `Q`); and "does `p` vanish at `ζ_d`" is decided as "does `Φ_d` divide
  `p`" — a divisibility question over `Q`, never a floating-point evaluation.
  The same machinery gives the exact `Φ_d`-adic valuation of any element of
  `Q(q)`, which is the `q`-supercongruence statement in its precise form:
  `v ≥ r` is exactly `Φ_d(q)^r ∣ S(n)`.

  `spec = cert.specialize_at_root_of_unity(d, n)` returns a
  `QRootOfUnitySpecialization` whose `status` is `"specializes"` (every
  coefficient and every sum value proved to have non-negative `Φ_d`-adic
  valuation, so the specialisation map is defined on all of them, and the
  specialised identity was re-checked as an exact statement in `Q(ζ_d)` before
  being returned), `"obstructed"` (a pole at `ζ_d` was **exhibited** — no
  specialised value is offered, and this is a proof the route is blocked, not
  that the specialised identity is false), or `"unknown"` (the generic
  boundary verdict was already `"unknown"`). Three further conditions are
  reported on a `"specializes"` verdict rather than folded into it:
  `is_vacuous` (every coefficient died — always true at `d = 1`, the `q → 1`
  limit — so the recurrence is `0 = 0`, still a theorem but an empty one),
  `leading_coefficient_survives` (`False` means the specialised recurrence no
  longer determines the last value from the earlier ones), and
  `support_shrinks` / `effective_support` (the `q`-Lucas phenomenon —
  `[2;1]_q = 1 + q` is non-zero in `Q(q)` and zero at `ζ_2`, so the surviving
  window at a root of unity can be a strict subset of the generic one, though
  it can never grow, since a ring homomorphism sends the generic zero
  summands to zero).

  Verified end to end on `Σ_k [n;k]_q²·q^{k²} = [2n;n]_q` specialised at every
  `ζ_d` for `d = 1..6`: the returned value checked against a Gaussian binomial
  built independently by the Pascal recurrence directly in `Q(ζ_d)`, against
  the closed form `[2n;n]_{ζ_d}` predicted by the `q`-Lucas theorem from the
  base-`d` digits of `2n` and `n`, and — at the Python surface — against the
  same sum recomputed in floating-point `complex` arithmetic at the actual
  numeric root of unity `e^{2πi/d}`, evaluated by walking the returned
  expression's node tree by hand rather than through anything under test. Two
  refusals are exercised concretely rather than merely asserted: a genuine
  pole at `ζ_3` (obstructed at every `n` tested, never silently specialised)
  and the support-shrinks case above.

  New: `QZeilbergerCertificate.specialize_at_root_of_unity`,
  `alkahest.experimental.QRootOfUnitySpecialization`,
  `alkahest.experimental.cyclotomic_polynomial`. Experimental.

- **Double-sum creative telescoping: `experimental.telescope2d`** (M4).
  Everything `zeilberger`/`q_zeilberger` reach is a single sum over one
  index; `telescope2d` is the Apagodu–Zeilberger generalization to **two**
  bound indices — `F(n,j,k)` proper hypergeometric in each of `n`, `j`, `k`
  — finding `a_0(n), …, a_J(n)` (not all zero) and *two* rational
  certificates `c_1, c_2 ∈ Q(n,j,k)` with
  `Σ_i a_i(n)·F(n+i,j,k) = Δ_j(c_1·F) + Δ_k(c_2·F)`, re-checked as an exact
  identity in `Q(n,j,k)` — never trusted from the search — before being
  returned. This is a genuinely scoped-down piece of a much larger problem
  (full Wegschaider reduction is arbitrary rational summands over arbitrarily
  many indices), not a claim to have closed it: see the honest-limitations
  list in `alkahest_cas::holonomic::telescoping2d`'s module docs.

  **Method.** There is no standard 2-D analogue of Gosper's normal form for a
  general proper hypergeometric `F(n,j,k)`, so unlike the single-sum engine
  this is undetermined coefficients, not a normal-form reduction: the
  certificate ansatz `c_1 = P_1(n,j,k)/E_1`, `c_2 = P_2(n,j,k)/E_2` uses a
  *fixed*, search-independent denominator built from `F`'s own shift-ratio
  denominators — and, critically, **not just the raw denominator of the
  ratio being telescoped in that direction**. A certificate built from a
  product of two single-sum WZ pairs needs a factor from the *other*
  direction's `n`-shift ratio too (`c_1 ∝ R_A(n,j)·B(n+1,k)/B(n,k)` for
  `F = A(n,j)·B(n,k)`), which is why `E_1 := D_j·∏_i D_{n,i}` and
  symmetrically for `E_2`. Clearing that denominator turns the identity into
  one linear system over `Q`, solved by plain Gaussian elimination (nullspace,
  not a fixed right-hand side, since the leading `a_J(n)` is not normalized to
  a constant up front) — reusing nothing from `qfield`'s `Q(n)[k]` tower,
  because a fixed-denominator linear ansatz never needs that tower's gcd
  machinery; a new, deliberately simpler sparse `Q[n,j,k]` polynomial ring
  covers everything the search needs (`holonomic::telescoping2d::poly`).

  **The boundary is four strip sums, not four corner evaluations** — the
  single most important thing to get right at two dimensions, and the
  subject of its own module (`holonomic::telescoping2d::boundary`) kept
  strictly apart from the search so a returned certificate is checkable
  without reference to how it was found. Telescoping
  `Σ_j Σ_k [Δ_j G_1 + Δ_k G_2]` over a rectangle gives
  `Σ_k[G_1(j_hi+1,k) − G_1(j_lo,k)] + Σ_j[G_2(j,k_hi+1) − G_2(j,k_lo)]` —
  four *one-dimensional sums* along the rectangle's edges. Summing a strip in
  closed form is in general its own creative-telescoping problem, so this
  version proves the **sufficient** (not necessary) condition that each strip
  is identically the zero function of its remaining free variable — via the
  same `1/Γ` non-positive-integer-argument identity the single-sum engine's
  order counting uses, checked either on `F`'s own gamma factors (the natural
  boundary) or on the certificate's own numerator (the classical-WZ-style
  case, e.g. a certificate `∝ k` that is zero at `k = 0` even though `F`
  itself is not). It is honestly conservative: only **constant** (not
  `n`-dependent) rectangles are supported — the `n`-dependent-range case
  needs the same `D_i(n)` correction-term bookkeeping
  `holonomic::boundary`'s `b(n)` formula has, doubled for two independently
  moving bounds, and this version does not implement it — and an unresolved
  strip is reported `"unknown"`, never guessed. `BoundaryStatus2d::Nonzero`
  exists in the type for parity with the single-sum engine's three-valued
  discipline but is not yet produced by any code path: an inhomogeneous
  boundary term needs closed-form strip summation this version does not
  attempt.

  Verified on `S(n) = Σ_j Σ_k C(n,j)·C(j,k)`, a genuinely **non-separable**
  double sum (`C(j,k)` couples to the outer sum's own index `j`, so it is not
  a product of two independent single-index sums) with a known closed form,
  `S(n) = 3ⁿ` by the binomial theorem — checked by direct exact summation
  (`rug::Rational`, not floats) against the returned order-1 recurrence, and
  again on `2ⁿ·C(10,j)·C(j,k)` (the same non-separable coupling with the `n`
  dependence factored out, so the boundary genuinely is `n`-independent and
  `Vanishes` is provided rather than refused) — plus the separable-product
  fallback case (`C(n,j)·C(n,k)`, `S(n) = 4ⁿ`) the task's own scoping note
  flags as a weaker test, kept in the suite explicitly labeled as such since
  it does not exercise the corner-term logic.

  New: `alkahest.experimental.telescope2d`,
  `alkahest.experimental.Telescoping2dCertificate`. Experimental — the ansatz
  degree budgets, the fixed-denominator choice and the constant-rectangle
  boundary restriction are all real, stated limitations of this first cut,
  not polish left for later. Refusals: `E-HOLO-040` outside the proper
  hypergeometric class, `E-HOLO-041` when the bounded search is exhausted,
  `E-HOLO-042` for a malformed call.

- **Validated bounds reach five more functions: `asinh`, `acosh`, `atanh`,
  `erf`, `erfc`.** `bound_on_box` — and everything built on it,
  `verified_sign`, `verified_no_roots`, `verified_integral` — covered exactly
  13 elementary primitives and refused these five with `E-VALIDATED-001` even
  though `numeric_ball` reported `True` for all of them. The gap was not an
  oversight about ball arithmetic; a Taylor model needs a per-function rule
  with a *rigorous* remainder, and there was none. There is now, and each one
  is a proof rather than an estimate:

  - `asinh` uses `aₖ = b_{k-1}/k` from the exact point recurrence for
    `(1+x²)^{-1/2}` and the remainder bound
    `1/[(p+1)(1+ξ²)^{(p+1)/2}]`, which follows from
    `Σⱼ C(n,j)AⱼA_{n-j} = n!` for `Aⱼ = (2j-1)!!/2ʲ` — the same bound `atan`
    already used, arrived at the same way.
  - `acosh` uses the matching recurrence for `(x²-1)^{-1/2}`. Every term of
    its Leibniz expansion carries the sign `(-1)ⁿ`, so no cancellation is
    available to exploit and `|v⁽ⁿ⁾(x)| ≤ n!(x-1)^{-(n+1)}`, decreasing in
    `x`; the supremum therefore sits at the low end of the enclosure.
  - `atanh` expands `(1-x²)^{-1} = ½[(1-x)^{-1} + (1+x)^{-1}]` in closed
    form and bounds the two poles' contributions separately, each at its own
    maximising endpoint.
  - `erf` expands the Gaussian by its Hermite recurrence and bounds
    `|(e^{-z²})⁽ⁿ⁾|/n!` by a Cauchy estimate on a circle of radius `r`,
    using the *exact* minimum of `Re(z²)` on that circle rather than a
    triangle-inequality proxy. The bound holds for **every** `r > 0`, so the
    `r` the rule picks is a tightness choice that cannot affect soundness.
    `erfc` is `1 - erf`.

  All three inverse hyperbolics carry their branch's domain and refuse
  outside it with `E-VALIDATED-003` rather than returning a number: `acosh`
  needs the whole enclosure strictly above `1`, `atanh` needs it strictly
  inside `(-1, 1)` — **both** ends, so `[0.5, 2]` is refused rather than
  bounded off-domain — and a box that merely *touches* a boundary is refused
  too, because the derivative is unbounded there. `asinh`, `erf` and `erfc`
  are entire and never refuse on domain grounds; `asinh` in particular is
  expanded directly rather than through `log(x + √(1+x²))`, which loses the
  argument to cancellation for `x ≪ 0`.

  Each rule also computes a second, independent bound on the same remainder —
  a geometric bound on the series tail inside the disc of convergence — and
  keeps whichever is smaller. The Lagrange form takes the supremum of
  `|f⁽ᵖ⁺¹⁾|` over the *whole* argument enclosure, which near a singularity
  dwarfs the coefficients at the centre: on `atanh` over `[-0.5, 0.5]` at
  order 10 it gives `9.1e-2` where the tail bound gives `8.9e-5`.

  `capabilities()["primitives"][i]["taylor_model"]` and `bounds_supported`
  pick all five up with no edit — both are derived by running the evaluator,
  which is what that design was for.

- **…and five more after them: `bessel_j0`, `bessel_j1`, `digamma`, `gamma`,
  `lambert_w`.** That completes the M7 list and takes validated bounds from 13
  primitives to **23**. The two Bessel functions are the ones worth reading
  about: they *oscillate*, which is the property that made 3.8's ball kernel
  for them unsound (it hulled the two endpoint values, so on `[-1, 1]` it
  excluded `J₀(0) = 1`, the function's own maximum). Nothing in the rules
  below assumes monotonicity of anything.

  - `bessel_j0` / `bessel_j1` get both halves from one identity. Iterating
    `2Jν′ = J_{ν−1} − J_{ν+1}` by Pascal's rule gives
    `Jν⁽ⁿ⁾ = 2⁻ⁿ Σⱼ (−1)ʲ C(n,j) J_{ν−n+2j}`, which is the coefficient
    formula; feeding `|J_m(x)| ≤ 1` (from `J_m(x) = (1/π)∫₀^π cos(mθ − x sin θ)
    dθ`) into the same line collapses the binomials against the `2⁻ⁿ` and
    yields `|Jν⁽ⁿ⁾| ≤ 1` for **every** order, which is exactly the remainder
    `sin` and `cos` already use. Entire, so no box refuses on domain grounds.
    A Cauchy estimate against the entire-function growth
    (`|Jν(z)| ≤ |z/2|^ν e^{|Im z|}/ν!`) is available and was tried; minimised
    over the circle radius it is a factor `√(2πn)` *worse*, so it is not used.
  - `digamma` expands with `aₖ = (−1)^{k+1} ζ(k+1, m₀)`, the Hurwitz zeta
    being what `ψ`'s Taylor coefficients literally are. The remainder is
    `ζ(p+2, ξ)`, which every term of shows is decreasing in `ξ`, so its
    supremum is at the low end of the enclosure, where
    `ζ(s, L) ≤ L^{-s} + L^{1-s}/(s−1)` by comparing the sum to its integral.
  - `gamma` had **no ball arithmetic at all** before this release, let alone a
    Taylor rule. Coefficients come from `Γ′ = ψΓ` as the convolution
    `c_{n+1} = (1/(n+1)) Σⱼ dⱼ c_{n−j}` over the same `ψ` coefficients. The
    remainder is Cauchy's estimate, closed by two facts from the Euler
    integral: `|Γ(u+iv)| ≤ Γ(u)` for `u > 0`, and `Γ″ > 0` on `(0, ∞)` so `Γ`
    is convex and its maximum over an interval is at an endpoint. Every circle
    radius gives a valid bound, so the candidates the rule tries are a
    tightness choice only.
  - `lambert_w` uses the classical closed form
    `W₀⁽ⁿ⁾ = e^{−nw} pₙ(w)/(1+w)^{2n−1}` with `pₙ` carried as exact integers,
    and bounds each of the three factors by its own proved monotonicity in
    `w`, over a panelled split of the `w` range so the three maxima are not
    all taken at the same end.

  `Γ` and `ψ` refuse anything reaching `0` with `E-VALIDATED-003` — the strips
  between the negative poles are analytic but are not covered, since both the
  coefficients and the remainder are written for the positive axis. `W₀`
  refuses at and left of `−1/e`, where it has a square-root branch point and
  every derivative is unbounded; that guard is not a comparison against a
  rounded `−1/e` but the failure of the certified bracket itself.

  The Hurwitz zeta underneath `ψ` and `Γ` is Euler–Maclaurin after 100 exact
  terms, with exact rational Bernoulli numbers from their own recurrence and a
  remainder of twice the first omitted term — the factor 2 covering both
  standard forms of the Euler–Maclaurin remainder so the bound does not depend
  on which convention is quoted. It is cross-checked in tests against MPFR's
  Riemann `ζ(s)` at `a = 1` and against `ζ(s,a) − ζ(s,a+1) = a^{-s}` at
  arbitrary `a`.

  The reported set is now 23 names. `floor` and `ceil` are the only two left
  with ball arithmetic and no Taylor rule, and that is deliberate rather than
  pending: they are not differentiable, so on a box containing an integer no
  Taylor model exists, and on one that does not they are a constant. The four
  elliptic integrals still have neither ball arithmetic nor a Taylor rule.

- **`ArbBall::lambert_w0` was unsound; `ArbBall::gamma` is new.** The Lambert
  kernel hulled two `f64` evaluations — ~10⁻¹⁶ of error — inside a ball whose
  radius it set to `|mid|·2⁻ᵖʳᵉᶜ`, 5·10⁻⁴⁰ at the default 128 bits. On the
  degenerate ball `[1, 1]` that is an enclosure of width 10⁻³⁹ centred
  3·10⁻¹⁷ from `W₀(1)`: an interval that does not contain the value it
  encloses. It is now a Newton *guess* whose bracket is certified afterwards by
  evaluating `g(w) = w·eʷ` in ball arithmetic at both candidate endpoints —
  `g` is strictly increasing on `w ≥ −1`, so `g(v) ≤ x` proves `W₀(x) ≥ v` and
  `g(u) ≥ x` proves `W₀(x) ≤ u`, and how the candidates were produced never
  enters the argument. `ArbBall::gamma` uses convexity for both ends: the
  maximum of a convex function on `[a, b]` is at an endpoint, and each of its
  two tangent lines is a lower bound everywhere on the interval.

- **`guess_holonomic(terms, max_order, max_degree)` — the guessing half of
  *guess then prove*, with the guard that makes a fit mean something.** Alkahest
  shipped the proving half only (`zeilberger`), so the 2026-08-13 autoresearch
  run hand-rolled a fitter out of `Matrix.nullspace` and exact rationals in
  ~30 lines; it recovered Motzkin's recurrence from 21 terms, and every loop
  since has rewritten it. The rewrite is not the problem — the guard is. A
  recurrence of order `J` with degree-`D` coefficients has `U = (J+1)(D+1)`
  unknowns, and a homogeneous system in `U` unknowns has a nonzero solution the
  moment it has fewer than `U` independent equations, *whatever the numbers
  are*. An unguarded fitter therefore returns a recurrence for every input it
  is ever shown, and a hand-rolled one has nothing to say about which of those
  answers is evidence.

  So a candidate is fitted only where the terms **over-determine** it: at least
  `U + min_surplus` equations, `min_surplus` defaulting to `U` itself. The
  result carries `surplus_terms` (equations that were not needed and agreed
  anyway), `equations_used`, `dimension`, `untested_candidates` and
  `confirmed`, plus `evidence()` for logging the lot — `untested_candidates` is
  the minimality caveat, `0` when the returned order really is the smallest that
  fits anywhere in the bounds. Motzkin from 21 terms comes back order 2, degree 1,
  confirmed by 14 surplus equations; the same recurrence from the 7 terms that
  merely *determine* it is refused (`E-HOLO-005`), because that fit exists for
  any seven numbers.

  **`None` means the grid was swept and nothing fit.** If some `(order, degree)`
  candidate had to be skipped for lack of terms, the call refuses with
  `E-HOLO-005` and says how many terms the cheapest skipped candidate needs,
  rather than returning a negative for a question it never asked — 60 primes
  give an honest `None`, 40 primes give a refusal. This is the
  `relation_confidence` discipline for sequences, and it is deliberately the
  same shape: `check_evidence=False` is the escape hatch, in the role
  `check_precision=False` plays on `guess_relation`.

  Exact throughout: Python `int` of any size and `fractions.Fraction`;
  a `float` term is refused, not rounded. `holds_for(more_terms)` re-checks
  exactly against data the fit never saw and `to_exprs(pool, n)` hands the
  coefficient polynomials back to the expression layer, so a guess can be
  compared with a `ZeilbergerCertificate` coefficient for coefficient. Pure
  Python (`alkahest.guess_holonomic`, `alkahest.GuessedRecurrence`), because the
  one mathematical step is `Matrix.nullspace`, which was already in the kernel
  and already exact — everything on top is composition, validation and evidence
  bookkeeping, which is the Python column of `CONTRIBUTING.md` § *Rust vs
  Python* line by line, and the part where being easy to audit matters more than
  being fast.

- **`zeilberger` now says whether its order is minimal, and `minimal=True`
  makes it so.** The certified order is usually the publishable part — the one
  novel result of the 2026-08-13 run (OEIS A359643) was interesting *precisely*
  because the certified order was 4 where OEIS recorded a guessed 5. But nothing
  in 3.9.0 established minimality, and the natural assumption that an ascending
  search gives it for free is **false for this search**: since the iterative
  deepening added earlier in this cycle, the `(order, degree)` grid is visited
  cheapest-estimated-cost-first (weight `3·(J−1) + d`), which is exactly what
  took Dixon, Franel and Apéry from timeout to sub-second. Cheapest-first is not
  order-ascending, so the plan can reach a cheap order-2 probe long before an
  expensive order-1 one, and a returned order 2 does **not** rule out order 1.

  `ZeilbergerCertificate.order_is_minimal` reports it, computed from the probes
  that actually happened rather than from the mode, so it cannot drift away from
  what the search did. `False` means **not established**, never "a lower order
  exists" — a lower-order relation that had been found would have been the one
  returned. It is `True` for free at order 1, and `True` whenever the
  cost-ordered plan happened to spend every lower order first, which it does at
  narrow `max_degree`.

  `zeilberger(..., minimal=True)` walks the grid order-major instead — every
  degree `0..max_degree` at order `J` refused before order `J+1` is tried — so a
  returned order really is the least one reachable within `max_degree`. Same
  bounds, same exact `Q(n)(k)` verification, same certificate; only what was
  ruled out differs. **The default is unchanged and stays fast**, deliberately:
  the price of minimality is the whole hopeless low-order sweep, and it is
  charged against `max_degree`, which is the bound minimality is claimed
  relative to. Measured, `max_order=4`, default → `minimal=True`: Franel
  0.23 s → 0.23 s at `max_degree=6` (the default was already minimal there),
  0.56 s at 8, **9.7 s at 16**; Apéry 0.08 s → 0.11 s at 6, 0.29 s at 8,
  **13.1 s at 16**. The default column is flat in `max_degree` and the
  `minimal=True` column is not, which is the whole trade in one line. The sweep
  grows like `3^d`, so the useful move
  is to claim minimality against the smallest `max_degree` you are willing to
  state rather than against the default. In Rust the same thing is
  `holonomic::zeilberger_search` with `OrderSearch::MinimalOrder`, returning a
  `ZeilbergerSearchReport`; `zeilberger()` keeps its signature and its
  cost-ordered behaviour exactly.

- **A certified recurrence now answers the next question: how fast does the
  sequence grow?** `alkahest.experimental.asymptotics_from_recurrence(rec, n,
  terms=…)` takes what `zeilberger` or `guess_holonomic` just produced — or a
  bare list of coefficient polynomials — and returns
  `RecurrenceAsymptotics`. Until now the asymptotics family
  (`asymptotic_expand`, `euler_maclaurin`, `coefficient_asymptotics`) and the
  holonomic subsystem did not compose at all, so every loop that certified a
  recurrence stopped one step short of the growth law the recurrence already
  determines.

  **The derived half and the fitted half are separate fields, because the
  constant is the part that is usually hard and is exactly the part a loop is
  tempted to overclaim.** Poincaré–Perron gives the growth rate `ρ` (a root of
  the characteristic polynomial `χ(t) = Σᵢ [n^D]pᵢ · tⁱ`) and the polynomial
  exponent `α = −χ₁(ρ)/(ρ·χ'(ρ))` in `u(n) ~ C·ρⁿ·n^α`; both are functions of
  the coefficient polynomials and nothing else, and both come out **exact** as
  `growth_rate_exact` / `polynomial_exponent_exact` when the root is rational.
  The connection constant `C` does *not* follow from the recurrence — it is
  determined by the initial conditions — so it is extrapolated numerically from
  the exact terms, exposed only as `connection_constant`, and carries
  `connection_constant_converged` and `connection_constant_drift` from a second,
  independent extrapolation over a smaller index range. `evidence()` returns the
  two halves under separate `derived` / `fitted` keys, and `report()` is the
  family's usual `AsymptoticReport`, whose `rigor` here is always
  `numerically_consistent` and whose hypotheses name the fitted constant as
  `assumed`. This is the discipline `euler_maclaurin` uses for the `γ` in
  `H_n ~ log n + γ + …`, applied to the same kind of quantity.

  Measured against sequences whose asymptotics are known independently: the
  fitted constant reproduces `1/√5` for Fibonacci to `1.8e-14` (the control —
  it is the one case where `C` is derivable), `1/√π` for the central binomial
  coefficients to `3.6e-11` and for Catalan to `8.4e-9`, `3√3/(2√π)` for
  Motzkin to `7.9e-8`, and `(1+√2)²/(2^{9/4}π^{3/2})` for Apéry to `5.5e-11`.
  For **OEIS A359643** — the one novel result of the 2026-08-13 run — the
  order-4 recurrence gives `ρ = 283/27` and `α = −1/2` exactly and fits
  `C = √(283/3)/(2^{7/2}√π)` to `1.7e-10`, i.e. the whole of the entry's
  `a(n) ~ 283^(n+1/2)/(2^(7/2)·√(πn)·3^(3n+1/2))`.

  **Poincaré–Perron's hypotheses are stated and checked, not assumed.** Each way
  they fail gets its own `verdict` and no growth rate at all, rather than one of
  the roots reported as though it had won: `equal_modulus_roots` (`u(n+2) =
  4u(n)` has roots `±2` and its solutions oscillate), `repeated_dominant_root`
  (`χ'(ρ) = 0`, so the exponent formula does not apply), and
  `degenerate_leading_coefficient` (`deg χ < J`, a root at infinity, outside the
  theorem). Root multiplicity is **exact** — it comes from the squarefree
  decomposition of `χ` over `ℚ`, not from clustering numeric roots, which
  matters because A359643's `χ = (t−1)³·(27t−283)` has a triple root that is not
  the dominant one and a tolerance-based test would refuse the case. A leading
  coefficient vanishing at finitely many `n` is a reported side condition
  (`singular_indices`), not a refusal. And because Poincaré's conclusion is only
  that `u(n+1)/u(n)` tends to *some* root, a sequence whose dominant component
  is zero — the constant solution of `u(n+2) = 3u(n+1) − 2u(n)`, say — is caught
  and reported as `follows_dominant_root == False` instead of being handed the
  generic solution's growth rate. The sequence is run forward in exact rational
  arithmetic for that reason: `f64` iteration is attracted to the dominant
  solution and would manufacture the component the check exists to look for.

  In Rust: `holonomic::asymptotics_from_recurrence`, with
  `CharacteristicAnalysis`, `ConnectionConstant` and `PerronVerdict`.

- **Validated-bounds coverage is queryable: `bounds_supported(expr)` and a
  `taylor_model` bit in `capabilities()["primitives"]`.** The only
  per-function coverage flag the agent contract exposed was `numeric_ball`,
  and it is not the flag that governs `bound_on_box` / `verified_integral` /
  `verified_no_roots` / `verified_sign`. Ball arithmetic is *pointwise*; a
  Taylor model needs a rule with a rigorous Lagrange remainder, and eleven
  primitives have the first without the second — `erf`, `erfc`, `bessel_j0`,
  `bessel_j1`, `digamma`, `lambert_w`, `acosh`, `asinh`, `atanh`, `floor`,
  `ceil`. So
  `numeric_ball` said `True` for `bessel_j0` and every bound over a box died
  on `E-VALIDATED-001`. The boundary was enforced correctly and could not be
  found ahead of time, which is how a planning loop loses a whole designed
  workload (Turán-type inequalities for Bessel functions, in the 2026-08-13
  autoresearch run) to a route it could have ruled out for free.

  `taylor_model` reports it per primitive. When the flag was added that was
  `True` for the elementary fragment (`exp`, `log`, `sqrt`, `sin`, `cos`,
  `tan`, `asin`, `acos`, `atan`, `sinh`, `cosh`, `tanh`, `abs`) and `False`
  for every special function; by the time 3.9.0 shipped the two rounds of
  Taylor-model rules above had moved ten of those names across, leaving only
  `floor` and `ceil` with ball arithmetic and no rule. The flag needed no edit
  for either round, which is the point of deriving it.
  `ak.bounds_supported(expr)` asks for a whole expression, without
  running the bound: it is truthy when nothing in the expression will be
  refused as unsupported, and carries `.blocker` (the evaluator's own
  description of the first construct it has no rule for) and `.functions`
  (every blocking function, so a substitution can be planned in one round
  rather than found one at a time).

  **Neither is a maintained list.** Both are derived by running the real
  Taylor evaluator on a probe expression and asking whether it refuses with
  `E-VALIDATED-001` — a second hand-written table is how `numeric_ball` came
  to be read as coverage in the first place, and would have been a worse
  outcome than no flag at all. `tests/test_taylor_model_coverage.py`
  re-derives the bit the only other way there is, by calling `bound_on_box`
  on every registered primitive, and fails if the two ever disagree.

  `numeric_ball` itself is *accurate* and stays as it is: those eleven
  primitives really did have ball arithmetic. It answers a different
  question, and now says so next to a flag that answers this one. A `True`
  from either means "not `E-VALIDATED-001`" — a covered function can still be
  refused on a particular box for a domain violation (`E-VALIDATED-003`) or a
  non-finite enclosure (`-004`), which no box-free predicate can rule out.

  This is deliberately *not* folded into `certifiable`, which asks whether an
  operation emits a **Lean** certificate and answers from the certificate
  ledger. A rigorous enclosure is not a Lean proof term and the validated
  subsystem has no ledger rows; one predicate returning `True` for two kinds
  of evidence would be a worse contract than two predicates.

  New in Rust: `alkahest_cas::{taylor_model_refusal, taylor_model_blockers,
  taylor_model_supports, taylor_model_supports_call}` and
  `Capabilities::TAYLOR_MODEL` (also a `taylor_model` column in
  `CoverageReport::to_markdown`). `capabilities()["contract_version"]` stays
  `3`: the row gained a key and lost none, which is the same additive rule
  the `__all__` freeze check applies.

- **Gröbner results can be read back — `GbPoly.to_expr`, iteration over a
  `GroebnerBasis`, and `expr_to_gbpoly`.** Everything that returned a basis
  returned a handle nobody could open. `GbPoly` exposed only `is_zero` and
  `n_vars`; `GroebnerBasis` exposed only its own constructors plus `reduce` and
  `contains`, and `reduce` took a `GbPoly` that no exported function could
  build — `expr_to_gbpoly`, named in `compute_raw`'s own docstring, was never
  registered on the module. So `rosenfeld_groebner(...).final_basis()`,
  `triangularize(...)`, `primary_decomposition(...)` and a parametric `solve`
  all handed back objects whose only readable property was how many generators
  they had. Differential elimination was write-only: the input–output equations
  it computes could not be looked at, which is the whole of structural
  identifiability.

  Now: `alkahest.expr_to_gbpoly(expr, vars)` converts in, `GbPoly.to_expr()`
  converts back out, and `GbPoly.terms()` gives `(exponent tuple, exact
  int/Fraction)` pairs. A `GroebnerBasis` is a sequence — `len()`, indexing,
  iteration — with `polynomials()`, `to_exprs()`, `variables()` and an `order`
  property. `reduce()` now accepts an `Expr` as well as a `GbPoly`, so the
  membership and reduction API is reachable from expressions alone.
  `GroebnerBasis.eliminate(vars)` is bound too — the mdbook and Sphinx pages
  had documented it for releases, but it existed only in Rust, so the
  implicitization example on the solving page could not run.

  The part that needed a real fix rather than an accessor is the **variable
  ordering**. A `GbPoly` stores exponent vectors, not names, so a basis without
  its variable list cannot be read at all — and `rosenfeld_groebner` discovered
  its jet variables internally (`t`, `x`, `dx/dt`, `ddx/dt/dt`, …) and threw
  them away. Every object that hands out a `GbPoly` now carries that list:
  `RosenfeldGroebnerResult.variables()`, `GroebnerBasis.variables()`,
  `RegularChain.variables()`, and for a parametric `solve` the solve variables
  *followed by the free parameters*, which is the order the exponent vectors
  were actually built in. Asking for an `Expr` with too few variables named
  raises `ValueError` rather than silently misreading exponent slots.

  New in Rust: `alkahest_cas::gbpoly_to_expr`, `GroebnerBasis::order()`,
  `MonomialOrder::as_str()`, `solver::collect_parameters`, and
  `rosenfeld_groebner_ranked` / `dae_index_reduce_ranked`, which return the
  `DifferentialRanking` alongside the result (the existing entry points are
  unchanged wrappers, so no struct gained a field).

- **`DAE` can be read: `equations()`, `variables()`, `derivatives()`,
  `time_var`, `index`.** It previously exposed `n_equations` and `n_variables`
  and nothing else, so a prolonged system that reported six variables for a
  two-variable input gave no way to find out what any of them were.
  `pantelides` sets `index` on the DAE it returns — the number of
  differentiation rounds — and the equations it appended, plus the higher jets
  (`ddx/dt/dt`, …) they introduced, are now visible in `equations()` and
  `derivatives()`.
- **`UniPoly.leading_coeff`** — the leading (highest-degree) coefficient, `0`
  for the zero polynomial so it pairs with `degree == -1`. A **property**, per
  the accessor convention: it is a single FLINT coefficient read. It is also
  *exact*, returned as a Python `int` of any size, which `coefficients()` is
  not — that one is `i64` and truncates silently, so `3x² + 1` scaled by `2¹⁰⁰`
  reports a leading coefficient of `1` through the list and the true value
  through this accessor. Documented in `representations.md`, which had been
  showing a `leading_coeff()` *method* that never existed.

- **Gröbner bases over the coefficient field `Q(params)`: `GroebnerBasis.compute(polys, vars,
  params=[...])`, `experimental.ParametricGroebnerBasis` / `ParametricGbPoly`**
  (M9). Eliminating states from an ODE model's jet equations needs the rate
  constants to *not* enter the monomial order — computed over `Q[states, Y,
  params]` they are ordinary ring variables and generate S-pairs like any
  other, which is exactly the growth the elimination does not need. With
  `params=[...]` the same Buchberger engine (identical Gebauer–Möller pair
  management from `poly::groebner::pairs`, shared with the ℚ engine so a
  specialisation keeps every leading monomial and the whole pair schedule)
  runs over `Q(params)[vars]` instead: the parameters live in the
  coefficients as elements of `QParam`, a canonical, reduced fraction of
  sparse `ParamPoly`s (FLINT's `fmpz_mpoly_gcd` — a Hensel/Zippel hybrid, not
  a hand-rolled Euclidean gcd, which is exactly the swelling `holonomic::qfield`
  exists to avoid one variable further in) rather than ring monomials.

  Measured on a catenary compartmental model (linear ODE chain, output the
  first compartment, `n+1` derivatives eliminating `n` states down to the
  input–output relation): at `n = 4` states / 7 rate constants, the
  parametric route computes in 0.27s against 4.2s direct (both `Lex`,
  `--release`) — roughly 15× — and returns 5 total basis generators against
  25; at `n = 5` states / 9 rate constants the parametric route finishes in
  6.9s while the direct `Q[states, Y, params]` computation had not finished
  after 240s (>34× and counting). Numbers are wall-clock on one machine, not
  a guaranteed ratio — the point is the qualitative shape (S-pairs among the
  parameters are the cost the direct route pays and the parametric route
  never generates), not the specific multiplier.

  **The result is generic, and says so.** A leading coefficient in
  `Q(params)` can be a non-zero rational function of the parameters and still
  vanish at a particular parameter point, and there the basis the algorithm
  built is not the basis the same algorithm would have built over ℚ at that
  point. Every such assumption is logged as it happens — an inversion
  contributes its numerator and its denominator, an input coefficient
  contributes its denominator — and `conditions()` reports the union,
  factored into irreducible, primitive hypersurfaces so "wrong somewhere on
  this degree-12 surface" reads as a list of conditions rather than one
  opaque polynomial. `specialize(values)` substitutes and refuses with
  `ParamGroebnerError` (`E-PARAMGB-004`) on the locus rather than returning
  something that is not a basis; `is_regular_at` / `vanishing_conditions`
  check first. The set is sufficient, not necessary by construction — on the
  worked linear system `{a·x − y, x + y − 1}`, `a = -1` is a real
  disagreement (the direct basis over ℚ there is the unit ideal, not the
  2-generator triangular basis the generic formula predicts), while `a = 0`
  is flagged (the algorithm inverts `a` to make `a·x − y` monic) but the
  direct computation at `a = 0` agrees with the `a → 0` limit of the generic
  answer exactly — a refusal, not a wrong answer, on the conservative side of
  the report.

  Reads back the same way `GbPoly` does: `ParametricGbPoly.to_expr` /
  `.terms()`, `ParametricGroebnerBasis.to_exprs()`, `.conditions()` as
  `Expr`, and `.specialize(...)` returns an ordinary `GroebnerBasis` whose
  generators are `GbPoly` — the same read path issue #11 was about, so
  nothing here is write-only. `eliminate` has the same `Lex`-with-eliminated-
  variables-first contract as `GroebnerBasis.eliminate`, and refuses to
  eliminate a coefficient-field parameter (there is nothing to eliminate — it
  was never a ring variable) rather than silently ignoring the request.
  Errors: `E-PARAMGB-001` no generators, `E-PARAMGB-002` generators disagree
  on the variable/parameter shape, `E-PARAMGB-003` wrong specialisation
  arity, `E-PARAMGB-004` degenerate point (a result, not a malfunction — see
  above). New: `alkahest.experimental.ParametricGbPoly`,
  `ParametricGroebnerBasis`, `ParamGroebnerError`. Experimental; requires
  `--features groebner`. Tests: Rust `poly::groebner::parametric` and
  `poly::groebner::paramfield` (19 unit tests), Python
  `tests/test_parametric_groebner.py`, including a
  structural-identifiability worked example (two-compartment linear ODE
  model, states eliminated with rate constants in `Q(params)`, the recovered
  input–output relation checked against the model's characteristic
  polynomial `y'' − tr(M)·y' + det(M)·y = 0` at several parameter points).

- **Novelty filtering against OEIS: `experimental.novelty`** (M11). A search
  loop over this library can rediscover a known identity within the hour, and
  nothing before this told the difference between "produced 400 certified
  recurrences" and "produced three that nobody had". `RecurrenceClaim` puts a
  P-recursive relation into normal form — rescaling, sign flips, index shifts,
  a different clearing of denominators and a common polynomial factor are all
  quotiented out, so `(n+1)·u(n+1) − (4n+2)·u(n) = 0` and the same relation
  scaled by −2 and stated about `u(n+7)` hash equal via `claim_hash`, while
  genuinely different recurrences do not collide. `check_novelty(claim,
  sources, terms=…)` checks a claim against one or more sources — `OeisCache`
  offline (file-backed, the committed test fixture format) or `OeisWeb` when
  explicitly opted into (never constructed by default, serves from cache
  first, rate-limited, degrades to `unavailable` rather than raising when the
  network is unreachable) — and returns a `NoveltyVerdict`.

  **`NoveltyVerdict.found` is three-valued**, in the manner of
  `relation_confidence`'s tri-state `credible` and `GuessedRecurrence.confirmed`:
  `True` a source states the claim, `False` the sources searched do not state
  it (not "novel" — "not found in the one place looked"), `None` no source
  could answer. There is no `novel` attribute anywhere in the module, and
  `bool(verdict)` raises rather than reading `True`, because `if
  check_novelty(...):` is the exact sentence this module exists to prevent.
  `NoveltyVerdict.report()` carries the scope of the search — entries
  examined, statements compared, statements a parser could not use — so a
  negative's coverage is visible next to it. `RecurrenceClaim.from_text`
  parses OEIS's own prose formula lines by recursive descent over
  `+ - * / ^ ( )`, `n` and `a(n±k)`, refusing (returning `None`, never
  guessing) anything it does not model — a sum, a generating function, a
  reference to another sequence, an inhomogeneous relation — and every parsed
  line is re-checked against the entry's own data before it can produce a
  match, since a formula line is prose from a third party and the parser is
  the weakest link in the chain. No test in the repository requires the
  network: the offline path runs against `tests/data/oeis_novelty_fixture.json`,
  a cache recorded once from oeis.org (© The OEIS Foundation Inc., CC
  BY-NC-SA 4.0) and committed, exercising the four sequences this project
  already certifies recurrences for (Apéry, Motzkin, Catalan, central
  binomial) plus the session's own novel result (A359643, which OEIS records
  only as an unproved conjecture — the distinction `hedged` exists to keep
  separate from a proof).

- **`sos_decompose` searches the general PSD Gram cone and Reznick
  multipliers, not just diagonal dominance** (M10). `sos_decompose` already
  covered the diagonally dominant subcone (`gram::dsos_search`) — fast, but a
  strict subset of SOS, so it refused things that genuinely are SOS just not
  DSOS. It now falls back, when DSOS fails, to searching the *entire* PSD
  Gram cone (`real::sos::psd::psd_search`) over the same monomial basis, and
  — when even that fails on `p` itself — to a Positivstellensatz-lite
  multiplier search: trying `(x_1²+…+x_n²)^N·p` for `N = 1..4`
  (`MAX_MULTIPLIER_POWER`) and searching the PSD Gram cone of the product, up
  to a monomial-count budget (`MAX_MULTIPLIER_BASIS_LEN`). This is the
  standard route past DSOS's and even plain-SOS's incompleteness: some
  positive-definite forms are not SOS at all (Hilbert 1888), but Reznick's
  theorem guarantees `(Σxᵢ²)^N·p` is SOS for *some* `N` — the search just
  does not know `N` in advance and is honest when it runs out of budget
  before finding it (`multiplier_search_reports_undecided_not_not_sos_when_out_of_budget`):
  `SosError::NoCertificate` (`E-SOS-002`), never a claim that no certificate
  exists or that `p` is not SOS.

  The PSD Gram search underneath (`real::sos::psd`, `real::sos::sdp`,
  `real::sos::linalg` — an exact rational affine-system solver that reports
  free parameters on underdetermined systems, a Jacobi eigendecomposition,
  and a PSD-cone projection) is a floating-point *suggestion* mechanism only:
  it proposes a Gram matrix numerically, rounds it to nearby rationals, and
  the rounded result is re-expanded and compared against the target with
  exact rational arithmetic before anything is returned — a `Some` here is
  always sound regardless of what the numeric search actually converged to,
  the same discipline the rest of this module already applies. The search
  itself anneals a shrinking sequence of eigenvalue floors with several
  random restarts (`psd::FLOOR_SCHEDULE`, `psd::multistart_anneal`) rather
  than a single fixed-floor pass, specifically because the certificates this
  feature exists for are frequently *tight* — the witnessing Gram matrix is
  PSD but singular, sitting exactly on the boundary of the PSD cone rather
  than its interior, which a plain fixed-floor search reliably stalls short
  of.

  **Motzkin and Robinson now both certify — the gap that motivated this
  feature is closed, though not unconditionally.** The first version of this
  search (annealed alternating projection with several random restarts)
  reliably fell short of both classical textbook examples: a diagnostic
  trajectory (`psd::diag::diag_step1_step2_trajectory_and_family_sanity`)
  showed it converging *monotonically* toward Motzkin's boundary certificate
  (minimum eigenvalue running from roughly `−1.6` to roughly `−0.0018` as the
  floor annealed to `0`) without ever closing the last, asymptotically slow
  stretch to exactly `0` — the textbook signature of alternating projection
  stalling at a *tangential* (non-transversal) set intersection, which is
  exactly what a *singular* witnessing Gram matrix (sitting on the PSD cone's
  boundary rather than its interior) produces. The search now also tries
  Douglas–Rachford splitting with over-relaxation
  (`sdp::Family::douglas_rachford_from`) and a facial-reduction step
  (`psd::facial_reduction_search`) — both are standard escapes for exactly
  this stall — and with them, both `(x²+y²)·Motzkin(x,y)` (the affine,
  2-variable case, found via the full `sos_decompose` multiplier search, not
  just a hand-fed pre-multiplied target) and `(x²+y²+z²)·Robinson(x,y,z)`
  (via `psd_search` directly) are found and exactly re-verified —
  `real::sos::tests::motzkin_certifies_via_a_reznick_multiplier` and
  `psd::tests::psd_search_certifies_robinsons_form_with_a_reznick_multiplier`
  check the identities by hand, independent of the search that proposed them.

  > **RETRACTED 2026-08-20 — the premise of the block below is false.** It
  > claims the homogeneous ternary Motzkin form needs multiplier power
  > `N = 2` and that `N = 1` "is not classically expected to work … at all".
  > `(x²+y²+z²)·(x⁴y²+x²y⁴−3x²y²z²+z⁶)` **is** a sum of squares:
  >
  > ```text
  > = (½x³y+xy³−3⁄2xyz²)² + ¾(x³y−xyz²)² + (xy²z−xz³)² + (x²yz−yz³)² + (x²y²−z⁴)²
  > ```
  >
  > which is exactly why Motzkin is the standard example of a PSD non-SOS
  > form that becomes SOS after one factor of `Σxᵢ²`. The measurements below
  > are real; the diagnosis attached to them was not, and the round of
  > engineering they motivated was aimed at a problem that does not exist.
  > The real defect was a missing half-Newton-polytope reduction — see the
  > Unreleased entry. The test cited below asserted the wrong mathematics and
  > passed; it has been replaced by its contrapositive,
  > `psd::tests::psd_search_certifies_homogeneous_motzkin_times_sum_of_squares_at_n1`.
  > Kept here, struck through in spirit, because a retraction that deletes
  > the claim leaves nothing to warn the next reader off re-deriving it.

  **What's still open, now attempted to closure and precisely quantified
  (2026-08-17, round 3):** the homogeneous 3-variable form of Motzkin,
  `(x²+y²+z²)²·(x⁴y²+x²y⁴−3x²y²z²+z⁶)` — multiplier power `N = 2`, not `N = 1`
  (round 2 had already narrowed the target to this specific case and power;
  `N = 1` is not classically expected to work for this *homogeneous ternary*
  form at all, unlike the affine 2-variable case) — still is not found
  (`psd::tests::psd_search_does_not_yet_reach_homogeneous_motzkin_times_sum_of_squares`),
  despite a real attempt rather than a budget skip. Three approaches were
  tried:

  1. **Deep Douglas–Rachford on the raw 165-free-parameter family:** escalating
     from 15,000 to 615,000 cumulative iterations moved the minimum eigenvalue
     from `≈ −1.9·10⁻⁶` to only `≈ −1.7·10⁻⁷` — real progress, but clearly
     *sublinear*, not the finite-step convergence a transversal intersection
     would show.
  2. **Symmetry reduction** (new: `psd::symmetry_reduced_search`,
     `psd::detect_polynomial_symmetry_group`) — added specifically because of
     this case. `q`'s own signed-permutation symmetry (every exponent is even,
     so all eight sign patterns fix it; swapping `x, y` also fixes it — order
     16) restricts the 165-parameter family to a **26**-parameter symmetric
     slice, by construction still reproducing `q` exactly (a `G`-average of the
     original family). Deep DR on the smaller family converges *faster in wall
     time* (roughly 30× per iteration) but at essentially the **same iteration
     count** it does not reach a meaningfully different minimum eigenvalue
     (`≈ −2.4·10⁻⁸` at 2,000,000 iterations) — the bottleneck is the
     intersection's geometry, not raw parameter count.
  3. **Exact algebraic zero-vector restriction**, going further than either
     prior round: Motzkin's zero at `(1,1,1)` forces `Q·z(1,1,1) = 0` for any
     PSD witnessing `Q` (`z(1,1,1)` is literally the all-ones vector on this
     degree-5 basis — no rounding, no numerics). Imposing that exactly on the
     symmetric family collapses it again to **16** parameters. An additional
     tangent-direction candidate (the exact gradient of the basis vector at
     `(1,1,1)`) was also tried and found *inconsistent* with the family —
     confirming the corank contributed by this zero really is 1, not a missed
     higher-corank guess. Deep DR on this 16-parameter family still does not
     close it: 6,000,000 iterations reach only `≈ −1.4·10⁻⁸`, and rational
     rounding fails even with denominators tested up to roughly `10⁹`.

  All three lines of evidence agree: this is now a genuine, quantified
  numerical-hardness finding (an unusually slowly-converging tangential
  intersection), not an under-tuned budget or an unexplored structural avenue.
  *(2026-08-20: the measurements hold; the conclusion does not. The three
  approaches were all applied to `N = 2`, which was never the right power,
  and the tangential-intersection diagnosis does not explain the `N = 1`
  refusal either — the cyclic AM-GM sextic has the identical geometry and
  certifies on the unreduced family. See the retraction above.)*
  `symmetry_reduced_search` ships anyway as a real, general capability — it is
  wired into `psd_search` as a further fallback (only once the direct search
  and facial reduction have both already failed, so it adds no cost to any
  case those already close) and will help *other* targets whose Gram family
  happens to have exploitable symmetry, even though it did not close this one.
  So a boundary-only certificate is still not guaranteed to be found in
  general; `E-SOS-002` still means "not found within this search", never "not
  SOS" or "not non-negative".

  Everything reachable today is exact end to end: `verify()` re-expands
  every returned certificate with exact rational arithmetic, `to_lean()`
  emits a sorry-free Lean sketch, and `PositivityCertificate.multiplier()` is
  populated exactly when the certificate needed one (`None` for a direct SOS
  decomposition — a method rather than a field, since adding a field to this
  already fully-public, exhaustively-constructible struct is a semver break
  regardless of the field's own visibility; see the method's own doc comment).
  No new public API surface — `sos_decompose` and `PositivityCertificate` are
  unchanged in shape; this is entirely a strengthening of what the existing
  search covers before it refuses.

### Performance

- **`zeilberger`'s exact `Q(n)(k)` post-processing no longer swells its own
  coefficients.** With the search fixed (below), what was left was entirely
  after it: on `Σ_k C(n,k)³` the search reached `(order 2, degree 3)` in 0.22 s
  and the run then spent ~29 s normalising the certificate and re-verifying it.
  The cause was `PolyK::gcd` — a textbook Euclidean remainder sequence over the
  *field* `Q(n)`, whose coefficients are rational functions in `n`: every
  division step adds numerator and denominator degrees and no step ever removes
  content, the classic intermediate-expression-swell blowup, and
  `RatK::normalize` ran it on every normalisation. The gcd now leaves the field
  and runs **Brown's subresultant PRS in `Z[n][k]`** (Collins 1967, Brown 1971;
  Knuth TAOCP 2 § 4.6.1), with both cofactors divided out in the same integral
  domain, and `Q[n]` gcds (`rn_mul` / `rn_add` / `rn_inv`, which cancel
  crosswise now rather than reducing the full cross-multiplied product) go
  through the same subresultant sequence over `Z[n]`. At the shipped defaults,
  measured before and after on one machine: `Σ (−1)^k C(n,k)³` **1.6 s →
  0.11 s** (15×), `Σ_k C(n,k)³` **56 s → 0.07 s** (800×),
  `Σ_k C(n,k)²C(n+k,k)²` **16.5 s → 0.05 s** (330×, and still Apéry's
  recurrence coefficient for coefficient). Two OEIS targets that timed out past 300 s at certificate
  degree ≥ 3 are now decided: **A357510** `Σ k·C(n,k)²·C(n+k,k)²` and
  **A357512** `Σ k⁵·C(n,k)²·C(n+k,k)²` both yield a verified order-3 recurrence
  in under a second. This is a change of algorithm, not of contract: a monic
  gcd is unique, so every certificate is the same one as before, and every
  certificate is still checked as an exact `Q(n)(k)` identity before it is
  returned — nothing here is probabilistic and no verification was weakened.
- **`zeilberger`'s `max_order` / `max_degree` are now upper bounds instead of
  starting points.** The search used to sweep certificate degrees
  `d = 0..=max_degree` at order 1 before ever trying order 2, and a single
  degree probe gets ~3× more expensive per degree step (measured on
  `Σ (−1)^k C(n,k)³`: 0.7 ms at `d = 0`, 0.6 s at `d = 7`, 84 s at `d = 12`).
  Every order ≥ 2 identity — Dixon, Franel, Apéry — therefore ran for minutes
  or never at the shipped defaults while being seconds away at `max_degree=4`,
  i.e. **raising the bound made easy inputs slower rather than admitting harder
  ones**. The `(order, degree)` grid is now visited by iterative deepening,
  cheapest estimated probe first (one extra order is priced at three extra
  degrees, which is what the measurements say), and the first *verified*
  relation is returned. `Σ (−1)^k C(n,k)³` at the defaults goes from >400 s
  (killed) to **0.67 s**; `Σ_k C(n,k)³` from >400 s (killed) to ~31 s. Nothing
  is skipped — the plan still visits every pair inside the bounds, so an
  exhausted search costs what it always did — and verification is unchanged: a
  candidate that fails the exact `Q(n)(k)` check is still discarded, never
  returned.

### Testing

- The deterministic silent-error gate grew from **213 to 241 scored cases**
  (`tests/silent_errors/`), still at **0 silent errors**. The new cases cover the
  PSLQ precision verdict as a *word* rather than a truthy value, so an `unknown`
  verdict cannot silently collapse into a pass.
- **`test_run_with_wall_fallback_bounds_a_cooperative_callee` no longer fails
  because the box is busy.** Its bound read `elapsed_ms < 20 * 300` against a
  call that measurably costs 2.7–5.3 s of work when it is behaving — a 13%
  margin — so it went red repeatedly during saturated parallel runs and always
  passed in isolation, which is the pattern that teaches people to ignore red.
  The bound is now on **process CPU time**, which tracks the work the callee
  actually did rather than the time the harness spent waiting for it. Wall time
  here is `wall_ms` — a real-time timer, which does not stretch — plus the join
  of a still-running worker, and only that second term was being measured
  against load. Idle vs. 24 spinners on 12 cores: wall 5.3 s → 24.9 s (4× over
  the old bound, a guaranteed failure), CPU 5.3 s → 8.8 s against a 60 s
  ceiling. The
  property is unchanged and still enforced from both ends — a callee that stops
  seeing the budget burns CPU without limit and trips the assertion, and one
  that stops coming back at all trips the `timeout(120)` marker — plus the test
  now also pins that the call ended on the fallback's own join rather than on
  some other check that raises the same code.

## 3.8.0 — 2026-08-12

### Silent errors fixed — do results you already computed need rechecking?

A *silent error* is a confident, plausible, mathematically wrong answer with no
exception, no `NaN` and no verification flag. Eleven were found and fixed this
release. **Eight of them shipped in 3.7 or earlier**, so if you have results
from an affected call, re-run them. The other three were in code added during
this release cycle and never reached a published wheel.

| Affected call | Wrong answer it gave | First shipped in | Recheck? |
|---|---|---|---|
| `decide(Forall(x, φ))` where the counterexample is a rational root whose denominator is **not a power of two** | `True` for a **false** universal theorem, e.g. `∀x. (3x+2)² > 0` (false at `x = −2/3`) | ≤ 3.7 | **Yes** — any `decide` verdict |
| `decide(Exists(x, φ))` with an `=` atom | `(True, witness)` where the witness does **not** satisfy the sentence, e.g. `∃x. 3x−2 = 0 → x = 1/2` | ≤ 3.7 | **Yes** — any cited witness |
| `Matrix.nullspace()` on a 2×2 with a symbolic determinant | A confident wrong kernel basis; `[[x,0],[0,1]]` returned `(0, x)`, for which `M·v ≠ 0` | 3.7 | **Yes** — verify `M·v = 0` numerically |
| `simplify` / `simplify_egraph` on a product containing `0⁻¹` | `1`, or `0`, depending on the engine — for an expression with no value at all. Reachable from `diff(2/(x − x), x)` | ≤ 3.7 | Yes, if any input could reduce to `0⁻¹` |
| `decide` on a two-variable sentence true only at an irrational point | `False` for a satisfiable `∃x∃y`, and `True` for its false `∀x∀y` dual | this cycle (2-var `decide` is new) | No published release affected |
| `batch_map(..., parallel=True)` under `context(budget=…)` | Ran **unbudgeted**, so candidates a sequential sweep reported as `E-BUDGET-001` came back as `E-INT-001` — a *mathematical* verdict | this cycle (batch APIs are new) | No published release affected |
| `product_definite` on a term with any non-integer coefficient | Off by `c^(hi−lo+1)`: `Π_{k=1}^{5} ½` returned `1` instead of `1/32`, `Π (2k−1)/(2k)` at `n = 6` returned `14.4375` instead of `0.2255859375` | ≤ 3.7 | **Yes** — any `product_definite` / `product_indefinite` result |
| `sum_definite` where the summand has a pole strictly *between* the bounds | A clean finite number for a sum with an undefined term: `Σ_{k=1}^{10} 1/((k−3)(k−2))` returned `−5/8` | ≤ 3.7 | **Yes** — any `sum_definite` over a range containing a denominator root |
| `euler_maclaurin` when `corrections` is too small for the summand | A fabricated additive constant — the missing term frozen at the fitting point. `Σ k⁹` at the default `corrections = 2` acquired `34359738368 = 512⁴/2` in a Faulhaber polynomial whose constant term is `0` | this cycle (Euler–Maclaurin is new) | No published release affected |
| `rsolve` on a **forward-shift** spelling with a non-zero right-hand side | The solution of a *different* equation: `f(n+1) − f(n) = n²` with `f(0) = 0` returned `Σ_{j=1}^{n} j²` instead of `Σ_{j=0}^{n−1} j²` | ≤ 3.7 | **Yes** — any `rsolve` written with `f(n+i)`, `i > 0`, and an inhomogeneous term |
| `rsolve` / `solve_linear_recurrence_homogeneous` on an order-2 recurrence with a **repeated** characteristic root | `C₀·rⁿ + C₁·rⁿ` — a one-parameter family presented as the general solution of a second-order equation, losing the `n·rⁿ` branch | ≤ 3.7 | **Yes** — check the discriminant of `r² + b r + c` |

Also fixed, and not a silent error but worse for an unattended loop: a Rust
panic escaped `interval_eval` as `pyo3_runtime.PanicException`, which inherits
from `BaseException` and therefore slips past `except Exception`. Shipped in
3.7 — a loop that survived everything else died on `x^(3/2)` over a negative
ball.

The deterministic silent-error gate (`tests/silent_errors/`, Tier-1 CI) now
scores **0 silent errors out of 213 scored cases** across evaluation,
integration, limits, linear algebra, number theory, real QE, series,
simplification, solving, and sums/products. Every trap added this cycle was
re-run against a build with the fix reverted and confirmed to score
`silent_error` there, and every trap is paired with a **control** — its nearest
convergent neighbour — so a subsystem cannot pass the gate by refusing
everything. That is a statement about the corpus, not a guarantee about the
library.

### Behaviour changes to plan for

Fixing a silent error means some calls that used to return now refuse. Every one
of these is a call whose previous answer was not justified:

- **`decide` raises `CadError` (`E-CAD-001`) where it used to answer**, whenever
  the formula has a non-strict atom (`=`, `≠`, `≤`, `≥`) and a boundary root has
  not been shown rational. This includes mixed-alternation sentences that route
  through De Morgan — `∀x∃y. p > 0` becomes `¬∃x∀y. p ≤ 0`, and the negation
  makes a strict body non-strict. `decide` is **not** a complete decision
  procedure in this implementation; treat `E-CAD-001` as *undecided*, never as
  *false*.
- **`rank`, `rref`, `nullspace`, `eigenvects`, `jordan_form` raise
  `E-LINALG-010`, and `inverse` raises the new `E-MAT-004`**, when an entry's or
  the determinant's vanishing can be decided neither way. Previously "could not
  prove non-zero" was silently read as "zero".
- **`simplify` leaves `0 · 0⁻¹` unevaluated** instead of returning `1` (or `0`).
  A result containing `(0 * 0^-1)` is Alkahest declining to give an
  indeterminate form a value, not a simplifier failure.
- **`sum_definite` raises `SumError` (`E-SUM-003`) when the summand is undefined
  at an integer inside `[lo, hi]`**, not only when the pole lands on `lo` or
  `hi+1`. The refusal names the offending index. Sums whose poles lie outside
  the range are unaffected: `Σ_{k=4}^{10} 1/((k−3)(k−2))` still returns `7/8`.
- **`euler_maclaurin` may return a shorter expansion, with no additive
  constant.** The constant is now fitted at a point outside the gate's check
  points and re-fitted at a second one; if the two disagree it is not a constant
  and none is claimed. The report says which way that went in `derivation`, and
  the `"fitted numerically"` hypothesis is only listed when a fitted constant is
  actually part of the answer. Genuine constants (`γ`, `ζ(2)`, `½log 2π`, …) are
  unaffected — they agree across fitting points to 13+ digits.
- **`product_definite(term, k, lo, hi)` with `lo > hi` returns `1` even for a
  zero term.** The empty product takes no factors; it previously returned `0`
  for `Π_{k=1}^{0} 0` while returning `1` for `Π_{k=1}^{0} k`.
- **`capabilities()["contract_version"]` is `3`, and `features` lost two keys:
  `groebner_cuda` and `numpy`.** Indexing either now raises `KeyError`; use
  `features.get(name, False)` if you need to span versions. Both were removed
  rather than wired up because neither was *falsifiable* — no observation a
  Python caller could make distinguished `True` from `False`:
  - `groebner_cuda` reported that the CUDA Macaulay-matrix kernel had been
    compiled in. The string `groebner_cuda` occurred exactly once anywhere in
    `alkahest-py` — the capability line itself. There was no binding, no
    `*gpu*` name in the public or the private module, and `GroebnerBasis`
    exposes only CPU methods. The kernel is unchanged and still reachable from
    Rust as `alkahest_cas::poly::groebner::compute_groebner_basis_gpu`; if
    dispatch ever prefers it, the binding lands first and a bit follows it.
  - `numpy` mapped to a Cargo feature gating the `numpy` crate, which
    `alkahest-py` never used an item from. The feature and the dependency are
    both gone. `ak.numpy_eval` and `ak.numpy_eval_par` are unaffected — they go
    through the buffer protocol and always worked with the bit `False`, which
    is its value on every wheel ever published.

  An unreachable `True` makes a caller trust something it should not, which is
  the same class of defect as a silent wrong answer; a bit that correlates with
  nothing is better removed than left to be misread.
  `tests/test_agent_contract.py::test_every_advertised_feature_has_an_entry_point`
  now walks `features` and fails on any key without a named, reachable entry
  point, so the next one cannot ship.
- **Rust, `--features groebner-cuda`: `compute_groebner_basis_gpu` and
  `reduce_batch` return `(polys, GpuBackendReport)` instead of `polys`.** Both
  fall back to CPU row reduction — when `device_id` is `None`, and when the
  driver fails — and the basis is identical either way, so a caller previously
  had no way to tell a GPU run from a CPU one. `GpuBackendReport::ran_on_gpu()`
  is true only when at least one mod-p reduction ran on a device and none fell
  back; `reductions_on_gpu`, `reductions_on_cpu` and `first_gpu_error` carry
  the detail. A compile error on upgrade is the intended failure mode for code
  that was recording these results as GPU results. Nothing at the Python
  surface changes: the feature has no binding.
- **`residue(f, z, point)` refuses a non-constant `point` with
  `AlkahestError` / `E-RESIDUE-005`** instead of leaking
  `AttributeError: 'Expr' object has no attribute 'numerator'` from the
  argument parser. `AttributeError` is not an `AlkahestError`, so
  `except ak.AlkahestError` missed it entirely. The existing `E-RESIDUE-001..4`
  refusals are now `AlkahestError`s carrying `.code` and `.remediation` too,
  rather than bare `ValueError`s with the code glued into the message;
  `AlkahestError` subclasses `ValueError`, so `except ValueError` still works.
- **`series` refuses instead of running forever, with `SeriesError` /
  `E-SERIES-003`.** `series(sqrt(t**-2 + t**-1), t, 0, 32)` never returned:
  coefficients are formed by repeated differentiation without re-simplifying, so
  a nested radical's derivatives grow by a constant factor per coefficient and
  the cost doubles per order. It now honours an active `Budget` (raising
  `BudgetExceededError`) and, with none, an internal work ceiling. It never
  returns a *shorter* series: `O(h^order)` on fewer coefficients than were asked
  for is a false statement about the remainder, which is worse than the refusal.
  Ordinary expansions are unaffected — the heaviest in the suites intern a few
  thousand nodes against a ceiling of 50 000.
- **`simplify_expanded` records a derivation step when its expansion bound stops
  it** (`expand_pow_limit_reached`, a no-op step naming the power it declined),
  and the bound itself is now a budget on the number of distributed products
  rather than a flat exponent cap. `(x+y)**6` and `(x+y+1)**7` now expand where
  the exponent-only cap refused them while permitting a twenty-term sum to the
  fourth power; anything above the budget comes back unexpanded *and says so*
  instead of looking like an expression that was already expanded.

### Known limits — documented, not fixed

These are properties of the design as it stands. They are called out here
because 3.8 is aimed at long unattended loops, and each of them is a way such a
loop fails.

- **`ExprPool` never reclaims.** The arena is append-only: no `clear`, no
  refcount, no GC, and the storage cannot shrink. The only way to free interned
  nodes is to **drop the whole pool** — and every `Expr`, `Matrix`, `Series` and
  `DerivedResult` holds a *strong* reference to its pool, so retaining one
  interesting result retains everything. Growth on a shared pool is linear and
  unbounded (~200 bytes/node; measured ~2 KB per `integrate` call over 20 000
  calls, 0 B/call with a fresh pool per iteration) while per-call latency stays
  **flat**, so the failure mode is a clean OOM with no slowdown to warn you
  first. `ExprPool` also exposes no `__len__` or `stats()`, so the growth is not
  observable from Python. The supported pattern is **one pool per problem**,
  documented in [`budgets.md`](docs/mdbook/src/budgets.md#exprpool-never-reclaims).
- **`run_with_wall_fallback` does not bound wall time for an uncooperative
  callee.** It joins its worker before the exception propagates, so it returns
  when the callee returns: `run_with_wall_fallback(time.sleep, 3.0,
  budget=Budget(wall_ms=50))` raises `E-BUDGET-001` after 3000 ms, and the
  message reports the real elapsed time so this shows up in a log rather than
  being inferred later. Python cannot kill a thread, and abandoning one would
  leak a live thread that still allocates into the pool and can only be stopped
  through the process-wide cancel flag. Only an **OS-level bound** (subprocess,
  process watchdog) is a hard deadline.
- **`wall_ms` granularity is one primitive operation, and FLINT calls cannot be
  interrupted.** After the checkpoint work above the overshoot is a small
  additive term (1.0–1.2×), but past a certain degree a single operation is a
  FLINT factorisation or resultant — one foreign-function call, ~2 s on a
  degree-62 integrand, which no cooperative mechanism can stop part-way.
- **`Matrix.eigenvals()` grows the pool on identical input** (~1.9 KB/call,
  measured over 20 000 calls on the same 2×2 integer matrix): it interns a fresh
  `__eigen_lambda_N` gensym per call. Every other Python-facing entry point
  measured is flat on repeated input. Cache eigenvalue results.
- **`Matrix.eigenvals()` can emit casus-irreducibilis cube roots** — correct
  under Alkahest's real cube-root convention (and honestly refused by
  `eval_expr` with `E-EVAL-009`, with `interval_eval` returning an unbounded
  ball) but evaluated on the **principal** branch by SymPy, NumPy and most other
  tools, which return a confident number that is not an eigenvalue. 14 of 720
  random integer matrices produced one. An honest refusal here becomes somebody
  else's silent error the moment the expression crosses the boundary, so
  evaluate inside Alkahest before exporting, or export a verified numeric
  enclosure instead. See [`interop.md`](docs/mdbook/src/interop.md).
- **The LLVM JIT leaks an LLVM `Context` per compile** (`Box::leak`, on the
  error paths as well as the success path). Feature-gated behind `jit`, so
  default PyPI wheels (Cranelift) are unaffected; do not compile in a loop under
  a `+jit` / `+full` wheel.
- **No sanitizer covers any Python-facing path.** The PR-gating ASan job runs
  with `detect_leaks=0`, the nightly LSan shard cannot reach a `cdylib` with no
  `#[test]` functions, and `pytest` is never run under a sanitizer. The
  behavioural substitute is the fresh-pool sweep described in
  [`TESTING.md`](TESTING.md#3-memory-safety--sanitizers).
- **There is no `cuda_device_count()`.** `CudaCompiledFn.call_batch_on(ordinal,
  …)` selects a device, but the valid range can only be discovered by trying an
  ordinal and catching `CudaError` (`E-CUDA-003`); the loop that does it is in
  [`gpu.md`](docs/mdbook/src/gpu.md#discovering-the-valid-device-ordinals). Not
  added yet on purpose: `cuda` implies LLVM 15 with NVPTX, so such a binding
  cannot be compiled on an ordinary dev box, no CI job builds the Python
  extension with either CUDA feature, and exercising it needs a device — it
  would ship with no verification of any kind, which is the provenance of the
  capability overclaims fixed above. It belongs in the same change as the
  missing `maturin develop --features cuda` + `pytest tests/test_cuda.py`
  nightly step.

### Fixed

- **`cargo test --features groebner-cuda` could not pass on a machine with no
  NVIDIA driver**, contradicting the header comment of
  `alkahest-core/tests/groebner_cuda.rs`. `cudarc` *panics* rather than
  returning `Err` when `libcuda.so` cannot be `dlopen`ed, so `gpu_available()`
  — whose entire job is to decide whether the GPU tier can run — aborted three
  tests instead of skipping them. A missing library and a missing device now
  both mean *not available*, while `ALKAHEST_GPU_TESTS=1` asserting a device
  that is not usable still fails hard. The GPU tier additionally asserts
  `GpuBackendReport::ran_on_gpu()`, so a "GPU test" whose reductions all landed
  on the CPU fails rather than passing on identical results.
- **`product_definite` dropped the scale it used to clear denominators.**
  `ratuni_poly_to_univ` multiplies a `ℚ[k]` polynomial through by the LCM of its
  coefficient denominators and never returned that factor, so every index
  contributed one spurious copy of it and the answer was off by
  `c^(hi−lo+1)`. It is called separately on numerator and denominator, so the
  two cancelled only when they happened to be equal — which is why integer-
  coefficient products were always right and `Π ½` was not. The scale is now
  returned and re-applied (`product_indefinite` gets `c^k`, the same factor in
  antidifference form). A 1936-case sweep over `(a₁k+b₁)/(a₂k+b₂)` against exact
  `Fraction` arithmetic finds 0 mismatches, down from 26 of 160.
- **`sum_definite` could not see a pole strictly inside the summation range.**
  The only check was `contains_zero_to_negative_power` applied to the telescoped
  difference `G(hi+1) − G(lo)`, which never mentions the interior indices, so
  only poles landing exactly on an endpoint were caught. The summand itself is
  now scanned, the same way the definite integrator's interior-pole guards look
  at the integrand rather than at `F(b) − F(a)`: the integer roots of the
  summand's own denominators are read off its ℤ-factorisation (so the cost does
  not grow with the range), each candidate is substituted, and refusal requires
  seeing an actual `0^{negative}` survive simplification — positive evidence,
  never a guess.
- **`euler_maclaurin` fitted its additive constant at the point its own gate
  scored.** The residual there was then zero by construction, so the `o()`-gate's
  decay test was satisfied whatever the number was, and any term the expansion
  was missing came back as a "constant" — `Σ k⁹` acquired `512⁴/2`. The constant
  is now fitted outside the gate's check points and only emitted if a second fit
  reproduces it; across the clean battery a genuine constant drifts by ≤ 3.2e-3
  of itself, a fabricated one by ≥ 0.93.
- **`rsolve` solved a shifted equation for forward-shift spellings.**
  `extract_recurrence` re-indexes the sequence terms into lag form (`f(n+o) ↦
  f(n−(max_o−o))`), which is the original equation with `n ↦ n − max_o`, but left
  the right-hand side at `n`. The right-hand side is now shifted with them, so
  `f(n+1) − f(n) = n²` and `f(n) − f(n−1) = (n−1)²` mean the same thing again.
  The answer is checked by substituting it back into the equation as supplied.
- **Order-2 recurrences with a repeated characteristic root lost a branch.**
  `rsolve` returned `C₀·rⁿ + C₁·rⁿ` and `solve_linear_recurrence_homogeneous`
  divided by `r₁ − r₂ = 0`, producing a closed form containing `0^{-1}` that
  evaluated nowhere. Both now use the basis `{rⁿ, n·rⁿ}`; order ≥ 3 already
  handled multiplicity correctly.
- **A Zeilberger certificate claimed a recurrence for the sum without its
  boundary hypothesis.** The verified statement is the telescoping identity in
  `k`; summing it over `k = k_lo..k_hi` leaves the boundary difference
  `G(n, k_hi+1) − G(n, k_lo)`, and `Σ_i a_i(n)·S(n+i) = 0` holds only when that
  vanishes. Both the core docs and the Python docstring asserted it
  unconditionally. It is false for `F = C(n,k)/(k+1)`, where `G(n,0) = −1` and
  `(n+2)·S(n+1) − (2n+2)·S(n) = 1`. The certificates themselves were and are
  correct; what was missing was the hypothesis. `ZeilbergerCertificate` now
  carries `side_conditions` (the hypothesis, in the same spirit as
  `DerivedResult.verification["side_conditions"]`) and `boundary_term`
  (`G(n,k) = R(n,k)·F(n,k)`), so a caller can discharge or refute it for their
  own range.
- **Claim graphs: a merge could close a dependency cycle, making the graph
  unreadable.** Claim IDs are content-addressed over the *normalised*
  statement, so two textually different statements (`"a"` and `" a"`) share an
  ID. Re-adding one took `ClaimGraph.add`'s merge path, which unions in its
  dependency edges — and those can point at claims recorded later, including
  ones that already depend on it. The resulting graph served fine in memory and
  serialised fine, then could never be read back: `from_json` topologically
  sorts and raised `CycleError`. `add` now refuses an edge that would close a
  cycle, naming both claims, so "a `ClaimGraph` is acyclic" is a real invariant
  and a JSON round-trip is total. Legitimate acyclic merging is unaffected.
  Found by the `test_json_round_trip_is_lossless` property test.

- **Sparse interpolation: Zippel oracle cost is now polynomial, not
  multiplicative.** `sparse_interp` was formulated recursively — interpolate the
  coefficients of `x₁` as polynomials in the remaining variables, recursively —
  which makes each level's oracle a batched Vandermonde lift calling the level
  below `t` times, so black-box evaluations grew as the **product** `∏ tᵢ` down
  the recursion instead of the sum. Measured on the V2-3 roadmap corpus:
  70 calls at 2 variables, 1,771 at 3, 139,552 at 4, 15,019,900 at 5 (75 s) —
  a factor of 25 → 79 → 108 per added variable, extrapolating to ~1e17 at ten,
  i.e. it never returned. Replaced with Zippel's actual iterative algorithm,
  which introduces one variable at a time and recovers the coefficients of the
  *known* skeleton from a transposed Vandermonde system: `O(n·d·T)` calls.
  The same corpus now takes **34 / 62 / 97 / 139 calls at 2–5 variables and
  601 for the 10-variable, 15-term roadmap case**, which completes in
  milliseconds. That acceptance criterion (≥ 95% success over 20 seeds) passes
  for the first time and its test is un-skipped; a new Rust test asserts the
  oracle *call count* grows linearly in the variable count, since a functional
  test alone cannot tell a correct implementation from one that never finishes.
  `sparse_interp` additionally verifies each candidate against the black box at
  random points and re-draws its anchors on mismatch, so an unlucky anchor
  (Zippel's skeleton hypothesis is probabilistic) now produces a refusal rather
  than a confidently wrong polynomial.
- **`solve` states the hypotheses a parametric answer rests on.**
  `solve([a*x - b], [x])` returns `b/a`, which is the solution *for `a ≠ 0`*: at
  `a = 0` the equation reads `-b = 0`, so there is no solution when `b ≠ 0` and
  every `x` when `b = 0`, and `b/a` is not even a number there. The
  generic-parameter reading is deliberate, but a parametric tuple is not a number
  and is therefore returned **unverified** — nothing substitutes it back — so the
  hypothesis was the only auditable signal and it was not being given. New
  `alkahest.solve_side_conditions() -> list[str]` reports the non-vanishing
  hypotheses the most recent `solve` assumed, in the shape
  `DerivedResult.verification["side_conditions"]` and
  `ZeilbergerCertificate.side_conditions` already use. An empty list means the
  solver *proved* every divisor non-zero: `solve([2*x - b], [x])` reports none.
### Added

- **`alkahest.ansatz` — parametric families and coefficient fitting** (P2
  autoresearch item 1). "Guess the shape, let the CAS pin the constants" is the
  most common move in experimental mathematics and everybody re-improvises the
  plumbing for it. `ansatz.polynomial`, `.rational`, `.exponential_polynomial`,
  `.linear_combination` and `.quadratic_form` build an `Ansatz` — an object
  rather than a bare `Expr`, because a bare expression loses the distinction
  between an *unknown coefficient* and an *independent variable*, and every
  downstream step needs it. `ansatz.fit(A, residual)` solves for the
  coefficients and returns an `AnsatzSolution` carrying `expr`, `assignment`,
  `rank`, `free`, `residual`, `points` and a `status` — `fit` reports
  `exactly_verified` only when the residual is symbolically zero, never on the
  strength of the collocation points alone (`certify="residual" | "exact" |
  "none"`). `enumerate_family` walks a coefficient grid for conjecture
  generation; `certify_nonneg` hands a fitted candidate to `sos_decompose`.
  Pure Python over primitives that are already fast in Rust (`Matrix.rref`,
  `simplify`, `subs`), so it works without the `groebner` feature; a residual
  genuinely nonlinear in the unknowns refuses with `E-ANSATZ-004` rather than
  degrading silently, and *no member of this family fits* is `E-ANSATZ-003` —
  a closed branch for that family, deliberately not phrased as a proof that no
  such object exists. See
  [`docs/mdbook/src/ansatz.md`](docs/mdbook/src/ansatz.md).

- **`alkahest.crosscheck` — cross-CAS differential testing** (P2 autoresearch
  item 2). A loop that only checks itself finds the bugs it already knows
  about. `crosscheck.check(op, …)` runs one comparison against an external
  oracle (SymPy today; `register_oracle` takes others) through a ladder of
  four rungs — syntactic, symbolic, rigorous-numeric, invariant — and reports
  `agree` / `diverge` / `incomparable` / `unavailable`. The rungs exist because
  most apparent disagreements are not disagreements: two antiderivatives differ
  by a constant, two simplifiers pick different normal forms. Only the
  invariant rung (differentiate the antiderivative, substitute the solution
  back, telescope the antidifference) settles those, and an operation that has
  no invariant stops at rung 3 rather than pretending. **A missing oracle is
  `unavailable`, never `agree`** (`E-XCHECK-002`) — the one failure mode that
  would quietly turn the whole module into a no-op. `sweep(cases=…, seed=…)`
  generates a seeded corpus and prints its seed in `summary()` always, because
  a sweep is only useful as a bug report if the run that found something can be
  reproduced; the seed defaults to `budget_seed()`, so a nightly job and a
  local reproduction share one knob. `run_frozen_corpus()` replays 9 pinned
  cases whose expected outcome is recorded with the reason. See
  [`docs/mdbook/src/crosscheck.md`](docs/mdbook/src/crosscheck.md).

- **`alkahest.smt` — SMT-LIB 2 export and a z3/cvc5 bridge** (P2 autoresearch
  item 3). Discrete and mixed integer/real/boolean subproblems are not
  Alkahest's problem class, and the fastest way to make it worse would be to
  pretend otherwise. `to_smtlib` emits a complete runnable script (the emitter
  lives in Rust next to `Formula`, with no `_ =>` arm anywhere in it, so a
  kernel node added later fails to compile rather than silently emitting
  plausible-but-wrong SMT-LIB); `smt.solve` runs an installed solver and reads
  the answer back. The trust asymmetry is the design: a **`sat` model is lifted
  to exact rationals and substituted back and checked in-process**
  (`exactly_verified`; a model that fails raises `E-SMT-004`), while **`unsat`
  is reported as `externally_asserted`** and is deliberately excluded from
  `research.MACHINE_CHECKED_STATUSES`, because consuming an unsat proof is a
  different project. Decimal literals are parsed from the *string*, so `0.1`
  becomes `Fraction(1, 10)` and never the nearest binary double; an algebraic
  witness (`root-obj`) is refused with `E-SMT-003` rather than evaluated to a
  float, since a float witness recorded as an exact one is precisely the silent
  error the bridge exists to prevent. `smt.supported(f)` answers "would this
  route work, and should I take it" *before* any solver runs, and recommends
  `prefer_in_tree` for real arithmetic with no integer variables — the in-tree
  routes produce artifacts, `nlsat` produces only an answer. `solve` takes
  quantifier-free formulas; `to_smtlib` exports quantified ones. See
  [`docs/mdbook/src/smt.md`](docs/mdbook/src/smt.md).

- **Asymptotics of sums — Euler–Maclaurin** (P1 mathematics item 10):
  `alkahest.experimental.euler_maclaurin(f, k, a, n, corrections=…)` expands
  `Σ_{k=a}^{n} f(k)` as `n → ∞`, recovering
  `H_n ~ log n + γ + 1/(2n) − 1/(12n²) + …` for `f = 1/k`. `series` and Gruntz
  `limit` expand a *function*; this is the sum side, which is how conjectures
  about growth rates get settled. Returns an `AsymptoticReport` that records
  not just the terms but **how much is proved**: `rigor`, a per-hypothesis
  checked/assumed ledger, and the numeric evidence from the `o()`-gate. The
  additive constant (γ above) is *not* determined by Euler–Maclaurin from the
  `n`-side terms — it is fitted numerically, and the report says so rather than
  presenting it as derived. Terms are ordered by magnitude at the check points,
  so the constant lands below every growing term and above every decaying one.
  Refuses (`AsymptoticError`) when the summand has no symbolic antiderivative,
  is not evaluable at the check points, or no term survives the gate. See
  [`docs/mdbook/src/asymptotics.md`](docs/mdbook/src/asymptotics.md).

- **Rigorous global bounds — Taylor models and validated numerics** (P1
  mathematics item 9): `alkahest.bound_on_box(expr, box)` returns a rigorous
  enclosure of the *range* of an expression over an axis-aligned box;
  `alkahest.verified_integral(expr, var, a, b)` a rigorous enclosure of a
  definite integral; `alkahest.verified_no_roots` and
  `alkahest.verified_sign` three-valued (`"true"` / `"false"` /
  `"undecided"`) predicates. Ball arithmetic already gave rigorous *pointwise*
  evaluation — this closes the gap to rigorous statements quantified over a
  region, which is what turns a numeric observation into a theorem. New
  `alkahest_core::validated` module: Taylor model arithmetic in normalised box
  coordinates (polynomial part plus rigorously enclosing remainder, so `x - x`
  cancels symbolically instead of widening to `[-2, 2]`), and Moore–Skelboe
  branch-and-bound that prunes sub-boxes proven not to contain the extremum.
  Soundness over tightness throughout: outward rounding everywhere, and
  exhausting the work budget returns a wide-but-true enclosure with
  `budget_exhausted=True` rather than an error. Genuine failures refuse with
  `ValidatedError` (`E-VALIDATED-001` unsupported primitive, `-002` unbound
  symbol, `-003` singularity in the box, `-004` overflow, `-005` malformed
  request). See
  [`docs/mdbook/src/validated-bounds.md`](docs/mdbook/src/validated-bounds.md).
- **Positivity certificates — SOS and Positivstellensatz-lite** (P1 mathematics
  item 8): `alkahest.sos_decompose(p, vars)` returns an exact rational
  sum-of-squares decomposition `p = Σ σ_j q_j²`, and
  `alkahest.prove_nonneg(p, vars, constraints=[...], level=...)` returns a
  Handelman certificate `p = Σ_α c_α Π g_i^{α_i}` (`c_α ≥ 0`) on a basic
  semialgebraic set. This is the fast, certificate-producing complement to the
  complete-but-doubly-exponential `decide`: the output is a short algebraic
  identity anyone can re-expand, exportable to Lean via
  `PositivityCertificate.to_lean()`. New `alkahest_core::real::sos` module with
  its own exact rational simplex (Bland's rule — no floating point anywhere
  near a certificate), an ℚ multivariate polynomial layer, and a
  generator-cone Gram search. Every certificate is re-expanded and compared
  against the target identically before it is returned. The three outcomes are
  kept distinct on purpose: certified, `E-SOS-003` definitely negative (with a
  witness point), and `E-SOS-002` no certificate of this shape at this degree
  — which is a statement about the search, not a proof that none exists (the
  Motzkin polynomial refuses here rather than being misreported). See
  [`docs/mdbook/src/positivity.md`](docs/mdbook/src/positivity.md).
- **Creative telescoping — Zeilberger's algorithm** (P1 mathematics item 7):
  `alkahest.zeilberger(term, n, k, max_order=…, max_degree=…)` takes a proper
  hypergeometric term `F(n, k)` and returns a `ZeilbergerCertificate` carrying
  a P-recursive recurrence `Σ_i a_i(n)·F(n+i,k) = G(n,k+1) − G(n,k)` together
  with the rational certificate `R` (`G = R·F`) — so `S(n) = Σ_k F(n,k)`
  satisfies `Σ_i a_i(n)·S(n+i) = 0`. This is the first operation in the CAS
  that is both a *decision procedure* over its class and a *certificate
  emitter*, which is what makes discovery→proof automatic in an agent loop
  rather than heuristic. New `alkahest_core::holonomic` module: exact `Q(n)`
  and `Q(n)(k)` arithmetic towers, proper-hypergeometric recognition
  (`gamma`, `factorial`, `binomial`, `pochhammer` heads), and the Gosper-style
  reduction over `Q(n)`. Every certificate is re-checked as an exact
  `Q(n)(k)` identity before return; a candidate that fails is discarded, never
  returned with a caveat. Refuses via `HolonomicError` with stable codes —
  `E-HOLO-001` (outside the proper hypergeometric class), `E-HOLO-002` (search
  bounds exhausted), `E-HOLO-003` (candidate failed exact verification),
  `E-HOLO-004` (malformed call). See
  [`docs/mdbook/src/telescoping.md`](docs/mdbook/src/telescoping.md).

- **Docs: autoresearch / search-plumbing guide.** New mdBook chapter
  [`search-plumbing.md`](docs/mdbook/src/search-plumbing.md) ties budgets,
  batch APIs, compact `DerivedResult` envelopes, claim graphs, and certificate
  coverage together; Sphinx gains [`api/workload.rst`](docs/sphinx/api/workload.rst)
  plus `DerivedResult.to_dict` / `BudgetExceededError` entries. Cross-links from
  getting-started, intro, README, claim-graphs, batch, and budgets.

- **Budgets, cooperative cancellation, and a determinism seed** (P1 search
  plumbing item 4): `alkahest.Budget(wall_ms=..., max_steps=..., seed=...)`
  and `alkahest.context(budget=...)` push a wall-clock/step budget into a
  new Rust-side cooperative checkpoint (`alkahest_core::budget`), so a
  fan-out loop trying many candidate integrals/rewrites can bound one
  candidate's cost instead of hanging on it. `alkahest.integrate` checks it
  at its top-level entry and its recursion boundary and raises
  `BudgetExceededError` (`E-BUDGET-001` wall clock, `E-BUDGET-002` step
  limit, `E-BUDGET-003` cancelled) rather than running unbounded;
  `alkahest.simplify` checks it once per rewrite pass and, since it has no
  error channel, stops early instead of raising (`run_with_wall_fallback`
  supplements this with a hard deadline via a worker thread when needed).
  `alkahest.request_cancel()` / `clear_cancel()` / `is_cancelled()` expose a
  process-wide cancellation flag so an orchestrator thread can stop a heavy
  call running elsewhere; `alkahest.budget_seed()` exposes the active
  budget's seed to RNG-consuming samplers for reproducible runs. See
  [`docs/mdbook/src/budgets.md`](docs/mdbook/src/budgets.md).

- **Batch and streaming evaluation** (`alkahest._batch`, Python-only): `batch_map` /
  `batch_map_iter` call a function once per item and **never raise** for a single bad
  element — the exception is captured into a `BatchItem(index, ok, value, error,
  elapsed_ms)`, with `error["code"]` set to the failing exception's own `E-*` code
  (`E-BATCH-001` as a fallback for exceptions with none). `batch_map` always returns
  results in input order, whether or not `parallel=True` fans the calls out over a
  `ThreadPoolExecutor`; `batch_map_iter` streams in input order when sequential and in
  completion order when parallel. `integrate_many`, `simplify_many`, and `diff_many` are
  thin `batch_map` wrappers over the three most common derivation entry points. See
  [`docs/mdbook/src/batch.md`](docs/mdbook/src/batch.md).

- **`DerivedResult.to_dict` / `.to_json`: versioned, token-efficient result
  envelopes** (P1 search plumbing item 6). Combines `.value`, `.verification`,
  `.certificate_status`, and `.steps` into one dict/JSON string with a stable
  `"kind": "alkahest.derived_result"` discriminator and independent
  `RESULT_SCHEMA_VERSION` / `STEPS_SCHEMA_VERSION` constants (also exported at
  module level and as `DerivedResult.SCHEMA_VERSION` /
  `.STEPS_SCHEMA_VERSION`). `mode="compact"` drops `before`/`after` step text
  and uses short step keys (`r`/`s`), but never renames, hides, or drops
  `verification["status"]` and never includes Lean certificate source in
  either mode. See `docs/mdbook/src/derivations.md`.

- **Python bindings for the parallel simplifiers**: `simplify_redex`,
  `simplify_auto` and `simplify_strategy` join the existing `simplify_par`.
  All take a single expression and return the same result as `simplify`; only
  the schedule differs. Each falls back to sequential `simplify` when the
  extension is built without `--features parallel` (as the PyPI wheel is), so
  the calls are always available and `simplify_strategy` then reports
  `"sequential"`. The three parallel entry points now release the GIL for the
  duration of the native call, so other Python threads run alongside them.

- **`simplify_redex`: level-scheduled parallel simplification** (Rust,
  `--features parallel`, exported through `experimental`). Buckets the
  expression DAG by height and simplifies each level with one `par_iter`, using
  a flat `Vec<AtomicU32>` indexed by `ExprId` as the memo instead of a hashed
  side table. Borrowed from HVM2's redex-bag scheduling; the interaction-net
  runtime itself does not transfer, since alkahest's hot paths are FLINT/Arb
  arithmetic. Does **not** replace `simplify_par` — best time over 1–32 threads
  on 32 cores: deep chain 23.1 ms → 5.5 ms, but a wide sum of independent terms
  5.1 ms → 10.3 ms. Fork-join keeps a chain on one worker and wins on width;
  level scheduling wins on depth, and on every shape at one thread. The
  traversal is iterative (no stack-overflow risk on deep inputs) and each node
  is visited once, so the derivation log is deterministic across thread counts.
  A barrier-free variant using per-node counters of unreduced children — HVM2's
  actual discipline — was measured and was never reliably faster, so it is not
  included.

### Fixes

- **`decide` proved false universal theorems** (silent error; shipped in 3.7).
  `∀x. (3x+2)² > 0` returned `(True, None)`. It is false at `x = −2/3`, exactly:
  `9·(4/9) + 12·(−2/3) + 4 = 0`, and `0 > 0` is false. No approximation appears
  anywhere in that argument, and `decide` is the engine behind every stability
  proof and bound check, so a false `True` here is a machine-checked-looking
  proof of a false theorem. Sweeping `∀x. (a·x − b)² > 0` over `a ∈ 1..9`,
  `b ∈ −6..6` gave a clean rule: the verdict was wrong **exactly when the double
  root `b/a` in lowest terms has a denominator that is not a power of two** —
  which is why `x² > 0` and `(x−1)² > 0`, the two cases already in the corpus,
  passed. The bug lived one denominator to the right of every existing test.
  Two layers, and the deeper one was a broken documented contract:
  `RootInterval` promises `lo == hi == r` for an exact rational root `r`, but
  the VAS isolator only recorded an exact root when the transformed polynomial
  vanished at a Möbius endpoint, which happens for dyadic roots and not in
  general (`real_roots(3x − 2, x)` returned the open bracket `(0, 1)`). CAD then
  built its sample set from rational bracket endpoints and midpoints and
  concluded `false` when none satisfied the formula — sound for a *strict* atom,
  whose solution set is open, but not for a non-strict one, whose solution set
  can be the single untested root; `∀x. φ` goes through `¬∃x. ¬φ`, so the missed
  witness became a `True` universal. Fixed exactly, not heuristically: by the
  rational-root theorem every rational root of an integer polynomial has
  denominator dividing the leading coefficient, so once a bracket is bisected
  below width `1/lc` it contains at most one such rational and exact rational
  evaluation settles it — `None` means "no rational root here", never "probably
  not". (Bisection requires a strict sign change and refuses to collapse onto a
  vanishing *endpoint*: neighbouring brackets share endpoints, and collapsing
  onto one deletes the root the bracket was isolating.) Where the boundary root
  is genuinely irrational the sample set is incomplete and nothing can fix that
  by sampling, so `decide` now refuses with `E-CAD-001` rather than fabricating
  a `false`. A randomised differential test against a `sympy.real_roots`
  multiplicity analysis found **18 wrong verdicts in the first 150 random
  polynomials** before the fix and **0 in 1 000** after.
- **`decide` returned existential witnesses that do not satisfy the sentence**
  (silent error; shipped in 3.7). `∃x. 3x − 2 = 0` returned
  `(True, {'x': '1/2'})`, and `3·(1/2) − 2 = −1/2 ≠ 0`. The verdict was right;
  the certificate was false — and a witness is the one part of an answer that
  looks like it needs no trust, so it is exactly the artefact a loop cites
  downstream. The `Eq`-interval fallback proved satisfiability on an isolating
  interval and then reported the interval **midpoint**. It now runs the same
  check any caller would (`eval_qf_formula` at the reported point) and reports
  `witness=None` rather than a point that fails. With the exact-rational-root
  recovery above in place the true witness is usually reported outright:
  `∃x. 3x − 2 = 0` → `(True, {'x': '2/3'})`, while `∃x. x² = 2` → `(True, None)`
  because no rational witness exists. Two existing tests that asserted the bogus
  witness are corrected with the reason spelled out.
- **A Rust panic escaped `interval_eval` as a `BaseException`** (shipped in 3.7).
  `interval_eval(x**Rational(3,2), {x: ArbBall(-3.3, 0.0)})` panicked at
  `ball/mod.rs` and surfaced as `pyo3_runtime.PanicException`, which inherits
  from `BaseException` — so a loop's `except Exception` handler did not catch it
  and the run died on an input it was supposed to survive. Not a silent error,
  but for multi-day unattended operation arguably worse than one. `ArbBall::pow_f`
  guarded a negative base with `!exp.is_exact()`, but `x^(3/2)` arrives as an
  *exact* point ball at 1.5, `(−3.3)^1.5` is `NaN`, and the corner-ordering
  `partial_cmp(...).unwrap()` then panicked; the same shape existed in
  `ArbBall::Div` via `∞/∞`, reachable from `(x^(3/2))^-2`. A negative base now
  requires an exact **integer** exponent, and both `pow_f` and `Div` check the
  corner set for `NaN`, returning the existing "no enclosure" answers. 306
  panicking expressions in the first fuzz run; **0** after, across 7 200
  expressions × 14 points.
- **`run_with_wall_fallback` poisoned the whole process on timeout.**
  `request_cancel()` sets a process-wide, sticky flag, and
  `run_with_wall_fallback` never cleared it — so one expired candidate, the exact
  event the API exists to handle, made every subsequent cooperative call in the
  process fail with `E-BUDGET-003` forever. A multi-day loop would have died at
  its first slow integral and then reported a cancellation storm that was really
  one timeout. The executor is now wrapped in `try/finally` and the flag restored
  *after* `ThreadPoolExecutor.__exit__` has joined the worker (so the cancelled
  call has already observed it), and only when this call was the one that raised
  it — an orchestrator with its own outstanding `request_cancel()` keeps its
  request. Survives 20 of 20 timeout+work cycles. Two regression tests in
  `tests/test_budget.py`. *(Introduced during this release cycle; no published
  release is affected.)*
- **`batch_map(parallel=True)` ran completely unbudgeted.** `BudgetGuard` is
  `!Send` and the budget frame stack is thread-local, so `context(budget=…)` had
  no effect on work fanned out over a `ThreadPoolExecutor`: measured, the main
  thread saw the budget and all four workers saw `False`. For unattended
  operation that is the safety mechanism silently not applying — and worse than
  simply "slower", because the candidates a sequential sweep reported as
  `E-BUDGET-001` came back from a parallel one as `E-INT-001`, the integrator's
  verdict that *no elementary antiderivative exists*. A loop records that as a
  permanently closed branch when nothing was decided. `batch_map` now snapshots
  the active budget on the calling thread and re-enters it inside every worker
  task, and `run_with_wall_fallback` likewise enters its `budget` argument on the
  worker thread it spawns. The semantics are documented rather than fudged:
  `wall_ms` stays a single sweep-wide deadline (captured at the `batch_map` call,
  since Python cannot read the frame's start instant), while `max_steps` becomes
  **per item**, because the Rust step counter lives in the frame and is not
  readable from Python. One item tripping its budget never cancels its siblings;
  `request_cancel()` still reaches every worker, because the flag is process-wide.
  *(Introduced during this release cycle; no published release is affected.)*
- **`simplify` gave `0 · 0⁻¹` a value** (silent error; shipped in 3.7). `0⁻¹` is division by
  zero, so `0 · 0⁻¹` is the indeterminate form `0·∞` and has no value under any
  convention — but `simplify` returned `1`, `simplify_egraph` returned `0`, and
  `simplify(5 · 0⁻¹ · 0)` returned `0`, so the three answers were their own
  proof that at least two of them were wrong. The rest of the library was
  already right: `eval_expr(0⁻¹)` raises `E-EVAL-009` and `simplify(0⁻¹)` leaves
  the power unevaluated. Four rules were each collapsing the surrounding
  product on their own: `collect_mul_factors` summed the exponents of a common
  base (`0¹ · 0⁻¹ → 0⁰ → 1`), which is `b^k·b^m = b^(k+m)` — an identity that
  needs `b ≠ 0` the moment one exponent is negative; `const_fold` absorbed the
  product to `0` because one factor was the literal zero; `collect_add_terms`
  dropped a summand whose integer coefficient was `0` without checking that the
  surviving factor was a *number*; and the e-graph's shrink ruleset contains
  both `(Mul ?x (Num 0)) → (Num 0)` and `(Mul ?x (Pow ?x (Num -1))) → (Num 1)`,
  so on this input it unioned `0` and `1` into one e-class. All four now decline.
  Reachable without writing `0⁻¹` by hand: `diff(2/(x - x), x)` returned `1` for
  a function whose domain is empty; it now returns an expression that
  `eval_expr` refuses. Scope, stated plainly: the guards test for a **literal**
  zero base, which — because the rule engine normalises strictly bottom-up —
  also covers every base the simplifier can reduce to zero, `x - x` included. A
  base that is zero but not provably so keeps the documented `b · b⁻¹ → 1`
  convention: a three-valued `zero_status` on the `Mul` rewrite path costs
  several 128-bit ball evaluations per node, which this path cannot afford.
  `simplify_egraph` is the exception — it hands the whole call to the rule
  engine when it finds a provably-zero denominator, and uses the full
  `zero_status` to decide that, because building and saturating an egglog
  program dwarfs the test. No measurable cost on
  `bench_codspeed.py::test_log_exp_simplify_depth4` (paired A/B over 20
  interleaved runs: median −0.8%, inside the ±13% noise of the machine).
  Nine cases added to the silent-error corpus, four of them controls that
  `x · x⁻¹ → 1`, `0 · x → 0`, `2x − 2x → 0` and the e-graph engine itself still
  work.
- **`decide` could deny a two-variable statement that is true only at an
  irrational point** (silent error; two-variable `decide` is new in this cycle,
  so no published release is affected). The univariate completeness guard shipped
  earlier in this release refuses rather than report an unsatisfiability it
  never checked at a boundary root; the two-variable path had the same guard but
  keyed on `=` / `≠` atoms only, so `≤` and `≥` still fell through.
  `∃x∃y. (x²−2)² + y² ≤ 0` — true at `(±√2, 0)`, where both squares vanish, and
  false everywhere else — came back `False`, and its dual
  `∀x∀y. (x²−2)² + y² > 0` came back `True`, a machine-checked-looking proof of
  a false theorem. `project_and_sample_x` already flagged the untested
  irrational projection root; the flag now escalates for every non-strict atom,
  matching `body_has_boundary_atom` one dimension down. Strict atoms are
  unaffected: their solution sets are open, so the open-cell midpoints are
  complete for them. Both sentences now refuse with `E-CAD-001`. The cost is
  more refusals in the mixed-alternation cases, which route through De Morgan
  and so present a negated (hence non-strict) body: `∀x∃y. p > 0` becomes
  `¬∃x∀y. p ≤ 0` and refuses where it used to answer. Five corpus cases and
  four Rust unit tests, including the controls that a *rational* boundary point
  is still found (`∃x∃y. (3x−2)² + y² ≤ 0` → `True` at `(2/3, 0)`) and that a
  genuinely unsatisfiable `≤` still decides `False`.
- **`Matrix.nullspace()` returned a confident wrong basis for any 2×2 with a
  symbolic determinant** (silent error; shipped in 3.7). The 2×2 fast path
  returns the perpendicular of a non-vanishing row, which is the kernel *only*
  when `det = 0`, and its full-rank gate recognised only a **literal** non-zero
  constant. Every non-literal determinant fell through into the rank-1 answer —
  "could not prove `det ≠ 0`" read as "`det = 0`", the exact mirror of the `rref`
  defect that motivated the three-valued zero test. `[[x, 0], [0, 1]]` returned
  the basis `(0, x)`, for which `M·v = (0, x) ≠ 0`, while `rank()` on the same
  matrix said 2 — two public calls making 2 + 1 = 3 for a 2-column matrix. No
  exotic function was needed to trigger it. The gate now uses the three-valued
  `zero_status`: proven non-zero → trivial kernel, proven zero → the
  perpendicular, undecidable → refuse with `E-LINALG-010`, matching what `rank`
  already did. The eigen paths (`eigenvects`, `jordan_form`, `matrix_exp`) are
  untouched: `det(A − λI) = 0` holds there *by construction* — λ is a root of the
  characteristic polynomial — so the caller states it via the new
  `KnownSingular` parameter rather than asking the simplifier to rediscover it
  from nested radicals, which it often cannot. Four cases added to the
  silent-error corpus, including a control that a genuinely rank-1 symbolic
  matrix still returns its kernel and one that checks `M·v = 0` numerically
  rather than just the dimension.
- **`nullspace`, `eigenvects` and `jordan_form` reported an undecidable entry
  with a vague code.** All three share one elimination routine, whose error
  type carried no payload (`Result<_, ()>`), so the specific refusal —
  "one entry's vanishing could be proven neither way, substitute concrete
  parameters and it works" (`E-LINALG-010`) — died at that boundary and came
  back as the generic `E-LINALG-002` / `E-EIGEN-006` "could not compute
  nullspace basis". The routine is `pub(crate)`, so widening its error type
  costs nothing on the public API (`cargo semver-checks` agrees). A *genuine*
  kernel failure still reports `E-LINALG-002` and can never inherit a previous
  refusal's code — `KernelFailed` is deliberately not an out-of-band carrier.
- **`Budget(wall_ms=…)` overshot `integrate` by an unbounded factor.** The
  checkpoints existed; the seconds were being spent between them. A 300 ms
  budget on `∫ cos x·sinⁿx/(sin⁹x + sin x + 1) dx` returned after 2–4 s, and the
  same family at degree 40 never returned at all — it had to be killed from
  outside the process. Measured rather than guessed: 98.7% of one such call was
  a single number-field Euclidean GCD (`alg_log_argument` → `kpoly_gcd`), and
  the residue after fixing that was a single ℚ[x] GCD normalising `A/D` to
  lowest terms (480 ms of a 482 ms call). Both Euclidean loops now check the
  budget per step, `integrate_raw` checks on entry (so a *sum* is bounded
  between summands), and the rational route checks at each stage boundary.
  The same ladder now overshoots by 1.0–1.2×, and the degree-40 case returns in
  317 ms. Because a GCD has no error channel and stopping one early returns a
  *wrong* GCD, the budgeted variants return `None` rather than a truncated
  answer, and the public `poly_gcd` / `NumberField::kpoly_gcd` signatures are
  unchanged. What remains is documented in `docs/mdbook/src/budgets.md`: the
  granularity is one primitive polynomial operation, and past a certain degree
  that is a FLINT call, which no cooperative mechanism can interrupt.
- **`request_cancel()` could not reach a running `integrate` or `limit`.**
  Two independent causes. The bindings held the GIL for the whole call, so a
  watchdog thread could not execute a single bytecode until the operation it
  wanted to cancel had already finished — only a flag set *before* the call was
  ever observed, which is the opposite of what a fan-out search loop needs.
  Both now release the GIL around the core call, using the idiom `simplify_par`
  already established. And `integrate`'s u-substitution search discarded every
  error from its recursive call, budget trips included, so it moved on to the
  next of up to twelve candidates instead of stopping; a budget error now
  propagates, and the search checks the budget once per candidate — the
  granularity where the seconds actually go.
- **Docs: `simplify_par` was documented with a signature it never had.** Both
  the Sphinx API page and the mdbook chapter showed it taking a list of
  expressions and returning a list; it takes one expression and returns one
  `DerivedResult`, and the documented call raises `TypeError`.
- **Docs: the documented local Valgrind command checked nothing.** `TESTING.md`
  globbed `target/.../deps/alkahest_core-*` and `CONTRIBUTING.md` /`TESTING.md`
  said `cargo test -p alkahest-core`, but the package is named **`alkahest-cas`**
  (`alkahest-core/` is only the directory). The glob matched zero binaries, the
  `[ -x "$bin" ] || continue` guard skipped the empty expansion, and the loop
  **exited 0 having run Valgrind on nothing**. Both are corrected, with a note
  on the naming so it does not come back. Also corrected in the same pass:
  `TESTING.md` claimed UndefinedBehaviorSanitizer coverage
  (`-Zsanitizer=undefined` appears nowhere in the repo), and `CONTRIBUTING.md`
  claimed Tier-1 CI runs "ASan on FFI tests" when that job is scoped to the crate
  *below* the FFI boundary and runs with `detect_leaks=0`.
- **Docs: `Matrix.inv()` and `M[i, j]` do not exist.** The Sphinx matrix page
  documented both; the methods are `inverse()` and `get(i, j)`, and `Matrix` is
  not subscriptable. The same page attributed the singular-matrix refusal to
  `E-MAT-001` (shape mismatch) rather than `E-MAT-003`.
- **Docs: the Rust crate path was wrong throughout.** Guide pages wrote
  `alkahest_core::…`, which is the *workspace-local alias* `alkahest-py` gives
  the dependency. A downstream crate writes `alkahest_cas::…`; corrected in the
  mdBook chapters, `ARCHITECTURE.md` and `CONTRIBUTING.md`.
- **Withhold Lean certificates for Basel-family infinite sums.** The
  `basel_zeta_even` derivation step had no Mathlib proof and fell through to
  the default `by ring_nf; simp` tactic, emitting false equalities (e.g.
  `3/k² = π²/2`) into the textbook-gate Lean pool. Treated like Gosper:
  withhold the whole certificate rather than emit a broken one.
- **Rustdoc:** drop a private-item intra-doc link from `sum_definite` that
  broke `cargo doc -D warnings`.
- **Ruff:** quiet unused `wit` bindings and a compound assert in
  `tests/test_cad_decide.py`.

### Performance

- **`numpy_eval` / `numpy_eval_par` no longer round-trip through a Python
  list of floats.** The previous implementation converted every NumPy array
  to a flat Python list via `.tolist()` before crossing into Rust
  (`compiled_fn.call_batch_raw(inputs_flat, ...)`), which boxes/unboxes one
  `PyFloat` object per element on both the input and output side — the root
  cause of `numpy_eval` measuring ~25× slower than `sympy.lambdify(...,
  "numpy")` for large batches. `CompiledFn` gains
  `call_batch_buffer`/`call_batch_buffer_par`, which read NumPy (or any
  buffer-protocol) `float64` arrays via a single bulk copy per array, run
  the native `call_batch`/`call_batch_par` with the GIL released, and write
  results directly into a caller-supplied output array. `numpy_eval` and
  `numpy_eval_par` (and the JAX primitive's concrete-eval path) use this
  fast path automatically, with a transparent fallback to the legacy
  `call_batch_raw`/`call_batch_raw_par` for older extension builds that
  lack it. `call_batch_raw`/`call_batch_raw_par` are unchanged and kept for
  backward compatibility. Non-contiguous or non-float64 inputs are still
  converted once via `np.ascontiguousarray(..., dtype=np.float64)`, never
  via `.tolist()`.

### Additions — earlier in this cycle

- **`decide` now handles two real variables with a quantifier prefix of
  length ≤ 2** (`alkahest_core::real::cad`), not just the single-variable
  fragment from V2-9: `∃x∃y`, `∀x∀y` (same-flavor blocks), and mixed
  alternation `∃x∀y` / `∀x∃y`, all for purely polynomial bodies over ℚ. The
  approach eliminates one variable via the existing [`cad_project`] (Brown
  projection), then re-decides the resulting univariate-in-the-other-variable
  sentence at every rational CAD-cell sample with the existing univariate
  engine — e.g. `∃x∃y. x²+y²=0` → `true` (witness `x=0, y=0`), `∃x∃y.
  x²+y²+1=0` → `false`, `∀x∀y. x²+y²≥0` → `true`, `∀x∀y. x·y>0` → `false`.
  If a projection root is irrational *and* the body contains an
  equality/inequation atom, that CAD cell can't be tested exactly with
  rational sampling alone (it would need full algebraic-number CAD lifting),
  so `decide` raises `Unsupported` (`E-CAD-001`) rather than risk an unsound
  `true`/`false` — same for quantifier prefixes longer than two variables.
  The univariate fragment's behavior is unchanged; `decide_exists_univariate`
  internals were also generalized (via `UniPoly::from_symbolic_clear_denoms`)
  to accept rational (not just integer) coefficient polynomials, which the
  two-variable path needs after substituting a rational sample for the
  eliminated variable.
- **`Assumptions` is now first-class for agent workflows.** Previously
  `Assumptions` had to be threaded through `simplify()` / `simplify_log_exp()`
  by hand on every call. Now:
  - `alkahest.context(pool=p, assumptions=my_assumptions)` sets a thread-local
    default; `simplify()`, `simplify_log_exp()`, and `solve()` pick it up
    automatically whenever the caller omits their own `assumptions=`/explicit
    argument (an explicit argument always overrides the context). See
    `alkahest._context.active_assumptions` and the updated `context()`
    docstring.
  - `solve(equations, vars, assumptions=...)` (or the context default) now
    drops any returned solution that assigns a non-positive value to a
    variable the assumptions declare `> 0` — e.g.
    `solve([x**2 - 4], [x], domain="real", assumptions=positive_x)` returns
    only `x = 2`. This composes with `domain="real"` as a final filter rather
    than replacing its complex/real logic, and is a no-op (returns the
    `GroebnerBasis`/list unfiltered) when there's nothing to check.
    `Assumptions.is_positive(expr)` is the new agent-facing predicate this is
    built on (true for an explicit `refine(x > 0)` fact or a `Domain.Positive`
    symbol).
  - **New sound rewrite: `abs(x) → x` under `x > 0`.** Joins the existing
    `sqrt(x**2) → x` / `exp(log(x)) → x` family gated on
    `Assumptions`/`Domain.Positive`. `abs(x) → -x` under `x < 0` is *not*
    added (a distinct, currently untracked, side condition) — only the sound
    direction ships. Emits a Lean certificate (`abs_of_pos`) for the
    bare-symbol case, withheld (no `sorry`) otherwise, matching the existing
    `exp_of_log`/`sqrt_of_square` certificate discipline.
  - `tests/test_assumptions.py` now imports `Assumptions` from the stable
    `alkahest` top level instead of `alkahest.experimental` (the experimental
    module still re-exports it unchanged, so old imports keep working).
- **Basel-family infinite sums:** `sum_definite(expr, k, lo, hi)` now recognizes
  `hi = pool.pos_infinity()` p-series with an even power, e.g.
  `sum_definite(1/k**2, k, 1, pool.pos_infinity())` → `π²/6` (the Basel
  problem) and `Σ 1/k⁴ = π⁴/90`, via a Bernoulli-number/even-zeta table
  (`alkahest_core::sum::special`) rather than Gosper, which cannot sum `1/k^p`
  in closed form. Odd powers (`ζ(3)`, …) and any other unrecognized infinite
  bound still honestly raise `E-SUM-002` instead of guessing. `sum_definite` /
  `sum_indefinite` docstrings also no longer claim Faulhaber/geometric sums
  are unsupported — they've worked via general Gosper summation all along.

### Lean certificates

- **Definite-integral certificates now cover finite sums and constant
  multiples**, not just a single `sin`/`cos`/`exp`/`xⁿ` term: `∫ (sin x + cos
  x)`, `∫ 3·cos x`, `∫ -exp x`, and mixed multi-term combinations like
  `∫ (x² + sin x + 3·cos x)` now emit a type-checking interval-FTC proof
  (`HasDerivAt.add`/`.const_mul`/`.mul_const` and the `IntervalIntegrable`
  analogues composed over the existing base fragment). A numeric-literal
  coefficient (`Integer` or `Rational`) is required — a symbolic factor (e.g.
  `y · cos x`) and any addend outside the certifiable base fragment still
  withhold the *entire* certificate, never a partial one.

### Fixes — earlier in this cycle

- **`alkahest.SumError` now actually catches native summation errors.**
  `sum_definite` / `sum_indefinite` raise the native `E-SUM-*` exception, but
  `SumError` was missing from the native-exception overlay list, so
  `except alkahest.SumError` (or `pytest.raises(alkahest.SumError)`) silently
  failed to catch it — the only error class with this gap.
- **`eval_expr` no longer returns `nan`/`inf` as if it were a value.**
  Substituting into an expression whose denominator is zero at that point
  (e.g. `(x²-1)/(x-1)` evaluated *as written* at `x = 1`) reduces to `0 ·
  (1/0)` under plain IEEE-754 arithmetic — previously `eval_expr` handed that
  `nan` straight back as a normal-looking float. It now raises `DomainError`
  (`E-EVAL-009`) instead. `cancel()` first is still the correct way to get
  the limit: `eval_expr(cancel((x**2-1)/(x-1)), {x: 1})` legitimately
  returns `2`. The structured `evaluate(..., mode="f64")` API already
  reported this case as `status="unsupported"`; `eval_expr` (the raw
  `float`-returning entry point, and the tree-walking interpreter
  `eval_interp` it's built on internally) is now consistent with it. New
  `alkahest_core::jit::eval_interp_checked` for Rust callers that want the
  same check without a panic-on-`None` `.unwrap()`.
- **`solve(..., domain="real")` filters out complex roots.** `solve([x**2 +
  1], [x])` always returns the complex roots `±i` (`x² = -1` has no real
  solutions) — previously there was no way to ask for real solutions only
  short of manually inspecting each returned expression for an imaginary
  part. `domain="real"` (default `None`, unchanged existing behavior) now
  filters the solver's output: `solve([x**2 + 1], [x], domain="real")` →
  `[]`, `solve([x**2 - 1], [x], domain="real")` → `±1`. Composes with
  `numeric=True` and the `numeric=True` degree-limit fallback to homotopy
  continuation (which already returns real roots only).
- **Definite integrals no longer integrate through poles.** `integrate(f, x, a, b)`
  computed the antiderivative and returned `F(b) − F(a)` without checking for
  singularities of `f` inside `[a, b]`, so divergent integrals came back as clean,
  plausible, wrong values with no error raised — `∫_{-1}^{1} x⁻² dx` returned
  `-2`, `∫_{-1}^{1} x⁻¹ dx` returned `-log(-1)`, and `∫_0^2 dx/(x²-1)` returned a
  residual containing `log(-1)`. (`verification.status` was `"unverified"` for
  these, but it is also `"unverified"` for correct results, so it did not
  distinguish them.) Rational integrands are now checked for real poles on the
  closed interval — with factors shared with the numerator divided out, so
  removable singularities such as `(x²-1)/(x-1)` at `x = 1` are still accepted —
  and an improper integral raises `E-INT-001` instead of returning a value.
  Non-polynomial denominators (`1/sin(x)`) are not analysed and are unaffected,
  as are symbolic bounds, which cannot be compared against root locations.

## 3.7.0 — 2026-07-25

### Matrix / linear algebra

- **SymPy-style matrix multiply:** `A * B` is the matrix product (same as
  `A @ B`); `A * k` / `k * A` scalar-multiply; `A ** n` for non-negative
  integer powers; named `multiply` / `scalar_mul` / `hadamard` methods.
- **Symbolic 3×3 eigenvalues:** closed-form eigenvalues for parametric 3×3
  matrices whose characteristic polynomial is an irreducible cubic over the
  parameter field (Cardano / trigonometric path), not only 2×2.

### Lean certificates

- **Definite-integral certificates:** definite `integrate` emits a
  type-checking Lean proof via Mathlib's FTC / interval-integral lemmas
  (previously only indefinite integrals had certificates).
- Broader Lean coverage for differentiation (chain rule, log/sqrt/tan,
  quotient) and assumption-gated exp/log identities; certificates that do
  not typecheck are withheld rather than emitting broken proofs.

### Fixes

- **Laplace hyperbolic inverse:** irreducible quadratics with `ω² < 0`
  (e.g. `1/(s²−2)`) now invert to sinh/cosh instead of `sin(√(−κ²))` (which
  evaluated to NaN / declined). Forward sinh/cosh folds `(√c)²→c` in the
  denominator and the inverse peels s-free amplitudes so `L⁻¹{L{sinh(√2 t)}}`
  round-trips. Literal negative Heaviside/Dirac shifts `θ(t+a)`, `δ(t+a)`
  with `a > 0` are refused (`E-TRANSFORM-001`) rather than emitting the wrong
  unilateral formula.

- **Transform round-trips:** Inverse Laplace now inverts repeated irreducible
  quadratic poles of order 2 (needed for `L⁻¹{L{t sin}}` / `t cos`). Inverse Z
  matches the forward sin/cos table forms directly so transcendental
  coefficients (`sin(ω)`, `cos(ω)`) do not block `Z⁻¹{Z{sin(ωn)}}` via `apart`.
  Locked in by Rust unit tests and `tests/test_transform_roundtrips.py`.

- **`log(exp(z))` over ℂ:** `simplify_log_exp` only folds `log(exp(x))→x` when
  every free symbol in `x` is real-valued; `Domain.Complex` (and `I`) refuse
  the rewrite. Egglog no longer loads `Log∘Exp` (no domain check). Prevents
  silent wrong answers when `Im(z) ∉ (−π, π]`. The real-valued check now also
  accounts for branch-cut sub-terms: a non-integer power of a negative real
  (`(−20)^(1/2) = √20·i`) and `sqrt`/`log`/inverse-trig of out-of-range real
  arguments are no longer misclassified as real, so `log(exp(√(−20)))` and
  `log(exp(log(−5)))` no longer fold to a wrong principal value.

- **Complex branch-cut evaluation:** `evaluate(..., mode="complex")` now
  auto-binds the canonical imaginary unit `I → 1j`, accepts real scalar
  bindings, and evaluates non-integer powers on the principal branch via
  `exp(w·Log z)` (so e.g. `(-1)**(1/2) → i`). Complex `sqrt` uses the same
  Log path to avoid cancellation near the negative-real cut. Locked in by an
  mpmath fuzz oracle (`tests/test_complex_branchcut_oracle.py`). Exact `Arg`
  on the cut still declines (`E-EVAL-011`). `ExprPool.imaginary_unit()` is
  exposed in Python; `Expr ** float` builds a float-exponent node.

- **Assumption-gated log/exp rewrites:** `simplify_log_exp` and egglog no longer
  apply branch-cut identities (`exp(log(x))→x`, `log(x)+log(y)→log(xy)`,
  `log(a^n)→n·log(a)`, `log(a/b)→log(a)−log(b)`) without positivity facts.
  Pass an `Assumptions` context or use `Domain.Positive` symbols; safe rules
  `log(exp(x))→x` and `exp(x)·exp(y)→exp(x+y)` still apply unconditionally.
  Static symbol domains are now collected into the colored e-graph pass for
  all `simplify_with` callers.

- **E-graph constant folding:** `simplify_egraph((x+x)/2)` now returns `x`
  instead of leaving `((x * 2) * 1/2)`. The post-extraction const-fold pass
  flattens nested `Add`/`Mul` so coefficients from linear canonization and
  reciprocal folds meet in one n-ary product.

- **Accurate `erf`/`erfc` in f64 eval:** use libm rather than a coarse
  approximation on the numeric evaluation path.

### Features

- **Parametric `solve`:** free symbols omitted from `vars` are treated as
  parameters, so e.g. `solve([x**2 - y], [x])` returns `±sqrt(y)` instead of
  raising `SolverError`.

### Output hygiene

- Parenthesize nested powers in `str` / LaTeX / Unicode so `x^(1/2)^3` is unambiguous.
- `MultiPoly.to_expr` omits unit coefficients (`cancel((x²−1)/(x−1))` → `x + 1`).
- `simplify(gamma(1))` → `1` via a new `PrimitiveFold` rule.
- Literal division by zero raises `ZeroDivisionError` instead of building `0^-1`.

### API

- Hide import-machinery leaks (`contextlib`, `exceptions`, `alkahest`) from
  ``dir(alkahest)`` / autocomplete; submodules remain explicitly importable.
- `UniPoly.from_coefficients` accepts Python ``int`` coefficients (not only ``Expr``).
- `cancel` / `together` / `MultiPoly.from_symbolic` / `radical` infer free symbols when
  *vars* is omitted.
- Structured error messages now include the stable code prefix, e.g. ``[E-INT-004] …``.

### Docs / release

- Document `parse` in the README quickstart; clarify that `limit` / `series` are not `DerivedResult`.
- Expand `sum_definite` / `sum_indefinite` / `diophantine` / `solve` docs (Faulhaber gap, binary Diophantine patterns, parametric solve).
- Release wheel smoke runs the README quickstart + fresh-interpreter `parse` against the built wheel; Windows runners force UTF-8 so Lean certificates containing `∫` do not abort the smoke step.

## 3.6.0 — 2026-07-17

### Release / packaging

- **Cranelift JIT in default PyPI wheels:** default Linux/macOS/Windows wheels ship `egraph` + `groebner` + Cranelift JIT (`cranelift_jit`); LLVM `+jit` / `+full` remain GitHub Release–only local versions.

### Complex / numeric evaluation

- **Complex numeric evaluation and rational residues:** complex-mode numeric evaluation with rational residue support.
- **Principal Arg and complex symbolics:** branch-safe `Arg` folds and conservative symbolic complex primitives.
- **Unified experimental evaluation API.**

### Special functions / solver

- **Special-function foundation:** Lambert W, digamma, Bessel J₀/J₁ primitives.
- **Lambert W / trig transcendental solve:** `solve` recognises `α·u·e^u = c` (affine `u`) via principal `W₀`, and `sin`/`cos`/`tan` of an affine argument equal to a constant (principal inverse only — no `2πk` family). Thin experimental constructor: `alkahest.experimental.lambert_w`.
- **Transcendental solve** for exp/log equations.

### Simplification

- **Trig normal form (`simplify_trig_normal_form`):** opt-in fixed-point simplifier for sin/cos polynomials (DCM `Rᵀ·R − I` → `0` in one call).
- **Sound assumptions:** conditional rewrites require explicit assumptions.

### Integration / Risch

- Genus-0 √quadratic (including arcsin / negative leading coeff), Weierstrass `t=tan(x/2)`, trig powers & products, inverse-trig / reciprocal-trig / inverse-hyperbolic antiderivatives, Coates genus≥2 hyperelliptic logs, and exact vs numeric verification status.

### Linear algebra / ODE / real

- **Matrix:** symbolic eigenvalues / `matrix_exp`; `Matrix.rref` on the agent surface.
- **ODE:** numeric RK4/RK45 integrator and `dsolve` Python binding.
- **Parametric Routh–Hurwitz (`routh_hurwitz`).**

### API / agents

- **`capabilities()` / feature parity reporting** and agent capability / verification contract metadata.

## 3.5.1 — 2026-06-15

### Integration / Risch

- **Exact elliptic-integral constants:** genus-1 elliptic antiderivatives now print their reduction constants as exact algebraic numbers (`√3`, `3^(-1/4)`, `(2+√3)/4`, `12^(-1/4)`, `2√3-2√2`, …) instead of `2^53`-denominator float reconstructions. `∫dx/√(x³+1)` → `3^(-1/4)·EllipticF(acos((√3-(x+1))/(x+1+√3)), 1/2+√3/4)`.
- **No-real-root quartic normalization:** the `atan` substitution's Möbius coefficients are normalized so they reduce to simple `a+b√n` forms (e.g. `∫dx/√(x⁴+1)`).
- **Region-aware soundness gate:** the elliptic verification gate samples each `P > 0` interval (derived from `P`'s real roots), so correct reductions whose valid region is narrow or shifted no longer spuriously decline (e.g. `∫dx/√(x³-7x-6)`, region `x ≥ 3`).

## 3.5.0 — 2026-06-12

### Kernel

- **Imaginary unit:** canonical `I = √(−1)` as a kernel-blessed `Complex` symbol (`ExprPool::imaginary_unit()`); `i^n` power cycling and `Mul` collapse via `i² = −1`.

### Transforms

- **Fourier / Laplace / Z-transform:** symbolic forward and inverse transforms.
- **Fourier:** shifted Gaussian `F{e^{−a(x−b)²}}` with explicit phase factor via completing the square.
- **Z-transform inverse:** irreducible quadratic denominators (complex-conjugate poles) → real damped sinusoids.

### Calculus

- **Formal power series:** lazy FPS ring over ℚ with analytic operations.
- **Multivariate limits:** path-certificate non-existence.
- **Asymptotic expansions** at infinity.

### ODE

- **Classical `dsolve`:** first-order classes, linear constant-coefficient, and Euler–Cauchy.
- **Series solutions:** power-series and Frobenius methods for linear ODEs.

### Python

- **Experimental surface** (`alkahest.experimental`) for calculus, ODE, and transform APIs.

### Integration / Risch

- **Elementary products:** `x·exp(a·x)` (and related cases).
- **K-rational Hermite** reduction in `k_rational_integrate`.

### Poly

- **Puiseux tower continuation** with additive API (semver-safe re-land).

### Lean certificates

- **Differentiation:** `to_lean` / `DerivedResult.certificate` on `diff` results now emit `deriv (fun x => …) x = …` goals with Mathlib derivative lemmas instead of incorrect rewrite equalities (e.g. `x³ = 3x²`).

### Demo playground

- **Outputs:** render cell results as markdown; copy cell with output.
- **Lean certificate** cell in the default notebook.
- **Server kernel:** isolated `alkahest-playground` kernelspec in the server venv; matplotlib inline + figure flush; route matplotlib/numpy/playground_helpers cells to the server.
- **Lean verify:** legacy diff certificate shim in `playground_helpers` for older wheels; `start.sh` builds local alkahest via `maturin develop` when developing in-repo.

### Fixes

- **JIT:** cover all numeric primitives in `eval_interp` (+ registry sync test).
- **simplify:** fold elementary constants, trivial powers, and rational canonicalization.
- **lean:** emit `deriv` goals for diff certificates.

## 3.4.0 — 2026-06-10

### Calculus / integration (Risch roadmap)

- **M4 algebraic tower:** `AlgExtension` as a `DifferentialField`; algebraic top-generator dispatch via radical-over-exp substitution; coupled `coupled_radical_rde` over exp/log tower bases; K-rational integration with K-log emission; certify `NonElementary` for entangled K-log coefficients.
- **Non-diagonal f Risch DE:** generalize coupled algebraic Risch DE to f ∈ ℚ(x)(α); ∫R·exp(β) with β algebraic; non-diagonal f for `RadicalExt` over ℚ(x); polymorphic RDE degree bounds (Bronstein §6.5).
- **Algebraic singular places:** van Hoeij enlargement; Newton–Puiseux expansion at algebraic base points.
- **Genus-1 elliptic:** diagnose and decline-stability for remaining genus-1 elliptic configs; M3 capstone tests.
- **Integration utilities:** partial fractions (`apart`) and definite integration via FTC; non-linear u-substitution (derivative-divides heuristic).

### Demo playground

- Clear notebook control and calculus starter demo.

### Fixes

- **simplify:** correct e-graph integer `Pow` constant folding.
- **poly:** accept integer-valued `Rational` nodes in `RationalFunction::from_symbolic`.

## 3.3.0 — 2026-06-08

### Calculus / integration (Risch roadmap)

- **M4 tower recursion:** `DifferentialField` trait with ℚ(x)/exp/log implementations; multi-generator recursive integrator (exp × radical-over-tower); radical extension as a generic `DifferentialField` with tower-recursive `rational_rde`.
- **Elliptic integral output:** `EllipticF` / `EllipticE` / `EllipticPi` / `EllipticK` primitives; first-, second-, and third-kind elliptic output for genus-1 ∫dx/√(cubic|quartic) and ∫R/√(cubic|quartic); all-complex-root genus-1 quartics (∫dx/√(x⁴+1)); cosφ-config third-kind output.
- **Genus-1 capstone:** wire quartic y²=quartic and cubic cases into the public engine; genus-1 quartic without a rational root (Nagell); genus-0 Euler substitution for ∫R(x,√quadratic)dx; Miller log-argument construction; Abel–Jacobi in FIND-ORDER.
- **Algebraic extensions:** tower algebraic base, conjugate reduction, non-Galois quartic, general quadratic; algebraic residues and ramified places; lazy Hermite; Trager Q-basis and algebraic places; FIND-ORDER for non-branch and algebraic places; genus-2 compositum and end-to-end path.

### Reinforcement learning

- Hub package import fixes and CI metadata for symbolic integration; Environments Hub install path updated to `alkahest` org.

## 3.2.0 — 2026-06-05

### Reinforcement learning

- **`alkahest.rl`:** framework-agnostic core (`BaseGenerator`, `BaseVerifier`, `Rubric`, `CurriculumScheduler`) and a symbolic integration environment (`alkahest.rl.envs.integration`) with Risch-tier task grammar, layered `IntegrationVerifier`, and Prime Intellect `verifiers` entry point (`load_environment`).
- Optional pip extra: `pip install "alkahest[rl]"` (Python ≥ 3.10; pulls `verifiers` + `datasets`).
- veRL recipe: `recipes/verl_integration_reward.py`.
- Environments Hub manifest: `python/alkahest/rl/envs/integration/`.

### Calculus / integration (Risch roadmap)

- Algebraic Risch extensions: tower field integration, simple radicals, coupled algebraic RDE, genus-0 reduction and parametrization.
- Genus-1 stack (in progress): integral basis (van Hoeij), Hermite on curve, residue divisor, FIND-ORDER, elliptic engine.
- Newton–Puiseux fractional-power expansions; algebraic-coefficient Puiseux.

### Linear algebra

- Expanded matrix coverage (`alkahest-core/src/matrix/linear_algebra.rs`); Python bindings and tests.

## Unreleased (historical notes)

### Breaking / default-feature change

- **`groebner` is now a default Cargo feature in `alkahest-cas`**, matching the Python wheel defaults. `alkahest-cas = "2"` now includes Gröbner-backed APIs (`solve`, `diophantine`, homotopy) without explicitly listing the feature. To opt out: `alkahest-cas = { version = "2", default-features = false }`.

## Unreleased (2.2.x)

### Calculus

- **Transcendental Risch integration (issue #4):** Implements the complete Risch decision procedure for elementary antiderivatives over the transcendental differential field tower K = ℚ(x)(t₁,…,tₙ) with tᵢ = exp(ηᵢ) or log(hᵢ). Modules: `risch/poly_rde.rs` (polynomial Risch DE solver over ℚ[x]), `risch/tower.rs` (generator detection and tower decomposition), `risch/exp_case.rs` (hyperexponential case via RDE), `risch/log_case.rs` (hyperlogarithmic case via IBP recursion), `risch/mod.rs` (router and detection predicate). The engine checks `contains_risch_form` before the rule-based fallback. **Non-elementary certification:** when the polynomial RDE y' + k·Dη·y = h has no polynomial solution, the integrand is certified non-elementary (`IntegrationError::NonElementary`, error code `E-INT-004`). **Elementary cases covered:** p(x)·exp(g(x)) for any polynomial p and any degree, log(x)ⁿ for any n, p(x)·log(x)ⁿ via IBP recursion. Derivation log records `risch_exp_rde` and `risch_exp` / `risch_log` steps. 24 Python tests in `tests/test_risch_integration.py` (4 non-elementary, 13 exp-tower, 7 log-tower). References: Risch (1969), *Trans. AMS* 139; Bronstein (2005), *Symbolic Integration I*, Ch. 5–7.

### Infrastructure (JIT and evaluation)

- **Cranelift Tier-1 JIT** (`--features cranelift`): pure-Rust backend in `jit/cranelift_backend.rs`; usage-based tier selection via `CompileConfig` (interp → Cranelift → LLVM).
- **`CompileCache`**: memoize `ExprId + inputs → Arc<CompiledFn>`; Python `CompileCache` class with hit/miss stats.
- **Bulk JIT evaluation**: native `alkahest_eval_bulk` in Cranelift/LLVM backends; `CompiledFn::call_bulk` / `call_batch` column-major batch path.
- **Parallel batch evaluation**: `CompiledFn::call_batch_par`, `numpy_eval_par` (Rayon, `--features parallel`, GIL released).
- **DAG traversal memo tables**: per-call `HashMap<ExprId, T>` on simplify, diff, forward diff, integrate `is_free_of`, and JIT interpreter paths.
- **SIMD Horner f64 eval**: `eval_horner_f64` / `eval_horner_f64_batch` (4-wide `wide::f64x4`) on the interpreter numeric path.

### Infrastructure (simplification and FFI)

- **Colored e-graphs**: native layered union-find (`simplify/colored_egraph.rs`); `SimplifyConfig::assumptions` wired through `simplify_with`.
- **Match-disjoint egglog schedule**: shrink/explore rules split by LHS root symbol; `EgraphConfig::disjoint_schedule` (default `true`).
- **Discrimination-net pattern indexing**: `DiscriminationIndex` / `PatternRuleSet` for user `PatternRule` sets (`simplify_with_pattern_rules`; Rust API).
- **FLINT drop-safe wrappers**: RAII `Drop` on all FLINT factor types; `FlintMPolyCtx` ref-counted via `Arc`.
- **Vendored egglog v0.4.0** (`vendor/egglog`): default PyPI wheels now ship with `egraph` feature.

### Tooling and CI

- **CodSpeed** continuous benchmarking (Rust + Python).
- **uv / ruff / ty** integrated for Python dev workflow (`pyproject.toml` dependency groups).

## 2.0.4 — 2026-05-22

### Polynomial algorithms

- **V2-3 — Sparse multivariate interpolation (Ben-Or/Tiwari, Zippel):** Rust `alkahest_core::poly::interp` — `sparse_interpolate_univariate(eval, T, p)` recovers a sparse univariate `f ∈ Fₚ[x]` from exactly `2T` evaluations via Berlekamp–Massey + Cantor–Zassenhaus root-finding + BSGS discrete-log + Vandermonde solve; `sparse_interpolate(eval, vars, T, D, p, seed)` recovers a sparse multivariate polynomial via Zippel's variable-by-variable algorithm with batched Vandermonde lifting. Supporting infrastructure: `MultiPolyFp` (sparse polynomial over `Fₚ`), `reduce_mod`, `lift_crt`, `rational_reconstruction`, `mignotte_bound`, `select_lucky_prime`. Python: `sparse_interp_univariate`, `sparse_interp`, `SparseInterpError`, `MultiPolyFp`, `modular` submodule. ROADMAP acceptance criteria: 10-variable 15-term polynomial recovered at ≥ 90% success over 20 random seeds (`test_roadmap_10var_15term`). Tests: Rust `poly::interp`, Python `tests/test_sparse_interp.py` (18 fast + 1 slow).

- **Sparse modular GCD (`gcd_sparse_modular` / `gcd_sparse`) — substrate for faster modular algorithms:** Rust `alkahest_core::poly::interp::gcd_sparse_modular` — Zippel evaluation–interpolation GCD over ℤ[x₁,…,xₙ]; for each lucky prime `p`: probes the GCD degree in `x₁` via one specialization, then for each `x₁^k` degree runs `sparse_interpolate` to recover the coefficient polynomial `c_k(x₂,…,xₙ)`, assembles the modular GCD image, and repeats until the CRT product exceeds the Mignotte bound; CRT lifting via `lift_crt`; result normalised to primitive part with positive leading coefficient. `SparseGcdError` (`E-INTERP-010…012`). Python: `gcd_sparse`, `SparseGcdError`. Rust unit tests: `gcd_sparse_univariate_linear_factor`, `gcd_sparse_univariate_coprime`, `gcd_sparse_bivariate_common_factor`. Python integration tests in `tests/test_sparse_interp.py::TestSparseGcd` (activated after wheel rebuild).

## 2.0.3 — 2026-05-21

### Calculus

- **Full Gruntz limits:** Rust `alkahest_core::calculus::gruntz` — Gruntz (1996) MRV comparability-graph algorithm for limits of exp-log combinations as var → +∞. Steps: collect diverging `exp(h)` subexpressions, build comparability ordering via limit ratios, extract the maximally-ranked (MRV) set, pick ω → 0⁺, rewrite as Laurent series in ω, and read off the limit from the leading power. Thread-local depth counter (max 8) prevents unbounded re-entry. Gruntz is invoked from `limit_inner` before the 1/t substitution so exp structure is visible; existing L'Hôpital and series fallback paths are preserved. 6 new tests in `tests/test_gruntz_v217.py`; Rust unit tests in `gruntz.rs`.

### Advanced polynomial solvers

- **Polyhedral / mixed-volume homotopy:** Rust `alkahest_core::solver::polyhedral` — Newton polytopes, Graham-scan convex hull, Shoelace mixed-volume for n=2; binomial start system per mixed cell via complex log branch enumeration; `polyhedral_cell_iter` yields `(GbPoly start system, start points)` per cell. `solve_numerical` auto-selects polyhedral start when MV < Bézout bound; new Euler–Newton tracker `track_path_sys`. `PolyhedralError` (`E-POLYHEDRAL-*`). Python tests in `tests/test_polyhedral_v217.py`.

- **F5 signature-based Gröbner basis:** Updated `alkahest-core/src/poly/groebner/f5.rs` — corrected signature comparison, S-polynomial formation, and reduction bookkeeping; new Criterion benchmark group `groebner_f5` in `benches/alkahest_bench.rs`.

### Lean 4

- **`Filter.Tendsto` certificate export:** `alkahest_core::lean::emit_tendsto_cert(expr, var, lim, pool)` generates a Lean 4 snippet with the appropriate `Filter.Tendsto` statement; pattern-dispatches to Mathlib theorems (`tendsto_exp_neg_atTop_nhds_zero`, `tendsto_exp_atTop`, etc.) and falls back to `by sorry` for unsupported cases. Codomain filter is `nhds L` for finite limits and `Filter.atTop` for +∞. `emit_limit_header()` emits the required Mathlib imports.

### Demo playground

- **Lean certificate panel:** `LeanCertificate.tsx` renders `Filter.Tendsto` proofs inline in notebook output cells with syntax highlighting and a copy button.
- **F5 verification in notebook:** `demo-playground/server/lean_verify.py` — server-side Lean 4 subprocess verification; `output_parse.py` and `playground_helpers.py` added for structured kernel output; agent chat gains awareness of Lean verification results.

### Packaging

- **Crate renamed to `alkahest-cas`:** The published Rust crate is now `alkahest-cas` on crates.io (was `alkahest-core`). All internal references updated; README badge updated.

## 2.0.2 — 2026-05-17

### Packaging / releases

- Version **2.0.2** (workspace + `pyproject.toml`). Git tag **`v2.0.2`** for release CI (PyPI default wheels + **`+jit` / `+full`** on GitHub Releases). (`v2.01.0` / `2.01.0` is not a valid Cargo semver — leading zeros in numeric components.)

## 2.0.1 — 2026-05-16

### Packaging / releases

- Version **2.0.1** (workspace + `pyproject.toml`).
- **Release CI (`+full` wheels):** Linux `linux_x86_64` wheels with PEP 440 local version **`X.Y.Z+full`**, built with Cargo features `jit groebner parallel egraph`, attached to **GitHub Releases** next to existing **`+jit`** wheels. **`+jit`** and **`+full`** wheels are **not** uploaded to the main PyPI simple API (same policy as before for `+jit`) so `pip install alkahest` stays on the small default wheels.

## 2.0.0 — 2026-05-06

### Calculus and series

- **V2-15 — `series()` / Laurent expansions:** Rust `alkahest_core::calculus::series` — `series(expr, var, point, order)`, `Series`, `SeriesError` (`E-SERIES-*`); truncated Taylor expansions via differentiation and Laurent tails for univariate rationals with poles; kernel `ExprData::BigO` (`ExprPool::big_o`); pool file format **v3** (node tag 12). Python: `series`, `Series`, `SeriesError`, `ExprPool.big_o`; `_pretty` recognizes `big_o` nodes for Unicode/LaTeX-style printing of $\mathcal{O}(\cdots)$. Tests: Rust `calculus::series`, Python `tests/test_series_v215.py`.

- **V2-16 — `limit()` (prototype rules):** Rust `calculus::limits` — `limit`, `LimitDirection`, `LimitError` (`E-LIMIT-*`); finite points via 0/0 L’Hôpital, local Laurent/Taylor expansions (`local_expansion`), specials, and guarded direct substitution (`0/0`, `0·pole` rejection); limits at `±∞` via `x ↦ ±1/t` with nested rational power flattening and polynomial quotient normalization before `t → 0⁺`; `ExprPool::pos_infinity()` (`∞` symbol). Python: `limit`, `LimitError`, `ExprPool.pos_infinity`. Limitations: not full Gruntz; oscillatory or unconstrained transcendental tails may return `Unsupported`. Tests: Rust `calculus::limits::tests`, Python `tests/test_limits_v216.py`.

- **Algebraic-function Risch integration (Trager):** `alkahest-core/src/integrate/algebraic/` — genus-0 integrals involving `sqrt(P(x))` over ℚ(x) for P of degree 0/1/2 (J₀ formula + substitution); `NonElementary` guard for deg P ≥ 3; mixed integrands `A(x) + B(x)·sqrt(P(x))` via field decomposition. 14 tests in `tests/test_algebraic_integration.py`; 10 worked examples in `examples/risch_integration.py`.

### Discrete mathematics

- **V2-10 — Symbolic summation (Gosper / Zeilberger):** Rust `alkahest_core::sum` — `sum_indefinite(term, k)`, `sum_definite(term, k, lo, hi)` for terms with rational shift ratio (polynomials × `gamma` of a linear expression in `k`); `solve_linear_recurrence_homogeneous` for constant-coefficient homogeneous recurrences; `verify_wz_pair(F, G, n, k)` for checking discrete telescoping certificates. `SumError` (`E-SUM-*`). Python: `sum_indefinite`, `sum_definite`, `solve_linear_recurrence_homogeneous`, `verify_wz_pair`, `SumError`. Tests: Rust `sum::tests`, Python `tests/test_sum_v210.py`.

- **V2-18 — Difference equations (`rsolve`):** Rust `alkahest_core::sum::rsolve` — linear recurrences with constant coefficients and polynomial right-hand side in the recurrence index; `rsolve(eq, n, fn_name, initials)` returns a closed-form `DerivedResult`; `RsolveError` (`E-RSOLVE-*`). Python: `rsolve`, `RsolveError`. Limitations: non-homogeneous order > 2 and polynomial-coefficient recurrences not implemented. Tests: `tests/test_rsolve.py`, Rust `sum::rsolve`.

- **V2-22 — Symbolic discrete products (`∏`):** Rust `alkahest_core::sum::product` — `product_definite` / `product_indefinite` for terms that are rational in the index variable with numerator and denominator polynomials that factor into ℤ-linear terms (Γ-ratio telescoping + leading powers); `ProductError` (`E-PROD-*`). Stable re-exports in `alkahest_core::stable`. Python: `product_definite`, `product_indefinite`, `Product` (SymPy-shaped `Product(term, (k, lo, hi))`), `ProductError`; `examples/products.py`; tests Rust `sum::product`, Python `tests/test_product_v222.py`.

### Algebra and number theory

- **V2-17 — Matrix eigenvalues / eigenvectors / diagonalize:** Rust `alkahest_core::matrix::eigen` — `characteristic_polynomial_lambda_minus_m`, `eigenvalues`, `eigenvectors`, `diagonalize`, `EigenError` (`E-EIGEN-*`); splits `det(λI−M)` via FLINT ℤ factorization after clearing rational denominators in the coefficients of χ; linear and quadratic characteristic factors; rotation `[[0,-1],[1,0]]` diagonalizes over ℚ(i). Python: `Matrix.characteristic_polynomial_lambda_minus_m`, `eigenvals`, `eigenvects`, `diagonalize`, `EigenError`. Limitations: defective matrices return `NonDiagonalizable`; irreducible χ factors of degree &gt; 2 are rejected. Tests: Rust `matrix::eigen`, Python `tests/test_eigen_v217.py`.

- **V3-1 — Integer number theory:** Rust `alkahest_core::number_theory` — FLINT-backed `isprime`, `factorint`, `nextprime`, `totient`, `jacobi_symbol`, `nthroot_mod` (prime modulus), `discrete_log` (moderate primes), `QuadraticDirichlet`; `NumberTheoryError` (`E-NT-*`); stable re-exports. Python: module `alkahest.number_theory` plus `DirichletChi` / `NumberTheoryError` from the native extension. Tests: Rust `number_theory::tests`, Python `tests/test_number_theory_v31.py`.

- **V2-19 — Diophantine equations (`diophantine`):** Rust `alkahest-core::solver::diophantine` — two integer unknowns; linear parametric families (extended gcd); `x² + y² = n` (enumeration); unit Pell `x² - D y² = 1` (fundamental `(x₀,y₀)` via continued-fraction convergents); `DiophantineError` (`E-DIOPH-*`). Python (`groebner`): `diophantine`, `DiophantineSolution`, `DiophantineError`. CI builds the wheel with `--features groebner`; `pytest.ini` sets `pythonpath = python`. Tests: Rust `solver::diophantine`, Python `tests/test_diophantine_v219.py`.

- **V3-2 — Non-commutative algebra:** `ExprData::Symbol` carries `commutative: bool` (default `true`). `ExprPool::mul` and `canonical_order` skip sorting when any factor subtree contains `commutative: false`; `collect_mul_factors` merges powers **globally** only for fully commutative products and **adjacent** identical bases otherwise. E-graph simplification falls back to the rule engine when a non-commutative symbol appears. `alkahest_core::algebra::noncommutative` — Pauli table (`sx`/`sy`/`sz`) and orthogonal Clifford snippet (`cliff_e1`/`cliff_e2`); `NoncommutativeCost` (e-graph tie-break). Pool file format **v4** adds `commutative` on symbol nodes. Python: `ExprPool.symbol(..., commutative=False)`, `simplify_pauli`, `simplify_clifford_orthogonal`; `examples/noncommutative.py`; `tests/test_noncommutative_v32.py`.

### Advanced polynomial solvers

- **V2-11 — Regular chains / triangular decomposition:** Rust `triangularize`, `RegularChain`, `extract_regular_chain_from_basis`, `main_variable_recursive` (`alkahest_core::solver::regular_chains`); optional bottom-univariate factor splitting via V2-7; `solve_polynomial_system` fallback backsolve from an extracted chain after a lex-basis stall. Python: `triangularize`, `RegularChain`; benchmark task `solve_6r_ik` (planar IK proxy). Tests: `tests/test_regular_chains_v211.py`, Rust `solver::regular_chains`.

- **V2-12 — Primary decomposition:** Rust `primary_decomposition`, `radical`, `PrimaryComponent`, `PrimaryDecompositionError` (`alkahest_core::ideal::primary`); partial GTZ-style splitting (saturations + Lex univariate factorization). Python: `primary_decomposition`, `radical`, `PrimaryComponent`; tests: `tests/test_primary_decomposition_v212.py`, Rust `ideal::primary`.

- **V2-13 — Differential algebra / Rosenfeld–Gröbner:** Rust `rosenfeld_groebner`, `rosenfeld_groebner_with_options`, `dae_index_reduce`, `DifferentialRing` / `DifferentialIdeal` / `RegularDifferentialChain`, `DiffAlgError` (`alkahest_core::diffalg`); Python (`groebner`): `rosenfeld_groebner`, `dae_index_reduce`, `RosenfeldGroebnerResult`, `DaeIndexReduction`. Tests: `tests/test_diffalg_v213.py`, Rust `diffalg::tests`.

- **V2-14 — Numerical algebraic geometry:** Total-degree homotopy continuation in `ℂⁿ` with predictor–corrector tracking, Newton polish, conservative Smale heuristic, and `ArbBall` enclosures (`alkahest_core::solver::homotopy`); `solve_numerical`, `HomotopyOpts`, `CertifiedPoint`, `HomotopyError` (`E-HOMOTOPY-*`). Python (groebner): `solve(..., method="homotopy")`, `solve_numerical`, `CertifiedSolution`, benchmark task `numerical_homotopy`. Limitation: deficient systems (fewer roots than the Bézout bound) need a polyhedral start — not included. Tests: `tests/test_homotopy_v214.py`, Rust `solver::homotopy`.

### Developer experience

- **LaTeX / Unicode pretty-printing:** Pure-Python tree walk; `latex(expr)` emits `\sin\!\left(x\right)`, `\frac`, `\sqrt`, `\mathcal{O}` etc.; `unicode_str(expr)` emits `sin(x)² + cos(x)²` style. `Expr.node()` kernel hook for tree introspection. Exported from `alkahest.__all__`. 74 tests.

- **String expression parsing (`parse`):** Pratt recursive-descent parser in `python/alkahest/_parse.py`; `parse(source, pool, symbols=None) -> Expr`; supports integer/float literals, all 23 registered primitives, `^` / `**`, unary `-`, parentheses; `ParseError` (`E-PARSE-001`) with byte-level `.span`. 54 tests in `tests/test_parse.py`.

- **E-graph default rule completeness:** `simplify_egraph` now loads trig (`sin²+cos²→1`) and log/exp (`exp(log x)→x`) rules by default; opt-out via `EgraphConfig(include_trig_rules=False, include_log_exp_rules=False)`; `simplify_egraph_with(expr, config)` Python API.

- **Python API completeness:** `ExprPool.save_to(path)` / `load_from(path)` PyO3 bindings; `GroebnerBasis.compute(polys, vars)` static method; `solve()` returns `dict[Expr, Expr]` by default (`numeric=True` for float output); `IoError` exported from `alkahest`.

- **Windows + macOS CI parity:** `ci-cross.yml` matrix — `macos-14` (parallel + egraph + jit, FLINT via Homebrew) and `windows-2022` GNU (parallel + egraph, FLINT via MSYS2). `build.rs` Windows link-search branch added. Known limitation: `jit` excluded on Windows (inkwell pins LLVM 15; MSYS2 ships 17+).

## 1.0.0

### Features

- Integer Hermite / Smith normal forms (`IntegerMatrix`, FLINT HNF + pure-Rust SNF) and polynomial-matrix HNF/Smith over ℚ\[x\] (`RatUniPoly`, `PolyMatrixQ`); stable re-exports in `alkahest_core::stable`
- Exact LLL lattice reduction over ℤ (`alkahest_core::lattice::lattice_reduce_rows`; optional Lovász `δ`), plus an augmented-lattice + LLL heuristic for approximate integer relations (`guess_integer_relation` / Python `guess_relation` — **not** the Ferguson–Bailey PSLQ iteration); exposes `LatticeError` (`E-LAT-*`) and `PslqError` (`E-PSLQ-*`)
- Production NVPTX codegen for `sm_86` (Ampere): full inkwell-driven lowering, `libdevice.10.bc` linking, PTX emission via LLVM target machine, `cudarc 0.19` runtime — 16.2× speedup over CPU JIT on RTX 3090
- Gröbner-based polynomial system solver (`alkahest.solve`): Lex basis → triangular back-substitution → exact symbolic solutions including irrational roots (`sqrt(2)/2`)
- **V2-7 — Polynomial factorization:** FLINT-backed `fmpz_poly_factor` for ℤ\[x\] (Zassenhaus + van Hoeij), `fmpz_mpoly_factor` for multivariate ℤ, and `nmod_poly_factor` for 𝔽_p\[x\]; Rust `factor_univariate_z`, `factor_multivariate_z`, `factor_univariate_mod_p` + Python `UniPoly.factor_z`, `MultiPoly.factor_z`, `factor_univariate_mod_p`; `FactorError` (`E-POLY-008…010`)
- Custom `alkahest` MLIR dialect: `Sym`, `Const`, `Add`, `Mul`, `Pow`, `Call`, `Horner`, `PolyEval`, `SeriesTaylor`, `IntervalEval`, `RationalFn` ops; three lowering targets (ArithMath, StableHLO, LLVM); 1000-case round-trip proptest
- CUDA Macaulay-matrix row reduction (`--features groebner-cuda`): PTX elimination kernel, multi-prime CRT rational reconstruction, CPU fallback when no CUDA device present
- Semver-stable 1.0 API: `alkahest_core::stable` / `alkahest_core::experimental` split; `alkahest.__all__` freeze; `cargo semver-checks` + `scripts/check_api_freeze.py` in CI
- Primitive registry expanded to 23 primitives: added `tan`, `sinh`, `cosh`, `tanh`, `asin`, `acos`, `atan`, `erf`, `erfc`, `abs`, `sign`, `floor`, `ceil`, `round`, `atan2`, `gamma`, `min`, `max`
- Cross-CAS benchmark driver: Mathematica WolframEngine 14.3 and SymEngine 0.14 adapters; all six benchmark tasks implemented; nightly `--competitors` CI; per-competitor ratio columns in HTML report
- Persistent `ExprPool`: `save_to`, `load_from`, `open_persistent`, `checkpoint`; versioned binary format (`ALKP` magic); atomic temp-rename + fsync crash safety; all `ExprData` variants including `Piecewise` and `Predicate`

### Internal

- Structured errors across all subsystems: `.code`, `.remediation`, `.span` on every `AlkahestError` variant; `CudaError` (`E-CUDA-001…004`) and `SolverError` (`E-SOLVE-001…003`) added; PyO3 exception classes with typed attributes

## 0.5.0

### Features

- Lean 4 certificate exporter: pure-Rust, no FFI; 20+ rule→tactic mappings (`norm_num`, `simp`, `ring`, `rw`); `emit_lean_expr`, `emit_step`, `emit_goal`
- StableHLO / XLA bridge: pure-text MLIR emitter for `Add`, `Mul`, `Pow`, `sin`, `cos`, `exp`, `log`, `sqrt` → `stablehlo.*` ops via `to_stablehlo`
- Expanded Risch integration: exp/log tower + linear substitution; `∫ log(x) dx`, `∫ exp(a·x+b) dx`, `∫ c·x·exp(x) dx`, `∫ 1/(a·x+b) dx`; `is_linear_in` helper
- Branch-cut-aware log/exp simplification: `LogOfProduct` records `SideCondition::Positive` per factor; `SimplifyConfig::allow_branch_cut_rewrites`; `log_exp_rules_safe()` excludes `LogOfProduct`
- JAX primitive source integration: `to_jax` registers a symbolic expression with `def_impl`, `def_abstract_eval`, JVP rule (via symbolic grad), and vmap batching; graceful no-JAX fallback
- Parallel F4 Gröbner basis: Buchberger + product-criterion pruning; Rayon parallel S-poly reduction; `interreduce`; `Lex`/`GrLex`/`GRevLex` orders (`--features groebner`)

### Internal

- Structured errors MVP: `remediation()` and `span()` on `ConversionError` and `IntegrationError`
- Lean CI: GitHub Actions workflow generates 8 proof files and verifies via `lean` compiler; Mathlib build cached
- CUDA compute-sanitizer nightly: `memcheck` + `racecheck` on self-hosted `gpu-3090` runner; sanitizer logs uploaded as artifacts
- GPU benchmark suite: `GPUPolynomialEval` (1M-pt, 5-var), `GPUJacobian` (65k-pt), `DLPackZeroCopy`; `--gpu` flag added to `cas_comparison.py`

## 0.4.0

### Features

- Horner-form code emission: `horner(expr, var)`, `emit_c(expr, var, var_name, fn_name)`
- NumPy / JAX batch evaluation: `CompiledFn.call_batch_raw`, `numpy_eval` accepting NumPy, PyTorch, and JAX arrays via DLPack
- `collect_like_terms`: `2*x + 3*x → 5*x`
- `poly_normal`: polynomial normal form over given variables
- FLINT 3.x feature gate (`--features flint3`)
- Sharded `ExprPool`: concurrent insertion via `DashMap` (`--features parallel`)

### Internal

- GitHub Actions CI: tier-1 PR checks (< 10 min) + nightly integration (4–8 h) with AFL++ fuzzing, deep proptest, Valgrind, and SymPy oracle

## 0.3.0

### Features

- Reverse-mode automatic differentiation (`symbolic_grad`)
- Symbolic matrices and Jacobian (`Matrix`, `jacobian`)
- ODE representation and first-order lowering (`ODE`, `lower_to_first_order`)
- DAE structural analysis and Pantelides index reduction (`DAE`, `pantelides`)
- Acausal component modeling (`AcausalSystem`, `Port`, `resistor`)
- Sensitivity analysis: forward (`sensitivity_system`) and adjoint (`adjoint_system`)
- Hybrid system event handling (`HybridODE`, `Event`)
- LLVM JIT compiled evaluation (`compile_expr`, `CompiledFn`, `eval_expr`; `--features jit`, LLVM 15)
- Ball arithmetic (`ArbBall`, `AcbBall`, `interval_eval`) backed by Arb/FLINT
- Parallel simplification (`simplify_par`; `--features parallel`)
- Multivariate polynomial GCD via FLINT (`MultiPoly::gcd`, `RationalFunction::new`)

### Internal

- SymPy oracle cross-validation test suite for `integrate`
- E-graph vs rule-based Criterion benchmark (`bench_simplifier_comparison`)
- Rule engine hardening: trig/log rule sets, pattern rules, substitution, CI, AFL++ fuzzing

## 0.2.0

### Features

- E-graph equality saturation via egglog (`simplify_egraph`, `--features egraph`)
- Associative-commutative pattern matcher
- Forward-mode automatic differentiation (`diff_forward`)
- Rule-based integration: Risch subset (power, trig, exp/log table entries)
- `RationalFunction` arithmetic with multivariate GCD normalization

### Internal

- Pluggable e-graph cost functions: `SizeCost`, `DepthCost`, `OpCost`, `StabilityCost`; phased saturation via `node_limit` / `iter_limit`
- `PrimitiveRegistry` with `Capabilities` bitflags and `coverage_report()`; sin/cos/exp/log/sqrt registered
- `TracedFn`, `trace`, `grad`, `jit`, `trace_fn` Python transformation façade
- DLPack + `__array__` protocol on compiled functions
- `Piecewise` / `Predicate` expression nodes; diff/simplify/pattern/poly updated
- JAX-style pytree support (`flatten_exprs`, `unflatten_exprs`, `map_exprs`, `TreeDef`)
- `alkahest.context(pool=..., domain=..., simplify=True)` context manager
- Flat n-ary egglog: binary output flattened back to n-ary `Add`/`Mul` on extraction
- `canonicalize_linear` post-extraction pass
- Cross-CAS benchmark driver: HTML/JSONL report, Criterion dashboard

## 0.1.0

### Features

- Hash-consed expression DAG (`ExprPool`, `ExprId`): structural equality as pointer comparison, automatic subexpression sharing
- N-ary `Add` / `Mul` with AC normalization at construction
- Arbitrary-precision integers and rationals (FLINT/GMP)
- Symbol domains: `real`, `positive`, `nonnegative`, `integer`, `complex`
- Rule-based simplification with fixpoint iteration: identity elements, constant folding, polynomial normalization
- Symbolic differentiation with chain/product/quotient rules (`diff`)
- `UniPoly`: dense univariate polynomial backed by FLINT; GCD, degree, coefficients, arithmetic
- `MultiPoly`: sparse multivariate polynomial over ℤ
- `RationalFunction`: quotient with automatic GCD normalization
- PyO3 bindings for the full core API
- Derivation logs: ordered `RewriteStep` list on every `DerivedResult`
