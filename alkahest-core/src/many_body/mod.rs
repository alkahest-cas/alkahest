//! Fermionic antisymmetry and permutation symmetry as exact, checkable
//! structure (experimental).
//!
//! * [`check_exchange`] — is `ψ(r_1, …, r_N)` symmetric / antisymmetric under
//!   particle exchange, at concrete `N`, optionally within spin blocks?
//!   Proved (exact identity), refuted (an exact rational counterexample with a
//!   rigorous enclosure) or undecided — never guessed.
//! * [`check_exchange_symbolic`] — the same for **every** `N`, for
//!   recognisable forms: one-body and pair sums / products over
//!   `Indexed(x, i)`, the Vandermonde product, [`SLATER_DET`] determinants.
//! * [`SlaterDeterminant`] — `det[φ_a(r_b)]` with orbitals as expressions:
//!   the Vandermonde and polynomial × common-factor closed forms, the
//!   log-determinant derivatives `tr(A⁻¹ ∂A)` and `Δ det / det`, and the
//!   exact eigenstate check; [`SlaterJastrow`] for `det↑ · det↓ · e^U`.
//! * [`verify_eigenstate`] — `Hψ = Eψ` for `ψ = P·e^Q` decided as a
//!   polynomial identity.
//! * [`SlaterJastrowEvaluator`] — float64 `ψ`, `∇ψ/ψ`, `Δψ/ψ` on a batch of
//!   points (LU + inverse), for variational Monte Carlo.
//!
//! Refusals are [`ManyBodyError`] (`E-MB-100` … `E-MB-106`).

mod error;
mod numeric;
mod qpoly;
mod slater;
mod symmetry;

#[cfg(test)]
mod tests;

pub use error::ManyBodyError;
pub use numeric::{SlaterJastrowEvaluator, SlaterJastrowValues};
pub use slater::{
    verify_eigenstate, ClosedFormKind, EigenCheck, SlaterClosedForm, SlaterDeterminant,
    SlaterJastrow,
};
pub use symmetry::{
    check_exchange, check_exchange_symbolic, product_node, slater_det_node, ClaimReport,
    ClaimStatus, ExchangeReport, ExchangeWitness, SwapCheck, SwapSign, SLATER_DET,
};
