//! Refusals of the many-body antisymmetry layer (`E-MB-100` … `E-MB-149`).
//!
//! Every variant is a refusal of malformed input or of a form the layer does
//! not handle. None of them is a verdict: a symmetry claim that cannot be
//! decided comes back as `Undecided` in the report, never as an error.

use std::fmt;

use crate::errors::AlkahestError;

/// Why a many-body (antisymmetry, Slater determinant, evaluator) call refused.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum ManyBodyError {
    /// `E-MB-100`: the particle coordinates are malformed — particles with
    /// different dimensions, a coordinate that is not a symbol, a coordinate
    /// repeated, or a spin block that is not a partition of the particles.
    Particles {
        /// What is wrong.
        detail: String,
    },
    /// `E-MB-101`: the orbitals do not fit the particles — not one orbital
    /// per particle, orbital variables that are not distinct symbols, or a
    /// dimension mismatch.
    Orbitals {
        /// What is wrong.
        detail: String,
    },
    /// `E-MB-102`: the requested closed form does not apply (the orbitals are
    /// not polynomials times one common factor, or the degrees are not
    /// `0 … N−1` for the Vandermonde identity).
    NoClosedForm {
        /// Why the form does not apply.
        detail: String,
    },
    /// `E-MB-103`: an expression could not be differentiated, compiled or
    /// converted for a numeric evaluator.
    Expression {
        /// What failed.
        detail: String,
    },
    /// `E-MB-104`: a point batch has the wrong length.
    Points {
        /// What is wrong.
        detail: String,
    },
    /// `E-MB-105`: a symbolic-`N` expression is malformed (a binder whose
    /// index is not a symbol, or a bound that mentions its own index).
    SymbolicForm {
        /// What is wrong.
        detail: String,
    },
    /// `E-MB-106`: the wavefunction is not of the form `P · exp(Q)` with
    /// polynomials `P`, `Q`, or the potential is not a polynomial, so the
    /// exact eigenstate check does not apply.
    NotPolynomialForm {
        /// What is not polynomial.
        detail: String,
    },
}

impl fmt::Display for ManyBodyError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ManyBodyError::Particles { detail } => {
                write!(f, "invalid particle coordinates: {detail}")
            }
            ManyBodyError::Orbitals { detail } => write!(f, "invalid orbitals: {detail}"),
            ManyBodyError::NoClosedForm { detail } => {
                write!(f, "no closed form for this determinant: {detail}")
            }
            ManyBodyError::Expression { detail } => write!(f, "unsupported expression: {detail}"),
            ManyBodyError::Points { detail } => write!(f, "invalid point batch: {detail}"),
            ManyBodyError::SymbolicForm { detail } => {
                write!(f, "malformed symbolic-N expression: {detail}")
            }
            ManyBodyError::NotPolynomialForm { detail } => {
                write!(f, "not of the form P·exp(Q) with polynomial P, Q: {detail}")
            }
        }
    }
}

impl std::error::Error for ManyBodyError {}

impl AlkahestError for ManyBodyError {
    fn code(&self) -> &'static str {
        match self {
            ManyBodyError::Particles { .. } => "E-MB-100",
            ManyBodyError::Orbitals { .. } => "E-MB-101",
            ManyBodyError::NoClosedForm { .. } => "E-MB-102",
            ManyBodyError::Expression { .. } => "E-MB-103",
            ManyBodyError::Points { .. } => "E-MB-104",
            ManyBodyError::SymbolicForm { .. } => "E-MB-105",
            ManyBodyError::NotPolynomialForm { .. } => "E-MB-106",
        }
    }

    fn remediation(&self) -> Option<&'static str> {
        Some(match self {
            ManyBodyError::Particles { .. } => {
                "pass one list of distinct coordinate symbols per particle, all of the same length D, and spin blocks that partition the particle indices 0..N"
            }
            ManyBodyError::Orbitals { .. } => {
                "pass exactly N orbitals, each an expression in the D distinct orbital variables"
            }
            ManyBodyError::NoClosedForm { .. } => {
                "use expand() for the plain determinant; the Vandermonde form needs D = 1 and polynomial parts of degrees 0..N-1 times one common factor"
            }
            ManyBodyError::Expression { .. } => {
                "build orbitals and Jastrow factors from elementary functions of their own variables only"
            }
            ManyBodyError::Points { .. } => {
                "pass a C-contiguous float64 array of shape (batch, N, D)"
            }
            ManyBodyError::SymbolicForm { .. } => {
                "write sums and products as Sum(body, i, lo, N) / Product(body, i, lo, N) with a symbol index that the bounds do not mention"
            }
            ManyBodyError::NotPolynomialForm { .. } => {
                "write the wavefunction as a polynomial times exp(polynomial) and the potential as a polynomial; otherwise check with verify_pde_solution"
            }
        })
    }
}
