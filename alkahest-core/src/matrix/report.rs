//! What one matrix call established besides its result.
//!
//! The matrix entry points return public types (`Matrix`, `usize`, exhaustive
//! error enums) that cannot carry the hypotheses an answer rests on or the
//! specific refusal behind a carrier error variant. Inside the crate both
//! travel in a [`MatrixReport`] passed to every internal function, so a nested
//! call (`matrix_exponential` inverting its eigenvector matrix, an elimination
//! inside an eigenvector computation) reports to its caller instead of to a
//! thread-local that a later call might overwrite or read as its own.
//!
//! The public accessors (`take_zero_test_refusal`, `take_spectrum_refusal`,
//! `take_matrix_exp_refusal`, `take_matrix_{rank,inverse,exp}_side_conditions`)
//! read thread-local slots written once, by [`MatrixReport::publish`], as a
//! public entry point returns.
//!
//! A report is an *overlay*: a slot the call never touched is left out of the
//! publish, so the thread-local keeps whatever it held, and a slot it did touch
//! is replaced. That is what the per-subsystem thread-locals used to do one
//! write at a time; the difference is that the writes of one public call are
//! now collected first and land together.

use crate::kernel::ExprId;
use std::cell::RefCell;

use super::exp_gate::MatrixExpRefusal;
use super::spectrum::SpectrumRefusal;
use super::zero_test::ZeroTestRefusal;

/// A refusal slot of a report: untouched, or set (to `None` when the call
/// cleared it because its error means what its variant usually means).
type Refusal<R> = Option<Option<R>>;

/// The out-of-band outcome of one public matrix call.
#[derive(Debug, Default)]
pub(crate) struct MatrixReport {
    zero_test: Refusal<ZeroTestRefusal>,
    spectrum: Refusal<SpectrumRefusal>,
    exp: Refusal<MatrixExpRefusal>,
    /// Pivots a symbolic elimination divided by (`rank`, `rref`, …).
    rank_conditions: Option<Vec<ExprId>>,
    /// `det A ≠ 0` for a symbolic inverse.
    inverse_conditions: Option<Vec<ExprId>>,
    /// Eigenvalue gaps (and the eigenvector matrix's determinant) a matrix
    /// exponential divided by.
    exp_conditions: Option<Vec<ExprId>>,
}

impl MatrixReport {
    pub(crate) fn refuse_zero_test(&mut self, r: ZeroTestRefusal) {
        self.zero_test = Some(Some(r));
    }

    /// The carrier error about to be returned means what its variant usually
    /// means: no zero-test refusal stands behind it.
    pub(crate) fn forget_zero_test(&mut self) {
        self.zero_test = Some(None);
    }

    pub(crate) fn refuse_spectrum(&mut self, r: SpectrumRefusal) {
        self.spectrum = Some(Some(r));
    }

    pub(crate) fn forget_spectrum(&mut self) {
        self.spectrum = Some(None);
    }

    pub(crate) fn refuse_exp(&mut self, r: MatrixExpRefusal) {
        self.exp = Some(Some(r));
    }

    pub(crate) fn forget_exp(&mut self) {
        self.exp = Some(None);
    }

    /// Start this call's elimination hypotheses afresh.
    pub(crate) fn clear_rank_conditions(&mut self) {
        self.rank_conditions = Some(Vec::new());
    }

    pub(crate) fn assume_pivot_nonzero(&mut self, e: ExprId) {
        let v = self.rank_conditions.get_or_insert_with(Vec::new);
        if !v.contains(&e) {
            v.push(e);
        }
    }

    pub(crate) fn clear_inverse_conditions(&mut self) {
        self.inverse_conditions = Some(Vec::new());
    }

    pub(crate) fn assume_det_nonzero(&mut self, e: ExprId) {
        self.inverse_conditions.get_or_insert_with(Vec::new).push(e);
    }

    /// Take the `det ≠ 0` hypotheses out, leaving none.
    pub(crate) fn take_inverse_conditions(&mut self) -> Vec<ExprId> {
        self.inverse_conditions
            .as_mut()
            .map(std::mem::take)
            .unwrap_or_default()
    }

    pub(crate) fn clear_exp_conditions(&mut self) {
        self.exp_conditions = Some(Vec::new());
    }

    pub(crate) fn set_exp_conditions(&mut self, gaps: Vec<ExprId>) {
        self.exp_conditions = Some(gaps);
    }

    /// Write the slots this call touched into the thread-local accessors.
    pub(crate) fn publish(self) {
        PUBLISHED.with(|p| {
            let mut p = p.borrow_mut();
            if let Some(r) = self.zero_test {
                p.zero_test = r;
            }
            if let Some(r) = self.spectrum {
                p.spectrum = r;
            }
            if let Some(r) = self.exp {
                p.exp = r;
            }
            if let Some(v) = self.rank_conditions {
                p.rank_conditions = v;
            }
            if let Some(v) = self.inverse_conditions {
                p.inverse_conditions = v;
            }
            if let Some(v) = self.exp_conditions {
                p.exp_conditions = v;
            }
        });
    }
}

/// Run `f` with a fresh report and publish it: the shape of every public
/// entry point.
pub(crate) fn published<T>(f: impl FnOnce(&mut MatrixReport) -> T) -> T {
    let mut report = MatrixReport::default();
    let out = f(&mut report);
    report.publish();
    out
}

/// Run `f` with a report that is dropped unread: for a caller outside the
/// matrix module that maps the matrix error into its own and has no use for
/// the matrix channels. Nothing is published.
pub(crate) fn unpublished<T>(f: impl FnOnce(&mut MatrixReport) -> T) -> T {
    f(&mut MatrixReport::default())
}

#[derive(Default)]
struct Published {
    zero_test: Option<ZeroTestRefusal>,
    spectrum: Option<SpectrumRefusal>,
    exp: Option<MatrixExpRefusal>,
    rank_conditions: Vec<ExprId>,
    inverse_conditions: Vec<ExprId>,
    exp_conditions: Vec<ExprId>,
}

thread_local! {
    static PUBLISHED: RefCell<Published> = RefCell::new(Published::default());
}

pub(super) fn take_zero_test() -> Option<ZeroTestRefusal> {
    PUBLISHED.with(|p| p.borrow_mut().zero_test.take())
}

pub(super) fn take_spectrum() -> Option<SpectrumRefusal> {
    PUBLISHED.with(|p| p.borrow_mut().spectrum.take())
}

pub(super) fn take_exp() -> Option<MatrixExpRefusal> {
    PUBLISHED.with(|p| p.borrow_mut().exp.take())
}

pub(super) fn take_rank_conditions() -> Vec<ExprId> {
    PUBLISHED.with(|p| std::mem::take(&mut p.borrow_mut().rank_conditions))
}

pub(super) fn take_inverse_conditions() -> Vec<ExprId> {
    PUBLISHED.with(|p| std::mem::take(&mut p.borrow_mut().inverse_conditions))
}

pub(super) fn take_exp_conditions() -> Vec<ExprId> {
    PUBLISHED.with(|p| std::mem::take(&mut p.borrow_mut().exp_conditions))
}
