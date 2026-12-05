//! What one solve established besides its solution set.
//!
//! [`SolutionSet`](super::SolutionSet) and [`SolverError`](super::SolverError)
//! are public exhaustive enums, so the hypotheses an answer rests on, the proof
//! status of the basis behind it and the specific refusal behind a carrier
//! error cannot travel inside them. Inside the crate they travel in a
//! [`SolveReport`] that every solver function takes as an argument: a nested
//! solve gets its own report and its caller decides what to keep, so nothing a
//! sub-call records can be lost, overwritten or mistaken for the caller's.
//!
//! The public accessors ([`take_solve_side_conditions`](super::take_solve_side_conditions),
//! [`take_solve_proof_status`](super::take_solve_proof_status),
//! [`take_undefined_equation`](super::take_undefined_equation),
//! [`take_transcendental_refusal`](super::take_transcendental_refusal)) read a
//! thread-local that is written exactly once per public call, by
//! [`SolveReport::publish`] at the public boundary. Nothing inside the solver
//! reads or writes those thread-locals.

use crate::deriv::log::SideCondition;
use crate::kernel::ExprId;
use std::cell::RefCell;

use super::UndefinedEquation;

/// The out-of-band outcome of one solve, accumulated explicitly.
///
/// Invariants: `nonzero` and `other` are de-duplicated and in the order the
/// hypotheses were assumed; `nonzero` holds only `≠ 0` hypotheses and `other`
/// never holds a [`SideCondition::NonZero`] (the public accessor lists the
/// `≠ 0` ones first, as it always has).
#[derive(Debug, Default, Clone)]
pub(crate) struct SolveReport {
    /// Input, not outcome: complex solutions were asked for with
    /// [`with_complex_domain`](super::with_complex_domain). Read from its
    /// thread-local once, at the public entry point, and handed down.
    complex_domain: bool,
    nonzero: Vec<ExprId>,
    other: Vec<SideCondition>,
    probabilistic: bool,
    undefined: Option<UndefinedEquation>,
    transcendental_refusal: Option<String>,
}

impl SolveReport {
    /// The report a public entry point starts with.
    pub(crate) fn for_call() -> Self {
        SolveReport {
            complex_domain: super::transcendental::complex_domain_requested(),
            ..SolveReport::default()
        }
    }

    /// A fresh report for a nested solve: the caller's inputs, nothing
    /// recorded yet.
    pub(crate) fn nested(&self) -> Self {
        SolveReport {
            complex_domain: self.complex_domain,
            ..SolveReport::default()
        }
    }

    pub(crate) fn complex_domain(&self) -> bool {
        self.complex_domain
    }

    /// Record that the solver divided by `e` without deciding it is non-zero.
    pub(crate) fn assume_nonzero(&mut self, e: ExprId) {
        if !self.nonzero.contains(&e) {
            self.nonzero.push(e);
        }
    }

    /// Record a hypothesis of any shape.
    pub(crate) fn record(&mut self, cond: SideCondition) {
        match cond {
            SideCondition::NonZero(e) => self.assume_nonzero(e),
            other => {
                if !self.other.contains(&other) {
                    self.other.push(other);
                }
            }
        }
    }

    /// The hypotheses recorded so far, `≠ 0` first.
    pub(crate) fn conditions(&self) -> Vec<SideCondition> {
        self.nonzero
            .iter()
            .copied()
            .map(SideCondition::NonZero)
            .chain(self.other.iter().cloned())
            .collect()
    }

    /// Take the hypotheses out, leaving none.
    pub(crate) fn take_conditions(&mut self) -> Vec<SideCondition> {
        let out = self.conditions();
        self.nonzero.clear();
        self.other.clear();
        out
    }

    /// Forget every hypothesis recorded so far: the answer they belonged to
    /// was discarded.
    pub(crate) fn clear_conditions(&mut self) {
        self.nonzero.clear();
        self.other.clear();
    }

    /// The answer rests on a basis that is only probabilistic.
    pub(crate) fn mark_probabilistic(&mut self) {
        self.probabilistic = true;
    }

    pub(crate) fn set_undefined(&mut self, refusal: UndefinedEquation) {
        self.undefined = Some(refusal);
    }

    pub(crate) fn set_transcendental_refusal(&mut self, reason: String) {
        self.transcendental_refusal = Some(reason);
    }

    /// What a nested solve reports besides its hypotheses: the proof status is
    /// joined, and a refusal it made replaces this one's. The caller decides
    /// separately which hypotheses to keep (it usually thaws or filters them).
    pub(crate) fn absorb_status(&mut self, inner: &SolveReport) {
        self.probabilistic |= inner.probabilistic;
        if inner.undefined.is_some() {
            self.undefined.clone_from(&inner.undefined);
        }
        if inner.transcendental_refusal.is_some() {
            self.transcendental_refusal
                .clone_from(&inner.transcendental_refusal);
        }
    }

    /// Write this report into the thread-local channels the public accessors
    /// read. Called once, by a public entry point, as it returns.
    ///
    /// The channels a public call owns are replaced, so after it they describe
    /// that call and nothing earlier; the proof status is joined, because
    /// [`take_solve_proof_status`](super::take_solve_proof_status) is
    /// documented as "since it was last read".
    pub(crate) fn publish(self, owns: Owns) {
        PUBLISHED.with(|p| {
            let mut p = p.borrow_mut();
            p.nonzero = self.nonzero;
            p.other = self.other;
            p.probabilistic |= self.probabilistic;
            if owns.undefined {
                p.undefined = self.undefined;
            }
            if owns.transcendental_refusal {
                p.transcendental_refusal = self.transcendental_refusal;
            }
        });
    }
}

/// Which refusal channels a public entry point owns (and therefore replaces
/// when it publishes). The hypotheses and the proof status are always
/// published.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Owns {
    pub(crate) undefined: bool,
    pub(crate) transcendental_refusal: bool,
}

impl Owns {
    /// [`solve_polynomial_system`](super::solve_polynomial_system).
    pub(crate) const POLYNOMIAL: Owns = Owns {
        undefined: true,
        transcendental_refusal: false,
    };
    /// [`solve_transcendental`](super::solve_transcendental).
    pub(crate) const TRANSCENDENTAL: Owns = Owns {
        undefined: false,
        transcendental_refusal: true,
    };
}

thread_local! {
    /// The last public solve's report on this thread, for the accessors.
    static PUBLISHED: RefCell<SolveReport> = RefCell::new(SolveReport::default());
}

pub(super) fn take_published_conditions() -> Vec<SideCondition> {
    PUBLISHED.with(|p| p.borrow_mut().take_conditions())
}

pub(super) fn take_published_probabilistic() -> bool {
    PUBLISHED.with(|p| std::mem::take(&mut p.borrow_mut().probabilistic))
}

pub(super) fn take_published_undefined() -> Option<UndefinedEquation> {
    PUBLISHED.with(|p| p.borrow_mut().undefined.take())
}

pub(super) fn take_published_transcendental_refusal() -> Option<String> {
    PUBLISHED.with(|p| p.borrow_mut().transcendental_refusal.take())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernel::{Domain, ExprPool};

    #[test]
    fn conditions_dedupe_and_list_nonzero_first() {
        let pool = ExprPool::new();
        let a = pool.symbol("a", Domain::Real);
        let b = pool.symbol("b", Domain::Real);
        let mut r = SolveReport::default();
        r.record(SideCondition::Positive(b));
        r.assume_nonzero(a);
        r.record(SideCondition::NonZero(a));
        r.record(SideCondition::Positive(b));
        assert_eq!(
            r.conditions(),
            vec![SideCondition::NonZero(a), SideCondition::Positive(b)]
        );
    }

    #[test]
    fn absorb_status_joins_proof_status_and_keeps_conditions_apart() {
        let pool = ExprPool::new();
        let a = pool.symbol("a", Domain::Real);
        let b = pool.symbol("b", Domain::Real);
        let mut outer = SolveReport::default();
        outer.assume_nonzero(a);
        let mut inner = outer.nested();
        inner.assume_nonzero(b);
        inner.mark_probabilistic();
        outer.absorb_status(&inner);
        assert_eq!(outer.conditions(), vec![SideCondition::NonZero(a)]);
        assert!(outer.probabilistic);
    }
}
