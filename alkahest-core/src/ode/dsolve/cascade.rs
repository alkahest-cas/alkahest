//! The classification cascade shared by the `dsolve` classes.
//!
//! A class looks at the equation and reports one of three things: a verified
//! solution, "not my form" ([`Outcome::NoMatch`]), or "my form, but the method
//! did not close" ([`Outcome::Declined`], with the reason).  [`Cascade`] runs
//! the classes in a fixed order — the order is part of the contract, since an
//! equation is usually in several classes at once — stops at the first explicit
//! answer, keeps the first implicit one as a fallback, and folds the declines
//! into the final error so the caller learns *why* a recognised class failed
//! instead of "no class matched".

use super::{ConstGen, DsolveBranch, DsolveError};
use crate::kernel::ExprPool;

/// What one class made of the equation.
pub(super) enum Outcome {
    /// A verified general solution.
    Solved(DsolveBranch),
    /// The equation is not of this class.  Carries no information.
    NoMatch,
    /// The equation *is* of this class, but the method did not close: an
    /// integral was not elementary, a candidate failed verification, a Riccati
    /// particular solution was not found.
    Declined(DsolveError),
}

/// Collects the outcomes of a run of classes.
pub(super) struct Cascade {
    /// The first implicit answer, kept in case no class answers explicitly.
    implicit: Option<DsolveBranch>,
    /// `class: reason` for every class that recognised the equation and then
    /// could not finish.
    notes: Vec<(String, DsolveError)>,
    /// Error text when no class recognised the equation at all.
    no_match: &'static str,
    /// Lead of the error text when some class declined.
    headline: &'static str,
}

/// Print one line per class under `ALKAHEST_DSOLVE_TRACE` in a test build.
///
/// The final error carries only the *declines*, so a class that reported
/// `NoMatch` — the usual reason an ODE that ought to solve does not — leaves no
/// trace in it at all.  This is how that is seen.
#[cfg(test)]
fn trace_class(class: &str, outcome: &Outcome, pool: &ExprPool) {
    if std::env::var_os("ALKAHEST_DSOLVE_TRACE").is_none() {
        return;
    }
    let what = match outcome {
        Outcome::Solved(s) if s.is_explicit() => format!("SOLVED {}", s.render(pool)),
        Outcome::Solved(s) => format!("SOLVED(implicit) {}", s.render(pool)),
        Outcome::NoMatch => "NO_MATCH".to_string(),
        Outcome::Declined(e) => format!("DECLINED {e}"),
    };
    eprintln!("CLASS\t{class}\t{what}");
}

#[cfg(not(test))]
fn trace_class(_class: &str, _outcome: &Outcome, _pool: &ExprPool) {}

impl Cascade {
    /// A cascade whose final error says `no_match` when nothing recognised the
    /// equation, and `headline (class: reason; …)` when something declined.
    pub(super) fn new(no_match: &'static str, headline: &'static str) -> Self {
        Cascade {
            implicit: None,
            notes: Vec::new(),
            no_match,
            headline,
        }
    }

    /// Record one class's outcome.  `Some` means the cascade is finished.
    pub(super) fn offer(
        &mut self,
        class: &str,
        outcome: Outcome,
        pool: &ExprPool,
    ) -> Option<Vec<DsolveBranch>> {
        trace_class(class, &outcome, pool);
        match outcome {
            Outcome::Solved(sol) if sol.is_explicit() => Some(vec![sol]),
            Outcome::Solved(sol) => {
                if self.implicit.is_none() {
                    self.implicit = Some(sol);
                }
                None
            }
            Outcome::NoMatch => None,
            Outcome::Declined(e) => {
                self.notes.push((class.to_string(), e));
                None
            }
        }
    }

    /// Run one class with its constants checkpointed: everything it allocated
    /// is released unless its answer ends the cascade.
    ///
    /// Safe for the implicit fallback the cascade may be holding: at most one
    /// solution is ever returned, so two classes cannot both spend `C1` in one
    /// answer.
    pub(super) fn attempt(
        &mut self,
        class: &str,
        gen: &mut ConstGen,
        pool: &ExprPool,
        run: impl FnOnce(&mut ConstGen) -> Outcome,
    ) -> Option<Vec<DsolveBranch>> {
        let mark = gen.checkpoint();
        let outcome = run(gen);
        if let Some(res) = self.offer(class, outcome, pool) {
            return Some(res);
        }
        gen.rollback(mark, pool);
        None
    }

    /// Did any class recognise the equation (an implicit answer or a decline)?
    pub(super) fn recognised(&self) -> bool {
        self.implicit.is_some() || !self.notes.is_empty()
    }

    /// No class answered explicitly: return the implicit answer if there is
    /// one, else the most informative decline the cascade collected.
    pub(super) fn finish(self) -> Result<Vec<DsolveBranch>, DsolveError> {
        if let Some(sol) = self.implicit {
            return Ok(vec![sol]);
        }
        if self.notes.is_empty() {
            return Err(DsolveError::Unsupported(self.no_match.to_string()));
        }
        let detail = self
            .notes
            .iter()
            .map(|(class, e)| format!("{class}: {}", e.detail()))
            .collect::<Vec<_>>()
            .join("; ");
        // Report the kind of the most actionable decline.  A failed quadrature
        // is the most actionable (it names an integral the engine could grow to
        // handle); a missing particular solution is next; a candidate that
        // failed verification is a statement about the candidate, not the
        // equation, and comes last.
        let kind = |e: &DsolveError| {
            if e.is_quadrature_failure() {
                3
            } else if e.is_missing_particular_solution() {
                2
            } else if matches!(e, DsolveError::VerificationFailed(_)) {
                1
            } else {
                0
            }
        };
        let best = self.notes.iter().map(|(_, e)| kind(e)).max().unwrap_or(0);
        let msg = format!("{} ({detail})", self.headline);
        Err(match best {
            3 => DsolveError::quadrature_failed(msg),
            2 => DsolveError::no_particular_solution(msg),
            _ => DsolveError::Unsupported(msg),
        })
    }
}
