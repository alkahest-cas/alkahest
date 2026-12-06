//! Per-call state of the limit and series engines.
//!
//! One [`LimitCtx`] is created by each public entry point — [`limit`],
//! [`series`], [`puiseux_series`] — and passed `&mut` to every rule, expansion
//! and sub-limit that call makes. It holds what used to live in a dozen
//! thread-locals across `limits.rs`, `series.rs`, `gruntz.rs` and `puiseux.rs`:
//! the work ceiling, the recursion counters, why the computation ran out of
//! room, the series refusal, and the sign the engine needed and did not have.
//!
//! Two invariants follow from it being a value rather than ambient state:
//!
//! * **Nothing outlives its call.** A nested public call builds its own
//!   context, so it cannot wipe or inherit the outer call's refusal or budget
//!   trip, and a panic unwinding through the engine leaves no counter raised.
//! * **The cause of a failure is carried, not reconstructed.** Every stop is
//!   recorded where it happens ([`LimitCtx::record_stop`]), and the public
//!   boundary reads it back ([`LimitCtx::conclude`]); the out-of-band public
//!   accessors (`last_budget_trip`, `last_missing_assumption`,
//!   `take_series_refusal`) are written once, at that boundary.
//!
//! [`limit`]: crate::calculus::limit
//! [`series`]: crate::calculus::series
//! [`puiseux_series`]: crate::calculus::puiseux_series

use crate::budget::BudgetError;
use crate::calculus::limits::{LimitError, MissingAssumption};
use crate::calculus::series::SeriesRefusal;
use crate::kernel::ExprPool;

/// Why a computation ran out of room.
///
/// This is the resource family only. The *other* reasons an expansion or a
/// limit gives up are carried where their consumers read them: a series
/// refusal (indeterminate coefficient, branch point, piecewise boundary,
/// infinite point) in [`LimitCtx::refusal`] as the public
/// [`crate::calculus::series::SeriesRefusalCause`], and a missing sign in
/// [`LimitCtx::missing`]. The per-frame recursion cap of `limit_inner` is not
/// a stop either: a sub-limit that hit it is routinely declined by the rule
/// that asked, and the call goes on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum StopCause {
    /// The engine's own node ceiling: the pool grew past the work allowance,
    /// or a coefficient step was predicted to cross it.
    NodeCeiling,
    /// The ambient [`crate::budget`] tripped (or was cancelled).
    Budget(BudgetError),
    /// A coefficient step was not started because the wall-clock budget had
    /// less time left than the step was predicted to take; carries the error
    /// that budget would have reported.
    PredictedWall(BudgetError),
}

impl StopCause {
    /// Precedence when several stops are recorded in one call: the most
    /// specific cause wins. A predicted wall trip names the step that was not
    /// started, so it beats the budget error a later checkpoint observes, and
    /// either budget error beats the anonymous node ceiling.
    fn rank(self) -> u8 {
        match self {
            StopCause::NodeCeiling => 0,
            StopCause::Budget(_) => 1,
            StopCause::PredictedWall(_) => 2,
        }
    }

    /// The budget error behind this stop, if it was a budget.
    pub(crate) fn budget(self) -> Option<BudgetError> {
        match self {
            StopCause::Budget(b) | StopCause::PredictedWall(b) => Some(b),
            StopCause::NodeCeiling => None,
        }
    }
}

/// See the [module docs](self).
pub(crate) struct LimitCtx {
    /// `pool.len()` when the [`limit`](crate::calculus::limit) call started;
    /// `None` for an expansion-only context.
    base_len: Option<usize>,
    /// Absolute `pool.len()` ceiling for the coefficient loops (and the
    /// Puiseux expander), or `None` for "compute every coefficient asked for".
    coeff_ceiling: Option<usize>,
    /// A truncated coefficient loop is a *refusal* (inside `series`) rather
    /// than the requested prefix (everywhere else).
    series_mode: bool,
    /// Depth of the innermost `limit_inner` frame that handed control to a
    /// helper without a depth parameter of its own (Gruntz); its sub-limits
    /// continue from here instead of restarting at 0.
    pub(crate) depth: u32,
    /// Nesting of Gruntz attempts.
    pub(crate) gruntz_depth: u32,
    /// Nesting of `log`-scale-up rewrites.
    pub(crate) scale_ups: usize,
    /// Why this call ran out of room, if it did.
    stop: Option<StopCause>,
    /// A budget error has been reported to the engine in this call: by a
    /// failed checkpoint, or by a concluded failure whose stop was a budget.
    /// Kept apart from [`Self::stop`]'s precedence because L'Hôpital's
    /// "propagate or decline" decision reads exactly this.
    budget_reported: bool,
    /// The series refusal behind an `InvalidOrder` that is about to be
    /// returned.
    pub(crate) refusal: Option<SeriesRefusal>,
    /// The first sign the call needed and did not have.
    pub(crate) missing: Option<MissingAssumption>,
    /// Test-only: switch the truncated-power-series fast path off.
    #[cfg(test)]
    pub(crate) tps_disabled: bool,
}

impl LimitCtx {
    fn with(base_len: Option<usize>, coeff_ceiling: Option<usize>, series_mode: bool) -> Self {
        LimitCtx {
            base_len,
            coeff_ceiling,
            series_mode,
            depth: 0,
            gruntz_depth: 0,
            scale_ups: 0,
            stop: None,
            budget_reported: false,
            refusal: None,
            missing: None,
            #[cfg(test)]
            tps_disabled: false,
        }
    }

    /// The context of one top-level `limit` call: the work allowance is
    /// `max_growth` nodes from here, and the coefficient loops stop at the
    /// same place.
    pub(crate) fn for_limit(pool: &ExprPool, max_growth: usize) -> Self {
        let base = pool.len();
        Self::with(Some(base), Some(base.saturating_add(max_growth)), false)
    }

    /// The context of one `series` call: a truncated coefficient loop is a
    /// refusal, recorded in [`Self::refusal`].
    pub(crate) fn for_series(ceiling: usize) -> Self {
        Self::with(None, Some(ceiling), true)
    }

    /// An expansion context with a node ceiling and no refusal semantics
    /// (the Puiseux expander).
    pub(crate) fn with_ceiling(ceiling: usize) -> Self {
        Self::with(None, Some(ceiling), false)
    }

    /// An expansion context with no ceiling: the coefficient loop computes
    /// every coefficient asked for, stopping only for the ambient budget.
    pub(crate) fn unbounded() -> Self {
        Self::with(None, None, false)
    }

    /// Test-only: this context with the truncated-power-series fast path off.
    #[cfg(test)]
    pub(crate) fn without_tps(mut self) -> Self {
        self.tps_disabled = true;
        self
    }

    pub(crate) fn coeff_ceiling(&self) -> Option<usize> {
        self.coeff_ceiling
    }

    pub(crate) fn series_mode(&self) -> bool {
        self.series_mode
    }

    /// Record a stop, keeping the most specific one (see [`StopCause::rank`];
    /// equal rank: the latest).
    pub(crate) fn record_stop(&mut self, cause: StopCause) {
        match self.stop {
            Some(prev) if prev.rank() > cause.rank() => {}
            _ => self.stop = Some(cause),
        }
    }

    pub(crate) fn stop(&self) -> Option<StopCause> {
        self.stop
    }

    /// The predicted wall-clock trip recorded in this call, if any.
    pub(crate) fn predicted_wall_trip(&self) -> Option<BudgetError> {
        match self.stop {
            Some(StopCause::PredictedWall(b)) => Some(b),
            _ => None,
        }
    }

    /// `true` once this `limit` call has interned more than its allowance.
    fn work_exhausted(&self, pool: &ExprPool) -> bool {
        self.coeff_ceiling
            .is_some_and(|ceiling| self.base_len.is_some() && pool.len() > ceiling)
    }

    /// Cooperative checkpoint for the limit engine: honours [`crate::budget`]
    /// and the work allowance, recording which one stopped it.
    pub(crate) fn checkpoint(&mut self, pool: &ExprPool) -> Result<(), LimitError> {
        if let Err(e) = crate::budget::check() {
            self.record_stop(StopCause::Budget(e));
            self.budget_reported = true;
            return Err(LimitError::DepthExceeded);
        }
        if self.work_exhausted(pool) {
            self.record_stop(StopCause::NodeCeiling);
            return Err(LimitError::DepthExceeded);
        }
        Ok(())
    }

    /// Has this call run out of room — a stop recorded, or out of room right
    /// now (one last checkpoint)? The predicate behind [`Self::conclude`].
    fn out_of_room(&mut self, pool: &ExprPool) -> bool {
        self.stop.is_some() || self.checkpoint(pool).is_err()
    }

    /// A budget error was reported in this call, or the work allowance is
    /// spent. Unlike [`Self::out_of_room`] a node-ceiling *prediction* in the
    /// coefficient loop does not count: that stops one expansion, and the
    /// other rules still get their turn.
    pub(crate) fn budget_reported_or_work_exhausted(&self, pool: &ExprPool) -> bool {
        self.budget_reported || self.work_exhausted(pool)
    }

    /// The error a failed limit reports, given what stopped it.
    ///
    /// Every rule turns a failed sub-problem into "this rule does not apply",
    /// and the coefficient loop simply stops producing terms, so a call that
    /// ran out of room usually surfaces as `Unsupported` — true, but useless:
    /// it tells the caller to rewrite the problem when what they need is a
    /// larger budget. A failure in a call that recorded a stop, or that is out
    /// of room right now (one last checkpoint), is
    /// [`LimitError::DepthExceeded`]; the budget behind it, if any, is in
    /// [`Self::stop`].
    pub(crate) fn conclude(&mut self, e: LimitError, pool: &ExprPool) -> LimitError {
        if self.out_of_room(pool) {
            if self.stop.and_then(StopCause::budget).is_some() {
                self.budget_reported = true;
            }
            return LimitError::DepthExceeded;
        }
        e
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    fn wall(ms: u64) -> BudgetError {
        BudgetError::WallClock {
            limit: Duration::from_millis(ms),
            elapsed: Duration::from_millis(ms + 1),
        }
    }

    #[test]
    fn the_most_specific_stop_is_kept() {
        let mut ctx = LimitCtx::unbounded();
        ctx.record_stop(StopCause::NodeCeiling);
        ctx.record_stop(StopCause::Budget(wall(1)));
        assert_eq!(ctx.stop(), Some(StopCause::Budget(wall(1))));
        ctx.record_stop(StopCause::PredictedWall(wall(2)));
        ctx.record_stop(StopCause::Budget(wall(3)));
        ctx.record_stop(StopCause::NodeCeiling);
        assert_eq!(ctx.stop(), Some(StopCause::PredictedWall(wall(2))));
        assert_eq!(ctx.predicted_wall_trip(), Some(wall(2)));
    }

    #[test]
    fn a_failure_after_a_stop_is_reported_as_running_out_of_room() {
        let pool = ExprPool::new();
        let mut ctx = LimitCtx::for_limit(&pool, 1_000);
        assert!(matches!(
            ctx.conclude(LimitError::Unsupported, &pool),
            LimitError::Unsupported
        ));
        ctx.record_stop(StopCause::NodeCeiling);
        assert!(matches!(
            ctx.conclude(LimitError::Unsupported, &pool),
            LimitError::DepthExceeded
        ));
    }
}
