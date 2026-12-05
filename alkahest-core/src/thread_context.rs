//! Carrying a thread's ambient state to the threads it hands work to.
//!
//! Several pieces of state that change what an engine computes live in
//! thread-locals: the active [`crate::budget`] frame (and whether interrupt
//! points are armed), and the ambient assumptions of
//! [`crate::simplify::assumptions::enter_assumptions`]. A thread that moves
//! work elsewhere — a fresh stack segment in `simplify::stack`, a rayon
//! worker in `simplify::parallel` or `simplify::redex` — must
//! carry them, or the work below the hand-off runs unbudgeted and forgets
//! `assuming(x > 0)`.
//!
//! [`ThreadContext::capture`] snapshots that state on the handing thread;
//! [`ThreadContext::enter`] puts it in place on the receiving thread for the
//! life of the returned guard. Dropping the `ThreadContext` (on the capturing
//! thread, once the workers are joined) charges the steps the workers spent to
//! the captured budget frame and passes on a trip they recorded under an
//! armed block — so a hand-off is invisible to the budget's accounting.
//!
//! Public so that a binding which moves a call onto a worker thread of its own
//! (the Python layer's interruptible workers) can carry the same state.
//!
//! Memo tables are deliberately not carried: a memo is keyed by the thread
//! that fills it, and sharing one would need locking that costs more than the
//! hits it saves; a worker simply starts with an empty memo, which changes how
//! fast it answers but never what.

use crate::budget::{Handoff, HandoffGuard};
use crate::simplify::assumptions::{AmbientScope, AmbientSnapshot};

/// The ambient state of one thread, for the threads it hands work to.
///
/// `Send + Sync`: one capture may be entered by several workers at once.
pub struct ThreadContext {
    budget: Handoff,
    ambient: AmbientSnapshot,
}

/// The state a [`ThreadContext`] put in place; restores the thread on drop.
#[must_use = "the context is only in place while the guard lives"]
pub struct Entered<'a> {
    // Dropped in declaration order: assumptions first, then the budget frame —
    // the reverse of `enter`.
    _ambient: AmbientScope,
    _budget: HandoffGuard<'a>,
}

impl ThreadContext {
    /// Snapshot the current thread's budget frame and ambient assumptions.
    pub fn capture() -> Self {
        ThreadContext {
            budget: Handoff::capture(),
            ambient: AmbientSnapshot::capture(),
        }
    }

    /// Put the captured state in place on the current thread until the guard
    /// is dropped.
    pub fn enter(&self) -> Entered<'_> {
        let budget = self.budget.enter();
        let ambient = self.ambient.enter();
        Entered {
            _ambient: ambient,
            _budget: budget,
        }
    }

    /// Run `f` under the captured state.
    pub fn run<R>(&self, f: impl FnOnce() -> R) -> R {
        let _entered = self.enter();
        f()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::budget::{self, Budget};
    use crate::kernel::{Domain, ExprPool};
    use crate::simplify::assumptions::{ambient_assumptions_active, enter_assumptions};

    #[test]
    fn a_worker_sees_the_budget_and_the_assumptions() {
        let pool = ExprPool::new();
        let x = pool.symbol("x", Domain::Real);
        let mut ctx = crate::simplify::assumptions::AssumptionContext::new();
        ctx.refine(
            pool.predicate(
                crate::kernel::expr::PredicateKind::Gt,
                vec![x, pool.integer(0_i32)],
            ),
            &pool,
        )
        .unwrap();
        let _scope = enter_assumptions(&ctx, &pool);
        let _budget = budget::enter(Budget::new().with_max_steps(1_000));
        let captured = ThreadContext::capture();
        let pool_ref = &pool;
        let (active, assumed) = std::thread::scope(|s| {
            s.spawn(|| {
                // A fresh thread starts with neither.
                assert!(!budget::is_active());
                assert!(!ambient_assumptions_active(pool_ref));
                captured.run(|| (budget::is_active(), ambient_assumptions_active(pool_ref)))
            })
            .join()
            .unwrap()
        });
        assert!(active, "the worker ran unbudgeted");
        assert!(assumed, "the worker lost the ambient assumptions");
    }

    #[test]
    fn worker_steps_are_charged_back_to_the_captured_frame() {
        let _budget = budget::enter(Budget::new().with_max_steps(10));
        let captured = ThreadContext::capture();
        std::thread::scope(|s| {
            s.spawn(|| {
                captured.run(|| {
                    for _ in 0..8 {
                        budget::check().unwrap();
                    }
                })
            })
            .join()
            .unwrap()
        });
        drop(captured);
        // 8 spent on the worker, so the 3rd step here passes the limit of 10.
        assert!(budget::check().is_ok());
        assert!(budget::check().is_ok());
        assert!(matches!(
            budget::check(),
            Err(budget::BudgetError::Steps { .. })
        ));
    }

    #[test]
    fn a_trip_under_an_armed_block_reaches_the_arming_thread() {
        let _budget = budget::enter(Budget::new().with_max_steps(1));
        let armed = budget::arm();
        let captured = ThreadContext::capture();
        std::thread::scope(|s| {
            s.spawn(|| captured.run(|| while !budget::interrupted() {}))
                .join()
                .unwrap()
        });
        drop(captured);
        assert!(armed.trip().is_some(), "the worker's trip was lost");
    }

    /// End to end: an `exp(log x)` buried deeper than one stack segment is
    /// rewritten on a segment thread. Under `x > 0` it is the certified
    /// `exp_of_log`; on a segment that had lost the ambient assumptions it
    /// came out as the withheld `exp_of_log_nonzero` instead.
    #[test]
    fn a_deep_rewrite_sees_the_ambient_assumptions() {
        let pool = ExprPool::new();
        let x = pool.symbol("x", Domain::Real);
        let mut ctx = crate::simplify::assumptions::AssumptionContext::new();
        ctx.refine(
            pool.predicate(
                crate::kernel::expr::PredicateKind::Gt,
                vec![x, pool.integer(0_i32)],
            ),
            &pool,
        )
        .unwrap();
        let _scope = enter_assumptions(&ctx, &pool);
        let mut e = pool.func("exp", vec![pool.func("log", vec![x])]);
        for i in 0..200 {
            e = pool.func(if i % 2 == 0 { "sin" } else { "cos" }, vec![e]);
        }
        let out = crate::simplify::full::simplify_full(e, &pool);
        let rules: Vec<&str> = out.log.steps().iter().map(|s| s.rule_name).collect();
        assert!(rules.contains(&"exp_of_log"), "{rules:?}");
        assert!(!rules.contains(&"exp_of_log_nonzero"), "{rules:?}");
    }
}
