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
//! [`ThreadContext::enter`] makes it the receiving thread's *exact* state for
//! the life of the returned guard — replacing whatever the thread had, an
//! empty capture included — and the guard puts the thread's own state back.
//! Exactness matters on a rayon pool: a worker blocked inside one call's job
//! (a nested `par_iter`) steals jobs of other, unrelated calls, and each of
//! those must run under its own caller's budget and assumptions, not under
//! the job it was stolen into.
//!
//! Dropping the `ThreadContext` (on the capturing thread, once the workers
//! are joined) charges the steps the workers spent to the captured budget
//! frame and records a budget trip a worker left behind, armed or not — so a
//! hand-off is invisible to the budget's accounting and to the bindings that
//! read the trip.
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
/// `Sync` but not `Send`: one capture may be entered by several workers at
/// once through a shared reference, but the value itself stays on (and is
/// dropped on) the thread that captured it, which is where the workers' steps
/// and trip are charged. Share it as `&ThreadContext`.
pub struct ThreadContext {
    budget: Handoff,
    ambient: AmbientSnapshot,
    _not_send: std::marker::PhantomData<std::sync::MutexGuard<'static, ()>>,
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
            _not_send: std::marker::PhantomData,
        }
    }

    /// Make the captured state the current thread's exact state until the
    /// guard is dropped (see the module docs).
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

    /// A worker blocked inside one call's job (a nested `par_iter`) steals
    /// jobs of unrelated calls. Each must run under *its own* caller's state:
    /// here thread B's jobs (no budget, no assumptions, nothing armed) are
    /// stolen into thread A's jobs (`x > 0`, a step budget, armed). An
    /// overlay `enter` (and a no-op for an empty capture) let about a third
    /// of B's jobs see A's assumptions, budget and armed flag. Not a data
    /// race, so ThreadSanitizer cannot see it.
    #[cfg(feature = "parallel")]
    #[test]
    fn a_stolen_job_never_sees_the_state_of_the_job_it_was_stolen_into() {
        use rayon::prelude::*;
        use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

        let tp = rayon::ThreadPoolBuilder::new()
            .num_threads(4)
            .build()
            .unwrap();
        let pool = ExprPool::new();
        let x = pool.symbol("x", Domain::Real);
        let mut assumed = crate::simplify::assumptions::AssumptionContext::new();
        assumed
            .refine(
                pool.predicate(
                    crate::kernel::expr::PredicateKind::Gt,
                    vec![x, pool.integer(0_i32)],
                ),
                &pool,
            )
            .unwrap();
        let done = AtomicBool::new(false);
        let (seen, leaked) = (AtomicUsize::new(0), AtomicUsize::new(0));
        let spin = || {
            let mut acc = 0u64;
            for i in 0..2_000u64 {
                acc = std::hint::black_box(acc.wrapping_add(i));
            }
            acc
        };
        std::thread::scope(|s| {
            s.spawn(|| {
                let _assumed = enter_assumptions(&assumed, &pool);
                let _budget = budget::enter(Budget::new().with_max_steps(1 << 40));
                let _armed = budget::arm();
                let outer = ThreadContext::capture();
                for _ in 0..8 {
                    // A job injected into the pool from outside carries its
                    // caller's state the way every entry point does: captured
                    // on the calling thread, entered on the worker.
                    tp.install(|| {
                        outer.run(|| {
                            let mid = ThreadContext::capture();
                            (0..32).into_par_iter().for_each(|_| {
                                mid.run(|| {
                                    let inner = ThreadContext::capture();
                                    (0..8).into_par_iter().for_each(|_| {
                                        inner.run(|| {
                                            spin();
                                        })
                                    });
                                })
                            });
                        })
                    });
                }
                done.store(true, Ordering::SeqCst);
            });
            s.spawn(|| {
                let mine = ThreadContext::capture();
                while !done.load(Ordering::SeqCst) {
                    tp.install(|| {
                        mine.run(|| {
                            let inner = ThreadContext::capture();
                            (0..64).into_par_iter().for_each(|_| {
                                inner.run(|| {
                                    spin();
                                    seen.fetch_add(1, Ordering::Relaxed);
                                    if ambient_assumptions_active(&pool)
                                        || budget::is_active()
                                        || budget::is_armed()
                                    {
                                        leaked.fetch_add(1, Ordering::Relaxed);
                                    }
                                })
                            });
                        })
                    });
                }
            });
        });
        assert!(seen.load(Ordering::Relaxed) > 0);
        assert_eq!(
            leaked.load(Ordering::Relaxed),
            0,
            "{} of {} jobs ran under another call's state",
            leaked.load(Ordering::Relaxed),
            seen.load(Ordering::Relaxed)
        );
    }

    /// A trip recorded on a worker while nothing is armed still reaches the
    /// caller, as it would had the work run on the caller's thread: a
    /// binding reading the trip raises BudgetExceededError, not the carrier
    /// variant's ordinary error.
    #[test]
    fn an_unarmed_trip_reaches_the_capturing_thread() {
        budget::clear_trip();
        let captured = ThreadContext::capture();
        std::thread::scope(|s| {
            s.spawn(|| captured.run(|| budget::record_trip(budget::BudgetError::Cancelled.into())))
                .join()
                .unwrap()
        });
        drop(captured);
        assert!(budget::take_trip().is_some(), "the worker's trip was lost");
    }

    /// A trip the worker's *own* thread already held (from the job it is
    /// running underneath) is neither handed to this caller nor lost.
    #[test]
    fn a_stale_trip_on_the_worker_is_not_forwarded() {
        budget::clear_trip();
        let captured = ThreadContext::capture();
        std::thread::scope(|s| {
            s.spawn(|| {
                budget::record_trip(budget::BudgetError::Cancelled.into());
                captured.run(|| {
                    assert_eq!(budget::take_trip(), None, "the job inherited a stale trip");
                });
                assert!(
                    budget::take_trip().is_some(),
                    "the worker's own trip was lost"
                );
            })
            .join()
            .unwrap()
        });
        drop(captured);
        assert_eq!(budget::take_trip(), None);
    }

    /// Assumption scopes dropped out of order each remove their own frame.
    #[test]
    fn an_assumption_scope_dropped_out_of_order_removes_its_own_frame() {
        let pool = ExprPool::new();
        let other = ExprPool::new();
        let x = pool.symbol("x", Domain::Real);
        let y = other.symbol("y", Domain::Real);
        let ctx_for = |p: &ExprPool, v| {
            let mut c = crate::simplify::assumptions::AssumptionContext::new();
            c.refine(
                p.predicate(
                    crate::kernel::expr::PredicateKind::Gt,
                    vec![v, p.integer(0_i32)],
                ),
                p,
            )
            .unwrap();
            c
        };
        let outer = enter_assumptions(&ctx_for(&pool, x), &pool);
        let inner = enter_assumptions(&ctx_for(&other, y), &other);
        drop(outer);
        assert!(
            !ambient_assumptions_active(&pool),
            "the outer frame survived"
        );
        assert!(
            ambient_assumptions_active(&other),
            "the inner frame was popped"
        );
        drop(inner);
        assert!(!ambient_assumptions_active(&other));
    }
}
