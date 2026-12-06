//! The M2 row of [`super::TIERS`]: `pdsolve` delegates a linear
//! second-order equation in two variables (and Cauchy data for it) to
//! [`crate::pde::second_order::solve_second_order_with`], which returns only
//! exactly verified answers; the dispatcher verifies them again.  Its
//! hypotheses (`c ≠ 0`, the region of a variable-type equation) become
//! [`SideCondition`]s.

use crate::deriv::log::SideCondition;
use crate::kernel::expr::PredicateKind;
use crate::kernel::{ExprData, ExprId, ExprPool};
use crate::pde::second_order::{solve_second_order_with, SecondOrderOptions};

use super::util::{simp, sub};
use super::{Candidate, Ctx, PdeSolutionKind};

/// The [`SideCondition`]s of an M2 hypothesis: `a ≠ b` is `NonZero(a − b)`,
/// `a > b` is `Positive(a − b)`, `a < b` is `Positive(b − a)`, and a
/// conjunction is each of its parts.  `None` when some part has no
/// [`SideCondition`] kind (`≤`, `≥`, a disjunction): that hypothesis is
/// stated in the steps only.
fn side_conditions(c: ExprId, pool: &ExprPool) -> Option<Vec<SideCondition>> {
    let ExprData::Predicate { kind, args } = pool.get(c) else {
        return None;
    };
    let diff = |a: ExprId, b: ExprId| {
        if b == pool.integer(0) {
            a
        } else {
            simp(sub(a, b, pool), pool)
        }
    };
    match kind {
        PredicateKind::Ne if args.len() == 2 => {
            Some(vec![SideCondition::NonZero(diff(args[0], args[1]))])
        }
        PredicateKind::Gt if args.len() == 2 => {
            Some(vec![SideCondition::Positive(diff(args[0], args[1]))])
        }
        PredicateKind::Lt if args.len() == 2 => {
            Some(vec![SideCondition::Positive(diff(args[1], args[0]))])
        }
        PredicateKind::And => {
            let mut out = Vec::new();
            for a in args {
                out.extend(side_conditions(a, pool)?);
            }
            Some(out)
        }
        _ => None,
    }
}

pub(crate) fn solve(ctx: &mut Ctx, pool: &ExprPool) -> Vec<Candidate> {
    let opts = SecondOrderOptions::new().with_prefix(&ctx.prefix);
    match solve_second_order_with(ctx.problem, &opts, pool) {
        Ok(s) => {
            let mut steps = vec![format!("M2 method: {}", s.method)];
            steps.extend(s.steps.iter().cloned());
            let mut side = Vec::new();
            for &c in &s.conditions {
                let is_ne = pool.with(c, |d| {
                    matches!(
                        d,
                        ExprData::Predicate {
                            kind: PredicateKind::Ne,
                            ..
                        }
                    )
                });
                let typed = side_conditions(c, pool);
                // A region is named in the steps too (as is a hypothesis
                // with no side-condition kind); `c ≠ 0` is not.
                if !(is_ne && typed.is_some()) {
                    steps.push(format!("valid on {}", pool.display(c)));
                }
                side.extend(typed.into_iter().flatten());
            }
            vec![Candidate {
                value: s.solution,
                implicit: false,
                kind: if s.kind == "general" {
                    PdeSolutionKind::General
                } else {
                    PdeSolutionKind::Particular
                },
                constants: s.parameters.clone(),
                side_conditions: side,
                steps,
                general: None,
            }]
        }
        Err(e) => {
            ctx.fail(format!("second_order: {e}"));
            Vec::new()
        }
    }
}
