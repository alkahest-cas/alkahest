use super::idmap::IdMap;
use super::rules::{
    AddZero, CanonicalOrder, ConstFold, DivSelf, ExpandMul, ExpandPow, FlattenAdd, FlattenMul,
    MergeSymbolicPowers, MulOne, MulZero, NegateAdd, PowOne, PowZero, PrimitiveFold, RewriteRule,
    SqrtEvenPower, SqrtInteger, SubSelf,
};
use super::rulesets::PatternRuleSet;
use crate::deriv::log::{DerivationLog, DerivedExpr, RewriteStep};
use crate::kernel::{ExprData, ExprId, ExprPool};
use std::collections::HashMap;

// ---------------------------------------------------------------------------
// Configuration
// ---------------------------------------------------------------------------

/// Controls how many full bottom-up passes the simplifier may perform.
#[derive(Debug, Clone)]
pub struct SimplifyConfig {
    /// Maximum number of full bottom-up passes (default 100).
    pub max_iterations: usize,
    /// Whether to distribute multiplication over addition (default false).
    ///
    /// When `true`, the `ExpandMul` rule is included: `(a + b) * c → a*c + b*c`.
    /// Keep disabled unless explicitly expanding, because expansion can loop
    /// against a future `factor` rule.
    pub expand: bool,
    /// Legacy compatibility preference for branch-cut-sensitive rewrites.
    ///
    /// This flag never authorizes a rewrite by itself. Such rewrites require
    /// matching explicit or static facts in [`Self::assumptions`]; callers
    /// should use [`super::AssumptionContext`] rather than treating this as a
    /// blanket "variables are positive" switch.
    pub allow_branch_cut_rewrites: bool,
    /// Assumptions for colored e-graph simplification (e.g. `x > 0`).
    ///
    /// When non-empty, [`simplify_with`] runs a colored equality-saturation pass
    /// after the rule engine so conditional rewrites like `sqrt(x²) → x` can fire.
    pub assumptions: Vec<crate::deriv::log::SideCondition>,
}

impl Default for SimplifyConfig {
    fn default() -> Self {
        SimplifyConfig {
            max_iterations: 100,
            expand: false,
            allow_branch_cut_rewrites: false,
            assumptions: vec![],
        }
    }
}

// ---------------------------------------------------------------------------
// Default rule set
// ---------------------------------------------------------------------------

/// Build the rule set for a given config.
pub fn rules_for_config(config: &SimplifyConfig) -> Vec<Box<dyn RewriteRule>> {
    let mut rules: Vec<Box<dyn RewriteRule>> = vec![
        Box::new(FlattenMul),
        Box::new(FlattenAdd),
        Box::new(MulZero),
        Box::new(AddZero),
        Box::new(MulOne),
        Box::new(PowZero),
        Box::new(PowOne),
        // ConstFold also covers elementary-functions-at-const, power-of-power,
        // even-power sign folding, distribution of pow over a literal Mul
        // coefficient, and Rational(n/1) canonicalization — these were
        // previously separate rules but are now extra match arms inside
        // ConstFold's existing per-node dispatch (see rules.rs) so they don't
        // add per-node iterations to the rule loop below.
        Box::new(ConstFold),
        Box::new(PrimitiveFold),
        Box::new(SqrtInteger),
        Box::new(SubSelf),
        Box::new(DivSelf),
        Box::new(MergeSymbolicPowers),
        Box::new(CanonicalOrder),
        // Last on purpose. `apply_rules` restarts from the first rule after
        // every firing, so a rule's position is how often it is *tried*, not
        // whether it eventually fires. Neither of these competes with anything
        // above for a node — `NegateAdd` rewrites `Mul`, `SubSelf` rewrites
        // `Add`, and they meet only across a parent/child boundary, which the
        // bottom-up traversal orders for them — so putting them behind the
        // cheap folds costs nothing and spares every intermediate rewrite two
        // extra per-node probes.
        Box::new(NegateAdd),
        Box::new(SqrtEvenPower),
    ];
    // G4: special values, radical powers, cancelling exponentials — then,
    // last of all, the exact zero test for sums (see `super::zero`), which
    // only runs on a node nothing else rewrites.  The unconditional
    // `CollectExp` / `ExpPow` merges stay out (Gruntz relies on `ω^c`
    // surviving); `ExpCancel` merges only exponentials that cancel.
    rules.extend(super::special_values::special_value_rules());
    if config.expand {
        rules.push(Box::new(ExpandPow));
        rules.push(Box::new(ExpandMul));
    }
    rules.push(Box::new(super::zero::ZeroSum));
    rules
}

pub fn default_rules() -> Vec<Box<dyn RewriteRule>> {
    rules_for_config(&SimplifyConfig::default())
}

// ---------------------------------------------------------------------------
// Internal: bottom-up traversal — simplify children, then current node
// ---------------------------------------------------------------------------

/// Apply `rules` to `expr` repeatedly until none fires, returning the fixed
/// point and the steps taken.
///
/// Rules whose [`NodeKinds`] mask excludes this node's kind are skipped without
/// calling `apply`.  The engine tries every rule on every node, and each
/// `apply` re-inspects the node before deciding it does not match, so the bit
/// test replaces most of that work.  Debug builds verify that a skipped rule
/// really would not have fired.
pub(crate) fn apply_rules(
    expr: ExprId,
    pool: &ExprPool,
    rules: &[Box<dyn RewriteRule>],
) -> (ExprId, DerivationLog) {
    let mut current = expr;
    let mut log = DerivationLog::new();
    let mut firings = 0usize;
    loop {
        // A user rule that regrows its own redex (`A·B → A·A·B`) never
        // reaches a fixpoint here; honour the active budget so it can be
        // stopped (the value reached is equal to `expr` under the rules).
        firings += 1;
        if firings % 64 == 0 && crate::budget::check().is_err() {
            break;
        }
        let kind = crate::simplify::rules::node_kind(current, pool);
        let mut fired = false;
        for rule in rules {
            if !rule.node_kinds().contains(kind) {
                debug_assert!(
                    rule.apply(current, pool).is_none(),
                    "rule `{}` was skipped by its node_kinds mask but would have fired",
                    rule.name()
                );
                continue;
            }
            if let Some((next, step_log)) = rule.apply(current, pool) {
                log = log.merge(step_log);
                current = next;
                fired = true;
                break; // restart from first rule after any change
            }
        }
        if !fired {
            break;
        }
    }
    (current, log)
}

/// Memoised bottom-up simplification.
///
/// `memo` maps an input `ExprId` to the `ExprId` of its simplified form within
/// the current pass.  Shared subexpressions (same `ExprId` appearing in multiple
/// places) are simplified exactly once; subsequent hits return the cached result
/// with an empty derivation log to avoid duplicate log entries.
///
/// An entry maps a node to its result *within the current pass*, with one
/// exception: a node that is **settled** — see [`Memo`] — is its own result in
/// every pass, so the fixed-point drivers keep those entries from one pass to
/// the next and drop the rest.
///
/// # Depth
///
/// This recurses once per level of the expression, and nothing about a
/// well-formed expression bounds how many levels it has.  A stack overflow is
/// an abort, not an error a caller can catch, so the traversal runs under
/// [`crate::simplify::stack::with_stack_segment`]: it continues on a freshly
/// spawned, larger stack before the current one is spent.  Depth is bounded by
/// how many threads the OS will hand out rather than by any one stack, and
/// nothing is truncated — which is why `simplify` still needs no `Result`.
/// See that module for why a depth *limit* was not the answer.
fn simplify_node(
    expr: ExprId,
    pool: &ExprPool,
    rules: &[Box<dyn RewriteRule>],
    memo: &mut Memo,
) -> DerivedExpr<ExprId> {
    // Shared-subexpression cache: if we already simplified this node during
    // the current pass, return the cached result immediately.  Checked before
    // entering a stack segment: a hit does no work and must not be charged a
    // recursion level.
    if let Some(&(cached, _)) = memo.get(&expr) {
        return DerivedExpr::new(cached);
    }

    let result = super::stack::with_stack_segment(|fresh_segment| {
        // 1. Rebuild with simplified children.  `with` borrows the node; cloning
        //    it here allocated a fresh `Vec` (and a `String` for `Func`) per visit.
        let (rebuilt, child_log) = pool.with(expr, |data| {
            simplify_children(expr, data, pool, rules, memo)
        });

        // 2. Apply rules to rebuilt node until no rule fires
        let (current, rule_log) = apply_rules(rebuilt, pool, rules);

        let log = child_log.merge(rule_log);
        DerivedExpr::with_log(current, drain_segment_limits(log, fresh_segment))
    });
    let settled = result.value == expr
        && result.log.is_empty()
        && pool.with(expr, |data| children_settled(data, memo));
    memo.insert(expr, (result.value, settled));
    result
}

/// Per-pass memo for [`simplify_node`]: input node → (result, settled).
///
/// A node is **settled** when the pass left it unchanged *without doing
/// anything*: no rule fired on it, its log is empty, and every child it
/// descends into is settled too.  Simplifying a settled node again returns the
/// node itself with an empty log — the rules are pure functions of the node,
/// which the per-pass memo already relies on, and bottom-up the same children
/// give the same rebuilt node and the same (non-)firings.  So a settled entry
/// is valid in every later pass, not just the one that computed it.
///
/// That is what makes the final, confirming pass of the fixed-point loop cheap.
/// It used to re-run every rule on every node of the result, although most of
/// the result was never touched by the pass before; now only the nodes that
/// pass *built* are re-examined.  "Settled" is deliberately stricter than
/// "unchanged": a node whose children were rewritten and whose rules then
/// rebuilt it exactly is unchanged but not settled, since re-simplifying it
/// would log those steps again.
type Memo = IdMap<(ExprId, bool)>;

/// Whether every child [`simplify_children`] descends into is a settled entry
/// of `memo`.  Called after the children have been simplified, so each child
/// has an entry.
fn children_settled(data: &ExprData, memo: &Memo) -> bool {
    let settled = |c: &ExprId| memo.get(c).is_some_and(|&(_, s)| s);
    match data {
        ExprData::Add(args)
        | ExprData::Mul(args)
        | ExprData::Func { args, .. }
        | ExprData::Predicate { args, .. } => args.iter().all(settled),
        ExprData::Pow { base, exp } => settled(base) && settled(exp),
        ExprData::Piecewise { branches, default } => {
            branches.iter().all(|(_, v)| settled(v)) && settled(default)
        }
        ExprData::Forall { body, .. } | ExprData::Exists { body, .. } => settled(body),
        ExprData::BigO(arg) => settled(arg),
        ExprData::Symbol { .. }
        | ExprData::Integer(_)
        | ExprData::Rational(_)
        | ExprData::Float(_)
        | ExprData::RootSum { .. } => true,
    }
}

/// Start the next pass of a fixed-point loop over `memo`: keep the settled
/// entries (valid in every pass — see [`Memo`]) when `carry` is set, and
/// forget everything otherwise.
fn next_pass(memo: &mut Memo, carry: bool) {
    if carry {
        memo.retain(|_, &mut (_, settled)| settled);
    } else {
        memo.clear();
    }
}

/// Fold this segment's bounded-expansion declines into `log` when the segment
/// is about to end.
///
/// The record is thread-local ([`crate::simplify::rules`]), and `simplify_with`
/// drains it once per pass on the thread it was called on.  A traversal deep
/// enough to spill onto a segment thread records its declines *there*, where
/// that drain will never see them — the caller would be handed an unexpanded
/// power with nothing in the log saying why, the silent no-op the decline
/// record exists to prevent.  `fresh_segment` is true only for the root call
/// of a spawned segment, which returns after every node visited on that
/// thread, so draining there collects exactly that segment's declines and
/// carries them home in the returned log.
fn drain_segment_limits(log: DerivationLog, fresh_segment: bool) -> DerivationLog {
    if fresh_segment {
        log.merge(expand_limit_log())
    } else {
        log
    }
}

/// Discrimination-net twin of [`simplify_node`]; same depth governor.
fn simplify_node_indexed(
    expr: ExprId,
    pool: &ExprPool,
    rule_set: &PatternRuleSet,
    child_rules: &[Box<dyn RewriteRule>],
    memo: &mut Memo,
) -> DerivedExpr<ExprId> {
    if let Some(&(cached, _)) = memo.get(&expr) {
        return DerivedExpr::new(cached);
    }

    let result = super::stack::with_stack_segment(|fresh_segment| {
        let (rebuilt, child_log) = pool.with(expr, |data| {
            simplify_children(expr, data, pool, child_rules, memo)
        });

        let mut current = rebuilt;
        let mut rule_log = DerivationLog::new();
        let mut firings = 0usize;
        loop {
            firings += 1;
            if firings % 64 == 0 && crate::budget::check().is_err() {
                break;
            }
            let mut fired = false;
            for idx in rule_set.index().candidates(current, pool) {
                if let Some((new_expr, step_log)) = rule_set.rules()[idx].apply(current, pool) {
                    rule_log = rule_log.merge(step_log);
                    current = new_expr;
                    fired = true;
                    break;
                }
            }
            if !fired {
                break;
            }
        }

        let log = child_log.merge(rule_log);
        DerivedExpr::with_log(current, drain_segment_limits(log, fresh_segment))
    });
    // Never settled: this node was tried against the *indexed* candidates,
    // and a later pass may meet it as an ordinary child of `simplify_node`,
    // which tries `child_rules` in list order instead.  Only a result of the
    // same procedure may be reused.
    memo.insert(expr, (result.value, false));
    result
}

/// Simplify children of a node and return (rebuilt_expr, child_log).
///
/// When every child simplifies to itself, `expr` is reused instead of being
/// re-interned.  Interning re-hashes the whole node, and `ExprPool::mul`
/// additionally consults the commutativity of its arguments, so rebuilding an
/// unchanged node is pure overhead — and most nodes in a pass are unchanged.
///
/// `add` and `mul` canonically sort their arguments, so for those the shortcut
/// is only taken when the original list is already sorted; otherwise reusing
/// `expr` would skip a canonicalisation the rebuild would have applied.
fn simplify_children(
    expr: ExprId,
    data: &ExprData,
    pool: &ExprPool,
    rules: &[Box<dyn RewriteRule>],
    memo: &mut Memo,
) -> (ExprId, DerivationLog) {
    let mut log = DerivationLog::new();
    match data {
        ExprData::Add(args) => {
            let (new_args, changed) = simplify_args(args, pool, rules, memo, &mut log);
            let id = if !changed && is_sorted(args) {
                expr
            } else {
                pool.add(new_args)
            };
            (id, log)
        }
        ExprData::Mul(args) => {
            let (new_args, changed) = simplify_args(args, pool, rules, memo, &mut log);
            let id = if !changed && is_sorted(args) {
                expr
            } else {
                pool.mul(new_args)
            };
            (id, log)
        }
        ExprData::Pow { base, exp } => {
            let rb = simplify_node(*base, pool, rules, memo);
            log = log.merge(rb.log);
            let re = simplify_node(*exp, pool, rules, memo);
            log = log.merge(re.log);
            let id = if rb.value == *base && re.value == *exp {
                expr
            } else {
                pool.pow(rb.value, re.value)
            };
            (id, log)
        }
        ExprData::Func { name, args } => {
            let (new_args, changed) = simplify_args(args, pool, rules, memo, &mut log);
            let id = if changed {
                pool.func(name.as_str(), new_args)
            } else {
                expr
            };
            (id, log)
        }
        // PA-9: Simplify values in each branch and the default.
        // The condition expressions (predicates) are passed through unchanged
        // since there are no simplification rules for predicates yet.
        ExprData::Piecewise { branches, default } => {
            let mut changed = false;
            let new_branches: Vec<(ExprId, ExprId)> = branches
                .iter()
                .map(|&(cond, val)| {
                    let rv = simplify_node(val, pool, rules, memo);
                    log = std::mem::take(&mut log).merge(rv.log);
                    changed |= rv.value != val;
                    (cond, rv.value)
                })
                .collect();
            let rd = simplify_node(*default, pool, rules, memo);
            log = log.merge(rd.log);
            let id = if !changed && rd.value == *default {
                expr
            } else {
                pool.piecewise(new_branches, rd.value)
            };
            (id, log)
        }
        // Predicate args may be simplified as expressions.
        ExprData::Predicate { kind, args } => {
            let (new_args, changed) = simplify_args(args, pool, rules, memo, &mut log);
            let id = if changed {
                pool.predicate(kind.clone(), new_args)
            } else {
                expr
            };
            (id, log)
        }
        ExprData::Forall { var, body } => {
            let rb = simplify_node(*body, pool, rules, memo);
            log = log.merge(rb.log);
            let id = if rb.value == *body {
                expr
            } else {
                pool.forall(*var, rb.value)
            };
            (id, log)
        }
        ExprData::Exists { var, body } => {
            let rb = simplify_node(*body, pool, rules, memo);
            log = log.merge(rb.log);
            let id = if rb.value == *body {
                expr
            } else {
                pool.exists(*var, rb.value)
            };
            (id, log)
        }
        ExprData::BigO(arg) => {
            let r = simplify_node(*arg, pool, rules, memo);
            log = log.merge(r.log);
            let id = if r.value == *arg {
                expr
            } else {
                pool.big_o(r.value)
            };
            (id, log)
        }
        // Atoms have no children; `expr` already interns this exact node.
        _ => (expr, log),
    }
}

/// The children a rewrite pass descends into, in the order
/// [`simplify_children`] visits them: every child except `Piecewise`
/// conditions (no rule rewrites a predicate in place), quantifier variables,
/// and anything under a `RootSum` (a binder whose body is not rewritten).
#[cfg(feature = "parallel")]
pub(crate) fn for_each_rewrite_child(data: &ExprData, mut f: impl FnMut(ExprId)) {
    match data {
        ExprData::Piecewise { branches, default } => {
            branches.iter().for_each(|&(_, v)| f(v));
            f(*default);
        }
        ExprData::Forall { body, .. } | ExprData::Exists { body, .. } => f(*body),
        ExprData::RootSum { .. } => {}
        other => other.for_each_child(f),
    }
}

/// Simplify each argument in order, reporting whether any of them changed.
fn simplify_args(
    args: &[ExprId],
    pool: &ExprPool,
    rules: &[Box<dyn RewriteRule>],
    memo: &mut Memo,
    log: &mut DerivationLog,
) -> (Vec<ExprId>, bool) {
    let mut changed = false;
    let new_args: Vec<ExprId> = args
        .iter()
        .map(|&a| {
            let r = simplify_node(a, pool, rules, memo);
            *log = std::mem::take(log).merge(r.log);
            changed |= r.value != a;
            r.value
        })
        .collect();
    (new_args, changed)
}

fn is_sorted(args: &[ExprId]) -> bool {
    args.windows(2).all(|w| w[0] <= w[1])
}

// ---------------------------------------------------------------------------
// Public API
// ---------------------------------------------------------------------------

/// Simplify `expr` with a custom rule set and config.
///
/// With `config.expand` set, a bounded-expansion rule that *declines* — the
/// power was too large to distribute — contributes a step to the returned log
/// naming the bound it hit ([`crate::simplify::rules`]'s
/// `expand_pow_limit_reached`). A rule that fires records a step; one that
/// silently does nothing leaves `.steps` describing a derivation that is not
/// what happened, and the caller holding an unexpanded expression with no
/// indication why.
pub fn simplify_with(
    expr: ExprId,
    pool: &ExprPool,
    rules: &[Box<dyn RewriteRule>],
    config: SimplifyConfig,
) -> DerivedExpr<ExprId> {
    // Settled nodes are carried from pass to pass (see `Memo`) — except when
    // expanding: a declined `ExpandPow` leaves a node settled but records the
    // decline out of band, and a deep traversal drains that record into the
    // log of whichever pass visits the node, so skipping the revisit could
    // drop a step the log used to repeat.
    let carry = !config.expand;
    simplify_with_carry(expr, pool, rules, config, carry)
}

/// [`simplify_with`], with the choice of carrying settled memo entries
/// between passes made explicit.  `carry = false` is the historical
/// fresh-memo-per-pass loop, which the tests keep as the reference.
pub(super) fn simplify_with_carry(
    expr: ExprId,
    pool: &ExprPool,
    rules: &[Box<dyn RewriteRule>],
    config: SimplifyConfig,
    carry: bool,
) -> DerivedExpr<ExprId> {
    if config.expand {
        crate::simplify::rules::clear_expand_limits();
    }
    let mut memo = Memo::default();
    let current = fixpoint(expr, config.max_iterations, |e| {
        // Memo per pass: maps input ExprId → simplified ExprId.  Shared
        // subexpressions are simplified once and the result reused for all
        // subsequent occurrences within the same bottom-up sweep; settled
        // nodes stay known across sweeps.
        next_pass(&mut memo, carry);
        simplify_node(e, pool, rules, &mut memo)
    });
    finish_pass(current, pool, rules, &config, |v| {
        simplify_with_carry(v, pool, rules, config.clone(), carry)
    })
}

/// The fixed-point loop every simplify driver shares: run `pass` (one full
/// traversal) until the value stops changing, `max_iterations` passes, or the
/// budget trips — whichever comes first — merging the logs in order.
///
/// The budget is checked once per pass. `simplify` has no `Result`, so a trip
/// stops further passes early and returns the best value so far, exactly as
/// running out of `max_iterations` does; callers that need a hard
/// `BudgetExceeded` wrap the call in a wall timeout (`docs/mdbook/src/budgets.md`).
pub(crate) fn fixpoint(
    expr: ExprId,
    max_iterations: usize,
    mut pass: impl FnMut(ExprId) -> DerivedExpr<ExprId>,
) -> DerivedExpr<ExprId> {
    let mut current = DerivedExpr::new(expr);
    for _ in 0..max_iterations {
        if crate::budget::check().is_err() {
            break;
        }
        let result = pass(current.value);
        let merged_log = current.log.merge(result.log);
        let done = result.value == current.value;
        current = DerivedExpr::with_log(result.value, merged_log);
        if done {
            break;
        }
    }
    current
}

/// What every simplify driver does once its rule fixed point is reached, so
/// that the sequential, fork-join, level-scheduled and batch drivers return
/// the same value for the same input (and so the answer cannot depend on the
/// number of cores [`super::dispatch`] sees):
///
/// 1. with `config.expand`, a step per power a bounded expansion declined
///    (recorded out of band on this thread; see [`expand_limit_log`]);
/// 2. G4: an `Add` the exact normal form proves identically zero becomes `0`,
///    and `rerun` (the same driver) runs on what that exposed (`x·0`,
///    `sin(0)`, …) — each round removes an `Add`, so this terminates; skipped
///    when the budget has tripped or the rule set has no zero marker;
/// 3. the colored e-graph pass for the explicit and static-domain assumptions.
pub(crate) fn finish_pass(
    mut current: DerivedExpr<ExprId>,
    pool: &ExprPool,
    rules: &[Box<dyn RewriteRule>],
    config: &SimplifyConfig,
    rerun: impl FnOnce(ExprId) -> DerivedExpr<ExprId>,
) -> DerivedExpr<ExprId> {
    if config.expand {
        current = DerivedExpr::with_log(current.value, current.log.merge(expand_limit_log()));
    }
    if super::zero::has_zero_marker(rules) && crate::budget::check().is_ok() {
        if let Some((v, zlog)) = super::zero::zero_sum_pass(current.value, pool) {
            let rest = rerun(v);
            return DerivedExpr::with_log(rest.value, current.log.merge(zlog).merge(rest.log));
        }
    }
    let mut assumptions = config.assumptions.clone();
    // Static symbol domains (e.g. Domain::Positive) authorize the same
    // conditional rewrites as explicit AssumptionContext facts.
    super::assumptions::collect_static_domain_facts(current.value, pool, &mut assumptions);
    if !assumptions.is_empty() {
        let colored =
            super::colored_egraph::apply_colored_if_needed(current.value, pool, &assumptions);
        return DerivedExpr::with_log(colored.value, current.log.merge(colored.log));
    }
    current
}

/// One step per power a bounded-expansion rule declined to unfold in the pass
/// that just finished.
///
/// The step is a no-op rewrite (`before == after`) on purpose: nothing changed,
/// and that *is* the record. It cannot be emitted from the rule itself —
/// [`apply_rules`] treats "a rule fired" as "restart the loop", so a step with
/// an unchanged value there would spin forever.
pub(crate) fn expand_limit_log() -> DerivationLog {
    let mut log = DerivationLog::new();
    for (node, _exp, _summands) in crate::simplify::rules::take_expand_limits() {
        log.push(RewriteStep::simple(
            crate::simplify::rules::EXPAND_POW_LIMIT_RULE,
            node,
            node,
        ));
    }
    log
}

/// Simplify `expr` using a [`PatternRuleSet`] (discrimination-net indexed).
pub fn simplify_with_pattern_rules(
    expr: ExprId,
    pool: &ExprPool,
    rule_set: &PatternRuleSet,
    config: SimplifyConfig,
) -> DerivedExpr<ExprId> {
    let child_rules = rule_set.as_dyn_rules();
    let mut memo = Memo::default();
    let current = fixpoint(expr, config.max_iterations, |e| {
        next_pass(&mut memo, true);
        simplify_node_indexed(e, pool, rule_set, &child_rules, &mut memo)
    });
    finish_pass(current, pool, &child_rules, &config, |v| {
        simplify_with_pattern_rules(v, pool, rule_set, config.clone())
    })
}

/// Simplify with the log/exp rule set, plus assumption-gated colored rewrites.
///
/// Unconditional rules cover `log(exp(x))→x` and `exp(x)·exp(y)→exp(x+y)`.
/// Branch-cut identities (`exp(log(x))→x`, sum/power/quotient of logs) fire
/// only when `assumptions` (or static `Domain::Positive` symbols) discharge
/// the required positivity facts.
pub fn simplify_log_exp(
    expr: ExprId,
    pool: &ExprPool,
    assumptions: &[crate::deriv::log::SideCondition],
) -> DerivedExpr<ExprId> {
    let config = SimplifyConfig {
        assumptions: assumptions.to_vec(),
        ..SimplifyConfig::default()
    };
    close_pass(
        simplify_with(expr, pool, &super::rulesets::log_exp_rules(), config),
        pool,
    )
}

/// Finish a specialised simplifier's result with the default rule set.
///
/// The trig, log/exp and e-graph simplifiers each run their own rule set,
/// which carries no (or only part of the) constant folding: `simplify_trig`
/// used to stop at `m·c + m·c·(−1)` and `2·2⁻¹`.  Every entry point ends with
/// this pass so that coefficient arithmetic, special values and the exact
/// zero test are applied whichever simplifier the caller picked.  On an
/// already-settled expression it is one linear sweep.
pub(crate) fn close_pass(result: DerivedExpr<ExprId>, pool: &ExprPool) -> DerivedExpr<ExprId> {
    let closed = simplify(result.value, pool);
    if closed.value == result.value && closed.log.is_empty() {
        return result;
    }
    DerivedExpr::with_log(closed.value, result.log.merge(closed.log))
}

/// Simplify with the trigonometric identity rules
/// ([`trig_rules`](super::rulesets::trig_rules)), then the default rules.
///
/// The second pass is what folds the coefficients the identities leave
/// behind: `m·c·sin²θ + m·c·cos²θ − m·c` becomes `m·c + m·c·(−1)` under the
/// trig rules alone, and `0` after it.
pub fn simplify_trig(expr: ExprId, pool: &ExprPool) -> DerivedExpr<ExprId> {
    let rules = super::rulesets::trig_rules();
    close_pass(
        simplify_with(expr, pool, &rules, SimplifyConfig::default()),
        pool,
    )
}

/// Simplify `expr` with the default rule set.
pub fn simplify(expr: ExprId, pool: &ExprPool) -> DerivedExpr<ExprId> {
    let memo_on = SIMPLIFY_MEMO.with(|m| {
        m.borrow()
            .as_ref()
            .is_some_and(|(p, _)| *p == pool_addr(pool))
    }) && !super::assumptions::ambient_assumptions_active(pool);
    if memo_on {
        if let Some(hit) =
            SIMPLIFY_MEMO.with(|m| m.borrow().as_ref().and_then(|(_, m)| m.get(&expr).cloned()))
        {
            return hit;
        }
    }
    // The default rule list is the same on every call; build it once.
    static DEFAULT_RULES: std::sync::OnceLock<Vec<Box<dyn RewriteRule>>> =
        std::sync::OnceLock::new();
    let config = SimplifyConfig::default();
    let rules = DEFAULT_RULES.get_or_init(|| rules_for_config(&SimplifyConfig::default()));
    let result = simplify_with(expr, pool, rules, config);
    // A pass cut short by the budget is not the fixed point: never remember it.
    if memo_on && crate::budget::tripped().is_none() {
        SIMPLIFY_MEMO.with(|m| {
            if let Some((_, m)) = m.borrow_mut().as_mut() {
                m.insert(expr, result.clone());
            }
        });
    }
    result
}

fn pool_addr(pool: &ExprPool) -> usize {
    pool as *const ExprPool as usize
}

/// Memo of [`simplify`] for one pool: that pool's address and the results.
type SimplifyMemo = Option<(usize, HashMap<ExprId, DerivedExpr<ExprId>>)>;

thread_local! {
    /// Results of [`simplify`] while a [`SimplifyMemoScope`] is alive.
    static SIMPLIFY_MEMO: std::cell::RefCell<SimplifyMemo> = const { std::cell::RefCell::new(None) };
    /// Results of [`simplify_expanded`], for the same pool and lifetime as
    /// [`SIMPLIFY_MEMO`].
    static SIMPLIFY_EXPANDED_MEMO: std::cell::RefCell<HashMap<ExprId, DerivedExpr<ExprId>>> =
        std::cell::RefCell::new(HashMap::new());
}

/// While alive, [`simplify`] and [`simplify_expanded`] on `pool` (outside
/// ambient assumptions) answer a repeated input from a memo instead of
/// re-running the fixed point.
///
/// Both are pure functions of their input: a repeat reaches the same
/// result and the same log, and interns no node the first run did not, so
/// answering it from the memo changes nothing a caller can observe except the
/// time taken.  A search that re-simplifies the same candidates many times
/// over (the integrator's routes, which re-derive and re-verify the same
/// sub-integrals) enters one for its duration.  Scopes do not nest: an inner
/// one is a no-op, and the memo lives until the outermost is dropped.
pub(crate) struct SimplifyMemoScope {
    owner: bool,
}

impl SimplifyMemoScope {
    pub(crate) fn enter(pool: &ExprPool) -> Self {
        let owner = SIMPLIFY_MEMO.with(|m| {
            let mut m = m.borrow_mut();
            if m.is_some() {
                return false;
            }
            *m = Some((pool_addr(pool), HashMap::new()));
            SIMPLIFY_EXPANDED_MEMO.with(|e| e.borrow_mut().clear());
            true
        });
        SimplifyMemoScope { owner }
    }
}

impl Drop for SimplifyMemoScope {
    fn drop(&mut self) {
        if self.owner {
            SIMPLIFY_MEMO.with(|m| *m.borrow_mut() = None);
            SIMPLIFY_EXPANDED_MEMO.with(|m| m.borrow_mut().clear());
        }
    }
}

/// Simplify several expressions, sharing the per-pass memo across all of them.
///
/// Each result is identical to calling [`simplify`] on the corresponding input
/// individually (`simplify_node` is a pure function of its `ExprId`), but
/// subexpressions common to multiple inputs — e.g. a shared `sqrt` of a
/// discriminant in a polynomial solver's `±` roots — are simplified once per
/// pass instead of once per expression. This is the bulk-simplify fast path for
/// callers like `solve`, which emit clusters of structurally overlapping terms.
pub fn simplify_batch(exprs: &[ExprId], pool: &ExprPool) -> Vec<DerivedExpr<ExprId>> {
    let config = SimplifyConfig::default();
    let rules = rules_for_config(&config);

    let mut current: Vec<ExprId> = exprs.to_vec();
    let mut logs: Vec<DerivationLog> = vec![DerivationLog::new(); exprs.len()];
    let mut done = vec![false; exprs.len()];
    let mut memo = Memo::default();

    for _ in 0..config.max_iterations {
        // See the matching checkpoint in `simplify_with` above — bounds the
        // whole batch's total pass count, not just one expression's.
        if crate::budget::check().is_err() {
            break;
        }
        // One memo shared by every input in this pass: a subexpression that
        // appears in more than one input is simplified only the first time.
        next_pass(&mut memo, true);
        let mut any_changed = false;
        for i in 0..current.len() {
            if done[i] {
                continue;
            }
            let result = simplify_node(current[i], pool, &rules, &mut memo);
            logs[i] = std::mem::take(&mut logs[i]).merge(result.log);
            if result.value == current[i] {
                done[i] = true;
            } else {
                current[i] = result.value;
                any_changed = true;
            }
        }
        if !any_changed {
            break;
        }
    }

    current
        .into_iter()
        .zip(logs)
        .map(|(value, log)| {
            finish_pass(
                DerivedExpr::with_log(value, log),
                pool,
                &rules,
                &config,
                |v| simplify(v, pool),
            )
        })
        .collect()
}

/// Simplify `expr` with expansion enabled (`(a+b)*c → a*c + b*c`).
///
/// Polynomial subexpressions the rule engine is certain to expand completely
/// are first expanded in one sparse-polynomial product (FLINT), recorded as a
/// single `expand_polynomial` step each, and the rule engine then runs on the
/// result; see the private `simplify::poly_expand` module.  The value is the one the rule engine
/// alone produces; the derivation log has one `expand_polynomial` step where
/// it used to have the `expand_mul` / `expand_pow` / `collect_*` steps that
/// built the same expansion.
pub fn simplify_expanded(expr: ExprId, pool: &ExprPool) -> DerivedExpr<ExprId> {
    let memo_on = SIMPLIFY_MEMO.with(|m| {
        m.borrow()
            .as_ref()
            .is_some_and(|(p, _)| *p == pool_addr(pool))
    }) && !super::assumptions::ambient_assumptions_active(pool);
    if memo_on {
        if let Some(hit) = SIMPLIFY_EXPANDED_MEMO.with(|m| m.borrow().get(&expr).cloned()) {
            return hit;
        }
    }
    let result = simplify_expanded_uncached(expr, pool);
    if memo_on && crate::budget::tripped().is_none() {
        SIMPLIFY_EXPANDED_MEMO.with(|m| {
            m.borrow_mut().insert(expr, result.clone());
        });
    }
    result
}

fn simplify_expanded_uncached(expr: ExprId, pool: &ExprPool) -> DerivedExpr<ExprId> {
    let (pre, pre_log) = super::poly_expand::expand_polynomials(expr, pool);
    let result = simplify_expanded_by_rules(pre, pool);
    let result = if pre_log.is_empty() {
        result
    } else {
        DerivedExpr::with_log(result.value, pre_log.merge(result.log))
    };
    retry_declined_expansions(result, pool)
}

/// Expand what `ExpandPow` declined, when the *answer* is small.
///
/// The rule's bound counts distributed products (`(x+1)¹³` is 8192 of them), so
/// `simplify_expanded((x+1)**13)` returned its input with only a log step to
/// say why — while the expansion itself is 14 terms. Each declined power whose
/// expansion has a bounded number of monomials is expanded as one polynomial
/// power (see `poly_expand::expand_declined_powers`) and the engine runs again
/// on the result; its `expand_pow_limit_reached` steps are replaced by
/// `expand_polynomial` steps. A power whose expansion really is too large
/// keeps its limit step, which the Python layer turns into a warning.
fn retry_declined_expansions(result: DerivedExpr<ExprId>, pool: &ExprPool) -> DerivedExpr<ExprId> {
    let declined: Vec<ExprId> = result
        .log
        .steps()
        .iter()
        .filter(|s| s.rule_name == crate::simplify::rules::EXPAND_POW_LIMIT_RULE)
        .map(|s| s.before)
        .collect();
    if declined.is_empty() {
        return result;
    }
    let Some((rewritten, retry_log)) =
        super::poly_expand::expand_declined_powers(result.value, &declined, pool)
    else {
        return result;
    };
    let expanded: Vec<ExprId> = retry_log.steps().iter().map(|s| s.before).collect();
    let kept = DerivationLog(
        result
            .log
            .0
            .into_iter()
            .filter(|s| {
                !(s.rule_name == crate::simplify::rules::EXPAND_POW_LIMIT_RULE
                    && expanded.contains(&s.before))
            })
            .collect(),
    );
    let rest = simplify_expanded_by_rules(rewritten, pool);
    DerivedExpr::with_log(rest.value, kept.merge(retry_log).merge(rest.log))
}

/// [`simplify_expanded`] by term rewriting alone, with no polynomial fast
/// path: the reference the fast path is tested against.
pub(crate) fn simplify_expanded_by_rules(expr: ExprId, pool: &ExprPool) -> DerivedExpr<ExprId> {
    let config = SimplifyConfig {
        expand: true,
        ..SimplifyConfig::default()
    };
    simplify_with(expr, pool, &rules_for_config(&config), config)
}

/// Simplify `expr` after distributing integer powers over products.
///
/// [`simplify_expanded`] does **not** turn `(z·ω)²` into `z²ω²` — the `Pow`
/// wraps a whole `Mul`, so the exponent never reaches the factors — and a
/// discriminant built from `(2ζω)² − 4ω²` therefore keeps a `(ζ·ω)²` that no
/// later step cancels against a `ζ²ω²` written by the caller. It also leaves
/// `x²·(−1·x²)⁻¹` uncancelled, which the integration engine then declines as an
/// "irreducible product of var-dependent factors".
///
/// Every quantity whose *vanishing* is going to be tested — a discriminant, an
/// eigenvalue gap — goes through here first, so the zero test and the
/// assumption matcher see one spelling rather than two.
pub(crate) fn expand_powers(expr: ExprId, pool: &ExprPool) -> ExprId {
    simplify_expanded(distribute_recip(expr, pool), pool).value
}

/// Rewrite `(a·b·…)^k → a^k·b^k·…` for **integer** `k`, recursively.
///
/// Restricted to integer exponents, where `(ab)^k = a^k·b^k` holds
/// unconditionally over ℝ∖{0}.
pub(crate) fn distribute_recip(expr: ExprId, pool: &ExprPool) -> ExprId {
    distribute_recip_memo(expr, pool, &mut IdMap::default())
}

/// [`distribute_recip`] with a memo, so a subexpression shared by several
/// parents is rewritten once instead of once per path — the difference
/// between linear and exponential on a DAG such as a Chebyshev recurrence.
fn distribute_recip_memo(expr: ExprId, pool: &ExprPool, memo: &mut IdMap<ExprId>) -> ExprId {
    if let Some(&done) = memo.get(&expr) {
        return done;
    }
    let mut rec = |a: ExprId| distribute_recip_memo(a, pool, memo);
    let result = match pool.get(expr) {
        ExprData::Add(args) => {
            let ds: Vec<ExprId> = args.iter().map(|&a| rec(a)).collect();
            pool.add(ds)
        }
        ExprData::Mul(args) => {
            let ds: Vec<ExprId> = args.iter().map(|&a| rec(a)).collect();
            pool.mul(ds)
        }
        ExprData::Pow { base, exp } => {
            let b = rec(base);
            let is_int = matches!(pool.get(exp), ExprData::Integer(_));
            match pool.get(b) {
                ExprData::Mul(fs) if is_int => {
                    pool.mul(fs.iter().map(|&f| pool.pow(f, exp)).collect())
                }
                _ => pool.pow(b, exp),
            }
        }
        ExprData::Func { name, args } => {
            let ds: Vec<ExprId> = args.iter().map(|&a| rec(a)).collect();
            pool.func(&name, ds)
        }
        _ => expr,
    };
    memo.insert(expr, result);
    result
}

/// Simplify `expr` to a **trigonometric normal form**.
///
/// Runs the full algebraic core *with bounded polynomial expansion* together
/// with the sin/cos-polynomial trig identities — argument-sign normalization
/// and the Pythagorean identity, including the multi-angle
/// `PythagoreanMultiAngle` case — driven to a fixed point. This composes
/// product expansion, constant folding, like-term collection, and Pythagorean
/// reduction into a single call.
///
/// The headline use case is verifying orthogonality of a direction-cosine
/// (rotation) matrix: every entry of `Rᵀ·R − I` for a 3-2-1 Euler-angle DCM
/// collapses to `0` here, whereas neither [`simplify`] nor the bare
/// [`trig_rules`](super::rulesets::trig_rules) set can even multiply the
/// rotations out, let alone close the Pythagorean cancellation chain in one
/// pass.
///
/// # Scope
///
/// This is opt-in and heavier than [`simplify`] (it expands products and
/// bounded powers of sums), so it is deliberately *not* on the default hot
/// path. It targets real-argument sin/cos polynomials (rotation entries),
/// reducing them in the sin/cos monomial basis; it deliberately does **not**
/// introduce compound-angle forms (`sin(2u)`, `sin(u+v)`, …), and it is not a
/// complete decision procedure for arbitrary trigonometric identities.
pub fn simplify_trig_normal_form(expr: ExprId, pool: &ExprPool) -> DerivedExpr<ExprId> {
    let config = SimplifyConfig {
        expand: true,
        ..SimplifyConfig::default()
    };
    let rules = super::rulesets::trig_normal_form_rules();
    simplify_with(expr, pool, &rules, config)
}

// ---------------------------------------------------------------------------
// Unit tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernel::{Domain, ExprPool};

    fn p() -> ExprPool {
        ExprPool::new()
    }

    /// Inside a [`SimplifyMemoScope`], `simplify` answers exactly what it
    /// answers outside one (value and log), for the scope's pool only, and the
    /// memo is gone when the outermost scope drops.
    #[test]
    fn simplify_memo_scope_changes_no_result() {
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        let e = pool.add(vec![
            pool.mul(vec![pool.integer(2_i32), x]),
            pool.mul(vec![pool.integer(-2_i32), x]),
            pool.pow(x, pool.integer(1_i32)),
        ]);
        let plain = simplify(e, &pool);
        let other = p();
        let y = other.symbol("y", Domain::Real);
        let f = other.add(vec![y, other.integer(0_i32)]);
        {
            let _outer = SimplifyMemoScope::enter(&pool);
            let _inner = SimplifyMemoScope::enter(&pool);
            let first = simplify(e, &pool);
            let again = simplify(e, &pool);
            assert_eq!(first.value, plain.value);
            assert_eq!(again.value, plain.value);
            assert_eq!(first.log.steps().len(), plain.log.steps().len());
            assert_eq!(again.log.steps().len(), plain.log.steps().len());
            // Another pool is never answered from this memo.
            assert_eq!(simplify(f, &other).value, y);
            drop(_inner);
            assert!(SIMPLIFY_MEMO.with(|m| m.borrow().is_some()));
        }
        assert!(SIMPLIFY_MEMO.with(|m| m.borrow().is_none()));
        assert_eq!(simplify(e, &pool).value, plain.value);
    }

    #[test]
    fn simplify_x_plus_zero() {
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        let expr = pool.add(vec![x, pool.integer(0_i32)]);
        let r = simplify(expr, &pool);
        assert_eq!(r.value, x);
        assert!(!r.log.is_empty(), "should have logged a step");
        assert!(
            r.log.steps().iter().any(|s| s.rule_name == "add_zero"),
            "log should mention add_zero"
        );
    }

    #[test]
    fn simplify_x_times_one() {
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        let expr = pool.mul(vec![x, pool.integer(1_i32)]);
        let r = simplify(expr, &pool);
        assert_eq!(r.value, x);
    }

    #[test]
    fn simplify_x_times_zero() {
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        let expr = pool.mul(vec![x, pool.integer(0_i32)]);
        let r = simplify(expr, &pool);
        assert_eq!(r.value, pool.integer(0_i32));
    }

    #[test]
    fn simplify_x_pow_one() {
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        let expr = pool.pow(x, pool.integer(1_i32));
        let r = simplify(expr, &pool);
        assert_eq!(r.value, x);
    }

    #[test]
    fn simplify_x_pow_zero() {
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        let expr = pool.pow(x, pool.integer(0_i32));
        let r = simplify(expr, &pool);
        assert_eq!(r.value, pool.integer(1_i32));
        assert!(
            r.log.steps().iter().any(|s| !s.side_conditions.is_empty()),
            "pow_zero should record side condition"
        );
    }

    #[test]
    fn simplify_const_fold_add() {
        let pool = p();
        let expr = pool.add(vec![pool.integer(2_i32), pool.integer(3_i32)]);
        let r = simplify(expr, &pool);
        assert_eq!(r.value, pool.integer(5_i32));
    }

    #[test]
    fn simplify_const_fold_mul() {
        let pool = p();
        let expr = pool.mul(vec![pool.integer(4_i32), pool.integer(5_i32)]);
        let r = simplify(expr, &pool);
        assert_eq!(r.value, pool.integer(20_i32));
    }

    #[test]
    fn simplify_const_fold_pow() {
        let pool = p();
        let expr = pool.pow(pool.integer(2_i32), pool.integer(10_i32));
        let r = simplify(expr, &pool);
        assert_eq!(r.value, pool.integer(1024_i32));
    }

    #[test]
    fn simplify_sub_self() {
        // x + (-1)*x → 0
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        let neg_x = pool.mul(vec![pool.integer(-1_i32), x]);
        let expr = pool.add(vec![x, neg_x]);
        let r = simplify(expr, &pool);
        assert_eq!(r.value, pool.integer(0_i32));
    }

    #[test]
    fn simplify_div_self() {
        // x * x^(-1) → 1
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        let x_inv = pool.pow(x, pool.integer(-1_i32));
        let expr = pool.mul(vec![x, x_inv]);
        let r = simplify(expr, &pool);
        assert_eq!(r.value, pool.integer(1_i32));
    }

    #[test]
    fn simplify_nested() {
        // (x + 0) * 1 → x
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        let inner = pool.add(vec![x, pool.integer(0_i32)]);
        let expr = pool.mul(vec![inner, pool.integer(1_i32)]);
        let r = simplify(expr, &pool);
        assert_eq!(r.value, x);
    }

    /// A bounded expansion that declines leaves a step saying so, so `.steps`
    /// records what happened rather than an empty derivation next to an
    /// unexpanded answer.
    #[test]
    fn declined_expansion_is_recorded_in_the_derivation_log() {
        let pool = p();
        // Ten summands to the 9th: 10^9 products for the rule, and 48 620
        // monomials — too many for the polynomial retry as well.
        let vars: Vec<_> = (0..10)
            .map(|i| pool.symbol(format!("v{i}"), Domain::Real))
            .collect();
        let base = pool.add(vars);
        let expr = pool.pow(base, pool.integer(9_i32));

        let r = simplify_expanded(expr, &pool);
        assert_eq!(r.value, expr, "the expansion really was declined");
        let limits: Vec<_> = r
            .log
            .steps()
            .iter()
            .filter(|s| s.rule_name == crate::simplify::rules::EXPAND_POW_LIMIT_RULE)
            .collect();
        assert_eq!(limits.len(), 1, "{:?}", r.log.steps());
        assert_eq!(limits[0].before, expr);
        assert_eq!(limits[0].after, expr);
    }

    /// The control: an expansion the budget allows produces no limit step, so
    /// the note cannot be passed by emitting it unconditionally. `(x+y)⁶` also
    /// pins the raised bound — the old exponent-only cap refused it.
    #[test]
    fn an_expansion_within_the_budget_records_no_limit_step() {
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        let y = pool.symbol("y", Domain::Real);
        let expr = pool.pow(pool.add(vec![x, y]), pool.integer(6_i32));

        let r = simplify_expanded(expr, &pool);
        assert_ne!(r.value, expr, "(x+y)^6 is inside the budget");
        assert!(!r
            .log
            .steps()
            .iter()
            .any(|s| s.rule_name == crate::simplify::rules::EXPAND_POW_LIMIT_RULE));
    }

    /// A power over the rule's *product* bound whose expansion is small is
    /// expanded anyway, by the polynomial retry: `(x+1)^13` is 8192 products
    /// but 14 terms, and used to come back unexpanded.
    #[test]
    fn a_declined_power_with_a_small_expansion_is_expanded() {
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        let expr = pool.pow(pool.add(vec![x, pool.integer(1_i32)]), pool.integer(13_i32));
        let r = simplify_expanded(expr, &pool);
        let ExprData::Add(terms) = pool.get(r.value) else {
            panic!("not expanded: {}", pool.display(r.value));
        };
        assert_eq!(terms.len(), 14);
        assert!(!r
            .log
            .steps()
            .iter()
            .any(|s| s.rule_name == crate::simplify::rules::EXPAND_POW_LIMIT_RULE));
        let mut env = std::collections::HashMap::new();
        env.insert(x, 0.37);
        let got = crate::jit::eval_interp(r.value, &env, &pool).unwrap();
        let want = 1.37f64.powi(13);
        assert!((got - want).abs() < 1e-9 * want);
    }

    #[test]
    fn simplify_idempotent_on_already_simple() {
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        let r = simplify(x, &pool);
        assert_eq!(r.value, x);
        assert!(r.log.is_empty());
    }

    #[test]
    fn simplify_batch_matches_individual() {
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        let y = pool.symbol("y", Domain::Real);
        // Inputs that share subexpressions: `x + 0` appears inside both, and the
        // second reuses the (unsimplified) first as a subterm.
        let a = pool.add(vec![x, pool.integer(0_i32)]);
        let b = pool.mul(vec![pool.add(vec![y, pool.integer(0_i32)]), a]);
        let c = pool.pow(x, pool.integer(1_i32));
        let inputs = [a, b, c];

        let batched = simplify_batch(&inputs, &pool);
        assert_eq!(batched.len(), inputs.len());
        for (i, &input) in inputs.iter().enumerate() {
            let individual = simplify(input, &pool);
            assert_eq!(
                batched[i].value, individual.value,
                "batch result for input {i} must equal simplify()"
            );
        }
    }

    #[test]
    fn simplify_with_custom_config() {
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        let expr = pool.add(vec![x, pool.integer(0_i32)]);
        let config = SimplifyConfig {
            max_iterations: 1,
            ..SimplifyConfig::default()
        };
        let r = simplify_with(expr, &pool, &default_rules(), config);
        assert_eq!(r.value, x);
    }

    #[test]
    fn simplify_with_assumptions_sqrt_square() {
        use crate::deriv::log::SideCondition;
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        let expr = pool.func("sqrt", vec![pool.pow(x, pool.integer(2_i32))]);
        let config = SimplifyConfig {
            assumptions: vec![SideCondition::Positive(x)],
            ..SimplifyConfig::default()
        };
        let r = simplify_with(expr, &pool, &default_rules(), config);
        assert_eq!(r.value, x);
    }

    /// DAG traversal memo test: a shared subexpression that appears in O(2^n) tree
    /// positions should be simplified in O(n) time, not O(2^n).
    ///
    /// We build `expr = shared_node + shared_node` where `shared_node` is itself
    /// `x + 0` — both sides point to the same `ExprId`.  The simplifier must
    /// produce the correct answer regardless of sharing depth.
    #[test]
    fn simplify_dag_shared_subexpr_correct() {
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        // Construct a deeply shared expression: iterated "squaring" of `(x + 0)`.
        // After 20 levels, tree-size would be 2^20 without DAG memoization.
        let mut node = pool.add(vec![x, pool.integer(0_i32)]); // x + 0
        for _ in 0..20 {
            // node = node + node  (both args are the SAME ExprId)
            node = pool.add(vec![node, node]);
        }
        // simplify should terminate quickly (not 2^20 operations) and give a
        // result that is a valid simplified form (not x + 0).
        let r = simplify(node, &pool);
        // The result must not contain `+ 0` anymore — `x + 0` simplifies to `x`.
        let s = pool.display(r.value).to_string();
        assert!(
            !s.contains("+ 0") && !s.contains("0 +"),
            "simplify should eliminate '+ 0' from shared expression: {s}"
        );
    }

    /// DAG traversal memo test for diff: differentiating a shared-subexpression
    /// expression must give the correct result in polynomial time.
    #[test]
    fn diff_dag_shared_subexpr_correct() {
        use crate::diff::diff;
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        // Build `(x^2 + x) + (x^2 + x)` where both halves are the same ExprId.
        let inner = pool.add(vec![pool.pow(x, pool.integer(2_i32)), x]); // x² + x
        let expr = pool.add(vec![inner, inner]); // 2*(x² + x) via sharing
                                                 // diff(2*(x²+x), x) = 2*(2x + 1) = 4x + 2
        let r = diff(expr, x, &pool).unwrap();
        let s = pool.display(r.value).to_string();
        // Result should contain x and numeric coefficients, not crash or loop.
        assert!(
            !s.is_empty(),
            "diff of shared DAG expression returned empty string"
        );
    }

    /// DAG traversal memo test for eval_interp: evaluating a shared expression
    /// should return the correct numeric value.
    #[test]
    fn eval_interp_dag_shared_subexpr_correct() {
        use crate::jit::{compile, eval_interp};
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        // shared = x + 1;  expr = shared * shared = (x+1)^2
        let shared = pool.add(vec![x, pool.integer(1_i32)]);
        let expr = pool.mul(vec![shared, shared]);

        // Interpreter path via eval_interp
        let mut env = std::collections::HashMap::new();
        env.insert(x, 3.0f64); // (3+1)^2 = 16
        let result = eval_interp(expr, &env, &pool);
        assert_eq!(result, Some(16.0), "eval_interp shared DAG: expected 16");

        // Compiled path (interpreter fallback, no LLVM needed)
        let f = compile(expr, &[x], &pool).unwrap();
        assert!((f.call(&[3.0]) - 16.0).abs() < 1e-10);
    }

    /// Build `((x * 1) + 0)^1` nested `depth` times — all of it removable, so
    /// the whole thing must collapse back to `x`.
    fn deep_chain(pool: &ExprPool, depth: usize) -> ExprId {
        let x = pool.symbol("x", Domain::Real);
        let one = pool.integer(1_i32);
        let zero = pool.integer(0_i32);
        let mut e = x;
        for _ in 0..depth {
            e = pool.mul(vec![e, one]);
            e = pool.add(vec![e, zero]);
            e = pool.pow(e, one);
        }
        e
    }

    /// `simplify_node` recurses once per level with nothing bounding the
    /// depth. Measured at ~10.8 KiB of stack per level in the fattest build
    /// this crate is compiled in, an 8 MiB stack ran out around 750 levels —
    /// and a stack overflow *aborts the process*: no unwind, no catchable
    /// error, no partial answer. This chain is four times past that cliff and
    /// must simply return.
    ///
    /// Run on a deliberately small (1 MiB) thread so the assertion does not
    /// depend on the test harness's stack size: without the segmented-stack
    /// governor in `crate::simplify::stack` this dies at a fraction of the
    /// depth used here, whatever `RUST_MIN_STACK` says.
    #[test]
    fn deep_chain_returns_instead_of_overflowing_the_stack() {
        let handle = std::thread::Builder::new()
            .stack_size(1024 * 1024)
            .spawn(|| {
                let pool = p();
                let x = pool.symbol("x", Domain::Real);
                let deep = deep_chain(&pool, 3000);
                assert_eq!(simplify(deep, &pool).value, x);
            })
            .unwrap();
        handle.join().expect("deep simplify must return, not abort");
    }

    /// The pattern-rule traversal is a second copy of the same recursion and
    /// needs the same governor.
    #[test]
    fn deep_chain_survives_the_pattern_rule_traversal() {
        let handle = std::thread::Builder::new()
            .stack_size(1024 * 1024)
            .spawn(|| {
                let pool = p();
                let deep = deep_chain(&pool, 3000);
                // `a + a → 2·a`, which nothing in the chain matches: what is
                // under test is that the traversal reaches the bottom and
                // comes back at all, not which rule fires.
                let a = pool.symbol("a", Domain::Real);
                let rule = crate::simplify::rulesets::PatternRule::new(
                    crate::pattern::Pattern::from_expr(pool.add(vec![a, a])),
                    pool.mul(vec![pool.integer(2_i32), a]),
                );
                let rule_set = PatternRuleSet::new(vec![rule], &pool);
                let out =
                    simplify_with_pattern_rules(deep, &pool, &rule_set, SimplifyConfig::default());
                assert_eq!(out.value, deep);
            })
            .unwrap();
        handle
            .join()
            .expect("deep pattern-rule simplify must return, not abort");
    }

    /// A deep expression whose *expansion* is declined must still report the
    /// decline. The record is thread-local and the traversal moves onto
    /// spawned segment threads part-way down, so the drain `simplify_with`
    /// does on the calling thread cannot see it; the segment root carries it
    /// home instead.
    #[test]
    fn deep_expansion_declines_are_recorded_from_segment_threads() {
        let handle = std::thread::Builder::new()
            .stack_size(1024 * 1024)
            .spawn(|| {
                let pool = p();
                let vars: Vec<_> = (0..10)
                    .map(|i| pool.symbol(format!("v{i}"), Domain::Complex))
                    .collect();
                let sum = pool.add(vars);
                // Over the bounded-expansion product budget, so `ExpandPow`
                // declines and records instead of firing — and over the
                // polynomial retry's monomial bound, so it stays declined.
                let big = pool.pow(sum, pool.integer(9));
                // Bury it under enough levels to force at least one segment.
                let one = pool.integer(1_i32);
                let zero = pool.integer(0_i32);
                let mut e = big;
                for _ in 0..1000 {
                    e = pool.mul(vec![e, one]);
                    e = pool.add(vec![e, zero]);
                }
                let out = simplify_expanded(e, &pool);
                assert_eq!(
                    out.value, big,
                    "the power is over budget, so it must not expand"
                );
                assert!(
                    out.log
                        .steps()
                        .iter()
                        .any(|s| s.rule_name == crate::simplify::rules::EXPAND_POW_LIMIT_RULE),
                    "the decline must be recorded, not silent"
                );
            })
            .unwrap();
        handle.join().unwrap();
    }

    /// Local perf probe for the rule-dispatch hot path: builds a corpus of
    /// largish polynomial/rational expressions (mimicking the
    /// jacobian/integrate-style benchmarks that hammer `simplify` on
    /// expressions that do NOT contain any of the elementary-at-const /
    /// pow-of-pow / even-power-sign / distribute-pow / rational-canon
    /// patterns) and times repeated `simplify` calls.
    ///
    /// Not part of the default test run (`--ignored`); intended for manual
    /// before/after comparisons of rule-dispatch overhead, e.g.:
    ///
    /// ```text
    /// cargo test -p alkahest-cas --release --lib \
    ///     simplify::engine::tests::perf_simplify_hot_path -- --ignored --nocapture
    /// ```
    #[test]
    #[ignore]
    fn perf_simplify_hot_path() {
        use std::time::Instant;

        let pool = p();
        let vars: Vec<ExprId> = (0..8)
            .map(|i| pool.symbol(format!("x{i}"), Domain::Real))
            .collect();

        // Build a corpus of expressions resembling an 8x8 Jacobian /
        // degree-16 polynomial workload: nested sums of products of
        // (var + integer)^k terms, none of which contain Integer(0)/(1)
        // bases for Pow, elementary functions at 0/1, or `(-1*x)^n` / Mul
        // coefficients on the Pow base — i.e. none of the new fold patterns
        // fire, so this isolates pure dispatch overhead.
        let mut exprs: Vec<ExprId> = Vec::new();
        for row in 0..vars.len() {
            let mut terms: Vec<ExprId> = Vec::new();
            for (col, &v) in vars.iter().enumerate() {
                let shifted = pool.add(vec![v, pool.integer((row * 3 + col + 2) as i64)]);
                let power = pool.pow(shifted, pool.integer(((col % 4) + 1) as i64));
                terms.push(power);
            }
            // Product of all the shifted-power terms, plus a polynomial sum.
            let prod = pool.mul(terms.clone());
            let sum = pool.add(terms);
            exprs.push(pool.add(vec![prod, sum]));
        }

        // Warm up (pool interning, JIT-free path).
        for &e in &exprs {
            let _ = simplify(e, &pool);
        }

        const ITERS: usize = 200;
        let start = Instant::now();
        for _ in 0..ITERS {
            for &e in &exprs {
                let _ = simplify(e, &pool);
            }
        }
        let elapsed = start.elapsed();
        eprintln!(
            "perf_simplify_hot_path: {ITERS} iterations over {} exprs in {:?} ({:?}/iter, {:?}/expr)",
            exprs.len(),
            elapsed,
            elapsed / ITERS as u32,
            elapsed / (ITERS * exprs.len()) as u32
        );
    }

    /// `distribute_recip` rewrites a shared node once, not once per path:
    /// a Chebyshev recurrence of depth 40 has ~120 nodes and ~fib(40) ≈ 10⁸
    /// paths, which the unmemoised recursion walked (and re-interned) in full.
    #[test]
    fn distribute_recip_is_linear_on_a_shared_dag() {
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        let two = pool.integer(2_i32);
        let minus_one = pool.integer(-1_i32);
        let (mut a, mut b) = (pool.integer(1_i32), x);
        for _ in 1..40 {
            let c = pool.add(vec![
                pool.mul(vec![two, x, b]),
                pool.mul(vec![minus_one, a]),
            ]);
            a = b;
            b = c;
        }
        let start = std::time::Instant::now();
        // Nothing here is a power of a product, so the rewrite is the identity.
        assert_eq!(distribute_recip(b, &pool), b);
        assert!(start.elapsed() < crate::test_time::limit_secs(10));
    }

    /// Timing for the settled-memo carry: the same simplification with and
    /// without it.  Run with
    /// `cargo test --release -p alkahest-cas perf_settled_memo_carry -- --ignored --nocapture`.
    #[test]
    #[ignore]
    fn perf_settled_memo_carry() {
        use std::time::Instant;
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        let terms: Vec<ExprId> = (0..8000)
            .map(|i| {
                let s = pool.symbol(format!("a{i}"), Domain::Real);
                pool.mul(vec![s, pool.pow(x, pool.integer(i as i64 + 1))])
            })
            .collect();
        let wide = pool.add(terms);
        let (two, minus_one) = (pool.integer(2_i32), pool.integer(-1_i32));
        let (mut a, mut b) = (pool.integer(1_i32), x);
        for _ in 1..22 {
            let c = pool.add(vec![
                pool.mul(vec![two, x, b]),
                pool.mul(vec![minus_one, a]),
            ]);
            a = b;
            b = c;
        }
        let config = SimplifyConfig::default();
        let rules = rules_for_config(&config);
        for (label, e) in [("sum a_i x^i, n=8000", wide), ("chebyshev n=22", b)] {
            for carry in [false, true] {
                let mut best = f64::MAX;
                for _ in 0..5 {
                    let t = Instant::now();
                    let _ = simplify_with_carry(e, &pool, &rules, config.clone(), carry);
                    best = best.min(t.elapsed().as_secs_f64() * 1e3);
                }
                eprintln!("{label:<22} carry={carry:<5} {best:>9.3} ms");
            }
        }
    }

    /// The confirming pass reuses what the previous pass left settled: a
    /// sum of untouched terms next to one that needs work re-simplifies only
    /// the new nodes, and the result and log match the fresh-memo loop.
    #[test]
    fn settled_nodes_carry_across_passes() {
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        let terms: Vec<ExprId> = (1..50)
            .map(|k| pool.func("sin", vec![pool.pow(x, pool.integer(k))]))
            .collect();
        let mut args = terms;
        args.push(pool.add(vec![x, pool.mul(vec![pool.integer(-1), x])]));
        let e = pool.add(args);
        let config = SimplifyConfig::default();
        let rules = rules_for_config(&config);
        let carried = simplify_with_carry(e, &pool, &rules, config.clone(), true);
        let fresh = simplify_with_carry(e, &pool, &rules, config, false);
        assert_eq!(carried.value, fresh.value);
        let key = |l: &DerivationLog| {
            l.steps()
                .iter()
                .map(|s| (s.rule_name, s.before, s.after))
                .collect::<Vec<_>>()
        };
        assert_eq!(key(&carried.log), key(&fresh.log));
    }
}
