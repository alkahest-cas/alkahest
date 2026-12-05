//! Colored e-graphs for conditional simplification (arXiv:2305.19203).
//!
//! A colored e-graph maintains multiple layered congruence relations over a shared
//! term arena. The root color (id 0) holds equalities valid unconditionally; each
//! assumption color coarsens the root relation with additional merges that are only
//! valid under declared side conditions (e.g. `x > 0 ⊢ sqrt(x²) → x`).
//!
//! This module implements a native colored e-graph used by [`simplify_colored`] and
//! [`super::engine::simplify_with`] when [`super::engine::SimplifyConfig`]`::assumptions` is non-empty.
//! It does not require the optional `egraph` / egglog feature.

use crate::deriv::log::{DerivationLog, DerivedExpr, RewriteStep, SideCondition};
use crate::kernel::{ExprData, ExprId, ExprPool};
use std::collections::{BTreeSet, HashMap, HashSet};

// ---------------------------------------------------------------------------
// Colors and union-find
// ---------------------------------------------------------------------------

/// A layer id in the colored e-graph. [`ROOT_COLOR`] is unconditional.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ColorId(pub u32);

/// Root congruence: equalities that hold in all cases.
pub const ROOT_COLOR: ColorId = ColorId(0);

/// Context color used when at least one assumption is supplied.
pub const CONTEXT_COLOR: ColorId = ColorId(1);

/// Per-color union-find over [`ExprId`] handles (shared term arena).
#[derive(Debug, Default)]
struct ColorUnionFind {
    parent: HashMap<ExprId, ExprId>,
}

impl ColorUnionFind {
    fn make_set(&mut self, id: ExprId) {
        self.parent.entry(id).or_insert(id);
    }

    fn find(&mut self, mut x: ExprId) -> ExprId {
        let mut path = Vec::new();
        loop {
            match self.parent.get(&x) {
                Some(&p) if p != x => {
                    path.push(x);
                    x = p;
                }
                _ => break,
            }
        }
        for node in path {
            self.parent.insert(node, x);
        }
        x
    }

    /// Merge `other` into `rep` (directed union: `rep` is the e-class representative).
    fn union_into(&mut self, rep: ExprId, other: ExprId) {
        let rr = self.find(rep);
        let ro = self.find(other);
        if rr != ro {
            self.parent.insert(ro, rr);
        }
    }

    fn same(&mut self, a: ExprId, b: ExprId) -> bool {
        self.find(a) == self.find(b)
    }
}

// ---------------------------------------------------------------------------
// Colored e-graph
// ---------------------------------------------------------------------------

/// Colored e-graph: shared terms with layered union-find structures.
///
/// Root merges propagate to every assumption layer (coarsening). Conditional merges
/// apply only on [`CONTEXT_COLOR`] when the caller has declared matching assumptions.
#[derive(Debug)]
pub struct ColoredEgraph {
    /// Layer 0: unconditional congruence.
    root: ColorUnionFind,
    /// Layer 1: merges valid only under declared assumptions (if any).
    context: ColorUnionFind,
    /// All expression nodes reachable from the input, in id order so that
    /// saturation (and so the representative each union picks, and the log)
    /// is the same on every run.
    nodes: BTreeSet<ExprId>,
}

impl ColoredEgraph {
    /// Build a colored e-graph from `expr`, collecting all DAG nodes.
    ///
    /// `_assumptions` is unused: the e-graph itself is assumption-agnostic, and
    /// [`simplify_colored`] checks declared assumptions against each rule's side
    /// conditions via [`assumptions_satisfy`] before requesting a context merge.
    /// The parameter is retained because it is part of the released signature and
    /// because gating merges inside the union-find would need it.
    pub fn from_expr(expr: ExprId, pool: &ExprPool, _assumptions: &[SideCondition]) -> Self {
        let mut nodes = BTreeSet::new();
        collect_nodes(expr, pool, &mut nodes);
        let mut root = ColorUnionFind::default();
        let mut context = ColorUnionFind::default();
        for &id in &nodes {
            root.make_set(id);
            context.make_set(id);
        }
        ColoredEgraph {
            root,
            context,
            nodes,
        }
    }

    /// Merge `other` into `rep` in the root layer and propagate to the context layer.
    pub fn union_root(&mut self, rep: ExprId, other: ExprId) {
        self.root.union_into(rep, other);
        self.context.union_into(rep, other);
    }

    /// Merge `other` into `rep` only under assumptions (context layer).
    pub fn union_context(&mut self, rep: ExprId, other: ExprId) {
        self.context.union_into(rep, other);
    }

    /// Representative of `expr` in the given color layer.
    pub fn find(&mut self, expr: ExprId, color: ColorId) -> ExprId {
        match color {
            ROOT_COLOR => self.root.find(expr),
            CONTEXT_COLOR => self.context.find(expr),
            _ => expr,
        }
    }

    /// Whether `a` and `b` are equal in `color`.
    pub fn same(&mut self, color: ColorId, a: ExprId, b: ExprId) -> bool {
        match color {
            ROOT_COLOR => self.root.same(a, b),
            CONTEXT_COLOR => self.context.same(a, b),
            _ => a == b,
        }
    }

    /// Rebuild `expr` with children canonicalized under `color`.
    pub fn rebuild(&mut self, expr: ExprId, pool: &ExprPool, color: ColorId) -> ExprId {
        let mut memo = HashMap::new();
        self.rebuild_rec(expr, pool, color, &mut HashSet::new(), &mut memo)
    }

    /// `memo` maps a canonical id to its rebuilt form for this rebuild (the
    /// union-find does not change during one), so each e-class is rebuilt once
    /// however many paths reach it — without it the walk is exponential on a
    /// DAG. A class reached again while it is being rebuilt (a cycle through
    /// a merge) is returned as is and not memoised.
    fn rebuild_rec(
        &mut self,
        expr: ExprId,
        pool: &ExprPool,
        color: ColorId,
        visiting: &mut HashSet<ExprId>,
        memo: &mut HashMap<ExprId, ExprId>,
    ) -> ExprId {
        let canon = self.find(expr, color);
        if let Some(&done) = memo.get(&canon) {
            return done;
        }
        if !visiting.insert(canon) {
            return canon;
        }
        let out = super::stack::with_stack_segment(|_| {
            self.rebuild_node(canon, pool, color, visiting, memo)
        });
        visiting.remove(&canon);
        memo.insert(canon, out);
        out
    }

    fn rebuild_node(
        &mut self,
        canon: ExprId,
        pool: &ExprPool,
        color: ColorId,
        visiting: &mut HashSet<ExprId>,
        memo: &mut HashMap<ExprId, ExprId>,
    ) -> ExprId {
        let out = match pool.get(canon) {
            ExprData::Integer(_)
            | ExprData::Rational(_)
            | ExprData::Float(_)
            | ExprData::Symbol { .. } => canon,
            ExprData::Add(args) => {
                let mut children: Vec<ExprId> = args
                    .iter()
                    .map(|&a| self.rebuild_rec(a, pool, color, visiting, memo))
                    .collect();
                children.sort_by_key(|id| self.find(*id, color).0);
                if children.is_empty() {
                    pool.integer(0_i32)
                } else if children.len() == 1 {
                    children[0]
                } else {
                    pool.add(children)
                }
            }
            ExprData::Mul(args) => {
                let mut children: Vec<ExprId> = args
                    .iter()
                    .map(|&a| self.rebuild_rec(a, pool, color, visiting, memo))
                    .collect();
                children.sort_by_key(|id| self.find(*id, color).0);
                if children.is_empty() {
                    pool.integer(1_i32)
                } else if children.len() == 1 {
                    children[0]
                } else {
                    pool.mul(children)
                }
            }
            ExprData::Pow { base, exp } => {
                let b = self.rebuild_rec(base, pool, color, visiting, memo);
                let e = self.rebuild_rec(exp, pool, color, visiting, memo);
                pool.pow(b, e)
            }
            ExprData::Func { name, args } => {
                let rebuilt: Vec<ExprId> = args
                    .iter()
                    .map(|&a| self.rebuild_rec(a, pool, color, visiting, memo))
                    .collect();
                pool.func(&name, rebuilt)
            }
            ExprData::Piecewise { branches, default } => {
                let branches: Vec<(ExprId, ExprId)> = branches
                    .iter()
                    .map(|&(c, v)| {
                        (
                            self.rebuild_rec(c, pool, color, visiting, memo),
                            self.rebuild_rec(v, pool, color, visiting, memo),
                        )
                    })
                    .collect();
                let def = self.rebuild_rec(default, pool, color, visiting, memo);
                pool.piecewise(branches, def)
            }
            ExprData::Predicate { kind, args } => {
                let rebuilt: Vec<ExprId> = args
                    .iter()
                    .map(|&a| self.rebuild_rec(a, pool, color, visiting, memo))
                    .collect();
                pool.predicate(kind.clone(), rebuilt)
            }
            ExprData::Forall { var, body } => pool.forall(
                self.rebuild_rec(var, pool, color, visiting, memo),
                self.rebuild_rec(body, pool, color, visiting, memo),
            ),
            ExprData::Exists { var, body } => pool.exists(
                self.rebuild_rec(var, pool, color, visiting, memo),
                self.rebuild_rec(body, pool, color, visiting, memo),
            ),
            ExprData::BigO(arg) => pool.big_o(self.rebuild_rec(arg, pool, color, visiting, memo)),
            ExprData::RootSum { poly, var, body } => pool.root_sum(
                self.rebuild_rec(poly, pool, color, visiting, memo),
                self.rebuild_rec(var, pool, color, visiting, memo),
                self.rebuild_rec(body, pool, color, visiting, memo),
            ),
        };
        out
    }

    /// Propagate congruence in `color`: two applications of the same head to
    /// children that are equal in `color` are merged.
    ///
    /// Each round buckets every node by its signature — head plus the
    /// children's representatives — so a round is linear in the node count
    /// (it was all pairs); rounds repeat until nothing merges, at most 16.
    fn rebuild_congruence(&mut self, pool: &ExprPool, color: ColorId) {
        const MAX_ROUNDS: usize = 16;
        let nodes: Vec<ExprId> = self.nodes.iter().copied().collect();
        for _ in 0..MAX_ROUNDS {
            let mut changed = false;
            let mut seen: HashMap<Signature, ExprId> = HashMap::new();
            for &id in &nodes {
                let Some(sig) = signature(id, pool, self, color) else {
                    continue;
                };
                match seen.get(&sig) {
                    Some(&other) => {
                        let (a, b) = (self.find(id, color), self.find(other, color));
                        if a != b {
                            let (canon, other_id) = if a.0 <= b.0 { (a, b) } else { (b, a) };
                            match color {
                                ROOT_COLOR => self.union_root(canon, other_id),
                                CONTEXT_COLOR => self.union_context(canon, other_id),
                                _ => {}
                            }
                            changed = true;
                        }
                    }
                    None => {
                        seen.insert(sig, id);
                    }
                }
            }
            if !changed {
                break;
            }
        }
    }
}

/// A node's head with its children replaced by their representatives.
#[derive(PartialEq, Eq, Hash)]
enum Signature {
    Add(Vec<ExprId>),
    Mul(Vec<ExprId>),
    Pow(ExprId, ExprId),
    Func(String, Vec<ExprId>),
}

/// The congruence signature of `id` in `color`; `None` for a node kind
/// congruence does not merge (atoms are interned, so equal atoms are already
/// one node).
fn signature(
    id: ExprId,
    pool: &ExprPool,
    eg: &mut ColoredEgraph,
    color: ColorId,
) -> Option<Signature> {
    let data = pool.get(id);
    let mut reps =
        |xs: &[ExprId]| -> Vec<ExprId> { xs.iter().map(|&x| eg.find(x, color)).collect() };
    Some(match data {
        ExprData::Add(xs) => Signature::Add(reps(&xs)),
        ExprData::Mul(xs) => Signature::Mul(reps(&xs)),
        ExprData::Pow { base, exp } => {
            let r = reps(&[base, exp]);
            Signature::Pow(r[0], r[1])
        }
        ExprData::Func { name, args } => Signature::Func(name, reps(&args)),
        _ => return None,
    })
}

fn collect_nodes(expr: ExprId, pool: &ExprPool, out: &mut BTreeSet<ExprId>) {
    crate::kernel::subs::for_each_node(expr, pool, |id, _| {
        out.insert(id);
    });
}

// ---------------------------------------------------------------------------
// Assumption checking
// ---------------------------------------------------------------------------

/// True when every `required` condition is implied by `declared`.
pub fn assumptions_satisfy(required: &[SideCondition], declared: &[SideCondition]) -> bool {
    required
        .iter()
        .all(|req| declared.iter().any(|d| condition_implies(d, req)))
}

fn condition_implies(declared: &SideCondition, required: &SideCondition) -> bool {
    match (declared, required) {
        (a, b) if a == b => true,
        // Positive implies NonZero and NonNegative-style use.
        (SideCondition::Positive(id), SideCondition::NonZero(rid)) if id == rid => true,
        (SideCondition::InDomain(id, domain), SideCondition::InDomain(rid, rdom))
            if id == rid && domain_implies(*domain, *rdom) =>
        {
            true
        }
        _ => false,
    }
}

fn domain_implies(have: crate::kernel::Domain, need: crate::kernel::Domain) -> bool {
    use crate::kernel::Domain;
    match (have, need) {
        (a, b) if a == b => true,
        (Domain::Positive, Domain::NonNegative | Domain::NonZero | Domain::Real) => true,
        (Domain::NonNegative, Domain::Real) => true,
        (Domain::Integer, Domain::Real) => true,
        _ => false,
    }
}

// ---------------------------------------------------------------------------
// Conditional rewrite rules
// ---------------------------------------------------------------------------

type ConditionalApplyFn = fn(ExprId, &ExprPool) -> Option<(ExprId, Vec<SideCondition>)>;

struct ConditionalRule {
    name: &'static str,
    apply: ConditionalApplyFn,
}

fn is_int_n(expr: ExprId, n: i64, pool: &ExprPool) -> bool {
    matches!(pool.get(expr), ExprData::Integer(v) if v.0.to_i64() == Some(n))
}

fn func_arg(name: &str, expr: ExprId, pool: &ExprPool) -> Option<ExprId> {
    match pool.get(expr) {
        ExprData::Func { name: n, args } if n == name && args.len() == 1 => Some(args[0]),
        _ => None,
    }
}

/// `sqrt(x^2) → x` when `x > 0`.
fn rule_sqrt_of_square(expr: ExprId, pool: &ExprPool) -> Option<(ExprId, Vec<SideCondition>)> {
    let inner = func_arg("sqrt", expr, pool)?;
    let (base, exp) = match pool.get(inner) {
        ExprData::Pow { base, exp } => (base, exp),
        _ => return None,
    };
    if !is_int_n(exp, 2, pool) {
        return None;
    }
    let cond = SideCondition::Positive(base);
    Some((base, vec![cond]))
}

/// `abs(x) → x` when `x > 0`.
///
/// Sound direction only: `x ≥ 0` (not just `x > 0`) would also license this,
/// but this context only tracks [`SideCondition::Positive`], not a weaker
/// non-negative fact, so we require the stronger hypothesis. Do not add an
/// `abs(x) → -x` companion under `x < 0` here — that's a distinct, currently
/// untracked, side condition and out of scope for this rule.
fn rule_abs_of_positive(expr: ExprId, pool: &ExprPool) -> Option<(ExprId, Vec<SideCondition>)> {
    let inner = func_arg("abs", expr, pool)?;
    Some((inner, vec![SideCondition::Positive(inner)]))
}

/// `log(a * b) → log(a) + log(b)` when all factors are positive.
fn rule_log_of_product(expr: ExprId, pool: &ExprPool) -> Option<(ExprId, Vec<SideCondition>)> {
    let arg = func_arg("log", expr, pool)?;
    let factors = match pool.get(arg) {
        ExprData::Mul(v) if v.len() >= 2 => v,
        _ => return None,
    };
    let logs: Vec<ExprId> = factors.iter().map(|&f| pool.func("log", vec![f])).collect();
    let after = pool.add(logs);
    let conds: Vec<SideCondition> = factors
        .iter()
        .map(|&f| SideCondition::Positive(f))
        .collect();
    Some((after, conds))
}

/// `exp(log(x)) → x` when `x > 0`.
fn rule_exp_of_log(expr: ExprId, pool: &ExprPool) -> Option<(ExprId, Vec<SideCondition>)> {
    let arg = func_arg("exp", expr, pool)?;
    let inner = func_arg("log", arg, pool)?;
    Some((inner, vec![SideCondition::Positive(inner)]))
}

/// `log(x) + log(y) + ⋯ → log(x·y·⋯)` when every argument is positive.
fn rule_sum_of_logs(expr: ExprId, pool: &ExprPool) -> Option<(ExprId, Vec<SideCondition>)> {
    let terms = match pool.get(expr) {
        ExprData::Add(v) if v.len() >= 2 => v,
        _ => return None,
    };
    let mut args = Vec::with_capacity(terms.len());
    for t in terms {
        let a = func_arg("log", t, pool)?;
        args.push(a);
    }
    let after = pool.func("log", vec![pool.mul(args.clone())]);
    let conds: Vec<SideCondition> = args.iter().map(|&a| SideCondition::Positive(a)).collect();
    Some((after, conds))
}

/// `log(a^n) → n * log(a)` when `a > 0`.
fn rule_log_of_pow(expr: ExprId, pool: &ExprPool) -> Option<(ExprId, Vec<SideCondition>)> {
    let arg = func_arg("log", expr, pool)?;
    let (base, exp) = match pool.get(arg) {
        ExprData::Pow { base, exp } => (base, exp),
        _ => return None,
    };
    let log_base = pool.func("log", vec![base]);
    let after = pool.mul(vec![exp, log_base]);
    Some((after, vec![SideCondition::Positive(base)]))
}

/// `log(a · b⁻¹ · ⋯) → log(a) − log(b) − ⋯` when factors are positive.
fn rule_log_of_quotient(expr: ExprId, pool: &ExprPool) -> Option<(ExprId, Vec<SideCondition>)> {
    let arg = func_arg("log", expr, pool)?;
    let factors = match pool.get(arg) {
        ExprData::Mul(v) if v.len() >= 2 => v,
        _ => return None,
    };
    let has_reciprocal = factors.iter().any(|&f| match pool.get(f) {
        ExprData::Pow { exp, .. } => match pool.get(exp) {
            ExprData::Integer(n) => n.0 < 0,
            _ => false,
        },
        _ => false,
    });
    if !has_reciprocal {
        return None;
    }
    let mut terms: Vec<ExprId> = Vec::with_capacity(factors.len());
    let mut conds: Vec<SideCondition> = Vec::new();
    for f in factors {
        match pool.get(f) {
            ExprData::Pow { base, exp } => {
                conds.push(SideCondition::Positive(base));
                let log_base = pool.func("log", vec![base]);
                terms.push(pool.mul(vec![exp, log_base]));
            }
            _ => {
                conds.push(SideCondition::Positive(f));
                terms.push(pool.func("log", vec![f]));
            }
        }
    }
    Some((pool.add(terms), conds))
}

/// `x^0 → 1` when `x ≠ 0`.
fn rule_pow_zero_nonzero(expr: ExprId, pool: &ExprPool) -> Option<(ExprId, Vec<SideCondition>)> {
    let (base, exp) = match pool.get(expr) {
        ExprData::Pow { base, exp } => (base, exp),
        _ => return None,
    };
    if !is_int_n(exp, 0, pool) {
        return None;
    }
    Some((pool.integer(1_i32), vec![SideCondition::NonZero(base)]))
}

/// `x * x^-1 → 1` when `x ≠ 0`.
fn rule_mul_inverse_nonzero(expr: ExprId, pool: &ExprPool) -> Option<(ExprId, Vec<SideCondition>)> {
    let factors = match pool.get(expr) {
        ExprData::Mul(factors) if factors.len() == 2 => factors,
        _ => return None,
    };
    for &(base, other) in [(factors[0], factors[1]), (factors[1], factors[0])].iter() {
        let ExprData::Pow {
            base: inverse_base,
            exp,
        } = pool.get(other)
        else {
            continue;
        };
        // `x ≠ 0` is not enough for an infinite `x`: `∞ · ∞⁻¹` is `∞ / ∞`,
        // indeterminate, and `∞` carries a static `Positive` (hence
        // `NonZero`) fact that would otherwise license this.
        if inverse_base == base && is_int_n(exp, -1, pool) && !pool.has_non_finite(base) {
            return Some((pool.integer(1_i32), vec![SideCondition::NonZero(base)]));
        }
    }
    None
}

fn default_conditional_rules() -> &'static [ConditionalRule] {
    &[
        ConditionalRule {
            name: "sqrt_of_square_positive",
            apply: rule_sqrt_of_square,
        },
        ConditionalRule {
            name: "abs_of_positive",
            apply: rule_abs_of_positive,
        },
        ConditionalRule {
            name: "log_of_product_positive",
            apply: rule_log_of_product,
        },
        ConditionalRule {
            name: "exp_of_log",
            apply: rule_exp_of_log,
        },
        ConditionalRule {
            name: "sum_of_logs",
            apply: rule_sum_of_logs,
        },
        ConditionalRule {
            name: "log_of_pow",
            apply: rule_log_of_pow,
        },
        ConditionalRule {
            name: "log_of_quotient",
            apply: rule_log_of_quotient,
        },
        ConditionalRule {
            name: "pow_zero_nonzero",
            apply: rule_pow_zero_nonzero,
        },
        ConditionalRule {
            name: "mul_inverse_nonzero",
            apply: rule_mul_inverse_nonzero,
        },
    ]
}

// ---------------------------------------------------------------------------
// Saturation
// ---------------------------------------------------------------------------

/// Run colored equality saturation on `expr` under `assumptions`.
///
/// Returns the expression canonicalized in the context layer when assumptions are
/// non-empty, otherwise in the root layer. Unconditional rules still update the root.
pub fn simplify_colored(
    expr: ExprId,
    pool: &ExprPool,
    assumptions: &[SideCondition],
) -> DerivedExpr<ExprId> {
    let mut eg = ColoredEgraph::from_expr(expr, pool, assumptions);
    let rules = default_conditional_rules();
    let mut log = DerivationLog::new();
    let has_context = !assumptions.is_empty();
    let extract_color = if has_context {
        CONTEXT_COLOR
    } else {
        ROOT_COLOR
    };

    let max_iters = 32;
    for _ in 0..max_iters {
        let mut fired = false;
        let nodes: Vec<ExprId> = eg.nodes.iter().copied().collect();
        for &node in &nodes {
            for rule in rules {
                let Some((after, conds)) = (rule.apply)(node, pool) else {
                    continue;
                };
                let unconditional = conds.is_empty();
                if unconditional {
                    if !eg.same(ROOT_COLOR, node, after) {
                        eg.union_root(after, node);
                        log.push(RewriteStep::simple(rule.name, node, after));
                        fired = true;
                    }
                } else if has_context
                    && assumptions_satisfy(&conds, assumptions)
                    && !eg.same(CONTEXT_COLOR, node, after)
                {
                    eg.union_context(after, node);
                    log.push(RewriteStep::with_conditions(rule.name, node, after, conds));
                    fired = true;
                }
            }
        }
        eg.rebuild_congruence(pool, ROOT_COLOR);
        if has_context {
            eg.rebuild_congruence(pool, CONTEXT_COLOR);
        }
        if !fired {
            break;
        }
        // New canonical forms may enable further matches.
        let rebuilt_root = eg.rebuild(expr, pool, extract_color);
        collect_nodes(rebuilt_root, pool, &mut eg.nodes);
    }

    let simplified = eg.rebuild(expr, pool, extract_color);
    if simplified != expr && log.is_empty() {
        log.push(RewriteStep::simple("colored_rebuild", expr, simplified));
    }
    DerivedExpr::with_log(simplified, log)
}

/// Apply colored simplification when assumptions are present; otherwise no-op.
pub(crate) fn apply_colored_if_needed(
    expr: ExprId,
    pool: &ExprPool,
    assumptions: &[SideCondition],
) -> DerivedExpr<ExprId> {
    if assumptions.is_empty() || !has_conditional_head(expr, pool) {
        return DerivedExpr::new(expr);
    }
    simplify_colored(expr, pool, assumptions)
}

/// Whether some node of `expr` has the head of a [`default_conditional_rules`]
/// rule: `sqrt`, `abs`, `log`, `exp`, `b^0`, a two-factor product with a
/// reciprocal, or a sum of logarithms. Without one no rule can fire, and the
/// pass (which runs after every `simplify` of an expression mentioning a
/// `Positive` or `NonZero` symbol) would only rebuild the input.
fn has_conditional_head(expr: ExprId, pool: &ExprPool) -> bool {
    let mut found = false;
    crate::kernel::subs::for_each_node(expr, pool, |_, d| {
        if found {
            return;
        }
        found = match d {
            ExprData::Func { name, args } => {
                args.len() == 1 && matches!(name.as_str(), "sqrt" | "abs" | "log" | "exp")
            }
            ExprData::Pow { exp, .. } => is_int_n(*exp, 0, pool),
            ExprData::Mul(xs) => {
                xs.len() == 2
                    && xs.iter().any(|&x| {
                        matches!(pool.get(x), ExprData::Pow { exp, .. } if is_int_n(exp, -1, pool))
                    })
            }
            ExprData::Add(xs) => {
                xs.len() >= 2 && xs.iter().all(|&x| func_arg("log", x, pool).is_some())
            }
            _ => false,
        };
    });
    found
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernel::Domain;

    fn pool() -> ExprPool {
        ExprPool::new()
    }

    #[test]
    fn sqrt_square_positive_simplifies() {
        let pool = pool();
        let x = pool.symbol("x", Domain::Positive);
        let expr = pool.func("sqrt", vec![pool.pow(x, pool.integer(2_i32))]);
        let assumptions = vec![SideCondition::Positive(x)];
        let r = simplify_colored(expr, &pool, &assumptions);
        assert_eq!(r.value, x);
        assert!(r
            .log
            .steps()
            .iter()
            .any(|s| s.rule_name == "sqrt_of_square_positive"));
    }

    #[test]
    fn sqrt_square_without_assumption_unchanged() {
        let pool = pool();
        let x = pool.symbol("x", Domain::Real);
        let expr = pool.func("sqrt", vec![pool.pow(x, pool.integer(2_i32))]);
        let r = simplify_colored(expr, &pool, &[]);
        assert_eq!(r.value, expr);
    }

    #[test]
    fn abs_of_positive_simplifies() {
        let pool = pool();
        let x = pool.symbol("x", Domain::Positive);
        let expr = pool.func("abs", vec![x]);
        let assumptions = vec![SideCondition::Positive(x)];
        let r = simplify_colored(expr, &pool, &assumptions);
        assert_eq!(r.value, x);
        assert!(r
            .log
            .steps()
            .iter()
            .any(|s| s.rule_name == "abs_of_positive"));
    }

    #[test]
    fn abs_without_assumption_unchanged() {
        let pool = pool();
        let x = pool.symbol("x", Domain::Real);
        let expr = pool.func("abs", vec![x]);
        let r = simplify_colored(expr, &pool, &[]);
        assert_eq!(r.value, expr);
    }

    #[test]
    fn log_product_under_positive_assumptions() {
        let pool = pool();
        let a = pool.symbol("a", Domain::Positive);
        let b = pool.symbol("b", Domain::Positive);
        let expr = pool.func("log", vec![pool.mul(vec![a, b])]);
        let assumptions = vec![SideCondition::Positive(a), SideCondition::Positive(b)];
        let r = simplify_colored(expr, &pool, &assumptions);
        let expected = pool.add(vec![pool.func("log", vec![a]), pool.func("log", vec![b])]);
        assert_eq!(r.value, expected);
    }

    #[test]
    fn exp_of_log_requires_positive_assumption() {
        let pool = pool();
        let x = pool.symbol("x", Domain::Real);
        let expr = pool.func("exp", vec![pool.func("log", vec![x])]);
        let r = simplify_colored(expr, &pool, &[]);
        assert_eq!(r.value, expr);

        let r = simplify_colored(expr, &pool, &[SideCondition::Positive(x)]);
        assert_eq!(r.value, x);
    }

    #[test]
    fn colored_rebuild_preserves_repeated_children() {
        let pool = pool();
        let x = pool.symbol("x", Domain::Real);
        let assumptions = [SideCondition::Positive(x)];

        let doubled = pool.add(vec![x, x]);
        let squared = pool.mul(vec![x, x]);
        assert_eq!(
            simplify_colored(doubled, &pool, &assumptions).value,
            doubled
        );
        assert_eq!(
            simplify_colored(squared, &pool, &assumptions).value,
            squared
        );
    }

    #[test]
    fn assumptions_satisfy_positive_implies_nonzero() {
        let pool = pool();
        let x = pool.symbol("x", Domain::Real);
        let pos = SideCondition::Positive(x);
        let nz = SideCondition::NonZero(x);
        assert!(assumptions_satisfy(&[nz], &[pos]));
    }
}
