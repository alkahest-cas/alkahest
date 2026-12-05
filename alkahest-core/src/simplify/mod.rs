pub mod assumptions;
pub mod colored_egraph;
pub mod depth;
pub mod discrimination_net;
#[cfg(feature = "parallel")]
pub mod dispatch;
pub mod egraph;
pub mod engine;
pub mod full;
pub(crate) mod idmap;
#[cfg(feature = "parallel")]
pub mod parallel;
pub mod piecewise_lower;
pub(crate) mod poly_expand;
pub mod real_form;
pub(crate) mod reality;
#[cfg(feature = "parallel")]
pub mod redex;
pub mod rules;
pub mod rulesets;
pub mod special_values;
pub(crate) mod stack;
pub mod zero;

#[cfg(test)]
mod proptests;

pub use assumptions::{
    ambient_assumptions_active, ambient_equalities, assumed_sign, enter_assumptions,
    simplify_with_assumptions, AssumptionContext, AssumptionError, AssumptionScope, Sign,
};
pub use colored_egraph::{
    assumptions_satisfy, simplify_colored, ColorId, ColoredEgraph, CONTEXT_COLOR, ROOT_COLOR,
};
pub use depth::check_simplify_depth;
pub use discrimination_net::{expr_head, pattern_head, DiscriminationIndex, PatternHead};
pub use egraph::{
    simplify_egraph, simplify_egraph_with, DepthCost, EgraphConfig, EgraphCost, NoncommutativeCost,
    OpCost, SizeCost, StabilityCost,
};
pub use engine::{
    rules_for_config, simplify, simplify_batch, simplify_expanded, simplify_log_exp, simplify_trig,
    simplify_trig_normal_form, simplify_with, simplify_with_pattern_rules, SimplifyConfig,
};
pub use full::{
    expr_size, find_division_by_zero, self_difference_is_zero, simplify_domain_passes,
    simplify_full,
};
pub use piecewise_lower::rewrite_piecewise;
pub use real_form::{real_sign, to_real_form};
pub use rules::{node_kind, NodeKinds, RewriteRule};
pub use rulesets::{PatternRule, PatternRuleSet};
pub use zero::{zero_test, ZeroStatus, ZeroTest};
