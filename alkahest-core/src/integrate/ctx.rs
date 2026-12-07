//! The integrator's recursion state, passed explicitly.
//!
//! Routes of [`super::engine::integrate`] integrate sub-problems through the
//! full engine, and several decisions depend on *where* in that recursion a
//! call sits: only the caller's own integrand gets the outermost-only passes
//! and the branch / real-log / continuity post-processing, a pass that is
//! running must not re-enter itself, by-parts nests at most once, and so on.
//! All of that lives in one [`IntegrateCtx`], created by the public entry point
//! and handed down by `&mut` to every route that can recurse.  Nothing about
//! it is thread-local, so a nested call cannot see a stale flag from an earlier
//! call and two integrations on one thread cannot observe each other.  (A panic
//! that unwinds out of a route skips the restore, but the context is owned by
//! the public call it belongs to and dies with it, so nothing outlives it.)
//!
//! Every field is changed only through a scoped helper that restores it on
//! the way out ([`IntegrateCtx::frame`], [`IntegrateCtx::scoped`]), so the
//! value seen by a frame is always the one its ancestors set.

use crate::kernel::ExprId;
use std::collections::HashSet;

/// Why a frame of the integrator was entered.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Role {
    /// The integrand the caller asked about.
    Caller,
    /// An exact rewrite of the parent frame's integrand (an identity such as
    /// `exp(c·log u) = u^c`), integrated in its place.
    Rewrite,
    /// A sub-problem a route invented (a by-parts residual, a substituted
    /// integrand, a coefficient of a tower element).
    Sub,
}

/// What a `RootSum` in a rational sub-integral is worth to the frame that asked.
///
/// A statement about the caller's frame, not about the integral: it only says
/// whether the Lazard–Rioboo–Trager work needed to build the `RootSum` can end up
/// in an answer.  No value of it ever changes a verdict — the strict ones turn a
/// `Some(F)` into a `None`, which is a decline.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum RootSumUse {
    /// Whatever comes back is kept as-is, so emit `RootSum`s freely.
    Keep,
    /// The caller pipes the result through
    /// [`crate::integrate::algebraic::rootsum_expand::expand_rootsums`] and
    /// declines when that pass cannot rewrite it into explicit real form.
    Expandable,
    /// The caller cannot use a `RootSum` at all (a cost decision: the frames
    /// that set it try many candidates and would pay the number-field GCD of
    /// the log part on every one).
    Discard,
}

/// Non-reentrant passes: a pass in this set is running in an ancestor frame
/// and declines when it is reached again.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Pass {
    /// [`super::prenorm::try_prenormalised`].
    Prenorm = 1,
    /// [`super::trig_angle::try_trig_angle_reduction`].
    TrigAngle = 2,
    /// The composite candidates of [`super::special_subst`].
    SpecialSubst = 4,
    /// [`super::algebraic::try_rationalized_cofactor`].
    Rationalize = 8,
}

/// Options the caller of the integrator chooses.  They hold for the whole
/// recursion unless a route re-scopes them (the definite path asks for the raw
/// antiderivative of a sub-integral).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct IntegrateOptions {
    /// Keep principal-branch logarithms (`log x`, not `log|x|`) in the answer:
    /// the caller absorbs the imaginary constant (a free constant of a family,
    /// an exponentiated integrating factor, the `n → +∞` end of an expansion).
    pub(crate) principal_logs: bool,
    /// Skip the step correction of substitution antiderivatives: the definite
    /// path splits the interval at substitution poles and takes one-sided
    /// limits there itself.
    pub(crate) raw_antiderivative: bool,
}

/// The integrator's recursion state.  See the module docs.
#[derive(Debug)]
pub(crate) struct IntegrateCtx {
    /// Options of the innermost scope (see [`IntegrateCtx::scoped`]).
    pub(crate) options: IntegrateOptions,
    /// Frames of [`super::engine::integrate`] entered on this context.
    depth: u32,
    /// Whether the innermost frame integrates the caller's integrand (itself
    /// or an exact rewrite of it).
    caller_like: bool,
    /// Bitset of [`Pass`]es running in an ancestor frame.
    active: u8,
    /// Re-entry depth of general integration by parts.
    pub(crate) ibp_depth: u32,
    /// Set while the outermost by-parts call closes its first-step residual
    /// (one extra by-parts level is allowed inside).
    pub(crate) grown_close: bool,
    /// Re-entry depth of the inverse-trig by-parts reduction.
    pub(crate) inverse_trig_ibp_depth: u32,
    /// Nesting depth of the exponential substitution pass.
    pub(crate) exp_subst_depth: u32,
    /// `(coefficient, log generator, var)` triples whose lower-tower
    /// full-engine dispatch is running.
    pub(crate) lower_tower: HashSet<(ExprId, ExprId, ExprId)>,
    /// What a `RootSum` is worth to the innermost frame.
    pub(crate) root_sum: RootSumUse,
}

impl IntegrateCtx {
    /// A context with no frame entered yet.
    pub(crate) fn new(options: IntegrateOptions) -> Self {
        IntegrateCtx {
            options,
            depth: 0,
            caller_like: false,
            active: 0,
            ibp_depth: 0,
            grown_close: false,
            inverse_trig_ibp_depth: 0,
            exp_subst_depth: 0,
            lower_tower: HashSet::new(),
            root_sum: RootSumUse::Keep,
        }
    }

    /// The context a public entry point other than `integrate` itself starts
    /// from: no frame, default options.
    pub(crate) fn detached() -> Self {
        Self::new(IntegrateOptions::default())
    }

    /// `true` once a frame has been entered on this context.
    pub(crate) fn has_frame(&self) -> bool {
        self.depth > 0
    }

    /// `true` in the frame that integrates the caller's own integrand, the one
    /// whose answer the caller receives.
    pub(crate) fn is_outermost(&self) -> bool {
        self.depth == 1
    }

    /// `true` in a frame that integrates the caller's integrand or an exact
    /// rewrite of it: the passes that start several full integrations of their
    /// own run only here, so their cost is paid once per caller rather than
    /// once per sub-integral.
    pub(crate) fn is_caller_like(&self) -> bool {
        self.caller_like
    }

    /// Run `f` in a new frame of the given role.
    pub(crate) fn frame<R>(&mut self, role: Role, f: impl FnOnce(&mut Self) -> R) -> R {
        let saved = self.caller_like;
        // The first frame on a context is the caller's whatever its role (a
        // public route entry point such as `try_by_parts` starts detached, and
        // the integral it hands the engine is its caller's).  A rewrite frame
        // is the same integral as its parent and keeps its standing.
        self.caller_like = self.depth == 0 || (role == Role::Rewrite && self.caller_like);
        self.depth += 1;
        let r = f(self);
        self.depth -= 1;
        self.caller_like = saved;
        r
    }

    /// Run `f` with `set` applied to the context, restoring every field `set`
    /// may touch afterwards.
    pub(crate) fn scoped<R>(
        &mut self,
        set: impl FnOnce(&mut Self),
        f: impl FnOnce(&mut Self) -> R,
    ) -> R {
        let saved = (
            self.options,
            self.ibp_depth,
            self.grown_close,
            self.inverse_trig_ibp_depth,
            self.exp_subst_depth,
            self.root_sum,
        );
        set(self);
        let r = f(self);
        (
            self.options,
            self.ibp_depth,
            self.grown_close,
            self.inverse_trig_ibp_depth,
            self.exp_subst_depth,
            self.root_sum,
        ) = saved;
        r
    }

    /// Run `f` with the given `RootSum` use.
    pub(crate) fn with_root_sum<R>(
        &mut self,
        use_: RootSumUse,
        f: impl FnOnce(&mut Self) -> R,
    ) -> R {
        self.scoped(|c| c.root_sum = use_, f)
    }

    /// Whether `pass` is running in an ancestor frame.
    pub(crate) fn is_active(&self, pass: Pass) -> bool {
        self.active & pass as u8 != 0
    }

    /// Run `f` with `pass` marked active, or return `None` when it already is
    /// (the pass is running in an ancestor frame).
    pub(crate) fn enter_pass<R>(
        &mut self,
        pass: Pass,
        f: impl FnOnce(&mut Self) -> R,
    ) -> Option<R> {
        if self.is_active(pass) {
            return None;
        }
        let bit = pass as u8;
        self.active |= bit;
        let r = f(self);
        self.active &= !bit;
        Some(r)
    }

    /// Run `f` with `key` marked as a running lower-tower dispatch, or return
    /// `None` when it already is.
    pub(crate) fn enter_lower_tower<R>(
        &mut self,
        key: (ExprId, ExprId, ExprId),
        f: impl FnOnce(&mut Self) -> R,
    ) -> Option<R> {
        if !self.lower_tower.insert(key) {
            return None;
        }
        let r = f(self);
        self.lower_tower.remove(&key);
        Some(r)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frames_nest_and_restore() {
        let mut c = IntegrateCtx::detached();
        assert!(!c.is_outermost());
        c.frame(Role::Caller, |c| {
            assert!(c.is_outermost() && c.is_caller_like());
            c.frame(Role::Sub, |c| {
                assert!(!c.is_outermost() && !c.is_caller_like());
                // A `Caller` frame below another frame is not the caller's.
                c.frame(Role::Caller, |c| assert!(!c.is_caller_like()));
            });
            // An exact rewrite of the caller's integrand keeps its standing,
            // through any number of rewrites, but not below a sub-problem.
            c.frame(Role::Rewrite, |c| {
                assert!(c.is_caller_like() && !c.is_outermost());
                c.frame(Role::Rewrite, |c| assert!(c.is_caller_like()));
                c.frame(Role::Sub, |c| {
                    c.frame(Role::Rewrite, |c| assert!(!c.is_caller_like()));
                });
            });
            assert!(c.is_outermost() && c.is_caller_like());
            assert!(c.is_outermost() && c.is_caller_like());
        });
        assert_eq!(c.depth, 0);
    }

    #[test]
    fn passes_do_not_reenter_and_are_released() {
        let mut c = IntegrateCtx::detached();
        let inner = c.enter_pass(Pass::Prenorm, |c| {
            assert!(c.enter_pass(Pass::Prenorm, |_| ()).is_none());
            assert!(c.enter_pass(Pass::TrigAngle, |_| ()).is_some());
        });
        assert!(inner.is_some());
        assert!(c.enter_pass(Pass::Prenorm, |_| ()).is_some());
    }

    #[test]
    fn scoped_fields_are_restored() {
        let mut c = IntegrateCtx::detached();
        c.with_root_sum(RootSumUse::Discard, |c| {
            c.scoped(|c| c.ibp_depth += 1, |c| assert_eq!(c.ibp_depth, 1));
            assert_eq!(c.root_sum, RootSumUse::Discard);
        });
        assert_eq!(c.root_sum, RootSumUse::Keep);
        assert_eq!(c.ibp_depth, 0);
    }
}
