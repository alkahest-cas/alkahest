//! The three-way (four-way) outcome of one integration route.
//!
//! A route of [`super::engine::integrate`] can answer, prove that no
//! elementary answer exists, decline, or stop because the caller's
//! [`crate::budget`] ran out — and those must not share an encoding.  The
//! public [`IntegrationError`] is an exhaustive, semver-frozen enum, so a
//! budget trip travels through it as a marked `NotImplemented` string; inside
//! the integrator that encoding is never matched on: routes return a
//! [`RouteOutcome`], and only the public boundary flattens it back.

use super::engine::IntegrationError;
use crate::budget::BudgetError;

/// What one route made of an integrand.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum RouteOutcome<T> {
    /// An answer, already verified by the route.
    Solved(T),
    /// A proof that no elementary antiderivative exists (`E-INT-004`).
    Impossible(String),
    /// This route cannot decide the integrand; says nothing about it.
    Declined(String),
    /// The caller's budget ran out or cancellation was requested.
    Stopped(Stop),
}

/// A budget trip or cancellation, as carried out of a route.
///
/// Built only from a [`BudgetError`] or from an [`IntegrationError`] that
/// [`IntegrationError::is_budget`] — the latter keeps the exact text of a trip
/// reported by a nested call.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Stop(IntegrationError);

impl Stop {
    /// `Some` exactly when `e` carries a budget trip.
    pub(crate) fn from_error(e: &IntegrationError) -> Option<Self> {
        e.is_budget().then(|| Stop(e.clone()))
    }
}

impl From<BudgetError> for Stop {
    fn from(e: BudgetError) -> Self {
        Stop(e.into())
    }
}

impl From<Stop> for IntegrationError {
    fn from(s: Stop) -> Self {
        s.0
    }
}

impl<T> RouteOutcome<T> {
    /// A route that has nothing to say: `Stopped` when the budget has already
    /// run out (an `Option`-returning proposer's `None` cannot tell the two
    /// apart), else `Declined(reason)`.
    pub(crate) fn nothing(reason: impl Into<String>) -> Self {
        match crate::budget::tripped() {
            Some(e) => RouteOutcome::Stopped(e.into()),
            None => RouteOutcome::Declined(reason.into()),
        }
    }

    /// `Solved` for `Some`, else [`RouteOutcome::nothing`].
    pub(crate) fn from_option(value: Option<T>, reason: &str) -> Self {
        match value {
            Some(v) => RouteOutcome::Solved(v),
            None => Self::nothing(reason),
        }
    }

    /// Flatten to the public error type: the API boundary.
    pub(crate) fn into_result(self) -> Result<T, IntegrationError> {
        match self {
            RouteOutcome::Solved(v) => Ok(v),
            RouteOutcome::Impossible(msg) => Err(IntegrationError::NonElementary(msg)),
            RouteOutcome::Declined(msg) => Err(IntegrationError::NotImplemented(msg)),
            RouteOutcome::Stopped(s) => Err(s.into()),
        }
    }
}

impl<T> From<Result<T, IntegrationError>> for RouteOutcome<T> {
    /// Read a nested call's result: the only place the budget marker of
    /// [`IntegrationError`] is decoded.
    fn from(r: Result<T, IntegrationError>) -> Self {
        match r {
            Ok(v) => RouteOutcome::Solved(v),
            Err(e) => match Stop::from_error(&e) {
                Some(stop) => RouteOutcome::Stopped(stop),
                None => match e {
                    IntegrationError::NonElementary(msg) => RouteOutcome::Impossible(msg),
                    IntegrationError::NotImplemented(msg) => RouteOutcome::Declined(msg),
                    // `DivisionByZero` / `UnsupportedExtensionDegree` have no
                    // constructor left in the integrator (they are kept on the
                    // public enum for semver).  The old cascade *stopped* on
                    // them; a decline here would let the next route run, so a
                    // revived constructor must decide its outcome explicitly —
                    // the debug assertion makes the tests say so.
                    other => {
                        debug_assert!(
                            false,
                            "legacy IntegrationError variant reached a route: {other}"
                        );
                        RouteOutcome::Declined(other.to_string())
                    }
                },
            },
        }
    }
}

impl<T> From<Result<Option<T>, IntegrationError>> for RouteOutcome<T> {
    /// A route of the `Ok(None)`-is-a-decline shape (its `Err` is only ever a
    /// budget trip).
    fn from(r: Result<Option<T>, IntegrationError>) -> Self {
        match r {
            Ok(Some(v)) => RouteOutcome::Solved(v),
            Ok(None) => Self::nothing("the route declined"),
            Err(e) => RouteOutcome::from(Err::<T, _>(e)),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_budget_trip_is_never_a_decline() {
        let e: IntegrationError = BudgetError::Cancelled.into();
        let o: RouteOutcome<()> = Err::<(), _>(e.clone()).into();
        assert_eq!(o, RouteOutcome::Stopped(Stop(e.clone())));
        assert_eq!(o.into_result(), Err(e));
    }

    #[test]
    fn verdicts_and_declines_round_trip() {
        let o: RouteOutcome<()> = Err::<(), _>(IntegrationError::NonElementary("p".into())).into();
        assert_eq!(o, RouteOutcome::Impossible("p".into()));
        assert_eq!(
            o.into_result(),
            Err(IntegrationError::NonElementary("p".into()))
        );
        let o: RouteOutcome<()> = Err::<(), _>(IntegrationError::NotImplemented("r".into())).into();
        assert_eq!(o, RouteOutcome::Declined("r".into()));
    }
}
