//! Cauchy data in the evolution variable: at most one condition per
//! derivative order `0..order`.
//!
//! Shared by the separation solver and the Fourier-transform solver, which
//! both take `u(x, t0)`, `u_t(x, t0)`, … and must refuse rather than drop a
//! duplicated condition, ignore one of too high an order, or assume a
//! missing one is zero.

/// Why a condition could not be placed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum CauchyIssue {
    /// A derivative of order `≥ order` was given.
    TooHigh(usize),
    /// Two conditions give the same derivative order.
    Duplicate(usize),
}

/// The initial data of an equation of order `order` in the evolution
/// variable, indexed by derivative order.
#[derive(Clone, Debug)]
pub(crate) struct CauchySlots<T> {
    slots: Vec<Option<T>>,
}

impl<T> CauchySlots<T> {
    /// No data yet for an equation of order `order`.
    pub(crate) fn new(order: usize) -> Self {
        CauchySlots {
            slots: (0..order).map(|_| None).collect(),
        }
    }

    /// Record the datum for derivative order `j`.
    pub(crate) fn put(&mut self, j: usize, v: T) -> Result<(), CauchyIssue> {
        match self.slots.get_mut(j) {
            None => Err(CauchyIssue::TooHigh(j)),
            Some(Some(_)) => Err(CauchyIssue::Duplicate(j)),
            Some(s) => {
                *s = Some(v);
                Ok(())
            }
        }
    }

    /// The lowest derivative order with no datum, if any.
    pub(crate) fn first_missing(&self) -> Option<usize> {
        self.slots.iter().position(Option::is_none)
    }

    /// The data, by derivative order (`None` where nothing was given).
    pub(crate) fn into_slots(self) -> Vec<Option<T>> {
        self.slots
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn complete_data() {
        let mut c = CauchySlots::new(2);
        c.put(1, "v").unwrap();
        c.put(0, "u").unwrap();
        assert_eq!(c.first_missing(), None);
        assert_eq!(c.into_slots(), vec![Some("u"), Some("v")]);
    }

    #[test]
    fn refusals() {
        let mut c = CauchySlots::new(1);
        assert_eq!(c.put(1, ()), Err(CauchyIssue::TooHigh(1)));
        assert_eq!(c.first_missing(), Some(0));
        c.put(0, ()).unwrap();
        assert_eq!(c.put(0, ()), Err(CauchyIssue::Duplicate(0)));
        let mut w = CauchySlots::new(2);
        w.put(1, ()).unwrap();
        assert_eq!(w.first_missing(), Some(0));
    }
}
