//! Exact linear systems over ℚ for the integrator's ansätze.
//!
//! The Risch-DE and Hermite-type solvers reduce an undetermined-coefficient
//! ansatz to `M·x = b` over ℚ.  "No solution" is then a mathematical statement
//! (with complete bounds, a non-existence proof), so it must never be confused
//! with "stopped early": [`solve`] returns the three cases apart, and a caller
//! that cannot be interrupted passes [`never`] and gets the third case ruled
//! out by the type system.

use rug::Rational;
use std::convert::Infallible;

/// The outcome of [`solve`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum QSolve<S> {
    /// A particular solution (free variables set to 0).
    Solved(Vec<Rational>),
    /// The system has no solution.
    Inconsistent,
    /// `stop` asked to give up before the system was decided.
    Stopped(S),
}

/// A stop condition that never fires: [`QSolve::Stopped`] is uninhabited.
pub(crate) fn never() -> Option<Infallible> {
    None
}

impl QSolve<Infallible> {
    /// The solution, or `None` exactly when the system is inconsistent.
    pub(crate) fn solution(self) -> Option<Vec<Rational>> {
        match self {
            QSolve::Solved(x) => Some(x),
            QSolve::Inconsistent => None,
            QSolve::Stopped(never) => match never {},
        }
    }
}

/// Solve `m · x = b` over ℚ by Gauss–Jordan elimination, every row of `m`
/// having `ncols` entries.  `stop` is consulted once per pivot column.
pub(crate) fn solve<S>(
    mut m: Vec<Vec<Rational>>,
    mut b: Vec<Rational>,
    ncols: usize,
    mut stop: impl FnMut() -> Option<S>,
) -> QSolve<S> {
    let nrows = m.len();
    let mut pivot_row_of_col: Vec<Option<usize>> = vec![None; ncols];
    let mut row = 0usize;
    for col in 0..ncols {
        if row >= nrows {
            break;
        }
        if let Some(s) = stop() {
            return QSolve::Stopped(s);
        }
        let Some(sel) = (row..nrows).find(|&r| m[r][col] != 0) else {
            continue;
        };
        m.swap(row, sel);
        b.swap(row, sel);
        // Entries left of `col` in the pivot row are already zero.
        let piv = m[row][col].clone();
        for v in m[row][col..].iter_mut() {
            *v /= &piv;
        }
        b[row] /= &piv;
        let pivot_row = m[row].clone();
        let pivot_b = b[row].clone();
        for r in 0..nrows {
            if r != row && m[r][col] != 0 {
                let factor = m[r][col].clone();
                for (dst, pv) in m[r][col..].iter_mut().zip(pivot_row[col..].iter()) {
                    *dst -= factor.clone() * pv;
                }
                b[r] -= factor * &pivot_b;
            }
        }
        pivot_row_of_col[col] = Some(row);
        row += 1;
    }
    // An all-zero row with a nonzero right-hand side has no solution.
    if (0..nrows).any(|r| m[r].iter().all(|v| *v == 0) && b[r] != 0) {
        return QSolve::Inconsistent;
    }
    let mut x = vec![Rational::from(0); ncols];
    for (col, pr) in pivot_row_of_col.iter().enumerate() {
        if let Some(r) = pr {
            x[col] = b[*r].clone();
        }
    }
    QSolve::Solved(x)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn q(n: i64) -> Rational {
        Rational::from(n)
    }

    #[test]
    fn solves_inconsistent_and_stops_apart() {
        // x + y = 3, x − y = 1  →  (2, 1)
        let m = vec![vec![q(1), q(1)], vec![q(1), q(-1)]];
        assert_eq!(
            solve(m.clone(), vec![q(3), q(1)], 2, never).solution(),
            Some(vec![q(2), q(1)])
        );
        // x + y = 1, 2x + 2y = 3: inconsistent.
        let bad = vec![vec![q(1), q(1)], vec![q(2), q(2)]];
        assert_eq!(solve(bad, vec![q(1), q(3)], 2, never).solution(), None);
        // A stop is not "inconsistent".
        assert_eq!(
            solve(m, vec![q(3), q(1)], 2, || Some("budget")),
            QSolve::Stopped("budget")
        );
    }

    #[test]
    fn free_variables_are_zero() {
        // x + y = 2 (one equation, two unknowns).
        let m = vec![vec![q(1), q(1)]];
        assert_eq!(
            solve(m, vec![q(2)], 2, never).solution(),
            Some(vec![q(2), q(0)])
        );
    }
}
