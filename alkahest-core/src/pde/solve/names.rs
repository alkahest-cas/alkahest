//! Fresh names for one `pdsolve` call: arbitrary constants `C1, …`,
//! internal symbols, and arbitrary functions `F1, …`.
//!
//! One generator per call, with dsolve's `ConstGen` semantics: a
//! [`FreshNames::checkpoint`] / [`FreshNames::rollback`] pair releases exactly
//! the names issued in between (never a name of the problem that happens to
//! look like one), so the dispatcher can run each tier, and each retry of a
//! tier, from the same state: the answer of a later tier is written with
//! `F1`, not with the count of functions earlier tiers tried.

use std::collections::HashSet;

use crate::kernel::{Domain, ExprId, ExprPool};

pub(crate) struct FreshNames {
    /// Names of the problem plus every name issued and not released.
    taken: HashSet<String>,
    /// Names this generator issued, in order.
    issued: Vec<String>,
    function_prefix: String,
    next_function: usize,
}

/// Opaque position in a [`FreshNames`]' allocation sequence.
#[derive(Clone, Copy, Debug)]
pub(crate) struct NameMark {
    issued: usize,
    next_function: usize,
}

impl FreshNames {
    /// A generator avoiding `taken`, with arbitrary functions
    /// `{function_prefix}1, {function_prefix}2, …`.
    pub(crate) fn new(taken: HashSet<String>, function_prefix: &str) -> Self {
        FreshNames {
            taken,
            issued: Vec::new(),
            function_prefix: function_prefix.to_string(),
            next_function: 1,
        }
    }

    /// Every name in use: the problem's and the issued ones.
    pub(crate) fn taken(&self) -> &HashSet<String> {
        &self.taken
    }

    fn issue(&mut self, name: &str) -> bool {
        if self.taken.insert(name.to_string()) {
            self.issued.push(name.to_string());
            true
        } else {
            false
        }
    }

    /// The real symbol `{stem}{k}` for the least `k ≥ 1` not in use.
    pub(crate) fn symbol(&mut self, stem: &str, pool: &ExprPool) -> ExprId {
        let mut k = 1usize;
        loop {
            let name = format!("{stem}{k}");
            if self.issue(&name) {
                return pool.symbol(name, Domain::Real);
            }
            k += 1;
        }
    }

    /// The next arbitrary-function name not in use.
    pub(crate) fn function_name(&mut self) -> String {
        loop {
            let name = format!("{}{}", self.function_prefix, self.next_function);
            self.next_function += 1;
            if self.issue(&name) {
                return name;
            }
        }
    }

    /// A fresh arbitrary function applied to `args`.
    pub(crate) fn function(&mut self, args: Vec<ExprId>, pool: &ExprPool) -> ExprId {
        let name = self.function_name();
        pool.func(name, args)
    }

    /// Mark for a later [`Self::rollback`].
    pub(crate) fn checkpoint(&self) -> NameMark {
        NameMark {
            issued: self.issued.len(),
            next_function: self.next_function,
        }
    }

    /// Release the names issued since `mark`.
    pub(crate) fn rollback(&mut self, mark: NameMark) {
        for name in self.issued.drain(mark.issued..) {
            self.taken.remove(&name);
        }
        self.next_function = mark.next_function;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rollback_releases_only_issued_names() {
        let pool = ExprPool::new();
        let mut n = FreshNames::new(["C2".to_string(), "F1".to_string()].into(), "F");
        let mark = n.checkpoint();
        assert_eq!(n.function_name(), "F2");
        let c = n.symbol("C", &pool);
        assert_eq!(pool.display(c).to_string(), "C1");
        assert_eq!(pool.display(n.symbol("C", &pool)).to_string(), "C3");
        n.rollback(mark);
        assert!(n.taken().contains("C2") && n.taken().contains("F1"));
        assert_eq!(n.function_name(), "F2");
        assert_eq!(pool.display(n.symbol("C", &pool)).to_string(), "C1");
    }
}
