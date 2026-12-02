//! Witnesses for goals stated directly in kernel data: the oracle behind the
//! Lean tactic `alkahest_check` (`lean/Alkahest/Tactic.lean`).
//!
//! The tactic reifies a Lean goal into `Alkahest.Kernel.AExpr` and prints it in
//! constructor syntax (`(.add (.var 0) .one)`). This module parses that data
//! back, runs the same witness search as the certificate emitters
//! (`prove_identity`, which mirrors the Lean checker), and returns the witness
//! `⟨atoms, relations, cofactors⟩` as Lean source for `alkahest_check using …`.
//!
//! Nothing here is trusted: the Lean checker re-decides the witness with
//! `decide +kernel`, and a wrong one only makes the tactic fail.

use rug::Integer;

use super::{
    dconds, deriv, implied, prove_identity, rc, Cond, IntegrationCertWithheld, KFn, AE, R,
    WITHHELD_UNSUPPORTED_NODE,
};

/// The query is not valid kernel data (unknown constructor, unbalanced
/// parentheses, a goal kind other than `"eq"` / `"deriv"`).
pub const WITHHELD_QUERY_UNPARSABLE: IntegrationCertWithheld = "withheld_query_unparsable";

/// A witness for a goal in kernel data, from [`kernel_witness`].
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct KernelWitness {
    /// Lean source of the `Alkahest.Kernel.Witness` (`⟨atoms, rels, cofs⟩`).
    pub witness: String,
    /// Side conditions the checker needs that do not follow from the given
    /// hypotheses, in Lean notation over the query's variable names. When this
    /// is non-empty the witness is correct but the checker will reject the goal
    /// until the hypotheses are strengthened.
    pub missing: Vec<String>,
}

/// Compute a kernel witness for a goal given as kernel data.
///
/// * `kind = "eq"`: `lhs = rhs` under `hyps` (`checkEq`).
/// * `kind = "deriv"`: `lhs` is `F` (a function of `var 0`), `rhs` is `f`, and
///   the goal is `F' = f` under `hyps` (`checkIntegral`, used by the tactic for
///   `HasDerivAt` and `deriv` goals). The derivative is the checker's own `D`.
///
/// `hyps` are `Cond` data (`(.ne (.var 0))`, `(.pos …)`, `(.nonneg …)`,
/// `(.lt … …)`); `names` are the variables' names, used only to print the
/// missing side conditions. Returns the reason the search failed otherwise
/// (`withheld_identity_not_reduced` when the claim is false or needs a
/// relation the solver does not know).
pub fn kernel_witness(
    kind: &str,
    hyps: &[String],
    lhs: &str,
    rhs: &str,
    names: &[String],
) -> Result<KernelWitness, IntegrationCertWithheld> {
    let l = parse_aexpr(lhs)?;
    let r = parse_aexpr(rhs)?;
    let hs = hyps
        .iter()
        .map(|h| parse_cond(h))
        .collect::<Result<Vec<_>, _>>()?;
    let mut needed = Vec::new();
    let proof = match kind {
        "eq" => prove_identity(&l, &r)?,
        "deriv" => {
            dconds(&l, &mut needed);
            prove_identity(&deriv(&l, 0), &r)?
        }
        _ => return Err(WITHHELD_QUERY_UNPARSABLE),
    };
    needed.extend(proof.conds());
    let nvars = needed
        .iter()
        .chain(hs.iter())
        .filter_map(Cond::max_var)
        .chain(max_var(&l))
        .chain(max_var(&r))
        .max()
        .map_or(0, |m| m as usize + 1);
    let mut names: Vec<String> = names.to_vec();
    for i in names.len()..nvars {
        names.push(format!("v{i}"));
    }
    let mut missing: Vec<String> = Vec::new();
    for c in &needed {
        if !implied(&hs, c) {
            let s = c.lean(&names);
            if !missing.contains(&s) {
                missing.push(s);
            }
        }
    }
    Ok(KernelWitness {
        witness: proof.data(),
        missing,
    })
}

fn max_var(e: &R) -> Option<u32> {
    match &**e {
        AE::Var(i) => Some(*i),
        AE::Zero | AE::One | AE::Lit(_) | AE::Pi => None,
        AE::Add(a, b) | AE::Sub(a, b) | AE::Mul(a, b) | AE::Div(a, b) => max_var(a).max(max_var(b)),
        AE::Neg(a) | AE::Inv(a) | AE::Pow(a, _) | AE::App(_, a) => max_var(a),
    }
}

impl Cond {
    fn max_var(&self) -> Option<u32> {
        match self {
            Cond::Ne(e) | Cond::Pos(e) | Cond::Nonneg(e) => max_var(e),
            Cond::Lt(a, b) => max_var(a).max(max_var(b)),
        }
    }
}

// ---------------------------------------------------------------------------
// Parsing constructor syntax
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, PartialEq)]
enum Tok {
    Open,
    Close,
    /// `.name`
    Ctor(String),
    Num(Integer),
    NatLit,
}

fn lex(s: &str) -> Result<Vec<Tok>, IntegrationCertWithheld> {
    let mut out = Vec::new();
    let cs: Vec<char> = s.chars().collect();
    let mut i = 0;
    while i < cs.len() {
        let c = cs[i];
        if c.is_whitespace() {
            i += 1;
        } else if c == '(' {
            out.push(Tok::Open);
            i += 1;
        } else if c == ')' {
            out.push(Tok::Close);
            i += 1;
        } else if c == '.' || c.is_alphabetic() || c == '_' {
            let dotted = c == '.';
            let start = if dotted { i + 1 } else { i };
            let mut j = start;
            while j < cs.len() && (cs[j].is_alphanumeric() || cs[j] == '_') {
                j += 1;
            }
            let word: String = cs[start..j].iter().collect();
            if word.is_empty() {
                return Err(WITHHELD_QUERY_UNPARSABLE);
            }
            match (dotted, word.as_str()) {
                (true, _) => out.push(Tok::Ctor(word)),
                (false, "nat_lit") => out.push(Tok::NatLit),
                _ => return Err(WITHHELD_QUERY_UNPARSABLE),
            }
            i = j;
        } else if c.is_ascii_digit() {
            let mut j = i;
            while j < cs.len() && cs[j].is_ascii_digit() {
                j += 1;
            }
            let digits: String = cs[i..j].iter().collect();
            if digits.len() > 4000 {
                return Err(WITHHELD_UNSUPPORTED_NODE);
            }
            out.push(Tok::Num(
                Integer::from_str_radix(&digits, 10).map_err(|_| WITHHELD_QUERY_UNPARSABLE)?,
            ));
            i = j;
        } else {
            return Err(WITHHELD_QUERY_UNPARSABLE);
        }
    }
    Ok(out)
}

struct Parser {
    toks: Vec<Tok>,
    pos: usize,
    depth: usize,
}

/// Nesting deeper than this is refused: the recursive parser, the recursive
/// normaliser and `Drop` all walk the tree, and must fit a 2 MiB thread stack
/// in a debug build. Reified goals are far shallower.
const MAX_DEPTH: usize = 256;

impl Parser {
    fn next(&mut self) -> Option<Tok> {
        let t = self.toks.get(self.pos).cloned();
        self.pos += 1;
        t
    }

    fn expect_close(&mut self) -> Result<(), IntegrationCertWithheld> {
        match self.next() {
            Some(Tok::Close) => Ok(()),
            _ => Err(WITHHELD_QUERY_UNPARSABLE),
        }
    }

    /// `n`, `nat_lit n` or `(nat_lit n)`.
    fn nat(&mut self) -> Result<Integer, IntegrationCertWithheld> {
        match self.next() {
            Some(Tok::Num(n)) => Ok(n),
            Some(Tok::NatLit) => match self.next() {
                Some(Tok::Num(n)) => Ok(n),
                _ => Err(WITHHELD_QUERY_UNPARSABLE),
            },
            Some(Tok::Open) => {
                let n = self.nat()?;
                self.expect_close()?;
                Ok(n)
            }
            _ => Err(WITHHELD_QUERY_UNPARSABLE),
        }
    }

    fn small(&mut self) -> Result<u32, IntegrationCertWithheld> {
        self.nat()?.to_u32().ok_or(WITHHELD_UNSUPPORTED_NODE)
    }

    fn expr(&mut self) -> Result<R, IntegrationCertWithheld> {
        self.depth += 1;
        if self.depth > MAX_DEPTH {
            return Err(WITHHELD_UNSUPPORTED_NODE);
        }
        let e = match self.next() {
            Some(Tok::Ctor(c)) => match c.as_str() {
                "zero" => rc(AE::Zero),
                "one" => rc(AE::One),
                "pi" => rc(AE::Pi),
                _ => return Err(WITHHELD_QUERY_UNPARSABLE),
            },
            Some(Tok::Open) => {
                let e = match self.next() {
                    Some(Tok::Ctor(c)) => self.applied(&c)?,
                    Some(Tok::Open) => {
                        // a parenthesised expression: re-read from its `(`
                        self.pos -= 1;
                        self.expr()?
                    }
                    _ => return Err(WITHHELD_QUERY_UNPARSABLE),
                };
                self.expect_close()?;
                e
            }
            _ => return Err(WITHHELD_QUERY_UNPARSABLE),
        };
        self.depth -= 1;
        Ok(e)
    }

    /// The arguments of constructor `c` (after `(.c`).
    fn applied(&mut self, c: &str) -> Result<R, IntegrationCertWithheld> {
        Ok(match c {
            "zero" => rc(AE::Zero),
            "one" => rc(AE::One),
            "pi" => rc(AE::Pi),
            "var" => rc(AE::Var(self.small()?)),
            "lit" => rc(AE::Lit(self.nat()?)),
            "add" | "sub" | "mul" | "div" => {
                let a = self.expr()?;
                let b = self.expr()?;
                rc(match c {
                    "add" => AE::Add(a, b),
                    "sub" => AE::Sub(a, b),
                    "mul" => AE::Mul(a, b),
                    _ => AE::Div(a, b),
                })
            }
            "neg" => rc(AE::Neg(self.expr()?)),
            "inv" => rc(AE::Inv(self.expr()?)),
            "pow" => {
                let a = self.expr()?;
                rc(AE::Pow(a, self.small()?))
            }
            "app" => {
                let f = match self.next() {
                    Some(Tok::Ctor(f)) => kfn_of_ctor(&f).ok_or(WITHHELD_QUERY_UNPARSABLE)?,
                    _ => return Err(WITHHELD_QUERY_UNPARSABLE),
                };
                rc(AE::App(f, self.expr()?))
            }
            _ => return Err(WITHHELD_QUERY_UNPARSABLE),
        })
    }

    fn cond(&mut self) -> Result<Cond, IntegrationCertWithheld> {
        if self.next() != Some(Tok::Open) {
            return Err(WITHHELD_QUERY_UNPARSABLE);
        }
        let c = match self.next() {
            Some(Tok::Ctor(c)) => match c.as_str() {
                "ne" => Cond::Ne(self.expr()?),
                "pos" => Cond::Pos(self.expr()?),
                "nonneg" => Cond::Nonneg(self.expr()?),
                "lt" => {
                    let a = self.expr()?;
                    Cond::Lt(a, self.expr()?)
                }
                _ => return Err(WITHHELD_QUERY_UNPARSABLE),
            },
            _ => return Err(WITHHELD_QUERY_UNPARSABLE),
        };
        self.expect_close()?;
        Ok(c)
    }

    fn done(&self) -> Result<(), IntegrationCertWithheld> {
        if self.pos == self.toks.len() {
            Ok(())
        } else {
            Err(WITHHELD_QUERY_UNPARSABLE)
        }
    }
}

/// The kernel function whose constructor is `.name` (as in `(.app .sin …)`).
/// New `Fn` constructors are found through [`KFn::from_name`] when the
/// constructor and the surface name agree.
fn kfn_of_ctor(name: &str) -> Option<KFn> {
    if let Some(f) = KFn::from_name(name).filter(|f| f.ctor() == name) {
        return Some(f);
    }
    match name {
        "arsinh" => Some(KFn::Arsinh),
        "logabs" => Some(KFn::Logabs),
        "fresnelS" => Some(KFn::FresnelS),
        "fresnelC" => Some(KFn::FresnelC),
        _ => None,
    }
}

fn parse_aexpr(s: &str) -> Result<R, IntegrationCertWithheld> {
    let mut p = Parser {
        toks: lex(s)?,
        pos: 0,
        depth: 0,
    };
    let e = p.expr()?;
    p.done()?;
    Ok(e)
}

fn parse_cond(s: &str) -> Result<Cond, IntegrationCertWithheld> {
    let mut p = Parser {
        toks: lex(s)?,
        pos: 0,
        depth: 0,
    };
    let c = p.cond()?;
    p.done()?;
    Ok(c)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn names(n: &[&str]) -> Vec<String> {
        n.iter().map(|s| s.to_string()).collect()
    }

    #[test]
    fn parses_both_literal_spellings() {
        let a = parse_aexpr("(.add (.var 0) (.lit 2))").unwrap();
        let b = parse_aexpr("(.add (.var (nat_lit 0)) (.lit (nat_lit 2)))").unwrap();
        assert_eq!(a, b);
        assert_eq!(
            a.data_string(),
            "(.add (.var (nat_lit 0)) (.lit (nat_lit 2)))"
        );
        let c = parse_aexpr("(.app .arsinh (.app .logabs (.var 1)))").unwrap();
        assert_eq!(
            c.data_string(),
            "(.app .arsinh (.app .logabs (.var (nat_lit 1))))"
        );
    }

    #[test]
    fn rejects_malformed_data() {
        for s in [
            "",
            "(.add (.var 0))",
            "(.app .erfz (.var 0))",
            "(.var 0) (.var 1)",
            "(.add (.var 0) .one",
            ".two",
            "(.var x)",
        ] {
            assert_eq!(parse_aexpr(s), Err(WITHHELD_QUERY_UNPARSABLE), "{s}");
        }
        assert_eq!(parse_cond("(.gt (.var 0))"), Err(WITHHELD_QUERY_UNPARSABLE));
        let deep = format!("{}(.var 0){}", "(.neg ".repeat(5000), ")".repeat(5000));
        assert!(parse_aexpr(&deep).is_err());
        let ok = format!("{}(.var 0){}", "(.neg ".repeat(200), ")".repeat(200));
        assert!(parse_aexpr(&ok).is_ok());
    }

    #[test]
    fn pythagoras_needs_one_relation() {
        let w = kernel_witness(
            "eq",
            &[],
            "(.add (.pow (.app .sin (.var 0)) 2) (.pow (.app .cos (.var 0)) 2))",
            ".one",
            &names(&["x"]),
        )
        .unwrap();
        assert!(w.witness.contains(".pyth"), "{}", w.witness);
        assert!(w.missing.is_empty());
    }

    #[test]
    fn inverse_relation_reports_missing_hypothesis() {
        // x/(x+1) + 1/(x+1) = 1 needs (x+1)·(x+1)⁻¹ = 1, i.e. x + 1 ≠ 0.
        let lhs = "(.add (.div (.var 0) (.add (.var 0) .one)) (.div .one (.add (.var 0) .one)))";
        let w = kernel_witness("eq", &[], lhs, ".one", &names(&["x"])).unwrap();
        assert!(w.witness.contains("(.inv "), "{}", w.witness);
        assert_eq!(w.missing.len(), 1, "{:?}", w.missing);
        assert!(w.missing[0].contains("≠ 0"), "{:?}", w.missing);
        let w = kernel_witness(
            "eq",
            &["(.ne (.add (.var 0) .one))".to_string()],
            lhs,
            ".one",
            &names(&["x"]),
        )
        .unwrap();
        assert!(w.missing.is_empty(), "{:?}", w.missing);
    }

    #[test]
    fn derivative_goals_use_the_checkers_derivative() {
        // d/dx log x = x⁻¹ needs x ≠ 0 (a domain condition of F).
        let w =
            kernel_witness("deriv", &[], "(.app .log (.var 0))", "(.inv (.var 0))", &[]).unwrap();
        assert_eq!(w.missing, vec!["(v0 : ℝ) ≠ 0".to_string()]);
        // d/dx tan x = 1 + tan² x: tan = sin/cos and sin² + cos² = 1.
        let w = kernel_witness(
            "deriv",
            &["(.ne (.app .cos (.var 0)))".to_string()],
            "(.app .tan (.var 0))",
            "(.add .one (.pow (.app .tan (.var 0)) 2))",
            &names(&["x"]),
        )
        .unwrap();
        assert!(w.missing.is_empty(), "{:?}", w.missing);
    }

    /// Every unary constructor the Lean reifier can print (`fnTable` in
    /// `Tactic.lean`, and `logabs`) is parsed back to itself.
    #[test]
    fn parses_every_reified_function() {
        for f in [
            "exp", "log", "sin", "cos", "tan", "sqrt", "atan", "asin", "acos", "sinh", "cosh",
            "tanh", "arsinh", "logabs", "erf", "erfc", "erfi", "Si", "Ci", "Shi", "Chi",
            "fresnelS", "fresnelC", "Ei", "li", "dilog",
        ] {
            let e = parse_aexpr(&format!("(.app .{f} (.var 0))")).unwrap();
            assert_eq!(e.data_string(), format!("(.app .{f} (.var (nat_lit 0)))"));
        }
    }

    #[test]
    fn special_function_goals() {
        // erfc x + erf x = 1 is the kernel relation `erfc`.
        let w = kernel_witness(
            "eq",
            &[],
            "(.add (.app .erfc (.var 0)) (.app .erf (.var 0)))",
            ".one",
            &names(&["x"]),
        )
        .unwrap();
        assert!(w.witness.contains(".erfc"), "{}", w.witness);
        assert!(w.missing.is_empty(), "{:?}", w.missing);
        // Ci' = cos x / x, only on x > 0.
        let w = kernel_witness(
            "deriv",
            &[],
            "(.app .Ci (.var 0))",
            "(.div (.app .cos (.var 0)) (.var 0))",
            &names(&["x"]),
        )
        .unwrap();
        assert_eq!(w.missing, vec!["(0 : ℝ) < (x : ℝ)".to_string()]);
    }

    #[test]
    fn false_claims_have_no_witness() {
        let r = kernel_witness(
            "eq",
            &[],
            "(.app .sin (.var 0))",
            "(.app .cos (.var 0))",
            &names(&["x"]),
        );
        assert!(r.is_err());
        let r = kernel_witness(
            "deriv",
            &[],
            "(.app .sin (.var 0))",
            "(.app .sin (.var 0))",
            &[],
        );
        assert!(r.is_err());
        assert_eq!(
            kernel_witness("limit", &[], ".one", ".one", &[]),
            Err(WITHHELD_QUERY_UNPARSABLE)
        );
    }
}
