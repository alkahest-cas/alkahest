/// LaTeX and Unicode pretty-printing for symbolic expressions.
///
/// Mirrors the logic of `python/alkahest/_pretty.py` but dispatches on the
/// typed `ExprData` enum instead of string-tagged Python lists, eliminating
/// the `if t == "symbol":` / `if t == "add":` pattern-matching in Python.
use crate::kernel::expr::{ExprData, PredicateKind};
use crate::kernel::{ExprId, ExprPool};
use rug::{Integer, Rational};

/// Logical connectives, all *below* [`PREC_ADD`] so an arithmetic operand of a
/// comparison is never parenthesised.  The relative order is the standard one
/// (`∀/∃` scope widest, then `∨`, then `∧`, then a comparison, then `¬`): a
/// printer that renders them all at one level emits `a ∨ b ∧ c` for
/// `(a ∨ b) ∧ c`, which re-reads as `a ∨ (b ∧ c)` — a different proposition.
const PREC_QUANT: i32 = 2;
const PREC_OR: i32 = 4;
const PREC_AND: i32 = 6;
const PREC_CMP: i32 = 8;
const PREC_NOT: i32 = 9;
const PREC_ADD: i32 = 10;
const PREC_MUL: i32 = 20;
/// Unary minus: binds tighter than `*` but looser than `^`, matching `BP_UNARY`
/// in `parse.rs` (and Python, and sympy).  A literal that renders with a leading
/// `-` therefore has to be parenthesised as a power base — `(-1)^n`, never
/// `-1^n`, which would re-read as `-(1^n)`.
const PREC_NEG: i32 = 25;
const PREC_POW: i32 = 30;
const PREC_ATOM: i32 = 100;

/// A big operator whose body extends to the right — `Σ_{c : p(c) = 0} body`.
///
/// **Not** [`PREC_ATOM`].  The rendering ends in the body, so an unparenthesised
/// `Σ` under a `^` or inside a product silently absorbs what follows it:
/// `(Σ_c c·ln(x+c))²` printed `\sum_{c : …} c \ln(x+c)^2`, which is character
/// for character the rendering of `Σ_c c·ln(x+c)²` — a different number.
/// Sitting at [`PREC_ADD`] makes [`latex_wrap`]/[`unicode_wrap`] bracket the
/// whole operator wherever it is an operand of `*`, `/` or `^`, while leaving
/// it bare as a term of a sum, where `Σ f + 1` and `Σ (f + 1)` are told apart
/// by the body's own brackets (see [`PREC_BIGOP_BODY`]).
const PREC_BIGOP: i32 = PREC_ADD;

/// The precedence a [`ExprData::RootSum`] body is wrapped at.
///
/// A body that binds looser than a product — an `Add`, a comparison — has to be
/// bracketed, or `Σ_c (c + 1)` prints as `Σ_c c + 1` and reads as `(Σ_c c) + 1`.
/// A product or an atom needs nothing: `Σ_c c·ln(x + c)` is unambiguous.
const PREC_BIGOP_BODY: i32 = PREC_MUL;

// ---------------------------------------------------------------------------
// Public entry points
// ---------------------------------------------------------------------------

/// Render `id` as a LaTeX string.
pub fn render_latex(id: ExprId, pool: &ExprPool) -> String {
    latex_r(id, pool).0
}

/// Render `id` as a Unicode pretty-printed string.
pub fn render_unicode(id: ExprId, pool: &ExprPool) -> String {
    unicode_r(id, pool).0
}

// ---------------------------------------------------------------------------
// Shared helpers
// ---------------------------------------------------------------------------

/// `id` decoded as a derivative of an undefined function, if it is one; see
/// [`crate::diff::undefined`].  The name test comes first so ordinary nodes
/// pay for one comparison, not a decode.
fn derivative_view(id: ExprId, pool: &ExprPool) -> Option<crate::diff::undefined::UndefView> {
    let is_derivative = pool.with(id, |d| {
        matches!(d, ExprData::Func { name, .. } if name == crate::diff::undefined::DERIVATIVE_FUNC)
    });
    if !is_derivative {
        return None;
    }
    crate::diff::undefined::view(id, pool)
}

/// Superscript `k` in prime notation: `′`, `″`, `‴`, then `⁽ᵏ⁾`.
fn unicode_primes(k: u32) -> String {
    match k {
        1 => "′".into(),
        2 => "″".into(),
        3 => "‴".into(),
        _ => format!(
            "⁽{}⁾",
            to_superscript(&k.to_string()).unwrap_or_else(|| k.to_string())
        ),
    }
}

/// A derivative of an undefined function in LaTeX.
///
/// * every differentiated slot a free-standing variable (see
///   `undefined::clean_slots`): Leibniz notation, `\frac{d^{2}}{d t^{2}} f(t)`
///   for a function of one argument and `\frac{\partial^{2}}{\partial x \partial t} u(x, t)`
///   for several;
/// * otherwise prime notation for one argument, `f'(t^{2})`, and the
///   per-slot order superscript `f^{(1,0)}(g(t), t)` for several.
fn latex_derivative(v: &crate::diff::undefined::UndefView, pool: &ExprPool) -> (String, i32) {
    let call = latex_func_generic(&v.name, &v.args, pool);
    let clean = crate::diff::undefined::clean_slots(v, pool);
    let total: u32 = v.orders.iter().sum();
    let all_clean = v.orders.iter().zip(&clean).all(|(&k, &c)| k == 0 || c);
    if all_clean {
        let sup = |k: u32| {
            if k == 1 {
                String::new()
            } else {
                format!("^{{{k}}}")
            }
        };
        let (d, num) = if v.args.len() == 1 {
            ("d", format!("d{}", sup(total)))
        } else {
            (r"\partial", format!(r"\partial{}", sup(total)))
        };
        let den: Vec<String> = v
            .orders
            .iter()
            .zip(&v.args)
            .filter(|(&k, _)| k > 0)
            .map(|(&k, &a)| format!("{d} {}{}", latex_r(a, pool).0, sup(k)))
            .collect();
        return (
            format!(r"\frac{{{num}}}{{{}}} {call}", den.join(" ")),
            PREC_MUL,
        );
    }
    let fname = latex_func_name(&v.name);
    let rendered: Vec<String> = v.args.iter().map(|&a| latex_r(a, pool).0).collect();
    let mark = if v.args.len() == 1 {
        match total {
            1 => "'".to_string(),
            2 => "''".to_string(),
            3 => "'''".to_string(),
            k => format!("^{{({k})}}"),
        }
    } else {
        let ks: Vec<String> = v.orders.iter().map(|k| k.to_string()).collect();
        format!("^{{({})}}", ks.join(","))
    };
    (
        format!(r"{fname}{mark}\!\left({}\right)", rendered.join(", ")),
        PREC_ATOM,
    )
}

/// A derivative of an undefined function in Unicode: primes for a function of
/// one argument (`f′(t)`, `f⁽⁴⁾(t)`); for several, `∂²u(x, t)/∂x∂t` when every
/// differentiated slot is a free-standing variable, else `u^(1,0)(g(t), t)`.
fn unicode_derivative(v: &crate::diff::undefined::UndefView, pool: &ExprPool) -> (String, i32) {
    let rendered: Vec<String> = v.args.iter().map(|&a| unicode_r(a, pool).0).collect();
    let call_args = rendered.join(", ");
    if v.args.len() == 1 {
        return (
            format!("{}{}({call_args})", v.name, unicode_primes(v.orders[0])),
            PREC_ATOM,
        );
    }
    let clean = crate::diff::undefined::clean_slots(v, pool);
    if v.orders.iter().zip(&clean).all(|(&k, &c)| k == 0 || c) {
        let total: u32 = v.orders.iter().sum();
        let sup = |k: u32| {
            if k == 1 {
                String::new()
            } else {
                to_superscript(&k.to_string()).unwrap_or_else(|| format!("^{k}"))
            }
        };
        let den: String = v
            .orders
            .iter()
            .zip(&v.args)
            .filter(|(&k, _)| k > 0)
            .map(|(&k, &a)| format!("∂{}{}", unicode_r(a, pool).0, sup(k)))
            .collect();
        return (
            format!("∂{}{}({call_args})/{den}", sup(total), v.name),
            PREC_MUL,
        );
    }
    let ks: Vec<String> = v.orders.iter().map(|k| k.to_string()).collect();
    (
        format!("{}^({})({call_args})", v.name, ks.join(",")),
        PREC_ATOM,
    )
}

fn greek_latex(name: &str) -> Option<&'static str> {
    match name {
        "alpha" => Some(r"\alpha"),
        "beta" => Some(r"\beta"),
        "gamma" => Some(r"\gamma"),
        "delta" => Some(r"\delta"),
        "epsilon" => Some(r"\epsilon"),
        "zeta" => Some(r"\zeta"),
        "eta" => Some(r"\eta"),
        "theta" => Some(r"\theta"),
        "iota" => Some(r"\iota"),
        "kappa" => Some(r"\kappa"),
        "lamda" | "lambda" => Some(r"\lambda"),
        "mu" => Some(r"\mu"),
        "nu" => Some(r"\nu"),
        "xi" => Some(r"\xi"),
        "pi" => Some(r"\pi"),
        "rho" => Some(r"\rho"),
        "sigma" => Some(r"\sigma"),
        "tau" => Some(r"\tau"),
        "upsilon" => Some(r"\upsilon"),
        "phi" => Some(r"\phi"),
        "chi" => Some(r"\chi"),
        "psi" => Some(r"\psi"),
        "omega" => Some(r"\omega"),
        "Alpha" => Some(r"\Alpha"),
        "Beta" => Some(r"\Beta"),
        "Gamma" => Some(r"\Gamma"),
        "Delta" => Some(r"\Delta"),
        "Epsilon" => Some(r"\Epsilon"),
        "Zeta" => Some(r"\Zeta"),
        "Eta" => Some(r"\Eta"),
        "Theta" => Some(r"\Theta"),
        "Iota" => Some(r"\Iota"),
        "Kappa" => Some(r"\Kappa"),
        "Lambda" => Some(r"\Lambda"),
        "Mu" => Some(r"\Mu"),
        "Nu" => Some(r"\Nu"),
        "Xi" => Some(r"\Xi"),
        "Pi" => Some(r"\Pi"),
        "Rho" => Some(r"\Rho"),
        "Sigma" => Some(r"\Sigma"),
        "Tau" => Some(r"\Tau"),
        "Upsilon" => Some(r"\Upsilon"),
        "Phi" => Some(r"\Phi"),
        "Chi" => Some(r"\Chi"),
        "Psi" => Some(r"\Psi"),
        "Omega" => Some(r"\Omega"),
        "inf" | "oo" => Some(r"\infty"),
        // Named constants (`crate::eval::symbols`), as SymPy renders them.
        "EulerGamma" => Some(r"\gamma"),
        "Catalan" => Some("G"),
        "Glaisher" => Some("A"),
        "GoldenRatio" => Some(r"\varphi"),
        // Stieltjes constants `γₙ` (`MAX_STIELTJES` of them).
        "StieltjesGamma1" => Some(r"\gamma_{1}"),
        "StieltjesGamma2" => Some(r"\gamma_{2}"),
        "StieltjesGamma3" => Some(r"\gamma_{3}"),
        "StieltjesGamma4" => Some(r"\gamma_{4}"),
        "StieltjesGamma5" => Some(r"\gamma_{5}"),
        "StieltjesGamma6" => Some(r"\gamma_{6}"),
        "StieltjesGamma7" => Some(r"\gamma_{7}"),
        "StieltjesGamma8" => Some(r"\gamma_{8}"),
        "StieltjesGamma9" => Some(r"\gamma_{9}"),
        "StieltjesGamma10" => Some(r"\gamma_{10}"),
        "StieltjesGamma11" => Some(r"\gamma_{11}"),
        "StieltjesGamma12" => Some(r"\gamma_{12}"),
        "StieltjesGamma13" => Some(r"\gamma_{13}"),
        "StieltjesGamma14" => Some(r"\gamma_{14}"),
        "StieltjesGamma15" => Some(r"\gamma_{15}"),
        "StieltjesGamma16" => Some(r"\gamma_{16}"),
        "StieltjesGamma17" => Some(r"\gamma_{17}"),
        "StieltjesGamma18" => Some(r"\gamma_{18}"),
        "StieltjesGamma19" => Some(r"\gamma_{19}"),
        "StieltjesGamma20" => Some(r"\gamma_{20}"),
        "StieltjesGamma21" => Some(r"\gamma_{21}"),
        "StieltjesGamma22" => Some(r"\gamma_{22}"),
        "StieltjesGamma23" => Some(r"\gamma_{23}"),
        "StieltjesGamma24" => Some(r"\gamma_{24}"),
        "StieltjesGamma25" => Some(r"\gamma_{25}"),
        "StieltjesGamma26" => Some(r"\gamma_{26}"),
        "StieltjesGamma27" => Some(r"\gamma_{27}"),
        "StieltjesGamma28" => Some(r"\gamma_{28}"),
        "StieltjesGamma29" => Some(r"\gamma_{29}"),
        "StieltjesGamma30" => Some(r"\gamma_{30}"),
        _ => None,
    }
}

fn greek_unicode(name: &str) -> Option<&'static str> {
    match name {
        "alpha" => Some("α"),
        "beta" => Some("β"),
        "gamma" => Some("γ"),
        "delta" => Some("δ"),
        "epsilon" => Some("ε"),
        "zeta" => Some("ζ"),
        "eta" => Some("η"),
        "theta" => Some("θ"),
        "iota" => Some("ι"),
        "kappa" => Some("κ"),
        "lamda" | "lambda" => Some("λ"),
        "mu" => Some("μ"),
        "nu" => Some("ν"),
        "xi" => Some("ξ"),
        "pi" => Some("π"),
        "rho" => Some("ρ"),
        "sigma" => Some("σ"),
        "tau" => Some("τ"),
        "upsilon" => Some("υ"),
        "phi" => Some("φ"),
        "chi" => Some("χ"),
        "psi" => Some("ψ"),
        "omega" => Some("ω"),
        "Alpha" => Some("Α"),
        "Beta" => Some("Β"),
        "Gamma" => Some("Γ"),
        "Delta" => Some("Δ"),
        "Epsilon" => Some("Ε"),
        "Zeta" => Some("Ζ"),
        "Eta" => Some("Η"),
        "Theta" => Some("Θ"),
        "Iota" => Some("Ι"),
        "Kappa" => Some("Κ"),
        "Lambda" => Some("Λ"),
        "Mu" => Some("Μ"),
        "Nu" => Some("Ν"),
        "Xi" => Some("Ξ"),
        "Pi" => Some("Π"),
        "Rho" => Some("Ρ"),
        "Sigma" => Some("Σ"),
        "Tau" => Some("Τ"),
        "Upsilon" => Some("Υ"),
        "Phi" => Some("Φ"),
        "Chi" => Some("Χ"),
        "Psi" => Some("Ψ"),
        "Omega" => Some("Ω"),
        "inf" | "oo" => Some("∞"),
        "EulerGamma" => Some("γ"),
        "StieltjesGamma1" => Some("γ₁"),
        "StieltjesGamma2" => Some("γ₂"),
        "StieltjesGamma3" => Some("γ₃"),
        "StieltjesGamma4" => Some("γ₄"),
        "StieltjesGamma5" => Some("γ₅"),
        "StieltjesGamma6" => Some("γ₆"),
        "StieltjesGamma7" => Some("γ₇"),
        "StieltjesGamma8" => Some("γ₈"),
        "StieltjesGamma9" => Some("γ₉"),
        "StieltjesGamma10" => Some("γ₁₀"),
        "StieltjesGamma11" => Some("γ₁₁"),
        "StieltjesGamma12" => Some("γ₁₂"),
        "StieltjesGamma13" => Some("γ₁₃"),
        "StieltjesGamma14" => Some("γ₁₄"),
        "StieltjesGamma15" => Some("γ₁₅"),
        "StieltjesGamma16" => Some("γ₁₆"),
        "StieltjesGamma17" => Some("γ₁₇"),
        "StieltjesGamma18" => Some("γ₁₈"),
        "StieltjesGamma19" => Some("γ₁₉"),
        "StieltjesGamma20" => Some("γ₂₀"),
        "StieltjesGamma21" => Some("γ₂₁"),
        "StieltjesGamma22" => Some("γ₂₂"),
        "StieltjesGamma23" => Some("γ₂₃"),
        "StieltjesGamma24" => Some("γ₂₄"),
        "StieltjesGamma25" => Some("γ₂₅"),
        "StieltjesGamma26" => Some("γ₂₆"),
        "StieltjesGamma27" => Some("γ₂₇"),
        "StieltjesGamma28" => Some("γ₂₈"),
        "StieltjesGamma29" => Some("γ₂₉"),
        "StieltjesGamma30" => Some("γ₃₀"),
        _ => None,
    }
}

fn to_superscript(s: &str) -> Option<String> {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        let sup = match ch {
            '0' => '⁰',
            '1' => '¹',
            '2' => '²',
            '3' => '³',
            '4' => '⁴',
            '5' => '⁵',
            '6' => '⁶',
            '7' => '⁷',
            '8' => '⁸',
            '9' => '⁹',
            '+' => '⁺',
            '-' => '⁻',
            _ => return None,
        };
        out.push(sup);
    }
    Some(out)
}

/// Precedence of a rendered numeric literal: [`PREC_NEG`] when it carries a
/// leading `-`, [`PREC_ATOM`] otherwise.
fn literal_prec(rendered: &str) -> i32 {
    if rendered.starts_with('-') {
        PREC_NEG
    } else {
        PREC_ATOM
    }
}

/// Precedence of a rendered float.
///
/// `rug::Float` prints `0.25` as `2.5e-1`, which is not an atom: the `-1` is
/// exposed, so `√0.25` printed as `√2.5e-1` reads as `(√2.5e) − 1` and
/// `0.25²` as `2.5e-1²`.  Treating it as a quotient gets it parenthesised
/// wherever a quotient would be.
fn float_prec(rendered: &str) -> i32 {
    if rendered.contains(['e', 'E']) {
        PREC_MUL.min(literal_prec(rendered))
    } else {
        literal_prec(rendered)
    }
}

/// Collapse maximal runs of the *identical* factor into `(factor, count)`.
///
/// `Mul([x, x])` is `x²`; printing it as `x x` (LaTeX) sets two juxtaposed
/// variables, which is how a power stops being visible in the output.  Only
/// **consecutive** equal ids are merged, so the rewrite never reorders a
/// product: `ExprPool::mul` sorts its arguments *only* when every factor is
/// multiplicatively commutative, and this has to stay correct for the
/// non-commutative generators too.
fn collapse_runs(args: &[ExprId]) -> Vec<(ExprId, i64)> {
    let mut out: Vec<(ExprId, i64)> = Vec::with_capacity(args.len());
    for &id in args {
        match out.last_mut() {
            Some((prev, n)) if *prev == id => *n += 1,
            _ => out.push((id, 1)),
        }
    }
    out
}

/// `Some(numerator)` when a rational is really an integer.  `ExprPool::intern`
/// now turns `Rational(2, 1)` into `Integer(2)`, so a pool no longer holds
/// one; this stays as a guard for a `BigRat` rendered directly.  Rendering it as
/// `\frac{2}{1}` or `2/1` is not wrong, but `x^(1/1)` reached the Unicode
/// `ⁿ√` branch and printed `¹√x`.
fn rational_as_integer(r: &crate::kernel::expr::BigRat) -> Option<String> {
    if *r.0.denom() == 1 {
        Some(r.0.numer().to_string())
    } else {
        None
    }
}

/// `num/den` in Unicode, as a single vulgar-fraction glyph where one exists.
///
/// Takes the exact values: this used to take `i64`s that every caller filled
/// with `to_i64().unwrap_or(0/1)`, so `1/21!` printed as `1/1` and
/// `10^30/7` as `0/7`.
fn unicode_frac(num: &Integer, den: &Integer) -> String {
    let small = num.to_i64().zip(den.to_i64());
    match small.unwrap_or((0, 0)) {
        (1, 2) => "½".into(),
        (1, 3) => "⅓".into(),
        (2, 3) => "⅔".into(),
        (1, 4) => "¼".into(),
        (3, 4) => "¾".into(),
        (1, 5) => "⅕".into(),
        (2, 5) => "⅖".into(),
        (3, 5) => "⅗".into(),
        (4, 5) => "⅘".into(),
        (1, 6) => "⅙".into(),
        (5, 6) => "⅚".into(),
        (1, 7) => "⅐".into(),
        (1, 8) => "⅛".into(),
        (3, 8) => "⅜".into(),
        (5, 8) => "⅝".into(),
        (7, 8) => "⅞".into(),
        (1, 9) => "⅑".into(),
        (1, 10) => "⅒".into(),
        _ => format!("{num}/{den}"),
    }
}

/// The numeric coefficient of a product, split from its other factors.
///
/// Returns `(sign, |numerator|, denominator, others)` with the coefficient in
/// lowest terms.  The product is accumulated in `rug` — it used to be two
/// `i64`s filled by `to_i64().unwrap_or(1)` and multiplied with a wrapping
/// `*=`, so `10^30·x` printed as `x`, `x/2^64` as `x`, and `-2^63·x` as
/// `--9223372036854775808·x` (negating `i64::MIN` is `i64::MIN`).
fn split_coefficient(args: &[ExprId], pool: &ExprPool) -> (i32, Integer, Integer, Vec<ExprId>) {
    let mut coeff = Rational::from(1);
    let mut others: Vec<ExprId> = Vec::new();
    for &child in args {
        pool.with(child, |data| match data {
            ExprData::Integer(n) => coeff *= &n.0,
            ExprData::Rational(r) => coeff *= &r.0,
            _ => others.push(child),
        });
    }
    let sign = if coeff < 0 { -1 } else { 1 };
    let (numer, denom) = coeff.into_numer_denom();
    (sign, numer.abs(), denom, others)
}

/// `|n|` for a negative power exponent `n` repeated `mult` times, or `None`
/// when the exponent is not a negative integer.
fn negative_exponent_abs(exp: ExprId, mult: i64, pool: &ExprPool) -> Option<Integer> {
    match pool.get(exp) {
        ExprData::Integer(n) if n.0 < 0 => Some(Integer::from(-&n.0) * mult),
        _ => None,
    }
}

// ---------------------------------------------------------------------------
// LaTeX renderer
// ---------------------------------------------------------------------------

fn latex_frac(num: &str, den: &str) -> String {
    format!(r"\frac{{{num}}}{{{den}}}")
}

/// `base^exp`, braced unless the exponent is a single character.
fn latex_sup(base_tex: &str, exp_tex: &str) -> String {
    if exp_tex.chars().count() == 1 {
        format!("{base_tex}^{exp_tex}")
    } else {
        format!("{base_tex}^{{{exp_tex}}}")
    }
}

/// A float literal, with scientific notation typeset rather than copied.
///
/// `rug::Float` prints `0.25` as `2.5e-1`.  Emitted verbatim into math mode
/// that reads as *e minus 1* — a subtraction against a variable called `e` —
/// so the exponent has to become an actual power of ten.  The result is a
/// product, hence [`PREC_MUL`] rather than an atom's precedence.
fn latex_float(s: &str) -> (String, i32) {
    match s.split_once(['e', 'E']) {
        Some((mantissa, exponent)) if !exponent.is_empty() => {
            let exponent = exponent.strip_prefix('+').unwrap_or(exponent);
            (
                format!(r"{mantissa} \times 10^{{{exponent}}}"),
                PREC_MUL.min(literal_prec(mantissa)),
            )
        }
        _ => (s.to_string(), literal_prec(s)),
    }
}

/// Render one factor of a product.
///
/// [`latex_wrap`] at [`PREC_MUL`] is not enough on its own: a factor that
/// renders with a leading `-` (a negative `Float`, a directly interned nested
/// `Mul`) is juxtaposed against its left neighbour as `x -1.5`, which sets —
/// and re-reads — as the *subtraction* `x − 1.5`.
fn latex_factor(id: ExprId, pool: &ExprPool) -> String {
    let (s, prec) = latex_r(id, pool);
    if prec < PREC_MUL || s.starts_with('-') {
        format!(r"\left({s}\right)")
    } else {
        s
    }
}

/// Join the factors of a product.
///
/// LaTeX multiplication is juxtaposition, so a factor that *begins with a
/// digit* fuses with whatever precedes it: `2 \cdot 3^n` written as `2 3^n`
/// sets as `23^n`, and `1.5 \cdot 2.5` as `1.52.5`.  An explicit `\cdot` is
/// the standard separator in exactly that position.
fn latex_join_factors(parts: &[String]) -> String {
    let mut out = String::new();
    for (i, part) in parts.iter().enumerate() {
        if i > 0 {
            if part.starts_with(|c: char| c.is_ascii_digit() || c == '.') {
                out.push_str(r" \cdot ");
            } else {
                out.push(' ');
            }
        }
        out.push_str(part);
    }
    out
}

/// A user symbol whose name collides with a kernel constant (`pi`, …; see
/// [`crate::kernel::USER_SYMBOL_MARKER`]) prints its plain name — *not* the
/// constant's glyph, so `π` and a variable called `pi` stay distinguishable.
fn marked_or(name: &str, render: fn(&str) -> String) -> String {
    match name.strip_suffix(crate::kernel::USER_SYMBOL_MARKER) {
        Some(plain) => plain.to_string(),
        None => render(name),
    }
}

fn latex_symbol(name: &str) -> String {
    // Exact Greek name: "alpha" -> "\alpha"
    if let Some(g) = greek_latex(name) {
        return g.to_string();
    }
    // Explicit underscore subscript: "u_0" -> "{u}_{0}", "alpha_1" -> "{\alpha}_{1}"
    if let Some((base, sub)) = name.split_once('_') {
        let base_tex = greek_latex(base)
            .map(str::to_string)
            .unwrap_or_else(|| base.to_string());
        return format!("{{{base_tex}}}_{{{sub}}}");
    }
    // Implicit subscript: trailing digits on a pure-letter base.
    // "u0" -> "{u}_{0}", "x12" -> "{x}_{12}", "alpha1" -> "{\alpha}_{1}"
    if let Some(i) = name.find(|c: char| c.is_ascii_digit()).filter(|&i| {
        i > 0
            && name[..i].chars().all(|c| c.is_ascii_alphabetic())
            && name[i..].chars().all(|c| c.is_ascii_digit())
    }) {
        let base = &name[..i];
        let sub = &name[i..];
        let base_tex = greek_latex(base)
            .map(str::to_string)
            .unwrap_or_else(|| base.to_string());
        return format!("{{{base_tex}}}_{{{sub}}}");
    }
    name.to_string()
}

fn latex_wrap(id: ExprId, pool: &ExprPool, req_prec: i32) -> String {
    let (s, prec) = latex_r(id, pool);
    if prec < req_prec {
        format!(r"\left({s}\right)")
    } else {
        s
    }
}

/// Returns `(sign, abs_latex)` for a term that might be negated.
fn latex_signed(id: ExprId, pool: &ExprPool) -> (i32, String) {
    pool.with(id, |data| match data {
        // Rendered from the `rug` value: `to_i64().unwrap_or(0)` printed
        // `x + 10^20` as `x + 0`.
        ExprData::Integer(n) => {
            if n.0 < 0 {
                (-1, n.0.as_abs().to_string())
            } else {
                (1, n.0.to_string())
            }
        }
        ExprData::Rational(r) => {
            let num = r.0.numer();
            let den = r.0.denom();
            let s = match rational_as_integer(r) {
                Some(n) => n.trim_start_matches('-').to_string(),
                None => latex_frac(num.to_string().trim_start_matches('-'), &den.to_string()),
            };
            if *num < 0 {
                (-1, s)
            } else {
                (1, s)
            }
        }
        ExprData::Mul(args) => latex_signed_mul(args, pool),
        _ => {
            let (s, _) = latex_r(id, pool);
            // A negative float is a subtraction in a sum, like every other
            // negative literal: `x + -1.5` becomes `x - 1.5`.
            match s.strip_prefix('-') {
                Some(rest) if matches!(data, ExprData::Float(_)) => (-1, rest.to_string()),
                _ => (1, s),
            }
        }
    })
}

fn latex_signed_mul(args: &[ExprId], pool: &ExprPool) -> (i32, String) {
    let (sign, numer_i, denom_i, others) = split_coefficient(args, pool);

    let mut num_parts: Vec<String> = Vec::new();
    let mut den_parts: Vec<String> = Vec::new();

    for (child, mult) in collapse_runs(&others) {
        let pushed = pool.with(child, |data| {
            if let ExprData::Pow { base, exp } = data {
                if let Some(exp_abs) = negative_exponent_abs(*exp, mult, pool) {
                    if exp_abs == 1 {
                        // `\frac{}{}` groups its denominator already, so the
                        // factor only has to be safe against its siblings.
                        den_parts.push(latex_factor(*base, pool));
                    } else {
                        let base_tex = latex_wrap(*base, pool, PREC_POW + 1);
                        den_parts.push(latex_sup(&base_tex, &exp_abs.to_string()));
                    }
                    return true;
                }
            }
            false
        });
        if !pushed {
            if mult > 1 {
                let base_tex = latex_wrap(child, pool, PREC_POW + 1);
                num_parts.push(latex_sup(&base_tex, &mult.to_string()));
            } else {
                num_parts.push(latex_factor(child, pool));
            }
        }
    }

    if numer_i != 1 || denom_i != 1 {
        let coeff = if denom_i != 1 {
            latex_frac(&numer_i.to_string(), &denom_i.to_string())
        } else {
            numer_i.to_string()
        };
        num_parts.insert(0, coeff);
    }

    if num_parts.is_empty() && den_parts.is_empty() {
        return (sign, "1".into());
    }

    if !den_parts.is_empty() {
        let num_str = if num_parts.is_empty() {
            "1".into()
        } else {
            latex_join_factors(&num_parts)
        };
        let den_str = latex_join_factors(&den_parts);
        return (sign, latex_frac(&num_str, &den_str));
    }

    (sign, latex_join_factors(&num_parts))
}

fn latex_add(args: &[ExprId], pool: &ExprPool) -> String {
    let mut parts: Vec<String> = Vec::new();
    for &child in args {
        let (sign, tex) = latex_signed(child, pool);
        if parts.is_empty() {
            if sign < 0 {
                parts.push(format!("-{tex}"));
            } else {
                parts.push(tex);
            }
        } else if sign < 0 {
            parts.push(format!(" - {tex}"));
        } else {
            parts.push(format!(" + {tex}"));
        }
    }
    parts.concat()
}

fn latex_pow(base: ExprId, exp: ExprId, pool: &ExprPool) -> String {
    // x^(1/n) → nth-root
    if let ExprData::Rational(r) = pool.get(exp) {
        let (num, den) = (r.0.numer(), r.0.denom());
        if *num == 1 && *den >= 2 {
            // The radical is delimited by its own braces, so the radicand needs
            // no parentheses of its own.
            let (base_tex, _) = latex_r(base, pool);
            return if *den == 2 {
                format!(r"\sqrt{{{base_tex}}}")
            } else {
                format!(r"\sqrt[{den}]{{{base_tex}}}")
            };
        }
    }
    // x^(-1) → 1/x
    if let ExprData::Integer(n) = pool.get(exp) {
        if n.0 == -1 {
            let base_tex = latex_factor(base, pool);
            return latex_frac("1", &base_tex);
        }
    }
    let base_tex = latex_wrap(base, pool, PREC_POW + 1);
    let (exp_tex, _) = latex_r(exp, pool);
    latex_sup(&base_tex, &exp_tex)
}

fn latex_func(name: &str, args: &[ExprId], pool: &ExprPool) -> String {
    // The PDE layer's heads (`crate::pde::sum`): Σ_{k=lo}^{hi} body and xᵢ.
    if name == crate::pde::sum::SUM && args.len() == 4 {
        let (body, _) = latex_r(args[0], pool);
        let (k, _) = latex_r(args[1], pool);
        let (lo, _) = latex_r(args[2], pool);
        let (hi, _) = latex_r(args[3], pool);
        return format!(r"\sum_{{{k}={lo}}}^{{{hi}}} \left({body}\right)");
    }
    if name == crate::pde::many_body::PRODUCT && args.len() == 4 {
        let (body, _) = latex_r(args[0], pool);
        let (k, _) = latex_r(args[1], pool);
        let (lo, _) = latex_r(args[2], pool);
        let (hi, _) = latex_r(args[3], pool);
        return format!(r"\prod_{{{k}={lo}}}^{{{hi}}} \left({body}\right)");
    }
    if name == crate::pde::sum::INDEXED && args.len() == 3 {
        let (b, _) = latex_r(args[0], pool);
        let (i, _) = latex_r(args[1], pool);
        let (c, _) = latex_r(args[2], pool);
        return format!("{b}_{{{i},{c}}}");
    }
    if name == crate::pde::sum::INDEXED && args.len() == 2 {
        let (b, _) = latex_r(args[0], pool);
        let (i, _) = latex_r(args[1], pool);
        return format!("{b}_{{{i}}}");
    }
    if name == crate::pde::sum::KRONECKER_DELTA && args.len() == 2 {
        let (i, _) = latex_r(args[0], pool);
        let (j, _) = latex_r(args[1], pool);
        return format!(r"\delta_{{{i} {j}}}");
    }
    if name == crate::poly::root_of::ROOT_OF {
        if let Some((coeffs, k)) = crate::poly::root_of::parts_from_args(args, pool) {
            let p = crate::poly::root_of::poly_text(&coeffs, |j| format!("x^{{{j}}}"));
            return format!(
                r"\operatorname{{RootOf}}\left({}, {k}\right)",
                p.replace('*', " ")
            );
        }
    }
    // A built-in name at the wrong arity (which `ExprPool::try_func` and the
    // parsers refuse, but the unchecked constructors and a pool file do not)
    // is printed as a plain call: the special forms below index positionally.
    if !crate::kernel::func_arity_ok(name, args.len()) {
        return latex_func_generic(name, args, pool);
    }
    match name {
        "abs" => {
            let (inner, _) = latex_r(args[0], pool);
            format!(r"\left|{inner}\right|")
        }
        "floor" => {
            let (inner, _) = latex_r(args[0], pool);
            format!(r"\lfloor {inner} \rfloor")
        }
        "ceil" => {
            let (inner, _) = latex_r(args[0], pool);
            format!(r"\lceil {inner} \rceil")
        }
        "sqrt" => {
            let (inner, _) = latex_r(args[0], pool);
            format!(r"\sqrt{{{inner}}}")
        }
        "exp" => {
            let (inner, _) = latex_r(args[0], pool);
            latex_sup("e", &inner)
        }
        // Elliptic integrals (parameter convention m = k²).  We mirror the
        // classical typeset notation: K(m), E(m), F(φ|m), E(φ|m), Π(n;φ|m).
        "EllipticK" => {
            let (m, _) = latex_r(args[0], pool);
            format!(r"K\!\left({m}\right)")
        }
        "EllipticE" if args.len() == 1 => {
            let (m, _) = latex_r(args[0], pool);
            format!(r"E\!\left({m}\right)")
        }
        "EllipticE" => {
            let (phi, _) = latex_r(args[0], pool);
            let (m, _) = latex_r(args[1], pool);
            format!(r"E\!\left({phi}\,\middle|\,{m}\right)")
        }
        "EllipticF" => {
            let (phi, _) = latex_r(args[0], pool);
            let (m, _) = latex_r(args[1], pool);
            format!(r"F\!\left({phi}\,\middle|\,{m}\right)")
        }
        "EllipticPi" => {
            let (n, _) = latex_r(args[0], pool);
            let (phi, _) = latex_r(args[1], pool);
            let (m, _) = latex_r(args[2], pool);
            format!(r"\Pi\!\left({n};{phi}\,\middle|\,{m}\right)")
        }
        "JacobiSN" | "JacobiCN" | "JacobiDN" | "JacobiAmplitude" if args.len() == 2 => {
            let op = match name {
                "JacobiSN" => r"\operatorname{sn}",
                "JacobiCN" => r"\operatorname{cn}",
                "JacobiDN" => r"\operatorname{dn}",
                _ => r"\operatorname{am}",
            };
            let (u, _) = latex_r(args[0], pool);
            let (m, _) = latex_r(args[1], pool);
            format!(r"{op}\!\left({u}\,\middle|\,{m}\right)")
        }
        "WeierstrassP" | "WeierstrassPPrime" if args.len() == 3 => {
            let op = if name == "WeierstrassP" {
                r"\wp"
            } else {
                r"\wp'"
            };
            let (z, _) = latex_r(args[0], pool);
            let (g2, _) = latex_r(args[1], pool);
            let (g3, _) = latex_r(args[2], pool);
            format!(r"{op}\!\left({z};\,{g2},\,{g3}\right)")
        }
        // Orthogonal polynomials, Bessel, Airy, zeta and polylogarithm
        // (G11a/b, F24): the textbook sub- and superscripted notation.
        "legendre_p" => latex_indexed("P", &[args[0]], &[], args[1], pool),
        "assoc_legendre_p" => latex_indexed("P", &[args[0]], &[args[1]], args[2], pool),
        "hermite_h" => latex_indexed("H", &[args[0]], &[], args[1], pool),
        "hermite_he" => latex_indexed(r"\mathit{He}", &[args[0]], &[], args[1], pool),
        "laguerre_l" => latex_indexed("L", &[args[0]], &[], args[1], pool),
        "assoc_laguerre_l" => latex_indexed("L", &[args[0]], &[args[1]], args[2], pool),
        "chebyshev_t" => latex_indexed("T", &[args[0]], &[], args[1], pool),
        "chebyshev_u" => latex_indexed("U", &[args[0]], &[], args[1], pool),
        "gegenbauer_c" => latex_indexed("C", &[args[0]], &[args[1]], args[2], pool),
        "jacobi_p" => latex_indexed("P", &[args[0]], &[args[1], args[2]], args[3], pool),
        "bessel_j" => latex_indexed("J", &[args[0]], &[], args[1], pool),
        "bessel_y" => latex_indexed("Y", &[args[0]], &[], args[1], pool),
        "bessel_i" => latex_indexed("I", &[args[0]], &[], args[1], pool),
        "bessel_k" => latex_indexed("K", &[args[0]], &[], args[1], pool),
        "spherical_jn" => latex_indexed("j", &[args[0]], &[], args[1], pool),
        "spherical_yn" => latex_indexed("y", &[args[0]], &[], args[1], pool),
        "hankel1" => latex_hankel(1, args[0], args[1], pool),
        "hankel2" => latex_hankel(2, args[0], args[1], pool),
        "airy_ai" => latex_call(r"\operatorname{Ai}", args, pool),
        "airy_bi" => latex_call(r"\operatorname{Bi}", args, pool),
        "airy_ai_prime" => latex_call(r"\operatorname{Ai}'", args, pool),
        "airy_bi_prime" => latex_call(r"\operatorname{Bi}'", args, pool),
        "zeta" | "hurwitz_zeta" => latex_call(r"\zeta", args, pool),
        "zeta_prime" => latex_call(r"\zeta'", args, pool),
        "zeta_deriv" => {
            let (n, _) = latex_r(args[0], pool);
            let (s, _) = latex_r(args[1], pool);
            format!(r"\zeta^{{({n})}}\!\left({s}\right)")
        }
        "loggamma" => latex_call(r"\log\Gamma", args, pool),
        "polylog" => {
            let (s, _) = latex_r(args[0], pool);
            let (z, _) = latex_r(args[1], pool);
            format!(r"\operatorname{{Li}}_{{{s}}}\!\left({z}\right)")
        }
        // G11c: ψ⁽ⁿ⁾(x) and ₚFq(a; b; z).
        "polygamma" => {
            let (n, _) = latex_r(args[0], pool);
            let (x, _) = latex_r(args[1], pool);
            format!(r"\psi^{{({n})}}\!\left({x}\right)")
        }
        "hyper" => match crate::specfun::hyper::parts(args, pool) {
            Some((a, b, z)) => {
                let show = |v: &[ExprId]| {
                    v.iter()
                        .map(|&e| latex_r(e, pool).0)
                        .collect::<Vec<_>>()
                        .join(", ")
                };
                format!(
                    r"{{}}_{{{}}}F_{{{}}}\!\left({}; {}; {}\right)",
                    a.len(),
                    b.len(),
                    show(&a),
                    show(&b),
                    latex_r(z, pool).0
                )
            }
            None => latex_func_generic(name, args, pool),
        },
        _ => latex_func_generic(name, args, pool),
    }
}

/// `symbol_{subs}^{(sups)}(x)`: the subscripted/superscripted family notation
/// (`P_{n}^{(\alpha,\beta)}\!\left(x\right)`). A single superscript that is
/// the order `m` of an associated function is parenthesised like the others;
/// `P_n^{m}` is conventionally written `P_n^{m}` for Legendre, so the caller
/// passes it through `sups` and this helper brackets only a parameter list.
fn latex_indexed(
    symbol: &str,
    subs: &[ExprId],
    sups: &[ExprId],
    x: ExprId,
    pool: &ExprPool,
) -> String {
    let join = |v: &[ExprId]| {
        v.iter()
            .map(|&e| latex_r(e, pool).0)
            .collect::<Vec<_>>()
            .join(",")
    };
    let sub = join(subs);
    let (x_tex, _) = latex_r(x, pool);
    if sups.is_empty() {
        format!(r"{symbol}_{{{sub}}}\!\left({x_tex}\right)")
    } else if symbol == "P" && sups.len() == 1 {
        // Associated Legendre `P_n^{m}` — the order is not parenthesised.
        format!(
            r"{symbol}_{{{sub}}}^{{{}}}\!\left({x_tex}\right)",
            join(sups)
        )
    } else {
        format!(
            r"{symbol}_{{{sub}}}^{{({})}}\!\left({x_tex}\right)",
            join(sups)
        )
    }
}

/// `H^{(kind)}_{ν}(x)`.
fn latex_hankel(kind: u8, nu: ExprId, x: ExprId, pool: &ExprPool) -> String {
    let (nu, _) = latex_r(nu, pool);
    let (x, _) = latex_r(x, pool);
    format!(r"H^{{({kind})}}_{{{nu}}}\!\left({x}\right)")
}

/// `\symbol\!\left(a, b, …\right)` for an already-typeset operator.
fn latex_call(symbol: &str, args: &[ExprId], pool: &ExprPool) -> String {
    let rendered: Vec<String> = args.iter().map(|&a| latex_r(a, pool).0).collect();
    format!(r"{symbol}\!\left({}\right)", rendered.join(", "))
}

/// `name(a, b, …)` with the operator name typeset, and nothing positional.
fn latex_func_generic(name: &str, args: &[ExprId], pool: &ExprPool) -> String {
    let fn_latex = latex_func_name(name);
    let rendered: Vec<String> = args.iter().map(|&a| latex_r(a, pool).0).collect();
    format!(r"{fn_latex}\!\left({}\right)", rendered.join(", "))
}

/// Precedence of a rendered function application.
///
/// A call is an atom — `\sin\!\left(x\right)` carries its own delimiters — with
/// one exception per renderer: a form that ends in an *open* superscript or
/// starts with a prefix operator does not, and appending `^2` to it silently
/// re-scopes the exponent.  In LaTeX that is `exp`, printed `e^{u}`: written as
/// a power base it produces `e^{u}^2`, which is not only ambiguous but the hard
/// TeX error "Double superscript".  In Unicode it is `exp` *and* `sqrt`, since
/// `√u` has no closing delimiter and `√u²` reads as `√(u²)`.
fn latex_func_prec(name: &str) -> i32 {
    match name {
        "exp" => PREC_POW,
        _ => PREC_ATOM,
    }
}

fn unicode_func_prec(name: &str) -> i32 {
    match name {
        "exp" | "sqrt" => PREC_POW,
        _ => PREC_ATOM,
    }
}

fn latex_func_name(name: &str) -> String {
    match name {
        "sin" => r"\sin".into(),
        "cos" => r"\cos".into(),
        "tan" => r"\tan".into(),
        "sinh" => r"\sinh".into(),
        "cosh" => r"\cosh".into(),
        "tanh" => r"\tanh".into(),
        "asin" => r"\arcsin".into(),
        "acos" => r"\arccos".into(),
        "atan" => r"\arctan".into(),
        "asinh" => r"\operatorname{arsinh}".into(),
        "acosh" => r"\operatorname{arcosh}".into(),
        "atanh" => r"\operatorname{artanh}".into(),
        "log" => r"\ln".into(),
        "sign" => r"\operatorname{sign}".into(),
        "round" => r"\operatorname{round}".into(),
        "erf" => r"\operatorname{erf}".into(),
        "erfc" => r"\operatorname{erfc}".into(),
        "gamma" => r"\Gamma".into(),
        "digamma" => r"\psi".into(),
        "lambert_w" => r"W".into(),
        "lambert_wm1" => r"W_{-1}".into(),
        "bessel_j0" => r"J_0".into(),
        "bessel_j1" => r"J_1".into(),
        // Exponential-integral family. `\operatorname` (not `\mathrm`)
        // because these are function names, and upright either way; the
        // fallback arm below would produce the same text, but pinning them
        // here keeps them from drifting if the fallback changes.
        "Ei" => r"\operatorname{Ei}".into(),
        "li" => r"\operatorname{li}".into(),
        "Si" => r"\operatorname{Si}".into(),
        "Ci" => r"\operatorname{Ci}".into(),
        "Shi" => r"\operatorname{Shi}".into(),
        "Chi" => r"\operatorname{Chi}".into(),
        // 3.10.0.
        // 3.10.0.  `S`/`C` are the DLMF §7.2(iii) names for the *normalised*
        // (π/2) Fresnel integrals, `ψ₁` is trigamma, and `Li₂` is the
        // principal-branch dilogarithm.
        "fresnels" => r"S".into(),
        "fresnelc" => r"C".into(),
        "trigamma" => r"\psi_1".into(),
        "dilog" => r"\operatorname{Li}_2".into(),
        // F11: DLMF 5.12 / 8.2 notation.
        "beta" => r"\mathrm{B}".into(),
        "uppergamma" => r"\Gamma".into(),
        "lowergamma" => r"\gamma".into(),
        // `\operatorname{}` typesets its argument in math mode, where a bare
        // `_` is a subscript: `\operatorname{my_func}` renders as `my_func`
        // with a subscripted `f`, and a second underscore is the hard error
        // "Double subscript" that stops a document compiling.
        other => format!(r"\operatorname{{{}}}", other.replace('_', r"\_")),
    }
}

/// Precedence of a rendered predicate, and the precedence its operands have to
/// clear.  `¬` and the quantifiers take the *whole* proposition to their right,
/// so their operand requirement is one above everything a connective produces.
fn predicate_prec(kind: &PredicateKind) -> i32 {
    match kind {
        PredicateKind::True | PredicateKind::False => PREC_ATOM,
        PredicateKind::Not => PREC_NOT,
        PredicateKind::And => PREC_AND,
        PredicateKind::Or => PREC_OR,
        _ => PREC_CMP,
    }
}

fn latex_predicate(kind: &PredicateKind, args: &[ExprId], pool: &ExprPool) -> String {
    match kind {
        PredicateKind::True => r"\top".into(),
        PredicateKind::False => r"\bot".into(),
        PredicateKind::Not if args.len() == 1 => {
            let inner = latex_wrap(args[0], pool, PREC_NOT + 1);
            format!(r"\lnot {inner}")
        }
        _ => {
            let op = match kind {
                PredicateKind::Lt => "<",
                PredicateKind::Le => r"\le",
                PredicateKind::Gt => ">",
                PredicateKind::Ge => r"\ge",
                PredicateKind::Eq => "=",
                PredicateKind::Ne => r"\ne",
                PredicateKind::And => r"\land",
                PredicateKind::Or => r"\lor",
                // Only a malformed `Not` (not one argument) reaches here.
                _ => r"\lnot",
            };
            // `∧`/`∨` are associative, so a same-kind operand needs no
            // parentheses; anything that binds *looser* does.
            let req = predicate_prec(kind);
            let rendered: Vec<String> = args.iter().map(|&a| latex_wrap(a, pool, req)).collect();
            rendered.join(&format!(" {op} "))
        }
    }
}

fn latex_piecewise(branches: &[(ExprId, ExprId)], default: ExprId, pool: &ExprPool) -> String {
    let mut rows: Vec<String> = Vec::new();
    for &(cond, val) in branches {
        let (val_tex, _) = latex_r(val, pool);
        let (cond_tex, _) = latex_r(cond, pool);
        rows.push(format!(r"{val_tex} & \text{{if }} {cond_tex}"));
    }
    let (def_tex, _) = latex_r(default, pool);
    rows.push(format!(r"{def_tex} & \text{{otherwise}}"));
    format!(r"\begin{{cases}} {} \end{{cases}}", rows.join(r" \\ "))
}

fn latex_r(id: ExprId, pool: &ExprPool) -> (String, i32) {
    if let Some(v) = derivative_view(id, pool) {
        return latex_derivative(&v, pool);
    }
    pool.with(id, |data| match data {
        ExprData::Symbol { name, .. } => (marked_or(name, latex_symbol), PREC_ATOM),
        ExprData::Integer(n) => (n.0.to_string(), literal_prec(&n.0.to_string())),
        ExprData::Rational(r) => {
            let num = r.0.numer();
            let den = r.0.denom();
            if let Some(n) = rational_as_integer(r) {
                let prec = literal_prec(&n);
                return (n, prec);
            }
            let s = latex_frac(num.to_string().trim_start_matches('-'), &den.to_string());
            // A fraction is a quotient, not an atom: it needs parentheses under
            // `^` just like any other product/quotient does.
            if *num < 0 {
                (format!("-{s}"), PREC_MUL)
            } else {
                (s, PREC_MUL)
            }
        }
        ExprData::Float(f) => latex_float(&f.to_string()),
        ExprData::Add(args) => (latex_add(args, pool), PREC_ADD),
        ExprData::Mul(args) => {
            let (sign, tex) = latex_signed_mul(args, pool);
            let s = if sign < 0 { format!("-{tex}") } else { tex };
            (s, PREC_MUL)
        }
        ExprData::Pow { base, exp } => (latex_pow(*base, *exp, pool), PREC_POW),
        ExprData::Func { name, args } => (latex_func(name, args, pool), latex_func_prec(name)),
        ExprData::Piecewise { branches, default } => {
            (latex_piecewise(branches, *default, pool), PREC_ATOM)
        }
        ExprData::Predicate { kind, args } => {
            (latex_predicate(kind, args, pool), predicate_prec(kind))
        }
        ExprData::Forall { var, body } => {
            let (v, _) = latex_r(*var, pool);
            let (b, _) = latex_r(*body, pool);
            (format!(r"\forall {v} \, . \, {b}"), PREC_QUANT)
        }
        ExprData::Exists { var, body } => {
            let (v, _) = latex_r(*var, pool);
            let (b, _) = latex_r(*body, pool);
            (format!(r"\exists {v} \, . \, {b}"), PREC_QUANT)
        }
        ExprData::BigO(arg) => {
            let (a, _) = latex_r(*arg, pool);
            (format!(r"\mathcal{{O}}\!\left({a}\right)"), PREC_ATOM)
        }
        ExprData::RootSum { poly, var, body } => {
            let (p, _) = latex_r(*poly, pool);
            let (v, _) = latex_r(*var, pool);
            let b = latex_wrap(*body, pool, PREC_BIGOP_BODY);
            (format!(r"\sum_{{{v} \, : \, {p} = 0}} {b}"), PREC_BIGOP)
        }
    })
}

// ---------------------------------------------------------------------------
// Unicode renderer
// ---------------------------------------------------------------------------

fn unicode_symbol(name: &str) -> String {
    if let Some(g) = greek_unicode(name) {
        return g.to_string();
    }
    name.to_string()
}

fn unicode_wrap(id: ExprId, pool: &ExprPool, req_prec: i32) -> String {
    let (s, prec) = unicode_r(id, pool);
    if prec < req_prec {
        format!("({s})")
    } else {
        s
    }
}

/// `base^exp` in Unicode superscripts where the exponent allows it.
fn unicode_sup(base_tex: &str, exp: &str) -> String {
    match to_superscript(exp) {
        Some(s) => format!("{base_tex}{s}"),
        None => format!("{base_tex}^({exp})"),
    }
}

/// One factor of a product.  See [`latex_factor`]: a factor rendering with a
/// leading `-` reads as a subtraction when it follows the `·`-free path, and
/// `x·-1.5` is at best unpleasant.
fn unicode_factor(id: ExprId, pool: &ExprPool) -> String {
    let (s, prec) = unicode_r(id, pool);
    if prec < PREC_MUL || s.starts_with('-') {
        format!("({s})")
    } else {
        s
    }
}

fn unicode_signed(id: ExprId, pool: &ExprPool) -> (i32, String) {
    pool.with(id, |data| match data {
        ExprData::Integer(n) => {
            if n.0 < 0 {
                (-1, n.0.as_abs().to_string())
            } else {
                (1, n.0.to_string())
            }
        }
        ExprData::Rational(r) => {
            let (num, den) = (r.0.numer(), r.0.denom());
            let abs = num.as_abs();
            let s = match rational_as_integer(r) {
                Some(_) => abs.to_string(),
                None => unicode_frac(&abs, den),
            };
            if *num < 0 {
                (-1, s)
            } else {
                (1, s)
            }
        }
        ExprData::Mul(args) => unicode_signed_mul(args, pool),
        _ => {
            let (s, _) = unicode_r(id, pool);
            match s.strip_prefix('-') {
                Some(rest) if matches!(data, ExprData::Float(_)) => (-1, rest.to_string()),
                _ => (1, s),
            }
        }
    })
}

fn unicode_signed_mul(args: &[ExprId], pool: &ExprPool) -> (i32, String) {
    let (sign, numer_i, denom_i, others) = split_coefficient(args, pool);

    let mut num_parts: Vec<String> = Vec::new();
    let mut den_parts: Vec<String> = Vec::new();

    for (child, mult) in collapse_runs(&others) {
        let pushed = pool.with(child, |data| {
            if let ExprData::Pow { base, exp } = data {
                if let Some(exp_abs) = negative_exponent_abs(*exp, mult, pool) {
                    let base_tex = unicode_wrap(*base, pool, PREC_POW + 1);
                    // `x^-1` is `1/x`, not `1/x¹`: the exponent has already
                    // been spent by moving the factor into the denominator.
                    den_parts.push(if exp_abs == 1 {
                        base_tex
                    } else {
                        unicode_sup(&base_tex, &exp_abs.to_string())
                    });
                    return true;
                }
            }
            false
        });
        if !pushed {
            if mult > 1 {
                let base_tex = unicode_wrap(child, pool, PREC_POW + 1);
                num_parts.push(unicode_sup(&base_tex, &mult.to_string()));
            } else {
                num_parts.push(unicode_factor(child, pool));
            }
        }
    }

    if numer_i != 1 || denom_i != 1 {
        let coeff = if denom_i != 1 {
            unicode_frac(&numer_i, &denom_i)
        } else {
            numer_i.to_string()
        };
        num_parts.insert(0, coeff);
    }

    if num_parts.is_empty() && den_parts.is_empty() {
        return (sign, "1".into());
    }

    if !den_parts.is_empty() {
        let num_str = if num_parts.is_empty() {
            "1".into()
        } else {
            num_parts.join("·")
        };
        let den_str = den_parts.join("·");
        let s = if den_parts.len() > 1 {
            format!("({num_str})/({den_str})")
        } else {
            format!("{num_str}/{den_str}")
        };
        return (sign, s);
    }

    (sign, num_parts.join("·"))
}

fn unicode_add(args: &[ExprId], pool: &ExprPool) -> String {
    let mut parts: Vec<String> = Vec::new();
    for &child in args {
        let (sign, tex) = unicode_signed(child, pool);
        if parts.is_empty() {
            if sign < 0 {
                parts.push(format!("-{tex}"));
            } else {
                parts.push(tex);
            }
        } else if sign < 0 {
            parts.push(format!(" - {tex}"));
        } else {
            parts.push(format!(" + {tex}"));
        }
    }
    parts.concat()
}

fn unicode_pow(base: ExprId, exp: ExprId, pool: &ExprPool) -> String {
    if let ExprData::Rational(r) = pool.get(exp) {
        let (num, den) = (r.0.numer(), r.0.denom());
        // `den >= 2` guards the radical branch: `x^(1/1)` is `x`, and the
        // fallback below printed it as the nonsense `¹√x`.  Compared as `rug`
        // values: `to_i64().unwrap_or(1)` read `1/10^20` as `1/1`.
        if *num == 1 && *den >= 2 {
            let base_tex = unicode_wrap(base, pool, PREC_POW + 1);
            return match den.to_u8() {
                Some(2) => format!("√{base_tex}"),
                Some(3) => format!("∛{base_tex}"),
                Some(4) => format!("∜{base_tex}"),
                _ => to_superscript(&den.to_string())
                    .map(|s| format!("{s}√{base_tex}"))
                    .unwrap_or_else(|| format!("{base_tex}^(1/{den})")),
            };
        }
    }
    let base_tex = unicode_wrap(base, pool, PREC_POW + 1);
    if let Some(v) = integral_exponent(exp, pool) {
        if v == 1 {
            return base_tex;
        }
        if let Some(sup) = to_superscript(&v.to_string()) {
            return format!("{base_tex}{sup}");
        }
    }
    let (exp_tex, _) = unicode_r(exp, pool);
    format!("{base_tex}^({exp_tex})")
}

/// The exponent as an exact integer when it is one — an `Integer`, or a
/// `Rational` that reduced to one (`Rational(2, 1)` is a distinct node from
/// `Integer(2)`).
fn integral_exponent(exp: ExprId, pool: &ExprPool) -> Option<Integer> {
    match pool.get(exp) {
        ExprData::Integer(n) => Some(n.0),
        ExprData::Rational(r) if *r.0.denom() == 1 => Some(r.0.numer().clone()),
        _ => None,
    }
}

fn unicode_func(name: &str, args: &[ExprId], pool: &ExprPool) -> String {
    if name == crate::poly::root_of::ROOT_OF {
        if let Some(s) = crate::poly::root_of::display_root_of_args(args, pool, |k| {
            format!("x{}", to_superscript(&k.to_string()).unwrap_or_default())
        }) {
            return s.replace('*', "·");
        }
    }
    // See `latex_func`: a wrong-arity built-in prints as a plain call.
    if !crate::kernel::func_arity_ok(name, args.len()) {
        let rendered: Vec<String> = args.iter().map(|&a| unicode_r(a, pool).0).collect();
        return format!("{name}({})", rendered.join(", "));
    }
    match name {
        "sqrt" => {
            let inner = unicode_wrap(args[0], pool, PREC_POW + 1);
            format!("√{inner}")
        }
        "abs" => {
            let (inner, _) = unicode_r(args[0], pool);
            // `|` is its own mirror, so a nested absolute value gives `||2||`,
            // which no reader can pair up.  Parenthesising the inner one makes
            // the grouping explicit: `|(|2|)|`.
            if inner.contains('|') {
                format!("|({inner})|")
            } else {
                format!("|{inner}|")
            }
        }
        "floor" => {
            let (inner, _) = unicode_r(args[0], pool);
            format!("⌊{inner}⌋")
        }
        "ceil" => {
            let (inner, _) = unicode_r(args[0], pool);
            format!("⌈{inner}⌉")
        }
        "exp" => {
            let (inner, _) = unicode_r(args[0], pool);
            if let Some(sup) = to_superscript(&inner) {
                format!("e{sup}")
            } else {
                format!("e^({inner})")
            }
        }
        _ => {
            let fn_name = match name {
                "gamma" => "Γ",
                "digamma" => "ψ",
                "trigamma" => "ψ₁",
                "bessel_j0" => "J₀",
                "bessel_j1" => "J₁",
                "lambert_w" => "W",
                "lambert_wm1" => "W₋₁",
                // Exponential-integral family: the ASCII spelling *is* the
                // conventional Unicode one (DLMF renders `Ei`, `li`, `Si`,
                // `Ci`, `Shi`, `Chi` upright), so these are pinned identities
                // rather than translations. `Chi` in particular must not
                // become `\u{3a7}` — it is a function, not the Greek letter.
                "Ei" => "Ei",
                "li" => "li",
                "Si" => "Si",
                "Ci" => "Ci",
                "Shi" => "Shi",
                "Chi" => "Chi",
                // DLMF §7.2(iii) names for the normalised (π/2) Fresnel
                // integrals, and the principal-branch dilogarithm.
                "fresnels" => "S",
                "fresnelc" => "C",
                "dilog" => "Li₂",
                "beta" => "B",
                "uppergamma" => "Γ",
                "lowergamma" => "γ",
                "asin" => "arcsin",
                "acos" => "arccos",
                "atan" => "arctan",
                "log" => "ln",
                other => other,
            };
            let rendered: Vec<String> = args.iter().map(|&a| unicode_r(a, pool).0).collect();
            format!("{fn_name}({})", rendered.join(", "))
        }
    }
}

fn unicode_predicate(kind: &PredicateKind, args: &[ExprId], pool: &ExprPool) -> String {
    match kind {
        PredicateKind::True => "⊤".into(),
        PredicateKind::False => "⊥".into(),
        PredicateKind::Not if args.len() == 1 => {
            let inner = unicode_wrap(args[0], pool, PREC_NOT + 1);
            format!("¬{inner}")
        }
        _ => {
            let op = match kind {
                PredicateKind::Lt => "<",
                PredicateKind::Le => "≤",
                PredicateKind::Gt => ">",
                PredicateKind::Ge => "≥",
                PredicateKind::Eq => "=",
                PredicateKind::Ne => "≠",
                PredicateKind::And => "∧",
                PredicateKind::Or => "∨",
                // Only a malformed `Not` (not one argument) reaches here.
                _ => "¬",
            };
            let req = predicate_prec(kind);
            let rendered: Vec<String> = args.iter().map(|&a| unicode_wrap(a, pool, req)).collect();
            rendered.join(&format!(" {op} "))
        }
    }
}

fn unicode_piecewise(branches: &[(ExprId, ExprId)], default: ExprId, pool: &ExprPool) -> String {
    let mut rows: Vec<String> = Vec::new();
    for &(cond, val) in branches {
        let (val_tex, _) = unicode_r(val, pool);
        let (cond_tex, _) = unicode_r(cond, pool);
        rows.push(format!("{val_tex}  if {cond_tex}"));
    }
    let (def_tex, _) = unicode_r(default, pool);
    rows.push(format!("{def_tex}  otherwise"));
    // The closing brace is what makes this an atom.  Without it the block ends
    // in the default branch, so `p^2` rendered as `… 2·x  otherwise²` — the
    // exponent on the last branch rather than on the piecewise.  The LaTeX side
    // has always been self-delimiting (`\end{cases}`); this is the Unicode
    // equivalent.
    format!("{{ {} }}", rows.join("\n  "))
}

fn unicode_r(id: ExprId, pool: &ExprPool) -> (String, i32) {
    if let Some(v) = derivative_view(id, pool) {
        return unicode_derivative(&v, pool);
    }
    pool.with(id, |data| match data {
        ExprData::Symbol { name, .. } => (marked_or(name, unicode_symbol), PREC_ATOM),
        ExprData::Integer(n) => (n.0.to_string(), literal_prec(&n.0.to_string())),
        ExprData::Rational(r) => {
            let (num, den) = (r.0.numer(), r.0.denom());
            let abs = num.as_abs();
            let s = match rational_as_integer(r) {
                Some(_) => abs.to_string(),
                None => unicode_frac(&abs, den),
            };
            // `unicode_frac` returns a single vulgar-fraction glyph (`½`) for a
            // handful of values and a `num/den` quotient otherwise; only the
            // former is atomic under `^`.
            let prec = if s.contains('/') { PREC_MUL } else { PREC_ATOM };
            if *num < 0 {
                (format!("-{s}"), prec.min(PREC_NEG))
            } else {
                (s, prec)
            }
        }
        ExprData::Float(f) => {
            let s = f.to_string();
            let prec = float_prec(&s);
            (s, prec)
        }
        ExprData::Add(args) => (unicode_add(args, pool), PREC_ADD),
        ExprData::Mul(args) => {
            let (sign, tex) = unicode_signed_mul(args, pool);
            let s = if sign < 0 { format!("-{tex}") } else { tex };
            (s, PREC_MUL)
        }
        ExprData::Pow { base, exp } => (unicode_pow(*base, *exp, pool), PREC_POW),
        ExprData::Func { name, args } => (unicode_func(name, args, pool), unicode_func_prec(name)),
        ExprData::Piecewise { branches, default } => {
            (unicode_piecewise(branches, *default, pool), PREC_ATOM)
        }
        ExprData::Predicate { kind, args } => {
            (unicode_predicate(kind, args, pool), predicate_prec(kind))
        }
        ExprData::Forall { var, body } => {
            let (v, _) = unicode_r(*var, pool);
            let (b, _) = unicode_r(*body, pool);
            (format!("∀{v}.{b}"), PREC_QUANT)
        }
        ExprData::Exists { var, body } => {
            let (v, _) = unicode_r(*var, pool);
            let (b, _) = unicode_r(*body, pool);
            (format!("∃{v}.{b}"), PREC_QUANT)
        }
        ExprData::BigO(arg) => {
            let (a, _) = unicode_r(*arg, pool);
            (format!("O({a})"), PREC_ATOM)
        }
        ExprData::RootSum { poly, var, body } => {
            let (p, _) = unicode_r(*poly, pool);
            let (v, _) = unicode_r(*var, pool);
            let b = unicode_wrap(*body, pool, PREC_BIGOP_BODY);
            (format!("∑_{{{v}:{p}=0}} {b}"), PREC_BIGOP)
        }
    })
}

// ---------------------------------------------------------------------------
// Unit tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernel::Domain;

    /// A negative power base must be parenthesised in every exported form:
    /// `-1^n` means `-(1^n)` in LaTeX and in every parser that reads these
    /// strings back, so `(-1)^n` is the only round-trippable rendering.
    #[test]
    fn negative_pow_base_is_parenthesised() {
        let p = ExprPool::new();
        let n = p.symbol("n", Domain::Real);
        let pow_m1 = p.pow(p.integer(-1_i32), n);
        assert_eq!(render_latex(pow_m1, &p), r"\left(-1\right)^n");
        assert_eq!(render_unicode(pow_m1, &p), "(-1)^(n)");

        let pow_m2 = p.pow(p.integer(-2_i32), n);
        assert_eq!(render_latex(pow_m2, &p), r"\left(-2\right)^n");
        assert_eq!(render_unicode(pow_m2, &p), "(-2)^(n)");

        let pow_mhalf = p.pow(p.rational(-1, 2), n);
        assert_eq!(render_latex(pow_mhalf, &p), r"\left(-\frac{1}{2}\right)^n");
        assert_eq!(render_unicode(pow_mhalf, &p), "(-½)^(n)");
    }

    /// A fractional base is a quotient, not an atom, so it needs parentheses
    /// too — except where the Unicode renderer has a single glyph for it.
    #[test]
    fn fractional_pow_base_is_parenthesised() {
        let p = ExprPool::new();
        let n = p.symbol("n", Domain::Real);
        let pow_half = p.pow(p.rational(1, 2), n);
        assert_eq!(render_latex(pow_half, &p), r"\left(\frac{1}{2}\right)^n");
        assert_eq!(render_unicode(pow_half, &p), "½^(n)");

        let pow_3_7 = p.pow(p.rational(3, 7), n);
        assert_eq!(render_latex(pow_3_7, &p), r"\left(\frac{3}{7}\right)^n");
        assert_eq!(render_unicode(pow_3_7, &p), "(3/7)^(n)");
    }

    /// The negative base survives being embedded in a product — this is the
    /// `b(n) = -16 * (-2)^n` inhomogeneity shape that surfaced the bug.
    #[test]
    fn negative_pow_base_inside_product() {
        let p = ExprPool::new();
        let n = p.symbol("n", Domain::Real);
        let prod = p.mul(vec![p.integer(-16_i32), p.pow(p.integer(-2_i32), n)]);
        assert_eq!(render_latex(prod, &p), r"-16 \left(-2\right)^n");
        assert_eq!(render_unicode(prod, &p), "-16·(-2)^(n)");
    }

    /// Non-negative atoms stay bare — the fix must not add noise everywhere.
    #[test]
    fn positive_pow_base_is_bare() {
        let p = ExprPool::new();
        let n = p.symbol("n", Domain::Real);
        let x = p.symbol("x", Domain::Real);
        let pow_2 = p.pow(p.integer(2_i32), n);
        assert_eq!(render_latex(pow_2, &p), "2^n");
        assert_eq!(render_unicode(pow_2, &p), "2^(n)");
        let pow_x = p.pow(x, p.integer(2_i32));
        assert_eq!(render_latex(pow_x, &p), "x^2");
        assert_eq!(render_unicode(pow_x, &p), "x²");
    }

    /// A negative coefficient in a product is still printed bare (`-2 x`):
    /// unary minus binds tighter than `*`, so parentheses are unnecessary.
    #[test]
    fn negative_coefficient_in_product_stays_bare() {
        let p = ExprPool::new();
        let x = p.symbol("x", Domain::Real);
        let prod = p.mul(vec![p.integer(-2_i32), x]);
        assert_eq!(render_latex(prod, &p), "-2 x");
        assert_eq!(render_unicode(prod, &p), "-2·x");
    }

    /// `Mul([x, x])` is `x²`.  Printed as `x x` it sets as `xx`, because LaTeX
    /// math mode discards white space — the power stops being visible.
    #[test]
    fn a_repeated_factor_prints_as_a_power() {
        let p = ExprPool::new();
        let x = p.symbol("x", Domain::Real);
        let y = p.symbol("y", Domain::Real);
        assert_eq!(render_latex(p.mul(vec![x, x]), &p), "x^2");
        assert_eq!(render_unicode(p.mul(vec![x, x]), &p), "x²");
        assert_eq!(render_latex(p.mul(vec![x, x, x]), &p), "x^3");
        assert_eq!(render_latex(p.mul(vec![x, x, y]), &p), "x^2 y");
        // Distinct factors stay a juxtaposed product.
        assert_eq!(render_latex(p.mul(vec![x, y]), &p), "x y");
        // A repeated function application too.
        let s = p.func("sin", vec![x]);
        assert_eq!(
            render_latex(p.mul(vec![s, s]), &p),
            r"\sin\!\left(x\right)^2"
        );
    }

    /// Only *consecutive* equal factors are merged, so a non-commutative
    /// product — which `ExprPool::mul` does not sort — is never reordered.
    #[test]
    fn run_collapsing_does_not_reorder_a_product() {
        assert_eq!(
            collapse_runs(&[ExprId(1), ExprId(2), ExprId(1)]),
            vec![(ExprId(1), 1), (ExprId(2), 1), (ExprId(1), 1)]
        );
        assert_eq!(
            collapse_runs(&[ExprId(1), ExprId(1), ExprId(2)]),
            vec![(ExprId(1), 2), (ExprId(2), 1)]
        );
    }

    /// A factor that begins with a digit fuses with the one before it: `2 3^n`
    /// sets as `23^n`.  `\cdot` is the standard separator in that position.
    #[test]
    fn a_numeral_before_a_numeral_gets_a_cdot() {
        let p = ExprPool::new();
        let x = p.symbol("x", Domain::Real);
        let n = p.symbol("n", Domain::Real);
        let two_three_n = p.mul(vec![p.integer(2_i32), p.pow(p.integer(3_i32), n)]);
        assert_eq!(render_latex(two_three_n, &p), r"2 \cdot 3^n");
        // A coefficient before a *symbol* is unambiguous and stays bare.
        assert_eq!(render_latex(p.mul(vec![p.integer(2_i32), x]), &p), "2 x");
    }

    /// A factor whose rendering starts with `-` is read as a subtraction:
    /// `x -1.5` is `x − 1.5`, a different expression.
    #[test]
    fn a_negative_float_factor_is_parenthesised() {
        let p = ExprPool::new();
        let x = p.symbol("x", Domain::Real);
        let prod = p.mul(vec![x, p.float(-1.5_f64, 53)]);
        assert!(
            render_latex(prod, &p).contains(r"\left(-1.5"),
            "{}",
            render_latex(prod, &p)
        );
        assert!(render_unicode(prod, &p).contains("(-1.5"));
    }

    /// `rug::Float` prints `0.25` as `2.5e-1`; in math mode that reads as
    /// `2.5·e − 1`.  LaTeX gets a real power of ten.
    #[test]
    fn a_float_in_exponent_notation_is_typeset_as_a_power_of_ten() {
        let p = ExprPool::new();
        let quarter = p.float(0.25_f64, 53);
        assert_eq!(
            render_latex(quarter, &p),
            r"2.5000000000000000 \times 10^{-1}"
        );
        // It is a product, so it is parenthesised where a product would be.
        let n = p.symbol("n", Domain::Real);
        assert_eq!(
            render_latex(p.pow(quarter, n), &p),
            r"\left(2.5000000000000000 \times 10^{-1}\right)^n"
        );
        // Unicode keeps the machine-readable spelling, but it is not an atom:
        // `√2.5e-1` would read as `(√2.5e) − 1`.
        assert_eq!(
            render_unicode(p.pow(quarter, n), &p),
            "(2.5000000000000000e-1)^(n)"
        );
    }

    /// `x^-1` is `1/x`, not `1/x¹`: moving the factor into the denominator is
    /// what spends the exponent.
    #[test]
    fn a_reciprocal_factor_carries_no_exponent_of_one() {
        let p = ExprPool::new();
        let x = p.symbol("x", Domain::Real);
        let one = p.integer(1_i32);
        let denom = p.add(vec![one, x]);
        let recip = p.mul(vec![one, p.pow(denom, p.integer(-1_i32))]);
        assert_eq!(render_unicode(recip, &p), "1/(x + 1)");
        assert_eq!(render_latex(recip, &p), r"\frac{1}{\left(x + 1\right)}");
        // A genuine exponent survives.
        let squared = p.mul(vec![one, p.pow(denom, p.integer(-2_i32))]);
        assert_eq!(render_unicode(squared, &p), "1/(x + 1)²");
    }

    /// `∧` binds tighter than `∨`, so `(a ∨ b) ∧ c` needs the group and
    /// `a ∨ (b ∧ c)` does not.  Printed at one level, the first re-reads as the
    /// second — a different proposition.
    #[test]
    fn connective_precedence_is_parenthesised() {
        let p = ExprPool::new();
        let x = p.symbol("x", Domain::Real);
        let a = p.predicate(PredicateKind::Lt, vec![x, p.integer(0_i32)]);
        let b = p.predicate(PredicateKind::Gt, vec![x, p.integer(1_i32)]);
        let c = p.predicate(PredicateKind::Eq, vec![x, p.integer(2_i32)]);
        let or_in_and = p.predicate(
            PredicateKind::And,
            vec![p.predicate(PredicateKind::Or, vec![a, b]), c],
        );
        assert_eq!(
            render_latex(or_in_and, &p),
            r"\left(x < 0 \lor x > 1\right) \land x = 2"
        );
        assert_eq!(render_unicode(or_in_and, &p), "(x < 0 ∨ x > 1) ∧ x = 2");

        let and_in_or = p.predicate(
            PredicateKind::Or,
            vec![a, p.predicate(PredicateKind::And, vec![b, c])],
        );
        assert_eq!(render_latex(and_in_or, &p), r"x < 0 \lor x > 1 \land x = 2");

        // `¬` takes one operand, not the rest of the line.
        let not_and = p.predicate(
            PredicateKind::Not,
            vec![p.predicate(PredicateKind::And, vec![a, b])],
        );
        assert_eq!(
            render_latex(not_and, &p),
            r"\lnot \left(x < 0 \land x > 1\right)"
        );
        assert_eq!(render_unicode(not_and, &p), "¬(x < 0 ∧ x > 1)");
    }

    /// A quantifier scopes over everything to its right, so it has to be
    /// grouped when it is an operand of a connective.
    #[test]
    fn a_quantifier_inside_a_connective_is_parenthesised() {
        let p = ExprPool::new();
        let x = p.symbol("x", Domain::Real);
        let a = p.predicate(PredicateKind::Lt, vec![x, p.integer(0_i32)]);
        let b = p.predicate(PredicateKind::Gt, vec![x, p.integer(1_i32)]);
        let quantified = p.forall(x, a);
        let conj = p.predicate(PredicateKind::And, vec![quantified, b]);
        assert_eq!(
            render_latex(conj, &p),
            r"\left(\forall x \, . \, x < 0\right) \land x > 1"
        );
        assert_eq!(render_unicode(conj, &p), "(∀x.x < 0) ∧ x > 1");
    }

    /// `exp` prints as `e^{u}` and `sqrt` as `√u`; neither closes, so as a
    /// power base both have to be grouped.  `e^{x}^2` is also the hard TeX
    /// error "Double superscript".
    #[test]
    fn an_open_ended_function_rendering_is_grouped_as_a_power_base() {
        let p = ExprPool::new();
        let x = p.symbol("x", Domain::Real);
        let two = p.integer(2_i32);
        let e = p.func("exp", vec![x]);
        assert_eq!(render_latex(p.pow(e, two), &p), r"\left(e^x\right)^2");
        assert_eq!(render_unicode(p.pow(e, two), &p), "(e^(x))²");
        let r = p.func("sqrt", vec![x]);
        assert_eq!(render_unicode(p.pow(r, two), &p), "(√x)²");
        // A delimited rendering still needs no group.
        let s = p.func("sin", vec![x]);
        assert_eq!(render_latex(p.pow(s, two), &p), r"\sin\!\left(x\right)^2");
    }

    /// A bare `_` inside `\operatorname{}` is a subscript, and two of them are
    /// the error "Double subscript".  A symbol's subscript is left alone.
    #[test]
    fn an_unregistered_head_escapes_its_underscores() {
        let p = ExprPool::new();
        let x = p.symbol("x", Domain::Real);
        assert_eq!(
            render_latex(p.func("my_func", vec![x]), &p),
            r"\operatorname{my\_func}\!\left(x\right)"
        );
        assert_eq!(render_latex(p.symbol("u_0", Domain::Real), &p), "{u}_{0}");
    }

    /// `4/2` used to intern as `Rational(2, 1)`, a node distinct from
    /// `Integer(2)` (it is now `Integer(2)` itself).  It is an integer on the
    /// page, and `x^(1/1)` reached the Unicode `ⁿ√` branch and printed the
    /// nonsense `¹√x`.
    #[test]
    fn a_rational_with_denominator_one_prints_as_an_integer() {
        let p = ExprPool::new();
        let x = p.symbol("x", Domain::Real);
        let two_over_one = p.rational(4, 2);
        assert_eq!(render_latex(two_over_one, &p), "2");
        assert_eq!(render_unicode(two_over_one, &p), "2");
        assert_eq!(render_latex(p.pow(x, p.rational(1, 1)), &p), "x^1");
        assert_eq!(render_unicode(p.pow(x, p.rational(1, 1)), &p), "x");
    }

    /// A `RootSum` under a power must bracket the operator, not the body.
    ///
    /// `Σ_{c : c²−2=0} c·ln(x+c)` squared printed
    /// `\sum_{c : c^2 - 2 = 0} c \ln\!\left(x + c\right)^2`, which is character
    /// for character the rendering of `Σ_{c : c²−2=0} c·ln(x+c)²`.  Two
    /// different numbers — at `x = 3` they are `2.096…` and `2.817…` — with one
    /// printed form between them.
    #[test]
    fn a_root_sum_under_a_power_brackets_the_operator() {
        let p = ExprPool::new();
        let x = p.symbol("x", Domain::Real);
        let c = p.symbol("c", Domain::Real);
        let poly = p.add(vec![p.pow(c, p.integer(2_i32)), p.integer(-2_i32)]);
        let log = p.func("log", vec![p.add(vec![x, c])]);
        let body = p.mul(vec![c, log]);

        let squared_sum = p.pow(p.root_sum(poly, c, body), p.integer(2_i32));
        let sum_of_squares = p.root_sum(poly, c, p.mul(vec![c, p.pow(log, p.integer(2_i32))]));

        assert_ne!(
            render_latex(squared_sum, &p),
            render_latex(sum_of_squares, &p)
        );
        assert_ne!(
            render_unicode(squared_sum, &p),
            render_unicode(sum_of_squares, &p)
        );
        assert!(render_latex(squared_sum, &p).starts_with(r"\left(\sum"));
        assert!(render_unicode(squared_sum, &p).starts_with("(∑"));
    }

    /// A `RootSum` body that binds looser than a product is bracketed, or
    /// `Σ_c (c + 1)` prints as `Σ_c c + 1` and reads as `(Σ_c c) + 1`.
    #[test]
    fn a_root_sum_brackets_a_body_that_binds_looser_than_a_product() {
        let p = ExprPool::new();
        let c = p.symbol("c", Domain::Real);
        let poly = p.add(vec![p.pow(c, p.integer(2_i32)), p.integer(-2_i32)]);

        let add_body = p.root_sum(poly, c, p.add(vec![c, p.integer(1_i32)]));
        assert_eq!(
            render_latex(add_body, &p),
            r"\sum_{c \, : \, c^2 - 2 = 0} \left(c + 1\right)"
        );
        assert_eq!(render_unicode(add_body, &p), "∑_{c:c² - 2=0} (c + 1)");

        // A product needs nothing; over-bracketing would be its own defect.
        let mul_body = p.root_sum(poly, c, p.mul(vec![c, p.integer(3_i32)]));
        assert_eq!(render_unicode(mul_body, &p), "∑_{c:c² - 2=0} 3·c");
    }

    /// A `RootSum` inside a product is bracketed: `x · Σ_c c` must not print as
    /// `Σ_c c x`, which reads as `Σ_c (c·x)`.
    #[test]
    fn a_root_sum_inside_a_product_is_bracketed() {
        let p = ExprPool::new();
        let x = p.symbol("x", Domain::Real);
        let c = p.symbol("c", Domain::Real);
        let poly = p.add(vec![p.pow(c, p.integer(2_i32)), p.integer(-2_i32)]);
        let rs = p.root_sum(poly, c, c);
        let tex = render_latex(p.mul(vec![rs, x]), &p);
        assert!(tex.contains(r"\left(\sum"), "{tex}");
        assert!(tex.contains(r"\right)"), "{tex}");
    }

    /// The Unicode piecewise block is self-delimiting.
    ///
    /// Without the closing brace the block ended in its default branch, so a
    /// power landed on that branch: `p²` printed `{ x + 1  if x < 0\n  2·x
    /// otherwise²`, i.e. the square of the *default value* rather than of the
    /// piecewise.  `\end{cases}` has always closed the LaTeX one.
    #[test]
    fn a_unicode_piecewise_closes_its_brace() {
        let p = ExprPool::new();
        let x = p.symbol("x", Domain::Real);
        let cond = p.predicate(PredicateKind::Lt, vec![x, p.integer(0_i32)]);
        let pw = p.piecewise(
            vec![(cond, p.add(vec![x, p.integer(1_i32)]))],
            p.mul(vec![p.integer(2_i32), x]),
        );
        let block = render_unicode(pw, &p);
        assert!(block.starts_with("{ "), "{block}");
        assert!(block.ends_with(" }"), "{block}");
        // The exponent now attaches to the closed block, not to `2·x`.
        let squared = render_unicode(p.pow(pw, p.integer(2_i32)), &p);
        assert!(squared.ends_with(" }²"), "{squared}");
    }

    /// `|` is its own mirror, so `||x||` has no unique reading.
    #[test]
    fn a_nested_absolute_value_is_grouped() {
        let p = ExprPool::new();
        let x = p.symbol("x", Domain::Real);
        let inner = p.func("abs", vec![x]);
        assert_eq!(render_unicode(inner, &p), "|x|");
        assert_eq!(render_unicode(p.func("abs", vec![inner]), &p), "|(|x|)|");
    }

    fn pow10(e: u32) -> Integer {
        use rug::ops::Pow;
        Integer::from(10).pow(e)
    }

    /// Audit A2: numbers past `i64` were read with `to_i64().unwrap_or(0/1)`.
    #[test]
    fn integers_past_i64_are_printed_exactly() {
        let p = ExprPool::new();
        let x = p.symbol("x", Domain::Real);
        let e20 = pow10(20).to_string();
        let sum = p.add(vec![x, p.integer(pow10(20))]);
        assert_eq!(render_latex(sum, &p), format!("x + {e20}"));
        assert_eq!(render_unicode(sum, &p), format!("x + {e20}"));
        let diff = p.add(vec![x, p.integer(-pow10(20))]);
        assert_eq!(render_latex(diff, &p), format!("x - {e20}"));
        assert_eq!(render_unicode(diff, &p), format!("x - {e20}"));

        let e30 = pow10(30).to_string();
        let prod = p.mul(vec![p.integer(pow10(30)), x]);
        assert_eq!(render_latex(prod, &p), format!("{e30} x"));
        assert_eq!(render_unicode(prod, &p), format!("{e30}·x"));
    }

    #[test]
    fn i64_min_coefficient_has_one_minus_sign() {
        let p = ExprPool::new();
        let x = p.symbol("x", Domain::Real);
        let prod = p.mul(vec![p.integer(i64::MIN), x]);
        assert_eq!(render_latex(prod, &p), "-9223372036854775808 x");
        assert_eq!(render_unicode(prod, &p), "-9223372036854775808·x");
        let sum = p.add(vec![x, p.integer(i64::MIN)]);
        assert_eq!(render_unicode(sum, &p), "x - 9223372036854775808");
        assert_eq!(render_latex(sum, &p), "x - 9223372036854775808");
    }

    #[test]
    fn rationals_past_i64_are_printed_exactly() {
        use rug::Complete;
        let p = ExprPool::new();
        let x = p.symbol("x", Domain::Real);
        let f21 = Integer::factorial(21).complete();
        let r = p.rational(1, f21.clone());
        assert_eq!(render_unicode(r, &p), format!("1/{f21}"));
        assert_eq!(render_latex(r, &p), format!("\\frac{{1}}{{{f21}}}"));
        let r = p.rational(pow10(30), 7);
        assert_eq!(render_unicode(r, &p), format!("{}/7", pow10(30)));
        assert_eq!(render_latex(r, &p), format!("\\frac{{{}}}{{7}}", pow10(30)));
        let r = p.rational(-pow10(30), 7);
        assert_eq!(render_unicode(r, &p), format!("-{}/7", pow10(30)));
        // As a coefficient, and as a term of a sum.
        let two64 = Integer::from(1u128 << 64);
        let over = p.mul(vec![p.rational(1, two64.clone()), x]);
        assert_eq!(render_unicode(over, &p), format!("1/{two64}·x"));
        assert_eq!(render_latex(over, &p), format!("\\frac{{1}}{{{two64}}} x"));
        let term = p.add(vec![x, p.rational(-1, f21.clone())]);
        assert_eq!(render_unicode(term, &p), format!("x - 1/{f21}"));
    }

    #[test]
    fn exponents_past_i64_are_printed_exactly() {
        let p = ExprPool::new();
        let x = p.symbol("x", Domain::Real);
        let e20 = pow10(20);
        // A radical index past `i64`: was `x^(1/1)`.
        let root = p.pow(x, p.rational(1, e20.clone()));
        assert_eq!(
            render_unicode(root, &p),
            format!("{}√x", to_superscript(&e20.to_string()).unwrap())
        );
        assert_eq!(render_latex(root, &p), format!("\\sqrt[{e20}]{{x}}"));
        // A negative exponent past `i64` goes to the denominator exactly.
        let inv = p.mul(vec![p.integer(3), p.pow(x, p.integer(-e20.clone()))]);
        assert_eq!(render_latex(inv, &p), format!("\\frac{{3}}{{x^{{{e20}}}}}"));
        assert_eq!(
            render_unicode(inv, &p),
            format!("3/x{}", to_superscript(&e20.to_string()).unwrap())
        );
        let big = p.pow(x, p.integer(e20.clone()));
        assert_eq!(render_latex(big, &p), format!("x^{{{e20}}}"));
    }
}
