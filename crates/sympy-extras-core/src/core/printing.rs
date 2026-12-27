//! Port of `sympy_extras/core/printing.py` for the classes of the Rust
//! core: [`sstr`], the string form in SymPy's notation (`str(e)`), and the
//! printing order of the terms of a sum, [`ordered_terms`], which is also
//! the order of the arguments in the sort key of a sum; the orders of the
//! printers ([`PrintOrder`], [`printed_terms`], [`printed_factors`],
//! [`sstr_ordered`]); the tree as constructor calls, [`srepr`].

use std::cmp::Ordering;

use crate::numbers::*;

use super::assumptions::{is_number, Predicate};
use super::basic::{Basic, Head};
use super::evalf::{numeric_value, parts};
use super::expr::{as_base_exp, as_coeff_mul, factors_of, is_false, is_rational_value, is_true};
use super::mul::{mul, neg};
use super::power::pow;
use super::sorting::{ordered, sort_key, SortKey};
use crate::error::{value_error, PolyResult};

pub const PREC_ADD: i32 = 40;
pub const PREC_MUL: i32 = 50;
pub const PREC_POW: i32 = 60;
pub const PREC_ATOM: i32 = 1000;
pub const PREC_XOR: i32 = 10;
pub const PREC_IMPLIES: i32 = 10;
pub const PREC_OR: i32 = 20;
pub const PREC_AND: i32 = 30;
pub const PREC_RELATIONAL: i32 = 35;
pub const PREC_FUNC: i32 = 70;
pub const PREC_NOT: i32 = 100;
/// The arguments of `|`, `^` and `&` are parenthesized below these.
pub const PREC_OR_ARGS: i32 = 36;
pub const PREC_XOR_ARGS: i32 = 37;
pub const PREC_AND_ARGS: i32 = 38;

/// Python's `NumberSymbol`: the named constants.
pub(crate) fn is_number_symbol(e: &Basic) -> bool {
    matches!(
        e.head(),
        Head::Pi | Head::Exp1 | Head::EulerGamma | Head::Catalan | Head::GoldenRatio | Head::TribonacciConstant
    )
}

fn is_commutative_maybe(e: &Basic) -> bool {
    !is_false(e, Predicate::commutative)
}

/// Whether the factor is known to commute (SymPy's `args_cnc`: a `Limit`,
/// whose commutativity is unknown, is among the others).
fn commutes(e: &Basic) -> bool {
    is_true(e, Predicate::commutative)
}

/// Whether the expression is printed with a leading minus
/// (`could_extract_minus_sign`).
pub fn could_extract_minus_sign(e: &Basic) -> bool {
    if e.is_add() {
        let negatives: usize = e.args().iter().filter(|a| could_extract_minus_sign(a)).count();
        let positives: usize = e.args().len() - negatives;
        if negatives != positives {
            return negatives > positives;
        }
        return match mul(&[Basic::negative_one(), e.clone()]) {
            Ok(negated) => sort_key(e) < sort_key(&negated),
            Err(_) => false,
        };
    }
    let (c, _) = as_coeff_mul(e);
    is_true(&c, Predicate::extended_negative)
}

/// The precedence of the printed form.
pub fn precedence(e: &Basic) -> i32 {
    match e.head() {
        // (the empty sum is printed as 0)
        Head::Add if e.args().is_empty() => PREC_ATOM,
        Head::Add => PREC_ADD,
        Head::Mul => {
            if could_extract_minus_sign(e) {
                PREC_ADD
            } else {
                PREC_MUL
            }
        }
        Head::Pow => {
            // 1/x and 1/sqrt(x) are printed as quotients: as a base, or in
            // a denominator, they need their parentheses (1/(1/x), (1/x)**2)
            let quotient: bool = e.args()[1].as_rational().is_some_and(|r| {
                crate::numbers::numer(r) == crate::numbers::Int::from(-1)
                    && [crate::numbers::Int::from(1), crate::numbers::Int::from(2)].contains(&crate::numbers::denom(r))
            }) && is_commutative_maybe(&e.args()[0]);
            if quotient {
                PREC_MUL
            } else {
                PREC_POW
            }
        }
        Head::Relational(op) => {
            if matches!(op, super::basic::RelOp::Eq | super::basic::RelOp::Ne) {
                PREC_FUNC
            } else {
                PREC_RELATIONAL
            }
        }
        Head::And => PREC_AND,
        Head::Or => PREC_OR,
        Head::Xor => PREC_XOR,
        Head::Implies | Head::Equivalent => PREC_IMPLIES,
        Head::Not => PREC_NOT,
        Head::Rational { value, .. } => {
            if rat_is_negative(value) {
                PREC_ADD
            } else if denom(value) > Int::ONE {
                PREC_MUL
            } else {
                PREC_ATOM
            }
        }
        Head::Float { value, .. } if rat_is_negative(value) => PREC_ADD,
        Head::NegativeInfinity => PREC_ADD,
        // printed as its expression: x*(sqrt(2) + 2) (sympy/sympy#30844)
        Head::AlgebraicNumber => precedence(&super::algebraic_number::value_or_node(e)),
        _ => PREC_ATOM,
    }
}

/// `(b, n)` with `f == b**n` and `n` an integer (`_decompose_power`).
fn decompose_power(f: &Basic) -> (Basic, Rat) {
    let Ok((b, e)) = as_base_exp(f) else {
        return (f.clone(), Rat::ONE);
    };
    if let Some(x) = e.as_rational() {
        if x.is_int() {
            return (b, x.clone());
        }
        let root: Rat = rat_from_parts(Int::ONE, denom(x));
        return match pow(&b, &Basic::from_rational(root)) {
            Ok(r) => (r, rat_from_int(&numer(x))),
            Err(_) => (f.clone(), Rat::ONE),
        };
    }
    let (c, rest) = as_coeff_mul(&e);
    if let Some(v) = c.as_rational() {
        if *v != Rat::ONE {
            // exp(-2*z/3) is (exp(z/3), -2)
            let root: Basic = Basic::from_rational(rat_from_parts(Int::ONE, denom(v)));
            let exponent = if v.is_int() {
                Ok(rest.clone())
            } else {
                mul(&[root, rest.clone()])
            };
            if let Ok(r) = exponent.and_then(|x| pow(&b, &x)) {
                return (r, rat_from_int(&numer(v)));
            }
            return (f.clone(), Rat::ONE);
        }
    }
    if negative_float(&c) {
        // SymPy's as_coeff_Mul(rational=True) takes the sign of a float: exp(-2.5*z) is (exp(2.5*z), -1)
        if let Ok(r) = crate::core::mul::mul(&[negated_float(&c), rest]).and_then(|m| pow(&b, &m)) {
            return (r, -Rat::ONE);
        }
    }
    (f.clone(), Rat::ONE)
}

/// The factors of the non-numerical part of a term.
fn rest_factors(term: &Basic) -> Vec<Basic> {
    let (_, rest) = as_coeff_mul(term);
    factors_of(&rest)
}

/// The value of a factor without free symbols as a complex float, `None`
/// when it has none (an infinity, `Sum(f(k), (k, 0, 1))`) or does not fit
/// a float (`_numeric_value`, Python's `to_complex`).
fn factor_value(f: &Basic) -> Option<(f64, f64)> {
    let value = numeric_value(f, 53)?;
    let (re, im) = parts(&value);
    let (re, im): (f64, f64) = (re.to_f64().value(), im.to_f64().value());
    if re.is_finite() && im.is_finite() {
        Some((re, im))
    } else {
        None
    }
}

/// `f.is_number` of the class: a sum or a product without free symbols is a
/// number (`ExprWithLimits.is_number`), though not inside another node.
fn counts_as_number(f: &Basic) -> bool {
    if matches!(f.head(), Head::Sum | Head::Product) {
        return f.free_symbols().is_empty();
    }
    is_number(f)
}

/// Whether the factor counts in the numerical coefficient of its term
/// (`_is_numeric`): SymPy's `as_terms` takes the factors without free
/// symbols which have a numerical value; one which has none is a
/// generator (`oo*I`, `zoo**EulerGamma`).
fn is_numeric(f: &Basic) -> bool {
    counts_as_number(f) && factor_value(f).is_some()
}

fn monomial_key(term: &Basic, gens: &[Basic]) -> Vec<Rat> {
    let mut bases: Vec<Basic> = Vec::new();
    let mut exponents: Vec<Rat> = Vec::new();
    for f in rest_factors(term) {
        if matches!(f.head(), Head::ImaginaryUnit) || is_number_symbol(&f) || is_numeric(&f) {
            continue;
        }
        let (b, n) = decompose_power(&f);
        if is_number_symbol(&b) {
            continue;
        }
        match bases.iter().position(|x| *x == b) {
            Some(k) => exponents[k] += n,
            None => {
                bases.push(b);
                exponents.push(n);
            }
        }
    }
    gens.iter()
        .map(|g| match bases.iter().position(|x| x == g) {
            Some(k) => -exponents[k].clone(),
            None => Rat::ZERO,
        })
        .collect()
}

fn generators(term: &Basic) -> Vec<Basic> {
    let mut gens: Vec<Basic> = Vec::new();
    for f in rest_factors(term) {
        if f.is_number_class() || matches!(f.head(), Head::ImaginaryUnit) || is_number_symbol(&f) || is_numeric(&f) {
            continue;
        }
        // SymPy's as_terms: the factors which are not known to commute (a
        // Limit, whose commutativity is unknown) are not generators
        if !is_true(&f, Predicate::commutative) {
            continue;
        }
        let (b, _) = decompose_power(&f);
        if is_number_symbol(&b) {
            continue;
        }
        gens.push(b);
    }
    gens
}

/// Whether the exponent has a negative numerical coefficient.
fn negative_exponent(e: &Basic) -> bool {
    let (c, _) = as_coeff_mul(e);
    c.exact_value().is_some_and(rat_is_negative)
}

/// A negative float (`isinstance(c, Float) and c.as_fraction() < 0`).
fn negative_float(c: &Basic) -> bool {
    c.is_float() && c.exact_value().is_some_and(rat_is_negative)
}

/// The float with the opposite value and the same precision.
fn negated_float(c: &Basic) -> Basic {
    Basic::float(
        &-c.exact_value().expect("a float").clone(),
        c.float_precision().expect("a float"),
    )
}

/// Whether the arguments are as an evaluating function stores them: a
/// number first, then the `compare` order (`_in_compare_order`).
pub fn in_compare_order(args: &[Basic]) -> bool {
    let rest: &[Basic] =
        if !args.is_empty() && (args[0].is_number_class() || matches!(args[0].head(), Head::AccumBounds)) {
            &args[1..]
        } else {
            args
        };
    rest.windows(2).all(|w| w[0].compare_key() <= w[1].compare_key())
}

/// The factors of a product in the printing order (`_printing_order`).
pub(crate) fn printing_order(factors: &[Basic]) -> Vec<Basic> {
    // (SymPy's args_cnc: the factors which are not known to commute, a
    // Limit among them, follow the commutative ones in their order)
    let commutative: Vec<Basic> = factors.iter().filter(|f| commutes(f)).cloned().collect();
    if !in_compare_order(&commutative) {
        return factors.to_vec();
    }
    let mut ordered: Vec<Basic> = commutative;
    ordered.sort_by_cached_key(sort_key);
    ordered.extend(factors.iter().filter(|f| !commutes(f)).cloned());
    ordered
}

/// Among the terms with the same monomial, by the increasing numerical
/// coefficient, the imaginary ones after the others (`_coefficient_rank`).
#[derive(Debug, Clone, PartialEq)]
struct CoefficientRank {
    imaginary: bool,
    imag: f64,
    real: f64,
    imag_again: f64,
}

impl CoefficientRank {
    fn cmp(&self, other: &CoefficientRank) -> Ordering {
        let floats = |a: f64, b: f64| a.partial_cmp(&b).unwrap_or(Ordering::Equal);
        self.imaginary
            .cmp(&other.imaginary)
            .then(floats(self.imag, other.imag))
            .then(floats(self.real, other.real))
            .then(floats(self.imag_again, other.imag_again))
    }
}

fn coefficient_rank(term: &Basic) -> CoefficientRank {
    // the product of the values of the numeric factors, as SymPy's
    // as_terms: a factor without a value is a generator
    let (mut real, mut imag): (f64, f64) = (1.0, 0.0);
    for f in factors_of(term) {
        if counts_as_number(&f) {
            if let Some((a, b)) = factor_value(&f) {
                (real, imag) = (real * a - imag * b, real * b + imag * a);
            }
        }
    }
    CoefficientRank {
        imaginary: imag != 0.0,
        imag,
        real,
        imag_again: imag,
    }
}

/// SymPy's special case of a sum of two terms printed as `1 - x`
/// (`_leads_a_difference`).
fn leads_a_difference(number: &Basic, term: &Basic) -> bool {
    if !(number.is_number_class() || is_number_symbol(number))
        || !is_true(number, Predicate::positive)
        || !is_true(number, Predicate::finite)
    {
        return false;
    }
    let (c, rest) = as_coeff_mul(term);
    if rest.is_mul() {
        return false;
    }
    if c.is_rational_class() {
        return c.as_rational().is_some_and(rat_is_negative);
    }
    // a negative float times a single factor (SymPy: 6.25 - 2.5*x); a float alone is not a product
    negative_float(&c) && !rest.is_number_node()
}

/// The monomial orders of the terms of a printed sum (SymPy's
/// `monomial_key`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MonomialOrder {
    Lex,
    GrLex,
    GrevLex,
    ILex,
    IGrLex,
    IGrevLex,
}

/// The values of the setting `order` of the printers (`PRINT_ORDERS`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PrintOrder {
    /// `None`: the printing order, `'lex'` with the special case `1 - x`
    Printing,
    /// a monomial order, or with `reverse` (`'rev-lex'`, ...) the same key,
    /// decreasing
    Monomial { order: MonomialOrder, reverse: bool },
    /// `'old'`: SymPy's order before 0.7, by the exponent of the last power
    /// of a term, then the compare order
    Old,
    /// `'none'`: the arguments as they are stored
    Stored,
}

impl PrintOrder {
    /// The order of its name, a `ValueError` for another one
    /// (`check_print_order`).
    pub fn parse(order: Option<&str>) -> PolyResult<PrintOrder> {
        let Some(given) = order else {
            return Ok(PrintOrder::Printing);
        };
        match given {
            "old" => return Ok(PrintOrder::Old),
            "none" => return Ok(PrintOrder::Stored),
            _ => {}
        }
        let (name, reverse): (&str, bool) = match given.strip_prefix("rev-") {
            Some(name) => (name, true),
            None => (given, false),
        };
        let order: MonomialOrder = match name {
            "lex" => MonomialOrder::Lex,
            "grlex" => MonomialOrder::GrLex,
            "grevlex" => MonomialOrder::GrevLex,
            "ilex" => MonomialOrder::ILex,
            "igrlex" => MonomialOrder::IGrLex,
            "igrevlex" => MonomialOrder::IGrevLex,
            _ => {
                return Err(value_error(format!(
                    "'order' must be None, 'lex', 'grlex', 'grevlex', 'ilex', 'igrlex', 'igrevlex', one of these \
                     after 'rev-', 'old' or 'none', not {}",
                    python_repr(given)
                )))
            }
        };
        Ok(PrintOrder::Monomial { order, reverse })
    }
}

// PORTED FROM SYMPY: sympy/polys/orderings.py:monomial_key, sympy/core/expr.py:Expr._parse_order (SymPy
// 1.14, BSD license; through sympy_extras/core/printing.py)
/// The key of a monomial under the order, smallest first in the sum:
/// SymPy's `neg(monomial_key(name)(m))`, flattened, for the exponents `m`
/// given negated (`_ordered_monomial`).
fn ordered_monomial(negated: Vec<Rat>, order: MonomialOrder) -> Vec<Rat> {
    let total = |values: &[Rat]| values.iter().fold(Rat::ZERO, |acc, v| acc + v);
    let opposite = |values: &[Rat]| values.iter().map(|v| -v.clone()).collect::<Vec<Rat>>();
    let mut key: Vec<Rat> = Vec::with_capacity(negated.len() + 1);
    match order {
        MonomialOrder::Lex => return negated,
        MonomialOrder::GrLex => {
            key.push(total(&negated));
            key.extend(negated);
        }
        MonomialOrder::GrevLex => {
            key.push(total(&negated));
            key.extend(opposite(&negated).into_iter().rev());
        }
        MonomialOrder::ILex => return opposite(&negated),
        MonomialOrder::IGrLex => {
            let exponents: Vec<Rat> = opposite(&negated);
            key.push(total(&exponents));
            key.extend(exponents);
        }
        MonomialOrder::IGrevLex => {
            key.push(total(&opposite(&negated)));
            key.extend(negated.into_iter().rev());
        }
    }
    key
}

/// The key of a term in a printed sum: its monomial, the factors which are
/// not known to commute, its numerical coefficient, its sort key.
type TermKey = (Vec<Rat>, Vec<SortKey>, CoefficientRank, SortKey);

fn compare_term_keys(a: &TermKey, b: &TermKey) -> Ordering {
    a.0.cmp(&b.0)
        .then_with(|| a.1.cmp(&b.1))
        .then_with(|| a.2.cmp(&b.2))
        .then_with(|| a.3.cmp(&b.3))
}

// PORTED FROM SYMPY: sympy/core/expr.py:Expr.as_ordered_terms (SymPy 1.14, BSD license; through
// sympy_extras/core/printing.py)
/// The terms by the monomial order of their generators, then the factors
/// which do not commute, then the numerical coefficients; in the
/// decreasing order of these keys with `reverse`. With order terms the
/// others are always in decreasing order (a series is printed by
/// increasing powers) and the order terms last (`_monomial_ordered`).
fn monomial_ordered(terms: &[Basic], order: MonomialOrder, reverse: bool) -> Vec<Basic> {
    let mut gens: Vec<Basic> = Vec::new();
    for t in terms {
        for g in generators(t) {
            if !gens.contains(&g) {
                gens.push(g);
            }
        }
    }
    gens.sort_by_cached_key(sort_key);
    let (mut orders, mut plain): (Vec<(TermKey, Basic)>, Vec<(TermKey, Basic)>) = terms
        .iter()
        .map(|t| {
            // (A*B before B*A; a term with such a factor after the ones without)
            let noncommutative: Vec<SortKey> = factors_of(t).iter().filter(|f| !commutes(f)).map(sort_key).collect();
            let monomial: Vec<Rat> = ordered_monomial(monomial_key(t, &gens), order);
            ((monomial, noncommutative, coefficient_rank(t), sort_key(t)), t.clone())
        })
        .partition(|(_, t)| matches!(t.head(), Head::Order));
    orders.sort_by(|(a, _), (b, _)| compare_term_keys(a, b));
    if reverse || !orders.is_empty() {
        // x - x**3/6 + O(x**5)
        plain.sort_by(|(a, _), (b, _)| compare_term_keys(b, a));
    } else {
        plain.sort_by(|(a, _), (b, _)| compare_term_keys(a, b));
    }
    plain.into_iter().chain(orders).map(|(_, t)| t).collect()
}

/// The terms of a sum in the printing order: decreasing degrees in the
/// generators (lexicographically), numbers last (`ordered_terms`).
pub fn ordered_terms(terms: &[Basic]) -> Vec<Basic> {
    if terms.len() == 2 && leads_a_difference(&terms[0], &terms[1]) {
        return terms.to_vec();
    }
    monomial_ordered(terms, MonomialOrder::Lex, false)
}

/// The exponent `p3` with which SymPy's pattern `p1 * p2**p3` (three wilds)
/// matches a term: the exponent of the last of its factors in the order of
/// `ordered`; `0` for the term 1; `None` for a term which is not known to
/// commute (`_old_exponent`).
fn old_exponent(term: &Basic) -> Option<Basic> {
    if !commutes(term) {
        return None;
    }
    if *term == Basic::one() {
        return Some(Basic::zero());
    }
    let last: Basic = ordered(factors_of(term)).pop()?;
    Some(as_base_exp(&last).map_or_else(|_| Basic::one(), |(_, e)| e))
}

// PORTED FROM SYMPY: sympy/printing/printer.py:Printer._compare_pretty (SymPy 1.14, BSD license; through
// sympy_extras/core/printing.py)
/// SymPy's comparison of two terms under the order `'old'`: the order terms
/// last, the rational numbers by value, then by the exponent of a power
/// which the term is a multiple of, then the compare order (`_compare_old`).
fn compare_old(a: &Basic, b: &Basic) -> i32 {
    match (matches!(a.head(), Head::Order), matches!(b.head(), Head::Order)) {
        (true, false) => return 1,
        (false, true) => return -1,
        _ => {}
    }
    if let (Some(x), Some(y)) = (a.as_rational(), b.as_rational()) {
        return match x.cmp(y) {
            Ordering::Less => -1,
            Ordering::Equal => 0,
            Ordering::Greater => 1,
        };
    }
    if let (Some(x), Some(y)) = (old_exponent(a), old_exponent(b)) {
        let c: i32 = x.compare(&y);
        if c != 0 {
            return c;
        }
    }
    a.compare(b)
}

/// The terms sorted by [`compare_old`], which is not transitive when some
/// terms do not commute: Python's sort of a short list written out (the
/// first run, reversed when it is decreasing, then a binary insertion),
/// since the sorts of Rust may panic on such a comparison.
fn sorted_old(terms: &[Basic]) -> Vec<Basic> {
    let mut items: Vec<Basic> = terms.to_vec();
    if items.len() < 2 {
        return items;
    }
    let mut run: usize = 2;
    if compare_old(&items[1], &items[0]) < 0 {
        while run < items.len() && compare_old(&items[run], &items[run - 1]) < 0 {
            run += 1;
        }
        items[..run].reverse();
    } else {
        while run < items.len() && compare_old(&items[run], &items[run - 1]) >= 0 {
            run += 1;
        }
    }
    for start in run..items.len() {
        let pivot: Basic = items.remove(start);
        let (mut left, mut right): (usize, usize) = (0, start);
        while left < right {
            let middle: usize = (left + right) / 2;
            if compare_old(&pivot, &items[middle]) < 0 {
                right = middle;
            } else {
                left = middle + 1;
            }
        }
        items.insert(left, pivot);
    }
    items
}

/// The terms of a sum in the order in which the printers ([`sstr`], the
/// LaTeX and the pretty printer) write them, as SymPy's printers do under
/// their setting `order`: the terms of an unevaluated sum, and all terms
/// under [`PrintOrder::Stored`], as they are given; the terms of an
/// evaluated sum (a number first, then the compare order) in the printing
/// order of [`ordered_terms`], by a monomial order of their generators, by
/// the same keys in decreasing order, or in SymPy's old order
/// (`printed_terms`).
pub fn printed_terms(terms: &[Basic], order: PrintOrder) -> Vec<Basic> {
    if order == PrintOrder::Stored || !in_compare_order(terms) {
        return terms.to_vec();
    }
    match order {
        PrintOrder::Printing => ordered_terms(terms),
        PrintOrder::Old => sorted_old(terms),
        PrintOrder::Monomial { order, reverse } => monomial_ordered(terms, order, reverse),
        PrintOrder::Stored => terms.to_vec(),
    }
}

/// The factors of a product in the order in which the printers write them:
/// the factors of an unevaluated product, and all factors under the orders
/// `'none'` and `'old'`, as they are given; the commutative factors of an
/// evaluated product by the sort key, the others after them
/// (`printed_factors`).
pub fn printed_factors(factors: &[Basic], order: PrintOrder) -> Vec<Basic> {
    if matches!(order, PrintOrder::Stored | PrintOrder::Old) {
        return factors.to_vec();
    }
    printing_order(factors)
}

/// The printer of [`sstr`].
struct StrPrinter {
    /// the order of the terms of the sums
    order: PrintOrder,
}

impl StrPrinter {
    fn doprint(&self, e: &Basic) -> String {
        match e.head() {
            Head::Float { value, prec } => crate::core::float::float_short_str(value, *prec),
            Head::Add => self.print_add(e.args()),
            Head::Mul => self.print_mul(e.args()),
            Head::Pow => self.print_pow(&e.args()[0], &e.args()[1]),
            Head::Function(f) => {
                let shown: Vec<Basic> = crate::functions::special::delta_functions::printed_args(e);
                let args: Vec<String> = shown.iter().map(|a| self.doprint(a)).collect();
                format!("{}({})", f.name(), args.join(", "))
            }
            Head::Undefined(u) => {
                let args: Vec<String> = e.args().iter().map(|a| self.doprint(a)).collect();
                format!("{}({})", u.name, args.join(", "))
            }
            Head::Tuple => {
                let args: Vec<String> = e.args().iter().map(|a| self.doprint(a)).collect();
                if args.len() == 1 {
                    format!("({},)", args[0])
                } else {
                    format!("({})", args.join(", "))
                }
            }
            Head::Dict => super::containers::print(e, &|a: &Basic| self.doprint(a)),
            Head::Lambda => super::lambda::print(e, &|a: &Basic| self.doprint(a)),
            Head::AlgebraicNumber => self.doprint(&super::algebraic_number::value_or_node(e)),
            Head::Derivative => {
                let mut parts: Vec<String> = vec![self.doprint(&e.args()[0])];
                for pair in &e.args()[1..] {
                    let (s, n) = (&pair.args()[0], &pair.args()[1]);
                    if is_rational_value(n, 1) {
                        parts.push(self.doprint(s));
                    } else {
                        parts.push(format!("({}, {})", self.doprint(s), self.doprint(n)));
                    }
                }
                format!("Derivative({})", parts.join(", "))
            }
            _ if crate::sets::sets::is_set(e) || matches!(e.head(), Head::Contains) => {
                crate::sets::sets::print_set(e, &|a: &Basic| self.doprint(a))
            }
            Head::Piecewise => format!(
                "Piecewise({})",
                e.args()
                    .iter()
                    .map(|p| self.doprint(p))
                    .collect::<Vec<String>>()
                    .join(", ")
            ),
            Head::ComplexRootOf(_) => crate::polys::complexrootof::print_root(e, &|a: &Basic| self.doprint(a)),
            Head::ForAll | Head::Exists => {
                crate::assumptions::quantifiers::print_quantifier(e, &|a: &Basic| self.doprint(a))
            }
            Head::Predicate(p) => format!("Q.{}", p.name),
            Head::AppliedPredicate => format!(
                "{}({})",
                self.doprint(&e.args()[0]),
                e.args()[1..]
                    .iter()
                    .map(|a| self.doprint(a))
                    .collect::<Vec<String>>()
                    .join(", ")
            ),
            Head::Hyper | Head::MeijerG => {
                crate::functions::special::hyper::print_hyper(e, &|a: &Basic| self.doprint(a))
            }
            Head::FoxH => crate::functions::special::foxh::print_foxh(e, &|a: &Basic| self.doprint(a)),
            Head::ExprCondPair => format!("({}, {})", self.doprint(&e.args()[0]), self.doprint(&e.args()[1])),
            Head::AccumBounds => format!(
                "AccumBounds({}, {})",
                self.doprint(&e.args()[0]),
                self.doprint(&e.args()[1])
            ),
            Head::BooleanTrue => "True".to_string(),
            Head::BooleanFalse => "False".to_string(),
            // the empty connectives (they printed as an empty string)
            Head::And if e.args().is_empty() => "True".to_string(),
            Head::Or | Head::Xor if e.args().is_empty() => "False".to_string(),
            Head::And | Head::Or | Head::Xor => {
                let (separator, level) = match e.head() {
                    Head::And => (" & ", PREC_AND_ARGS),
                    Head::Or => (" | ", PREC_OR_ARGS),
                    _ => (" ^ ", PREC_XOR_ARGS),
                };
                let parts: Vec<String> = e.args().iter().map(|a| self.parenthesize(a, level, false)).collect();
                parts.join(separator)
            }
            Head::Not => format!("~{}", self.parenthesize(&e.args()[0], PREC_FUNC, false)),
            Head::Implies | Head::Equivalent | Head::Ite => {
                let parts: Vec<String> = e.args().iter().map(|a| self.doprint(a)).collect();
                format!("{}({})", e.class_name(), parts.join(", "))
            }
            Head::Relational(op) => {
                let (lhs, rhs) = (&e.args()[0], &e.args()[1]);
                if matches!(op, super::basic::RelOp::Eq | super::basic::RelOp::Ne) {
                    format!("{}({}, {})", op.class_name(), self.doprint(lhs), self.doprint(rhs))
                } else {
                    format!(
                        "{} {} {}",
                        self.parenthesize(lhs, PREC_RELATIONAL, false),
                        op.symbol(),
                        self.parenthesize(rhs, PREC_RELATIONAL, false)
                    )
                }
            }
            Head::IndexedRoot => {
                let (f, t, k) = crate::polys::cad::indexedroot::shown_parts(e);
                format!("IndexedRoot({}, {}, {})", self.doprint(&f), self.doprint(&t), k)
            }
            Head::Series(_) => crate::series::nodes::print(e, &|a: &Basic| self.doprint(a)),
            Head::RootSum => crate::polys::rootoftools::print(e, &|a: &Basic| self.doprint(a)),
            Head::Order => crate::core::order::print(e, &|a: &Basic| self.doprint(a)),
            Head::Limit => crate::core::limits::print(e, &|a: &Basic| self.doprint(a)),
            Head::Sum | Head::Product => crate::concrete::expr_with_limits::print(e, &|a: &Basic| self.doprint(a)),
            Head::Integral | Head::NonElementaryIntegral => {
                crate::integrals::integral::print(e, &|a: &Basic| self.doprint(a))
            }
            Head::TranscendentalRoot => crate::solvers::isolation::print(e, &|a: &Basic| self.doprint(a)),
            Head::Subs => {
                let (expr, variables, point) = (&e.args()[0], e.args()[1].args(), e.args()[2].args());
                if variables.len() == 1 {
                    format!(
                        "Subs({}, {}, {})",
                        self.doprint(expr),
                        self.doprint(&variables[0]),
                        self.doprint(&point[0])
                    )
                } else {
                    let vs: Vec<String> = variables.iter().map(|v| self.doprint(v)).collect();
                    let ps: Vec<String> = point.iter().map(|p| self.doprint(p)).collect();
                    format!("Subs({}, ({}), ({}))", self.doprint(expr), vs.join(", "), ps.join(", "))
                }
            }
            _ => e.to_string(),
        }
    }

    fn parenthesize(&self, e: &Basic, level: i32, strict: bool) -> String {
        let p: i32 = precedence(e);
        let s: String = self.doprint(e);
        if p < level || (strict && p <= level) {
            format!("({s})")
        } else {
            s
        }
    }

    fn print_add(&self, terms: &[Basic]) -> String {
        if terms.is_empty() {
            return "0".to_string(); // the empty sum (unevaluated Add(); it printed as an empty string)
        }
        let ordered: Vec<Basic> = printed_terms(terms, self.order);
        let mut out: String = String::new();
        for (i, term) in ordered.iter().enumerate() {
            let s: String = self.parenthesize(term, PREC_ADD, false);
            if i == 0 {
                out.push_str(&s);
            } else if let Some(stripped) = s.strip_prefix('-') {
                out.push_str(" - ");
                out.push_str(stripped);
            } else {
                out.push_str(" + ");
                out.push_str(&s);
            }
        }
        out
    }

    fn print_mul(&self, factors: &[Basic]) -> String {
        let factors: Vec<Basic> = printed_factors(factors, self.order);
        let mut sign: &str = "";
        let mut numerator: Vec<String> = Vec::new();
        let mut denominator: Vec<String> = Vec::new();
        // a Mod factor is parenthesized, as SymPy prints 2*(Mod(x, 3)), except in -Mod(x, 3)
        let bare_negation: bool = factors.len() == 2 && is_rational_value(&factors[0], -1);
        for (i, f) in factors.iter().enumerate() {
            if f.is_function(super::basic::Function::Mod) && !bare_negation {
                numerator.push(format!("({})", self.doprint(f)));
                continue;
            }
            if let (Head::Rational { value, .. }, 0) = (f.head(), i) {
                let mut p: Int = numer(value);
                let q: Int = denom(value);
                if is_negative(&p) {
                    sign = "-";
                    p = -p;
                }
                if p != Int::ONE || (q == Int::ONE && factors.len() == 1) {
                    numerator.push(p.to_string());
                }
                if q != Int::ONE {
                    denominator.push(q.to_string());
                }
                continue;
            }
            if i == 0 && negative_float(f) {
                sign = "-";
                numerator.push(self.doprint(&negated_float(f)));
                continue;
            }
            if f.is_pow() && negative_exponent(&f.args()[1]) && is_commutative_maybe(f) {
                let (base, exp) = (&f.args()[0], &f.args()[1]);
                let inverse: Basic = match neg(exp) {
                    Ok(minus) if minus == Basic::one() && minus.is_number_class() => base.clone(),
                    Ok(minus) => Basic::new(Head::Pow, vec![base.clone(), minus]),
                    Err(_) => f.clone(),
                };
                denominator.push(self.parenthesize(&inverse, PREC_MUL, true));
                continue;
            }
            numerator.push(self.parenthesize(f, PREC_MUL, i > 0 && f.is_number_class()));
        }
        if numerator.is_empty() {
            numerator.push("1".to_string());
        }
        let num: String = numerator.join("*");
        if denominator.is_empty() {
            return format!("{sign}{num}");
        }
        let den: String = if denominator.len() == 1 {
            denominator.remove(0)
        } else {
            format!("({})", denominator.join("*"))
        };
        format!("{sign}{num}/{den}")
    }

    fn print_pow(&self, base: &Basic, exp: &Basic) -> String {
        if base.is_function(super::basic::Function::Mod) {
            return format!("({})**{}", self.doprint(base), self.parenthesize(exp, PREC_POW, true));
        }
        if let Head::Rational { value, .. } = exp.head() {
            let (p, q) = (numer(value), denom(value));
            if p == Int::ONE && q == int(2) {
                return format!("sqrt({})", self.doprint(base));
            }
            if p == -Int::ONE && q == int(2) && is_commutative_maybe(base) {
                return format!("1/sqrt({})", self.doprint(base));
            }
            if p == -Int::ONE && q == Int::ONE && is_commutative_maybe(base) {
                return format!("1/{}", self.parenthesize(base, PREC_MUL, true));
            }
        }
        format!(
            "{}**{}",
            self.parenthesize(base, PREC_POW, true),
            self.parenthesize(exp, PREC_POW, true)
        )
    }
}

/// The string form of `e` in SymPy's notation (`str(e)`).
pub fn sstr(e: &Basic) -> String {
    sstr_ordered(e, PrintOrder::Printing)
}

/// The string form of `e`, the terms of its sums in the order `order`
/// (`sstr(e, order)`).
pub fn sstr_ordered(e: &Basic, order: PrintOrder) -> String {
    // a float alone shows its trailing zeros, inside an expression it does not
    if let Head::Float { value, prec } = e.head() {
        return crate::core::float::float_str(value, *prec);
    }
    StrPrinter { order }.doprint(e)
}

/// `repr(text)` of Python: in single quotes, in double quotes when the text
/// has single quotes only, the backslash and the control characters escaped.
fn python_repr(text: &str) -> String {
    let quote: char = if text.contains('\'') && !text.contains('"') {
        '"'
    } else {
        '\''
    };
    let mut out: String = String::from(quote);
    for c in text.chars() {
        match c {
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if c == quote => {
                out.push('\\');
                out.push(c);
            }
            c if (c as u32) < 0x20 || (0x7f..0xa0).contains(&(c as u32)) => {
                out.push_str(&format!("\\x{:02x}", c as u32));
            }
            c => out.push(c),
        }
    }
    out.push(quote);
    out
}

/// `, name=True` for each of the assumptions.
fn assumption_arguments(given: &[(Predicate, bool)]) -> String {
    given
        .iter()
        .map(|(p, v)| format!(", {}={}", p.name(), if *v { "True" } else { "False" }))
        .collect()
}

/// Whether `e` is a float, or a complex number `a + b*I` with one float at
/// least (`_float_precision(e) > 0`).
fn has_float_precision(e: &Basic) -> bool {
    if e.is_float() {
        return true;
    }
    if !e.is_add() {
        return false;
    }
    let mut real: Option<Basic> = None;
    let mut imaginary: Option<Basic> = None;
    for term in e.args() {
        if term.is_number_class() && real.is_none() {
            real = Some(term.clone());
        } else if matches!(term.head(), Head::ImaginaryUnit) && imaginary.is_none() {
            imaginary = Some(Basic::one());
        } else if imaginary.is_none()
            && term.is_mul()
            && term.args().len() == 2
            && term.args()[0].is_number_class()
            && matches!(term.args()[1].head(), Head::ImaginaryUnit)
        {
            imaginary = Some(term.args()[0].clone());
        } else {
            return false;
        }
    }
    match (real, imaginary) {
        (Some(a), Some(b)) => a.is_float() || b.is_float(),
        _ => false,
    }
}

/// Whether the evaluating function returns this node for its arguments:
/// `Sin(x)` is, `Sin(0)` and `Sin(0.5)` are not
/// (`DefinedFunction.is_evaluated`).
fn is_evaluated(f: super::basic::Function, e: &Basic) -> bool {
    if !e.args().iter().all(super::expr::is_expr) {
        return false;
    }
    match crate::functions::apply_function(f, e.args()) {
        Ok(value) => value == *e && (e.args().is_empty() || !e.args().iter().all(has_float_precision)),
        Err(_) => {
            crate::timeout::check_infallible();
            false
        }
    }
}

/// The tree of `e` as constructor calls (`srepr`).
pub fn srepr(e: &Basic) -> String {
    let joined = |args: &[Basic]| args.iter().map(srepr).collect::<Vec<String>>().join(", ");
    match e.head() {
        Head::Wild(w) => {
            // (the exclusions are part of the wild; the predicates cannot be printed)
            if w.exclude.is_empty() {
                format!("Wild({})", python_repr(&w.symbol.name))
            } else {
                format!(
                    "Wild({}, exclude=[{}])",
                    python_repr(&w.symbol.name),
                    joined(&w.exclude)
                )
            }
        }
        Head::WildFunction(w) => format!("WildFunction({})", python_repr(&w.name)),
        Head::Dummy(d, index) => match &d.interval {
            // (with its interval: it was printed as a plain Dummy, which lost the bounds)
            Some((low, high)) => {
                let fraction = |v: &Rat| format!("Fraction({}, {})", numer(v), denom(v));
                format!(
                    "BoundedDummy({}, {}, {}, dummy_index={})",
                    python_repr(&d.name),
                    fraction(low),
                    fraction(high),
                    index
                )
            }
            None => format!(
                "Dummy({}, dummy_index={}{})",
                python_repr(&d.name),
                index,
                assumption_arguments(&d.given)
            ),
        },
        Head::AlgebraicNumber => {
            // (the alias takes part in the equality: without it the printed tree was another number)
            let alias: String = super::algebraic_number::alias(e)
                .map(|a| format!(", alias={}", srepr(a)))
                .unwrap_or_default();
            format!(
                "AlgebraicNumber({}, [{}]{})",
                srepr(super::algebraic_number::root(e)),
                joined(super::algebraic_number::coeffs(e)),
                alias
            )
        }
        Head::Symbol(s) => format!("Symbol({}{})", python_repr(&s.name), assumption_arguments(&s.given)),
        Head::Rational { value, .. } => {
            if value.is_int() {
                format!("Integer({})", numer(value))
            } else {
                format!("Rational({}, {})", numer(value), denom(value))
            }
        }
        Head::Float { value, prec } => format!(
            "Float({}, precision={})",
            python_repr(&crate::core::float::float_repr_str(value, *prec)),
            prec
        ),
        Head::Undefined(u) => {
            // (with the assumptions of the function, as for a Symbol: f real is not f)
            let mut given: Vec<(Predicate, bool)> = u.assumptions.clone();
            given.sort_by_key(|(p, _)| p.name());
            // (and its numbers of arguments: f of two arguments is not f)
            let nargs: String = match u.nargs.as_deref() {
                None => String::new(),
                Some([n]) => format!(", nargs={}", n),
                Some(counts) => {
                    let mut counts: Vec<usize> = counts.to_vec();
                    counts.sort_unstable();
                    let counts: Vec<String> = counts.iter().map(|n| n.to_string()).collect();
                    format!(", nargs=({})", counts.join(", "))
                }
            };
            format!(
                "Function({}{}{})({})",
                python_repr(&u.name),
                nargs,
                assumption_arguments(&given),
                joined(e.args())
            )
        }
        Head::Function(f) => {
            // the evaluating function (SymPy's name) for a node it returns, the
            // class for a node it would evaluate: sin(Symbol('x')), Sin(Integer(0))
            // (Mod is no DefinedFunction: its class)
            let evaluated: bool = *f != super::basic::Function::Mod && is_evaluated(*f, e);
            let head: &str = if evaluated { f.name() } else { f.class_name() };
            format!("{}({})", head, joined(e.args()))
        }
        Head::RootSum => {
            let (f, var, body, t) = crate::polys::rootoftools::parts(e);
            format!(
                "RootSum({}, Lambda(Tuple({}), {}), {})",
                srepr(f),
                srepr(var),
                srepr(body),
                srepr(t)
            )
        }
        _ if e.args().is_empty() => e.to_string(),
        Head::Add if in_compare_order(e.args()) => format!("Add({})", joined(&ordered_terms(e.args()))),
        Head::Mul if in_compare_order(e.args()) => {
            format!("Mul({})", joined(&super::sorting::as_ordered_factors(e)))
        }
        _ => format!("{}({})", e.class_name(), joined(e.args())),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::add::add;
    use crate::core::Symbol;

    #[test]
    fn printed_forms() {
        let x: Basic = Symbol::new("x", &[]).0;
        let y: Basic = Symbol::new("y", &[]).0;
        let two: Basic = Basic::int(2);
        let p = add(&[
            pow(&x, &two).unwrap(),
            mul(&[two.clone(), x.clone()]).unwrap(),
            Basic::one(),
        ])
        .unwrap();
        assert_eq!(sstr(&p), "x**2 + 2*x + 1");
        let q = mul(&[
            Basic::from_rational(rat(-1, 2)),
            x.clone(),
            pow(&y, &Basic::negative_one()).unwrap(),
        ])
        .unwrap();
        assert_eq!(sstr(&q), "-x/(2*y)");
        assert_eq!(sstr(&pow(&x, &Basic::int(-2)).unwrap()), "x**(-2)");
        assert_eq!(sstr(&add(&[Basic::one(), neg(&x).unwrap()]).unwrap()), "1 - x");
        assert_eq!(sstr(&pow(&Basic::int(12), &Basic::half()).unwrap()), "2*sqrt(3)");
    }

    #[test]
    fn printed_orders() {
        let x: Basic = Symbol::new("x", &[]).0;
        let y: Basic = Symbol::new("y", &[]).0;
        let p = add(&[
            pow(&x, &Basic::int(2)).unwrap(),
            mul(&[x.clone(), y.clone()]).unwrap(),
            pow(&y, &Basic::int(3)).unwrap(),
        ])
        .unwrap();
        let show = |order: &str| sstr_ordered(&p, PrintOrder::parse(Some(order)).unwrap());
        assert_eq!(show("grlex"), "y**3 + x**2 + x*y");
        assert_eq!(show("rev-lex"), "y**3 + x*y + x**2");
        assert!(PrintOrder::parse(Some("degrevlex")).is_err());
        let q = add(&[
            x.clone(),
            pow(&y, &Basic::int(2)).unwrap(),
            mul(&[x.clone(), y.clone()]).unwrap(),
            Basic::one(),
        ])
        .unwrap();
        assert_eq!(sstr_ordered(&q, PrintOrder::Old), "1 + x + x*y + y**2");
    }

    #[test]
    fn trees() {
        let x: Basic = Symbol::new("x", &[]).0;
        let e = add(&[mul(&[Basic::int(2), x.clone()]).unwrap(), Basic::one()]).unwrap();
        assert_eq!(srepr(&e), "Add(Mul(Integer(2), Symbol('x')), Integer(1))");
        let m = mul(&[Basic::from_rational(rat(-3, 8)), x.clone()]).unwrap();
        assert_eq!(srepr(&m), "Mul(Integer(-1), Rational(3, 8), Symbol('x'))");
        assert_eq!(python_repr("it's"), "\"it's\"");
    }
}
