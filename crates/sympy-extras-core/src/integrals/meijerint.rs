//! Port of `sympy_extras/integrals/meijerint.py`: integration by rewriting
//! the integrand as Meijer G-functions. A function is written as a sum of
//! terms `C x^s G(a x^b)` by a table of representations of the elementary
//! and special functions, by the functions' own rewrite rules to G-functions
//! (checked numerically), by the recursive Mellin transform (the theorem
//! for two G-functions, inverted) or by the Mellin transforms of the
//! kernels of [`crate::integrals::mellin`]; the integrals are theorems on
//! G-functions (the indefinite integral, the integral over `(0, oo)` of
//! one or of the product of two, the inverse Laplace transform).
//!
//! The conditions are sufficient, not necessary; they are written in
//! readable forms ([`readable`]), under what the symbols state:
//! `Abs(arg(a)) < pi/2` as `re(a) > 0`, `b**2/a**2 < 1` as `a > b` for
//! positive `a` and `b`.
//!
//! The G-functions are `MeijerG` nodes; the table entries are records
//! whose computed terms and hints are enum cases. Python's binary
//! operators evaluate at each step: the expressions are built with the
//! binary helpers in the same association.

#![allow(clippy::mutable_key_type)]
#![allow(clippy::too_many_arguments)]
#![allow(clippy::type_complexity)]

use std::collections::{HashMap, HashSet};
use std::sync::{Arc, Mutex, OnceLock};

use crate::core::assumptions::Predicate;
use crate::core::basic::{Basic, Function, Head, RelOp};
use crate::core::expr::is;
use crate::core::symbol::{Dummy, Wild};
use crate::error::{PolyError, PolyResult};
use crate::functions::special::hyper::{meijerg_delta, meijerg_get_period, meijerg_lists, meijerg_nu};
use crate::numbers::{Int, Rat};

type R = PolyResult<Basic>;

// ---------------------------------------------------------------------
// expressions with Python's binary operators

pub(super) fn int(n: i64) -> Basic {
    Basic::int(n)
}
pub(super) fn zero() -> Basic {
    Basic::zero()
}
pub(super) fn one() -> Basic {
    Basic::one()
}
pub(super) fn half() -> Basic {
    Basic::half()
}
pub(super) fn rational(p: i64, q: i64) -> Basic {
    Basic::from_rational(crate::numbers::rat(p, q))
}
pub(super) fn pi() -> Basic {
    Basic::pi()
}
pub(super) fn imag() -> Basic {
    Basic::atom(Head::ImaginaryUnit)
}
pub(super) fn oo() -> Basic {
    Basic::atom(Head::Infinity)
}
pub(super) fn neg_oo() -> Basic {
    Basic::atom(Head::NegativeInfinity)
}
pub(super) fn a2(a: &Basic, b: &Basic) -> R {
    crate::core::add::add(&[a.clone(), b.clone()])
}
pub(super) fn s2(a: &Basic, b: &Basic) -> R {
    crate::core::add::sub(a, b)
}
pub(super) fn m2(a: &Basic, b: &Basic) -> R {
    crate::core::mul::mul(&[a.clone(), b.clone()])
}
pub(super) fn d2(a: &Basic, b: &Basic) -> R {
    crate::core::mul::div(a, b)
}
pub(super) fn p2(a: &Basic, b: &Basic) -> R {
    crate::core::power::pow(a, b)
}
pub(super) fn ng(a: &Basic) -> R {
    crate::core::mul::neg(a)
}
pub(super) fn add_n(v: &[Basic]) -> R {
    crate::core::add::add(v)
}
pub(super) fn mul_n(v: &[Basic]) -> R {
    crate::core::mul::mul(v)
}
pub(super) fn sqrt(a: &Basic) -> R {
    p2(a, &half())
}
pub(super) fn apply(f: Function, args: &[Basic]) -> R {
    crate::functions::apply_function(f, args)
}
pub(super) fn f1(f: Function, a: &Basic) -> R {
    apply(f, std::slice::from_ref(a))
}
pub(super) fn gamma(a: &Basic) -> R {
    f1(Function::Gamma, a)
}
pub(super) fn exp(a: &Basic) -> R {
    crate::functions::elementary::exponential::exp(a)
}
pub(super) fn log(a: &Basic) -> R {
    crate::functions::elementary::exponential::log(a)
}
pub(super) fn sin(a: &Basic) -> R {
    f1(Function::Sin, a)
}
pub(super) fn cos(a: &Basic) -> R {
    f1(Function::Cos, a)
}
pub(super) fn re(a: &Basic) -> R {
    crate::functions::elementary::complexes::re(a)
}
pub(super) fn im(a: &Basic) -> R {
    crate::functions::elementary::complexes::im(a)
}
pub(super) fn abs_(a: &Basic) -> R {
    crate::functions::elementary::complexes::abs_(a)
}
pub(super) fn sign(a: &Basic) -> R {
    crate::functions::elementary::complexes::sign(a)
}
pub(super) fn arg_(a: &Basic) -> R {
    crate::functions::elementary::argument::arg(a)
}
pub(super) fn heaviside(a: &Basic) -> R {
    crate::functions::special::delta_functions::heaviside(a, None)
}
pub(super) fn exp_polar(a: &Basic) -> R {
    crate::functions::elementary::polar::exp_polar(a)
}
pub(super) fn polar_lift(a: &Basic) -> R {
    crate::functions::elementary::polar::polar_lift(a)
}
pub(super) fn unbranched_argument(a: &Basic) -> R {
    crate::functions::elementary::polar::unbranched_argument(a)
}
pub(super) fn unpolarify(e: &Basic, exponents_only: bool) -> R {
    crate::functions::elementary::polar::unpolarify(e, exponents_only)
}
/// `polarify(e, subs=False, lift)[0]`.
pub(super) fn polarify(e: &Basic, lift: bool) -> R {
    Ok(crate::functions::elementary::polar::polarify(e, false, lift)?.0)
}
pub(super) fn subs(e: &Basic, old: &Basic, new: &Basic) -> R {
    crate::core::subs::subs(e, old, new)
}
pub(super) fn subs_map(e: &Basic, pairs: &[(Basic, Basic)]) -> R {
    crate::core::subs::subs_mapping(e, pairs)
}
pub(super) fn xreplace(e: &Basic, rule: &[(Basic, Basic)]) -> R {
    if rule.is_empty() {
        return Ok(e.clone());
    }
    let map: HashMap<Basic, Basic> = rule.iter().cloned().collect();
    Ok(e.xreplace(&map))
}
pub(super) fn expand(e: &Basic) -> R {
    crate::core::function::expand_default(e)
}
pub(super) fn expand_mul(e: &Basic) -> R {
    crate::core::function::expand_mul(e, true)
}
pub(super) fn hints(power_base: bool, trig: bool) -> crate::core::function::Hints {
    crate::core::function::Hints {
        mul: false,
        multinomial: false,
        power_base,
        power_exp: false,
        log: false,
        force: false,
        complex: false,
        trig,
        func: false,
    }
}
pub(super) fn expand_power_base(e: &Basic) -> R {
    crate::core::function::expand_with(e, true, hints(true, false))
}
pub(super) fn expand_trig(e: &Basic) -> R {
    crate::core::function::expand_with(e, true, hints(false, true))
}
pub(super) fn powsimp(e: &Basic) -> R {
    crate::simplify::powsimp::powsimp_default(e)
}
pub(super) fn powdenest_polar(e: &Basic) -> R {
    crate::simplify::powsimp::powdenest(e, false, true)
}
pub(super) fn hyperexpand(e: &Basic) -> R {
    crate::simplify::hyperexpand::hyperexpand(e, false, crate::simplify::hyperexpand::Rewrite::Default, None)
}
pub(super) fn gammasimp(e: &Basic) -> R {
    crate::simplify::gammasimp::gammasimp(e)
}
pub(super) fn cancel(e: &Basic) -> R {
    crate::polys::polytools::cancel(e, &[])
}
pub(super) fn factor(e: &Basic) -> R {
    crate::polys::polytools::factor(e, &[], false, true)
}
pub(super) fn factor_terms(e: &Basic) -> R {
    crate::core::exprtools::factor_terms(e, false, false, false, true)
}
pub(super) fn piecewise_fold(e: &Basic, evaluate: Option<bool>) -> R {
    crate::functions::elementary::piecewise::piecewise_fold(e, evaluate)
}
pub(super) fn piecewise(pairs: &[(Basic, Basic)]) -> R {
    crate::functions::elementary::piecewise::piecewise(pairs)
}
pub(super) fn sort_key(e: &Basic) -> crate::core::sorting::SortKey {
    crate::core::sorting::sort_key(e)
}
pub(super) fn sorted(mut v: Vec<Basic>) -> Vec<Basic> {
    v.sort_by_cached_key(sort_key);
    v
}
pub(super) fn true_() -> Basic {
    crate::core::logic::true_()
}
pub(super) fn false_() -> Basic {
    crate::core::logic::false_()
}
pub(super) fn boolean(b: bool) -> Basic {
    crate::core::logic::boolean(b)
}
pub(super) fn and_(v: &[Basic]) -> Basic {
    crate::core::logic::and_(v)
}
pub(super) fn or_(v: &[Basic]) -> Basic {
    crate::core::logic::or_(v)
}
pub(super) fn eq(a: &Basic, b: &Basic) -> R {
    crate::core::relational::eq(a, b)
}
pub(super) fn ne(a: &Basic, b: &Basic) -> R {
    crate::core::relational::ne(a, b)
}
pub(super) fn lt(a: &Basic, b: &Basic) -> R {
    crate::core::relational::lt(a, b)
}
pub(super) fn le(a: &Basic, b: &Basic) -> R {
    crate::core::relational::le(a, b)
}
pub(super) fn gt(a: &Basic, b: &Basic) -> R {
    crate::core::relational::gt(a, b)
}
pub(super) fn ge(a: &Basic, b: &Basic) -> R {
    crate::core::relational::ge(a, b)
}
pub(super) fn is_true(b: &Basic) -> bool {
    *b == true_()
}
pub(super) fn is_false(b: &Basic) -> bool {
    *b == false_()
}
pub(super) fn yes(e: &Basic, p: Predicate) -> bool {
    is(e, p) == Some(true)
}
pub(super) fn func(e: &Basic) -> Option<Function> {
    match e.head() {
        Head::Function(f) => Some(*f),
        _ => None,
    }
}
pub(super) fn is_fn(e: &Basic, fs: &[Function]) -> bool {
    matches!(func(e), Some(f) if fs.contains(&f))
}
pub(super) fn is_meijerg(e: &Basic) -> bool {
    matches!(e.head(), Head::MeijerG)
}
pub(super) fn is_rational(e: &Basic) -> bool {
    e.as_rational().is_some()
}
pub(super) fn is_integer_node(e: &Basic) -> bool {
    e.as_rational().is_some_and(|q| q.is_int())
}
pub(super) fn int_value(e: &Basic) -> Option<i64> {
    e.as_rational()
        .filter(|q| q.is_int())
        .and_then(|q| i64::try_from(crate::numbers::numer(q)).ok())
}
pub(super) fn rat_of(e: &Basic) -> Option<Rat> {
    e.as_rational().cloned()
}
pub(super) fn mul_args(e: &Basic) -> Vec<Basic> {
    if e.is_mul() {
        e.args().to_vec()
    } else {
        vec![e.clone()]
    }
}
pub(super) fn add_args(e: &Basic) -> Vec<Basic> {
    if e.is_add() {
        e.args().to_vec()
    } else {
        vec![e.clone()]
    }
}
pub(super) fn has_any(e: &Basic, p: &dyn Fn(&Basic) -> bool) -> bool {
    e.preorder().iter().any(p)
}
pub(super) fn has_heads(e: &Basic, heads: &[Function]) -> bool {
    has_any(e, &|n| is_fn(n, heads))
}
pub(super) fn has_x(e: &Basic, x: &Basic) -> bool {
    e.has(x)
}
pub(super) fn free_of(e: &Basic, x: &Basic) -> bool {
    !e.free_symbols().contains(x)
}
pub(super) fn atoms_where(e: &Basic, p: &dyn Fn(&Basic) -> bool) -> Vec<Basic> {
    let mut found: Vec<Basic> = Vec::new();
    for n in e.preorder() {
        if p(&n) && !found.contains(&n) {
            found.push(n);
        }
    }
    found
}
pub(super) fn value_error(message: &str) -> PolyError {
    PolyError::Value(message.to_string())
}
pub(super) fn type_error(message: &str) -> PolyError {
    PolyError::Type(message.to_string())
}
pub(super) fn is_value_error(e: &PolyError) -> bool {
    matches!(e, PolyError::Value(_))
}
/// The classes of `polys.polyerrors` (`BasePolynomialError`).
pub(super) fn is_polynomial_error(e: &PolyError) -> bool {
    matches!(e, PolyError::Polys(..) | PolyError::HeuristicGCDFailed(_))
}
const HYPERBOLIC: [Function; 6] = [
    Function::Sinh,
    Function::Cosh,
    Function::Tanh,
    Function::Coth,
    Function::Sech,
    Function::Csch,
];
pub(super) fn has_infinity(e: &Basic) -> bool {
    has_any(e, &|n| {
        matches!(
            n.head(),
            Head::Infinity | Head::ComplexInfinity | Head::NegativeInfinity
        )
    })
}
pub(super) fn has_nan_zoo(e: &Basic) -> bool {
    has_any(e, &|n| matches!(n.head(), Head::NaN | Head::ComplexInfinity))
}

// ---------------------------------------------------------------------
// G-functions

/// The parameter lists `an`, `aother`, `bm`, `bother` of a `MeijerG`.
pub fn lists(g: &Basic) -> [Vec<Basic>; 4] {
    let [an, aother, bm, bother] = meijerg_lists(g);
    [an.to_vec(), aother.to_vec(), bm.to_vec(), bother.to_vec()]
}
pub(super) fn g_an(g: &Basic) -> Vec<Basic> {
    meijerg_lists(g)[0].to_vec()
}
pub(super) fn g_aother(g: &Basic) -> Vec<Basic> {
    meijerg_lists(g)[1].to_vec()
}
pub(super) fn g_bm(g: &Basic) -> Vec<Basic> {
    meijerg_lists(g)[2].to_vec()
}
pub(super) fn g_bother(g: &Basic) -> Vec<Basic> {
    meijerg_lists(g)[3].to_vec()
}
pub(super) fn g_ap(g: &Basic) -> Vec<Basic> {
    let l = meijerg_lists(g);
    l[0].iter().chain(l[1]).cloned().collect()
}
pub(super) fn g_bq(g: &Basic) -> Vec<Basic> {
    let l = meijerg_lists(g);
    l[2].iter().chain(l[3]).cloned().collect()
}
pub(super) fn g_argument(g: &Basic) -> Basic {
    g.args()[2].clone()
}

/// `meijerg` as a G-function node (`ValueError` on parameters which the
/// constructor refuses), the parameters unpolarified (`_g`).
pub fn g_(an: &[Basic], aother: &[Basic], bm: &[Basic], bother: &[Basic], argument: &Basic) -> R {
    let prep = |params: &[Basic]| -> PolyResult<Vec<Basic>> { params.iter().map(|p| unpolarify(p, false)).collect() };
    crate::functions::special::hyper::meijerg(&prep(an)?, &prep(aother)?, &prep(bm)?, &prep(bother)?, argument)
}

/// `g` with the bindings substituted (`_subs_g`).
pub(super) fn subs_g(g: &Basic, rule: &[(Basic, Basic)]) -> R {
    let mut new: Vec<Vec<Basic>> = Vec::new();
    for params in lists(g) {
        new.push(params.iter().map(|p| subs_map(p, rule)).collect::<PolyResult<_>>()?);
    }
    g_(&new[0], &new[1], &new[2], &new[3], &subs_map(&g_argument(g), rule)?)
}

pub(super) fn replace_symbol(g: &Basic, old: &Basic, new: &Basic) -> R {
    subs_g(g, &[(old.clone(), new.clone())])
}

/// `e.as_coeff_mul(x)`: the factors free of `x` multiplied, and those with
/// `x` (`_coeff_mul`).
pub(super) fn coeff_mul(e: &Basic, x: &Basic) -> PolyResult<(Basic, Vec<Basic>)> {
    if e.is_mul() {
        let mut free: Vec<Basic> = Vec::new();
        let mut dependent: Vec<Basic> = Vec::new();
        for f in e.args() {
            if has_x(f, x) {
                dependent.push(f.clone());
            } else {
                free.push(f.clone());
            }
        }
        return Ok((mul_n(&free)?, dependent));
    }
    if !has_x(e, x) {
        return Ok((e.clone(), Vec::new()));
    }
    Ok((one(), vec![e.clone()]))
}

/// `e.as_coeff_add(x)` (`_coeff_add`).
pub(super) fn coeff_add(e: &Basic, x: &Basic) -> PolyResult<(Basic, Vec<Basic>)> {
    let mut free: Basic = zero();
    let mut dependent: Vec<Basic> = Vec::new();
    for term in add_args(e) {
        if has_x(&term, x) {
            dependent.push(term);
        } else {
            free = a2(&free, &term)?;
        }
    }
    Ok((free, dependent))
}

pub(super) fn node_count(e: &Basic) -> usize {
    1 + e.args().iter().map(node_count).sum::<usize>()
}

/// Whether `res` has one of the nodes; for a `Piecewise` whether every
/// piece has one (`_has`).
pub(super) fn has_where(res: &Basic, p: &dyn Fn(&Basic) -> bool) -> PolyResult<bool> {
    let res: Basic = piecewise_fold(res, Some(true))?;
    if matches!(res.head(), Head::Piecewise) {
        return Ok(res.args().iter().all(|pair| has_any(pair, p)));
    }
    Ok(has_any(&res, p))
}
pub(super) fn is_hyper_or_g(n: &Basic) -> bool {
    matches!(n.head(), Head::Hyper | Head::MeijerG)
}

// ---------------------------------------------------------------------
// the table of representations

/// The computed terms of a table entry.
#[derive(Debug, Clone)]
pub enum Terms {
    /// `(factor, G)` pairs with the wilds of the formula.
    Fixed(Vec<(Basic, Basic)>),
    /// `log(t)**n*Heaviside(1 - t)`.
    Log1,
    /// `log(t)**n*Heaviside(t - 1)`.
    Log2,
    /// `log(t)**n`.
    Log3,
    /// `polylog(n, t)` for a negative `t`: `Li_n(t) = -G^{1,n+1}_{n+1,n+1}(-t
    /// | 1, ..., 1; 1, 0, ..., 0)` (on the cut `t > 1` the G-function is not
    /// the principal value: no formula for a positive `t`) (`make_polylog`).
    PolyLog,
    /// `exp(-t)*L_m^alpha(t) = G^{1,1}_{1,2}(t | -m - alpha; 0, -alpha)/m!`
    /// (`laguerre_terms`).
    Laguerre(Basic),
    /// `(1 - s)**a P_m^{(a, b)}(2 s - 1) = (-1)**m Gamma(m + a + 1)/m!
    /// G^{1,1}_{2,2}(s | -m - b, m + a + 1; 0, -b)`, `s = t/2` in `(0, 1)`,
    /// which is zero for `s > 1` (`jacobi_terms`).
    Jacobi,
    /// The same for the Legendre polynomials (`legendre_terms`).
    Legendre,
    /// `log(t + a) = c + log(1 + w*z**q)` on `z > 0`, the constant and the
    /// sheet of `w` chosen by [`log_shift`] (`log_shift`).
    LogShift,
}

/// Whether a table entry applies to the bindings of its wilds.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Hint {
    Always,
    /// SymPy's `Not(IsNonPositiveInteger(a))`.
    NotNonpositiveInteger,
    /// `p < 0`: the entry of `Ei` for a negative multiple.
    Negative,
    /// Not `p < 0`.
    NotNegative,
    /// `heaviside(c - z)` is `heaviside(1 - t)`: `t = p*z**q` is 1 at `z = c`,
    /// and grows (`step_at_one`).
    StepAtOne,
    /// The same with `t = 2` at `z = c` (`step_at_two`).
    StepAtTwo,
    /// `exp(e)` with `e = -t**power` (a wild `e`: the matcher of the core does
    /// not match `exp(-t)*assoc_laguerre(n, a, t)` directly) (`exp_of_minus`).
    ExpOfMinus(i64),
    /// `t + a` does not cross the cut of `log` ([`log_shift`])
    /// (`log_shift_exists`).
    LogShiftExists,
}

/// A formula of the table (`TableEntry`): `formula` (a pattern in the
/// dummy `z` with wilds) is `sum(factor * G)` over the terms when `cond`
/// holds and the hint accepts the bindings.
#[derive(Debug, Clone)]
pub struct TableEntry {
    pub formula: Basic,
    pub terms: Terms,
    pub cond: Basic,
    pub hint: Hint,
}

/// The wilds and the variable of the table.
pub struct TableSymbols {
    pub z: Basic,
    pub p: Basic,
    pub q: Basic,
    pub a: Basic,
    pub b: Basic,
    pub c: Basic,
    pub n: Basic,
    /// A degree of an orthogonal polynomial: an integer `>= 0`, a symbol so
    /// declared included (`_nonnegative_integer`).
    pub m: Basic,
    /// An exponential's exponent, a function of `z`.
    pub e: Basic,
}

pub type TableKey = Vec<String>;

pub(super) fn is_function_node(e: &Basic) -> bool {
    matches!(
        e.head(),
        Head::Function(_) | Head::Undefined(_) | Head::Hyper | Head::MeijerG | Head::FoxH | Head::Piecewise
    )
}

/// The sorted class names of the functions of `f` with `x` (`_mytype`).
pub(super) fn mytype(f: &Basic, x: &Basic) -> TableKey {
    if free_of(f, x) {
        return Vec::new();
    }
    if is_function_node(f) {
        return vec![f.class_name().to_string()];
    }
    let mut v: Vec<String> = f.args().iter().flat_map(|a| mytype(a, x)).collect();
    v.sort();
    v
}

/// The variable and the wilds of the table, made once.
pub fn table_symbols() -> &'static TableSymbols {
    static T: OnceLock<TableSymbols> = OnceLock::new();
    T.get_or_init(|| {
        let z: Basic = Dummy::new("z", &[]).0;
        let wild = |name: &str| Wild::new(name, vec![z.clone()], vec![], &[]).0;
        let positive_integer: crate::core::symbol::WildProperty =
            Arc::new(|k: &Basic| k.as_rational().is_some_and(|q| q.is_int() && *q > Rat::from(Int::ZERO)));
        let nonnegative_integer: crate::core::symbol::WildProperty = Arc::new(|k: &Basic| {
            crate::core::expr::is_expr(k) && yes(k, Predicate::integer) && yes(k, Predicate::nonnegative)
        });
        TableSymbols {
            c: wild("c"),
            m: Wild::new("m", vec![], vec![nonnegative_integer], &[]).0,
            e: Wild::new("e", vec![], vec![], &[]).0,
            p: wild("p"),
            q: wild("q"),
            a: wild("a"),
            b: wild("b"),
            n: Wild::new("n", vec![], vec![positive_integer], &[]).0,
            z,
        }
    })
}

/// The table of representations by the types of the functions of the
/// formulas (`lookup_table`).
pub fn lookup_table() -> PolyResult<&'static HashMap<TableKey, Vec<TableEntry>>> {
    static T: OnceLock<HashMap<TableKey, Vec<TableEntry>>> = OnceLock::new();
    if let Some(t) = T.get() {
        return Ok(t);
    }
    let table = create_lookup_table()?;
    Ok(T.get_or_init(|| table))
}

pub(super) fn constant(c: &Basic) -> PolyResult<Vec<(Basic, Basic)>> {
    let z: &Basic = &table_symbols().z;
    Ok(vec![
        (c.clone(), g_(&[one()], &[], &[], &[zero()], z)?),
        (c.clone(), g_(&[], &[one()], &[zero()], &[], z)?),
    ])
}

/// The constant `c` and the coefficient `w` with `log(p*y + a) = c + log(1 +
/// w*y)` for every `y > 0`, the second logarithm continued along `y` (the
/// G-function `G^{1,2}_{2,2}(w*y | 1, 1; 1, 0)`, on the sheet of the polar
/// number `w`), for the polar bindings `p` and `a` of the table; `None` when
/// `p*y + a` crosses the negative real axis, where `log` jumps.
///
/// The argument of `p*y + a` turns monotonically from `arg(a)` (at `y = 0`)
/// by `arg(p/a)`, and stays in `(-pi, pi]` when `arg(a) + arg(p/a)` is in
/// `[-pi, pi]` (the constant `log(a)`) or, for a negative `a` and `arg(p/a) >
/// 0`, when it starts from `-pi` (the constant `log(-a) - I*pi`: `log(-2 -
/// I*y)`). When `p/a` is negative, `p*y + a` goes through 0 and `log(1 +
/// w*y)` past `y = -a/p` is `log|1 + w*y| - I*pi` on the sheet
/// `exp_polar(-I*pi)`, `+ I*pi` on `exp_polar(I*pi)`: the sheet which gives
/// the principal argument of `p*y + a`, `-pi` for `arg(a) > 0`. SymPy took
/// `log(a)` and `t/a` with `p` and `a` lifted separately, the argument
/// `-3*pi/2` for `log(-2 - I*y)`, and its value was `log(-2 - I*y) + 2*I*pi`
/// for `y < 2` (sympy/sympy#32178 MI3). When the argument of `p` or `a` is not
/// known (a symbol not known positive or negative), the constant `log(a)` and
/// the principal lifts of `p` and `a` are taken where they are right: `p` or
/// `a` positive, or both real (`_log_shift`).
fn log_shift(p: &Basic, a: &Basic) -> PolyResult<Option<(Basic, Basic)>> {
    let (big_p, big_a) = (unpolarify(p, false)?, unpolarify(a, false)?);
    if yes(&big_a, Predicate::zero) || yes(&big_p, Predicate::zero) {
        return Ok(None);
    }
    let positive_ = |e: &Basic| yes(e, Predicate::extended_positive);
    let negative_ = |e: &Basic| yes(e, Predicate::extended_negative);
    let real = |e: &Basic| yes(e, Predicate::extended_real);
    let (Some(alpha), Some(phi)) = (known_argument(&big_a)?, known_argument(&big_p)?) else {
        if positive_(&big_p) || positive_(&big_a) || (real(&big_p) && real(&big_a)) {
            return Ok(Some((log(&big_a)?, d2(&polar_lift(&big_p)?, &polar_lift(&big_a)?)?)));
        }
        return Ok(None);
    };
    use std::f64::consts::PI;
    let ratio: Basic = d2(&big_p, &big_a)?;
    if negative_(&ratio) {
        let angle: Basic = m2(&if alpha > 0.0 { ng(&imag())? } else { imag() }, &pi())?;
        return Ok(Some((log(&big_a)?, m2(&abs_(&ratio)?, &exp_polar(&angle)?)?)));
    }
    let mut theta: f64 = phi - alpha;
    if theta > PI {
        theta -= 2.0 * PI;
    } else if theta <= -PI {
        theta += 2.0 * PI;
    }
    // (polar_lift, not polarify: the lift of -I*b/2 by its factors has the argument 3*pi/2)
    let sheet: Basic = polar_lift(&ratio)?;
    if negative_(&big_p) || (alpha + theta).abs() < PI {
        return Ok(Some((log(&big_a)?, sheet)));
    }
    if negative_(&big_a) && theta > 0.0 {
        return Ok(Some((s2(&log(&ng(&big_a)?)?, &m2(&imag(), &pi())?)?, sheet)));
    }
    Ok(None)
}

/// The principal argument of `e` when it is known: of a number, of an
/// expression known positive or negative, or of a number times one (`I*a` for
/// a positive `a`) (`_known_argument`).
fn known_argument(e: &Basic) -> PolyResult<Option<f64>> {
    if yes(e, Predicate::extended_positive) {
        return Ok(Some(0.0));
    }
    if yes(e, Predicate::extended_negative) {
        return Ok(Some(std::f64::consts::PI));
    }
    let (mut free, mut dependent): (Vec<Basic>, Vec<Basic>) = (Vec::new(), Vec::new());
    for part in mul_args(e) {
        if part.free_symbols().is_empty() {
            free.push(part);
        } else {
            dependent.push(part);
        }
    }
    let (mut number, rest) = (mul_n(&free)?, mul_n(&dependent)?);
    if yes(&rest, Predicate::extended_negative) {
        number = ng(&number)?;
    } else if !yes(&rest, Predicate::extended_positive) {
        return Ok(None);
    }
    Ok(crate::numeric::reliable_complex(&number, 15, &[]).map(|(x, y)| y.atan2(x)))
}

/// [`log_shift`] for the bindings of an entry.
fn bound_log_shift(subs: &[(Basic, Basic)]) -> PolyResult<Option<(Basic, Basic)>> {
    let w: &TableSymbols = table_symbols();
    log_shift(&subs_map(&w.p, subs)?, &subs_map(&w.a, subs)?)
}

/// The formulae of the function -> G-function table
/// (`_create_lookup_table`).
pub(super) fn create_lookup_table() -> PolyResult<HashMap<TableKey, Vec<TableEntry>>> {
    let w: &TableSymbols = table_symbols();
    let (z, p, q, a, b, n) = (&w.z, &w.p, &w.q, &w.a, &w.b, &w.n);
    let t: Basic = m2(p, &p2(z, q)?)?;
    let mut table: HashMap<TableKey, Vec<TableEntry>> = HashMap::new();
    let mut push = |table: &mut HashMap<TableKey, Vec<TableEntry>>, entry: TableEntry| {
        let key: TableKey = mytype(&entry.formula, z);
        table.entry(key).or_default().push(entry);
    };
    table.insert(
        Vec::new(),
        vec![TableEntry {
            formula: a.clone(),
            terms: Terms::Fixed(constant(a)?),
            cond: true_(),
            hint: Hint::Always,
        }],
    );
    // add(formula, an, ap, bm, bq, arg, fac, cond, hint)
    let add = |table: &mut HashMap<TableKey, Vec<TableEntry>>,
               push: &mut dyn FnMut(&mut HashMap<TableKey, Vec<TableEntry>>, TableEntry),
               formula: Basic,
               lists: [Vec<Basic>; 4],
               arg: &Basic,
               fac: Basic,
               cond: Basic,
               hint: Hint|
     -> PolyResult<()> {
        let [an, ap, bm, bq] = lists;
        let g: Basic = g_(&an, &ap, &bm, &bq, arg)?;
        push(
            table,
            TableEntry {
                formula,
                terms: Terms::Fixed(vec![(fac, g)]),
                cond,
                hint,
            },
        );
        Ok(())
    };
    let gb = |x: &Basic| -> R { gt(x, &zero()) };

    // [P], Section 8.4.2
    let t_b: Basic = d2(&t, b)?;
    let gab: Basic = m2(&gamma(a)?, &p2(b, &s2(a, &one())?)?)?;
    let am1: Basic = s2(a, &one())?;
    add(
        &mut table,
        &mut push,
        m2(&heaviside(&s2(&t, b)?)?, &p2(&s2(&t, b)?, &am1)?)?,
        [vec![a.clone()], vec![], vec![], vec![zero()]],
        &t_b,
        gab.clone(),
        gb(b)?,
        Hint::Always,
    )?;
    add(
        &mut table,
        &mut push,
        m2(&heaviside(&s2(b, &t)?)?, &p2(&s2(b, &t)?, &am1)?)?,
        [vec![], vec![a.clone()], vec![zero()], vec![]],
        &t_b,
        gab,
        gb(b)?,
        Hint::Always,
    )?;
    // not SymPy's: the matcher of the core binds Heaviside(1 - 2*z) to the first pattern with b = -1, p = -2 (not to the
    // second with b = 1, p = 2), whose condition b > 0 fails: the same step written with b < 0, p < 0, where t - b > 0
    // is t/b < 1 (Heaviside(1 - 2*x)*besselj(0, x) and Heaviside(1 - c*x) for a number c had no form)
    add(
        &mut table,
        &mut push,
        m2(&heaviside(&s2(&t, b)?)?, &p2(&s2(&t, b)?, &am1)?)?,
        [vec![], vec![a.clone()], vec![zero()], vec![]],
        &t_b,
        m2(&gamma(a)?, &p2(&abs_(b)?, &am1)?)?,
        and_(&[lt(b, &zero())?, lt(p, &zero())?]),
        Hint::Always,
    )?;
    // not SymPy's: its entries Heaviside(z - (b/p)**(1/q))*(t - b)**(a - 1) and Heaviside((b/p)**(1/q) - z)*(b -
    // t)**(a - 1) are left out, which the matcher of the core never binds (the wilds of the step are fixed by the
    // other factor only; known bugs batch 39, from sympy/sympy#32178 MI7, where SymPy matches them for a negative q
    // and is wrong there): Heaviside(x - 2)*(3*x**2 - 12)**(a - 1) comes from the Mellin transform
    add(
        &mut table,
        &mut push,
        p2(&a2(b, &t)?, &ng(a)?)?,
        [vec![s2(&one(), a)?], vec![], vec![zero()], vec![]],
        &t_b,
        d2(&p2(b, &ng(a)?)?, &gamma(a)?)?,
        true_(),
        Hint::NotNonpositiveInteger,
    )?;
    let one_a2: Basic = d2(&s2(&one(), a)?, &int(2))?;
    add(
        &mut table,
        &mut push,
        p2(&abs_(&s2(b, &t)?)?, &ng(a)?)?,
        [vec![s2(&one(), a)?], vec![one_a2.clone()], vec![zero()], vec![one_a2]],
        &t_b,
        m2(
            &m2(
                &m2(&int(2), &sin(&d2(&m2(&pi(), a)?, &int(2))?)?)?,
                &gamma(&s2(&one(), a)?)?,
            )?,
            &p2(&abs_(b)?, &ng(a)?)?,
        )?,
        and_(&[lt(&re(a)?, &one())?, gt(&m2(p, b)?, &zero())?]),
        Hint::Always,
    )?;
    add(
        &mut table,
        &mut push,
        d2(&s2(&p2(&t, a)?, &p2(b, a)?)?, &s2(&t, b)?)?,
        [vec![zero(), a.clone()], vec![], vec![zero(), a.clone()], vec![]],
        &t_b,
        d2(&m2(&p2(b, &am1)?, &sin(&m2(a, &pi())?)?)?, &pi())?,
        true_(),
        Hint::Always,
    )?;

    // 12
    let a1 = |r: &Basic, sgn: i64, nu: &Basic| -> R {
        m2(
            &p2(&pi(), &rational(-1, 2))?,
            &p2(&d2(&m2(&int(-sgn), nu)?, &int(2))?, &s2(&one(), &m2(&int(2), r)?)?)?,
        )
    };
    for (r, sgn) in [(zero(), 1), (zero(), -1), (half(), 1), (half(), -1)] {
        let a_sq_t: Basic = a2(&p2(a, &int(2))?, &t)?;
        let formula: Basic = d2(&p2(&a2(&sqrt(&a_sq_t)?, &m2(&int(sgn), a)?)?, b)?, &p2(&a_sq_t, &r)?)?;
        let sb: Basic = m2(&int(sgn), b)?;
        add(
            &mut table,
            &mut push,
            formula,
            [
                vec![
                    d2(&a2(&one(), b)?, &int(2))?,
                    a2(&s2(&one(), &m2(&int(2), &r)?)?, &d2(b, &int(2))?)?,
                ],
                vec![],
                vec![d2(&s2(b, &sb)?, &int(2))?],
                vec![d2(&a2(b, &sb)?, &int(2))?],
            ],
            &d2(&t, &p2(a, &int(2))?)?,
            // sqrt(a**2) is a: not in SymPy, where sqrt(x + 4) - 2 was
            // taken for the case a = -2 (sympy/sympy#30685)
            m2(&p2(a, &s2(b, &m2(&int(2), &r)?)?)?, &a1(&r, sgn, b)?)?,
            gt(a, &zero())?,
            Hint::Always,
        )?;
    }

    // 13
    for (r, sgn) in [(zero(), 1), (zero(), -1), (half(), 1), (half(), -1)] {
        let pzq: Basic = m2(p, &p2(z, q)?)?;
        let formula: Basic = d2(
            &p2(
                &a2(
                    &sqrt(&a2(a, &pzq)?)?,
                    &m2(&m2(&int(sgn), &sqrt(p)?)?, &p2(z, &d2(q, &int(2))?)?)?,
                )?,
                b,
            )?,
            &p2(&a2(a, &pzq)?, &r)?,
        )?;
        let sb2: Basic = d2(&m2(&int(sgn), b)?, &int(2))?;
        add(
            &mut table,
            &mut push,
            formula,
            [
                vec![a2(&s2(&one(), &r)?, &sb2)?],
                vec![s2(&s2(&one(), &r)?, &sb2)?],
                vec![zero(), half()],
                vec![],
            ],
            &d2(&pzq, a)?,
            m2(&p2(a, &s2(&d2(b, &int(2))?, &r)?)?, &a1(&r, sgn, b)?)?,
            true_(),
            Hint::Always,
        )?;
    }

    // Section 8.4.3: SymPy's exp(polar_lift(-1)*t) with the factor
    // polar_lift(-1) moved into the argument of the G-function
    add(
        &mut table,
        &mut push,
        exp(&t)?,
        [vec![], vec![], vec![zero()], vec![]],
        &m2(&exp_polar(&m2(&ng(&imag())?, &pi())?)?, &t)?,
        one(),
        true_(),
        Hint::Always,
    )?;

    let t2_4: Basic = d2(&p2(&t, &int(2))?, &int(4))?;
    let pi32: Basic = p2(&pi(), &rational(3, 2))?;
    let sqrt_pi: Basic = sqrt(&pi())?;
    let simple: Vec<(Basic, [Vec<Basic>; 4], Basic, Basic)> = vec![
        // 8.4.4 (hyperbolic functions)
        (
            f1(Function::Sinh, &t)?,
            [vec![], vec![one()], vec![half()], vec![one(), zero()]],
            t2_4.clone(),
            pi32.clone(),
        ),
        (
            f1(Function::Cosh, &t)?,
            [vec![], vec![half()], vec![zero()], vec![half(), half()]],
            t2_4.clone(),
            pi32.clone(),
        ),
        // Section 8.4.5
        (
            sin(&t)?,
            [vec![], vec![], vec![half()], vec![zero()]],
            t2_4.clone(),
            sqrt_pi.clone(),
        ),
        (
            cos(&t)?,
            [vec![], vec![], vec![zero()], vec![half()]],
            t2_4.clone(),
            sqrt_pi.clone(),
        ),
        // Section 8.4.6 (sinc function)
        (
            crate::functions::elementary::trigonometric::sinc(&t)?,
            [
                vec![],
                vec![],
                vec![zero()],
                vec![Basic::from_rational(crate::numbers::rat(-1, 2))],
            ],
            t2_4.clone(),
            crate::core::mul::div(&sqrt_pi, &Basic::int(2))?,
        ),
    ];
    for (formula, l, arg, fac) in simple {
        add(&mut table, &mut push, formula, l, &arg, fac, true_(), Hint::Always)?;
    }
    // Section 8.5.5
    let log_t: Basic = log(&t)?;
    let log_t_n: Basic = p2(&log_t, n)?;
    let addi = |table: &mut HashMap<TableKey, Vec<TableEntry>>,
                push: &mut dyn FnMut(&mut HashMap<TableKey, Vec<TableEntry>>, TableEntry),
                formula: Basic,
                terms: Terms,
                cond: Basic,
                hint: Hint| {
        push(
            table,
            TableEntry {
                formula,
                terms,
                cond,
                hint,
            },
        );
    };
    addi(
        &mut table,
        &mut push,
        m2(&log_t_n, &heaviside(&s2(&one(), &t)?)?)?,
        Terms::Log1,
        true_(),
        Hint::Always,
    );
    addi(
        &mut table,
        &mut push,
        m2(&log_t_n, &heaviside(&s2(&t, &one())?)?)?,
        Terms::Log2,
        true_(),
        Hint::Always,
    );
    addi(
        &mut table,
        &mut push,
        log_t_n.clone(),
        Terms::Log3,
        true_(),
        Hint::Always,
    );
    // log(t + a) = c + log(1 + w*z**q) on z > 0, with the constant and the
    // sheet of w chosen by log_shift (sympy/sympy#32178 MI3); refused when
    // t + a crosses the cut of log
    addi(
        &mut table,
        &mut push,
        log(&a2(&t, a)?)?,
        Terms::LogShift,
        true_(),
        Hint::LogShiftExists,
    );
    let mut terms: Vec<(Basic, Basic)> = constant(&log(&abs_(a)?)?)?;
    terms.push((
        pi(),
        g_(&[one(), one()], &[half()], &[one()], &[zero(), half()], &d2(&t, a)?)?,
    ));
    // (p*a > 0, not in SymPy: the G-function is not log(Abs(t + 3)) for a = -3)
    addi(
        &mut table,
        &mut push,
        log(&abs_(&s2(&t, a)?)?)?,
        Terms::Fixed(terms),
        gt(&m2(p, a)?, &zero())?,
        Hint::Always,
    );

    // Section 8.4.11
    // Ei(-y) = -E1(y) for y > 0; elsewhere the analytic continuation, with
    // the constant -I*pi. SymPy has the second formula alone, which for a
    // negative t gives the value above the cut, Ei(t) + I*pi
    add(
        &mut table,
        &mut push,
        f1(Function::Ei, &t)?,
        [vec![], vec![one()], vec![zero(), zero()], vec![]],
        &m2(&t, &exp_polar(&m2(&ng(&imag())?, &pi())?)?)?,
        int(-1),
        true_(),
        Hint::Negative,
    )?;
    let mut terms: Vec<(Basic, Basic)> = constant(&m2(&ng(&imag())?, &pi())?)?;
    terms.push((
        int(-1),
        g_(&[], &[one()], &[zero(), zero()], &[], &m2(&t, &polar_lift(&int(-1))?)?)?,
    ));
    addi(
        &mut table,
        &mut push,
        f1(Function::Ei, &t)?,
        Terms::Fixed(terms),
        lt(&abs_(&arg_(p)?)?, &pi())?,
        Hint::NotNegative,
    );

    let mh: Basic = rational(-1, 2);
    let t2: Basic = p2(&t, &int(2))?;
    let pi2t4_16: Basic = d2(&m2(&p2(&pi(), &int(2))?, &p2(&t, &int(4))?)?, &int(16))?;
    let inv_sqrt_pi: Basic = d2(&one(), &sqrt_pi)?;
    let rows: Vec<(Basic, [Vec<Basic>; 4], Basic, Basic)> = vec![
        // Section 8.4.12
        (
            f1(Function::Si, &t)?,
            [vec![one()], vec![], vec![half()], vec![zero(), zero()]],
            t2_4.clone(),
            d2(&sqrt_pi, &int(2))?,
        ),
        (
            f1(Function::Ci, &t)?,
            [vec![], vec![one()], vec![zero(), zero()], vec![half()]],
            t2_4.clone(),
            d2(&ng(&sqrt_pi)?, &int(2))?,
        ),
        // Section 8.4.13
        (
            f1(Function::Shi, &t)?,
            [vec![half()], vec![], vec![zero()], vec![mh.clone(), mh.clone()]],
            d2(&m2(&polar_lift(&int(-1))?, &t2)?, &int(4))?,
            d2(&m2(&t, &sqrt_pi)?, &int(4))?,
        ),
        (
            f1(Function::Chi, &t)?,
            [vec![], vec![half(), one()], vec![zero(), zero()], vec![half(), half()]],
            t2_4.clone(),
            d2(&ng(&pi32)?, &int(2))?,
        ),
        // generalized exponential integral
        (
            apply(Function::Expint, &[a.clone(), t.clone()])?,
            [vec![], vec![a.clone()], vec![am1.clone(), zero()], vec![]],
            t.clone(),
            one(),
        ),
        // Section 8.4.14
        (
            f1(Function::Erf, &t)?,
            [vec![one()], vec![], vec![half()], vec![zero()]],
            t2.clone(),
            inv_sqrt_pi.clone(),
        ),
        (
            f1(Function::Erfc, &t)?,
            [vec![], vec![one()], vec![zero(), half()], vec![]],
            t2.clone(),
            inv_sqrt_pi.clone(),
        ),
        (
            f1(Function::Erfi, &t)?,
            [vec![half()], vec![], vec![zero()], vec![mh.clone()]],
            ng(&t2)?,
            d2(&t, &sqrt_pi)?,
        ),
        // Fresnel integrals
        (
            f1(Function::FresnelS, &t)?,
            [vec![one()], vec![], vec![rational(3, 4)], vec![zero(), rational(1, 4)]],
            pi2t4_16.clone(),
            half(),
        ),
        (
            f1(Function::FresnelC, &t)?,
            [vec![one()], vec![], vec![rational(1, 4)], vec![zero(), rational(3, 4)]],
            pi2t4_16,
            half(),
        ),
    ];
    for (formula, l, arg, fac) in rows {
        add(&mut table, &mut push, formula, l, &arg, fac, true_(), Hint::Always)?;
    }
    let a_2: Basic = d2(a, &int(2))?;
    let ma_2: Basic = d2(&ng(a)?, &int(2))?;
    let ma1_2: Basic = d2(&ng(&a2(a, &one())?)?, &int(2))?;
    let a1_2: Basic = d2(&a2(&one(), a)?, &int(2))?;
    let rows: Vec<(Basic, [Vec<Basic>; 4], Basic, Basic)> = vec![
        // Section 8.4.19
        (
            apply(Function::BesselJ, &[a.clone(), t.clone()])?,
            [vec![], vec![], vec![a_2.clone()], vec![ma_2.clone()]],
            t2_4.clone(),
            one(),
        ),
        // Section 8.4.20
        (
            apply(Function::BesselY, &[a.clone(), t.clone()])?,
            [
                vec![],
                vec![ma1_2.clone()],
                vec![a_2.clone(), ma_2.clone()],
                vec![ma1_2],
            ],
            t2_4.clone(),
            one(),
        ),
        // Section 8.4.22
        (
            apply(Function::BesselI, &[a.clone(), t.clone()])?,
            [vec![], vec![a1_2.clone()], vec![a_2.clone()], vec![ma_2.clone(), a1_2]],
            t2_4.clone(),
            pi(),
        ),
        // Section 8.4.23
        (
            apply(Function::BesselK, &[a.clone(), t.clone()])?,
            [vec![], vec![], vec![a_2, ma_2], vec![]],
            t2_4,
            half(),
        ),
    ];
    for (formula, l, arg, fac) in rows {
        add(&mut table, &mut push, formula, l, &arg, fac, true_(), Hint::Always)?;
    }
    // Complete elliptic integrals K(z) and E(z); for a negative t (not in
    // SymPy) the argument -t of the G-function is written positive, as for
    // Ei above: -polar_lift(p)*z**q was a G-function of an argument of
    // polar angle 2*pi, which no theorem took (elliptic_k(-x)*exp(-x))
    let turned: Basic = m2(&t, &exp_polar(&m2(&ng(&imag())?, &pi())?)?)?;
    let e_fac: Basic = d2(&rational(-1, 2), &int(2))?;
    let three_halves: Basic = m2(&int(3), &half())?;
    for (arg, hint) in [(turned, Hint::Negative), (ng(&t)?, Hint::NotNegative)] {
        add(
            &mut table,
            &mut push,
            f1(Function::EllipticK, &t)?,
            [vec![half(), half()], vec![], vec![zero()], vec![zero()]],
            &arg,
            half(),
            true_(),
            hint,
        )?;
        add(
            &mut table,
            &mut push,
            f1(Function::EllipticE, &t)?,
            [vec![half(), three_halves.clone()], vec![], vec![zero()], vec![zero()]],
            &arg,
            e_fac.clone(),
            true_(),
            hint,
        )?;
    }
    add_more_entries(&mut table)?;
    Ok(table)
}

/// A formula filed under the types of the functions of `key` (of `formula`
/// by default: a wild standing for a function of `z` hides its type)
/// (`_add_terms`).
fn add_terms(
    table: &mut HashMap<TableKey, Vec<TableEntry>>,
    formula: Basic,
    terms: Terms,
    cond: Basic,
    hint: Hint,
    key: Option<&Basic>,
) {
    let filed: TableKey = mytype(key.unwrap_or(&formula), &table_symbols().z);
    table.entry(filed).or_default().push(TableEntry {
        formula,
        terms,
        cond,
        hint,
    });
}

/// The formulas of the table beyond SymPy's (each checked against mpmath at
/// real and complex points in the tests of the Python): the inverse
/// trigonometric and hyperbolic functions, the Airy functions, the
/// polylogarithms `Li_n(-t)`, the incomplete gamma functions, the spherical
/// Bessel and Hankel functions, the classical orthogonal polynomials times
/// their weights and the complementary complete elliptic integrals on `(0,
/// 1)`. `t = p*z**q`; a formula holding on `Re t > 0` only carries the
/// condition `|arg p| < pi/2` (the variable of the integrals is positive), one
/// holding for a negative `t` only the hint that `p` is negative; the formulas
/// with a step `heaviside(c - z)` hold when the step is at `t = 1` (`p*c**q =
/// 1`, `q > 0`) (`_add_more_entries`).
fn add_more_entries(table: &mut HashMap<TableKey, Vec<TableEntry>>) -> PolyResult<()> {
    let w: &TableSymbols = table_symbols();
    let (z, p, q, a, b, c, n, m, e) = (&w.z, &w.p, &w.q, &w.a, &w.b, &w.c, &w.n, &w.m, &w.e);
    let t: Basic = m2(p, &p2(z, q)?)?;
    let t2: Basic = p2(&t, &int(2))?;
    let right_half_plane: Basic = lt(&abs_(&arg_(p)?)?, &d2(&pi(), &int(2))?)?;
    let step_up: Basic = heaviside(&s2(z, c)?)?;
    let step_down: Basic = heaviside(&s2(c, z)?)?;
    let (o, zr, h) = (one(), zero(), half());
    let sqrt_pi_2: Basic = d2(&sqrt(&pi())?, &int(2))?;
    // _add_entry: fac * G(arg)
    let entry = |table: &mut HashMap<TableKey, Vec<TableEntry>>,
                 formula: Basic,
                 lists: [&[Basic]; 4],
                 arg: &Basic,
                 fac: Basic,
                 cond: Basic,
                 hint: Hint,
                 key: Option<&Basic>|
     -> PolyResult<()> {
        let g: Basic = g_(lists[0], lists[1], lists[2], lists[3], arg)?;
        add_terms(table, formula, Terms::Fixed(vec![(fac, g)]), cond, hint, key);
        Ok(())
    };

    // [P], 8.4.6 (the Mellin transform -pi/(2 s cos(pi s/2)) of arctan,
    // -1 < Re s < 0, [Erdelyi] 6.5 (21)): arctan and arccot on Re t > 0,
    // where t**2 is on the principal sheet (atan(-t) = -atan(t) is
    // evaluated before)
    entry(
        table,
        f1(Function::Atan, &t)?,
        [
            &[h.clone(), o.clone()],
            &[],
            std::slice::from_ref(&h),
            std::slice::from_ref(&zr),
        ],
        &t2,
        h.clone(),
        right_half_plane.clone(),
        Hint::Always,
        None,
    )?;
    entry(
        table,
        f1(Function::Acot, &t)?,
        [
            std::slice::from_ref(&h),
            std::slice::from_ref(&o),
            &[h.clone(), zr.clone()],
            &[],
        ],
        &t2,
        h.clone(),
        right_half_plane.clone(),
        Hint::Always,
        None,
    )?;
    // [P], 8.4.7: asinh t = t 2F1(1/2, 1/2; 3/2; -t**2), on Re t > 0
    entry(
        table,
        f1(Function::Asinh, &t)?,
        [
            &[o.clone(), o.clone()],
            &[],
            std::slice::from_ref(&h),
            std::slice::from_ref(&zr),
        ],
        &t2,
        d2(&o, &m2(&int(2), &sqrt(&pi())?)?)?,
        right_half_plane,
        Hint::Always,
        None,
    )?;
    // arccosh on (1, oo) (the Mellin transform -sqrt(pi) Gamma(-s/2)/(2 s Gamma((1 - s)/2)), Re s < 0)
    entry(
        table,
        m2(&f1(Function::Acosh, &t)?, &step_up)?,
        [&[o.clone(), o.clone()], &[], &[], &[zr.clone(), h.clone()]],
        &t2,
        sqrt_pi_2.clone(),
        true_(),
        Hint::StepAtOne,
        None,
    )?;
    // arcsin and arccos on (0, 1): acos(t) = (sqrt(pi)/2) G^{2,0}_{2,2}(t**2 | 1, 1; 0, 1/2) there (the
    // Mellin transform sqrt(pi) Gamma((s + 1)/2)/(2 s Gamma(s/2 + 1)), Re s > 0), asin = pi/2 - acos
    let acos_g: Basic = g_(&[], &[o.clone(), o.clone()], &[zr.clone(), h.clone()], &[], &t2)?;
    add_terms(
        table,
        m2(&f1(Function::Acos, &t)?, &step_down)?,
        Terms::Fixed(vec![(sqrt_pi_2.clone(), acos_g.clone())]),
        true_(),
        Hint::StepAtOne,
        None,
    );
    add_terms(
        table,
        m2(&f1(Function::Asin, &t)?, &step_down)?,
        Terms::Fixed(vec![
            (
                d2(&pi(), &int(2))?,
                g_(&[], std::slice::from_ref(&o), std::slice::from_ref(&zr), &[], &t)?,
            ),
            (d2(&ng(&sqrt(&pi())?)?, &int(2))?, acos_g),
        ]),
        true_(),
        Hint::StepAtOne,
        None,
    );

    // Airy functions (DLMF 9.6.1, 9.6.3, 9.6.6, 9.6.9: Ai(t) = sqrt(t/3) K_{1/3}(2 t**(3/2)/3)/pi, and
    // [P] 8.4.23.1, 8.4.22.1 for K and I); entire, so the polar forms hold for every t
    let third: Basic = rational(1, 3);
    let two_thirds: Basic = rational(2, 3);
    let cube: Basic = d2(&p2(&t, &int(3))?, &int(9))?;
    let two_pi: Basic = m2(&int(2), &pi())?;
    entry(
        table,
        f1(Function::AiryAi, &t)?,
        [&[], &[], &[zr.clone(), third.clone()], &[]],
        &cube,
        d2(&p2(&int(3), &rational(-1, 6))?, &two_pi)?,
        true_(),
        Hint::Always,
        None,
    )?;
    entry(
        table,
        f1(Function::AiryAiPrime, &t)?,
        [&[], &[], &[zr.clone(), two_thirds.clone()], &[]],
        &cube,
        d2(&ng(&p2(&int(3), &rational(1, 6))?)?, &two_pi)?,
        true_(),
        Hint::Always,
        None,
    )?;
    // Bi(t) = sqrt(t/3) (I_{-1/3} + I_{1/3})(2 t**(3/2)/3), Bi'(t) = t (I_{-2/3} + I_{2/3})(...)/sqrt(3)
    for (function, power, order, half_order) in [
        (Function::AiryBi, rational(-1, 6), third, rational(5, 6)),
        (Function::AiryBiPrime, rational(1, 6), two_thirds, rational(7, 6)),
    ] {
        let factor_: Basic = m2(&p2(&int(3), &power)?, &pi())?;
        add_terms(
            table,
            f1(function, &t)?,
            Terms::Fixed(vec![
                (
                    factor_.clone(),
                    g_(
                        &[],
                        std::slice::from_ref(&h),
                        std::slice::from_ref(&zr),
                        &[order.clone(), h.clone()],
                        &cube,
                    )?,
                ),
                (
                    factor_,
                    g_(
                        &[],
                        std::slice::from_ref(&half_order),
                        &[order],
                        &[zr.clone(), half_order.clone()],
                        &cube,
                    )?,
                ),
            ]),
            true_(),
            Hint::Always,
            None,
        );
    }

    // polylogarithms of a negative argument (the Mellin transform
    // -Gamma(1 + s) Gamma(-s)**(n + 1)/Gamma(1 - s)**n of Li_n(-x), -1 < Re s < 0, [P] 8.4.17)
    add_terms(
        table,
        apply(Function::PolyLog, &[n.clone(), t.clone()])?,
        Terms::PolyLog,
        true_(),
        Hint::Negative,
        None,
    );

    // incomplete gamma functions ([P] 8.4.16.1, 8.4.16.2; DLMF 8.6.2 for the Mellin transforms),
    // polar in t: Gamma(a, t) = G^{2,0}_{1,2}(t | 1; a, 0), gamma(a, t) = G^{1,1}_{1,2}(t | 1; a, 0)
    entry(
        table,
        apply(Function::UpperGamma, &[a.clone(), t.clone()])?,
        [&[], std::slice::from_ref(&o), &[a.clone(), zr.clone()], &[]],
        &t,
        o.clone(),
        true_(),
        Hint::Always,
        None,
    )?;
    entry(
        table,
        apply(Function::LowerGamma, &[a.clone(), t.clone()])?,
        [
            std::slice::from_ref(&o),
            &[],
            std::slice::from_ref(a),
            std::slice::from_ref(&zr),
        ],
        &t,
        o.clone(),
        true_(),
        Hint::NotNonpositiveInteger,
        None,
    )?;

    // spherical Bessel functions sqrt(pi/(2 t)) J_{a+1/2}(t) and sqrt(pi/(2 t)) Y_{a+1/2}(t) (DLMF 10.47.3,
    // 10.47.4, [P] 8.4.19.1, 8.4.20.1); Hankel functions J +- I Y (DLMF 10.4.3)
    let t2_4: Basic = d2(&t2, &int(4))?;
    let nu: Basic = a2(a, &h)?;
    let nu_2: Basic = d2(&nu, &int(2))?;
    let mnu_2: Basic = d2(&ng(&nu)?, &int(2))?;
    let nu1_2: Basic = d2(&ng(&a2(&nu, &o)?)?, &int(2))?;
    let root: Basic = m2(
        &m2(&sqrt(&d2(&pi(), &int(2))?)?, &p2(p, &rational(-1, 2))?)?,
        &p2(z, &d2(&ng(q)?, &int(2))?)?,
    )?;
    entry(
        table,
        apply(Function::SphericalJ, &[a.clone(), t.clone()])?,
        [&[], &[], std::slice::from_ref(&nu_2), std::slice::from_ref(&mnu_2)],
        &t2_4,
        root.clone(),
        true_(),
        Hint::Always,
        None,
    )?;
    entry(
        table,
        apply(Function::SphericalY, &[a.clone(), t.clone()])?,
        [
            &[],
            std::slice::from_ref(&nu1_2),
            &[nu_2, mnu_2],
            std::slice::from_ref(&nu1_2),
        ],
        &t2_4,
        root,
        true_(),
        Hint::Always,
        None,
    )?;
    let a_2: Basic = d2(a, &int(2))?;
    let ma_2: Basic = d2(&ng(a)?, &int(2))?;
    let ma1_2: Basic = d2(&ng(&a2(a, &o)?)?, &int(2))?;
    for (sign_, hankel) in [(1, Function::Hankel1), (-1, Function::Hankel2)] {
        add_terms(
            table,
            apply(hankel, &[a.clone(), t.clone()])?,
            Terms::Fixed(vec![
                (
                    o.clone(),
                    g_(&[], &[], std::slice::from_ref(&a_2), std::slice::from_ref(&ma_2), &t2_4)?,
                ),
                (
                    m2(&int(sign_), &imag())?,
                    g_(
                        &[],
                        std::slice::from_ref(&ma1_2),
                        &[a_2.clone(), ma_2.clone()],
                        std::slice::from_ref(&ma1_2),
                        &t2_4,
                    )?,
                ),
            ]),
            true_(),
            Hint::Always,
            None,
        );
    }

    // orthogonal polynomials of symbolic degree times their weights ([P] 8.4.33-8.4.36; the Mellin
    // transforms by Rodrigues' formula, and the Pfaff-Saalschuetz sum DLMF 16.4.3 for Jacobi's); the
    // degree unpolarified in the factors
    let weight: Basic = exp(e)?;
    let decay: Basic = exp(&ng(&t)?)?;
    let associated: Basic = apply(Function::AssocLaguerre, &[m.clone(), a.clone(), t.clone()])?;
    add_terms(
        table,
        m2(&weight, &associated)?,
        Terms::Laguerre(a.clone()),
        true_(),
        Hint::ExpOfMinus(1),
        Some(&m2(&decay, &associated)?),
    );
    let plain: Basic = apply(Function::Laguerre, &[m.clone(), t.clone()])?;
    add_terms(
        table,
        m2(&weight, &plain)?,
        Terms::Laguerre(zero()),
        true_(),
        Hint::ExpOfMinus(1),
        Some(&m2(&decay, &plain)?),
    );
    // exp(-t**2) H_m(t) = 2**m G^{2,0}_{1,2}(t**2 | (1 - m)/2; 0, 1/2)
    let hermite: Basic = apply(Function::Hermite, &[m.clone(), t.clone()])?;
    entry(
        table,
        m2(&weight, &hermite)?,
        [&[], &[d2(&s2(&o, m)?, &int(2))?], &[zr.clone(), h.clone()], &[]],
        &t2,
        p2(&int(2), m)?,
        true_(),
        Hint::ExpOfMinus(2),
        Some(&m2(&decay, &hermite)?),
    )?;

    // on (0, 1), with s = t/2 (the matcher of the core binds p in t - 1, not in 2*t - 1); the terms are zero for
    // s > 1 (the residues on the right vanish for an integer m)
    let t_1: Basic = s2(&t, &o)?;
    let jacobi: Basic = apply(Function::Jacobi, &[m.clone(), a.clone(), b.clone(), t_1.clone()])?;
    add_terms(
        table,
        m2(&m2(&p2(&s2(&o, &d2(&t, &int(2))?)?, a)?, &jacobi)?, &step_down)?,
        Terms::Jacobi,
        true_(),
        Hint::StepAtTwo,
        None,
    );
    add_terms(
        table,
        m2(&apply(Function::Legendre, &[m.clone(), t_1])?, &step_down)?,
        Terms::Legendre,
        true_(),
        Hint::StepAtTwo,
        None,
    );

    // complementary complete elliptic integrals on (0, 1) (the Mellin transforms
    // Gamma(s)**2/Gamma(s + 1/2)**2 and Gamma(s) Gamma(s + 1)/(Gamma(s + 1/2) Gamma(s + 3/2)) of
    // 2F1(1/2, -+1/2; 1; 1 - t), by Gauss's sum; DLMF 19.5.1, 19.5.2, 15.4.20)
    let complement: Basic = s2(&o, &t)?;
    let pi_2: Basic = d2(&pi(), &int(2))?;
    entry(
        table,
        m2(&f1(Function::EllipticK, &complement)?, &step_down)?,
        [&[], &[h.clone(), h.clone()], &[zr.clone(), zr.clone()], &[]],
        &t,
        pi_2.clone(),
        true_(),
        Hint::StepAtOne,
        None,
    )?;
    entry(
        table,
        m2(&f1(Function::EllipticE, &complement)?, &step_down)?,
        [&[], &[h, rational(3, 2)], &[zr, o], &[]],
        &t,
        pi_2,
        true_(),
        Hint::StepAtOne,
        None,
    )?;
    Ok(())
}

/// The value of the wild `w` for the bindings, without polar numbers
/// (`_unpolarified`).
fn unpolarified(sb: &[(Basic, Basic)], w: &Basic) -> R {
    unpolarify(&subs_map(w, sb)?, false)
}

/// The terms of an entry for the bindings.
pub(super) fn entry_terms(entry: &TableEntry, subs: &[(Basic, Basic)]) -> PolyResult<Vec<(Basic, Basic)>> {
    let w: &TableSymbols = table_symbols();
    let t: Basic = m2(&w.p, &p2(&w.z, &w.q)?)?;
    let order = || -> PolyResult<i64> {
        let found: Option<&Basic> = subs.iter().find(|(k, _)| *k == w.n).map(|(_, v)| v);
        match found.and_then(int_value) {
            Some(n) => Ok(n),
            None => Err(type_error("the order of the logarithm must be an integer")),
        }
    };
    let log1 = |n: i64| -> PolyResult<(Basic, Basic)> {
        let ones: Vec<Basic> = vec![one(); (n + 1) as usize];
        let zeros: Vec<Basic> = vec![zero(); (n + 1) as usize];
        Ok((
            m2(&p2(&int(-1), &int(n))?, &f1(Function::Factorial, &int(n))?)?,
            g_(&[], &ones, &zeros, &[], &t)?,
        ))
    };
    let log2 = |n: i64| -> PolyResult<(Basic, Basic)> {
        let ones: Vec<Basic> = vec![one(); (n + 1) as usize];
        let zeros: Vec<Basic> = vec![zero(); (n + 1) as usize];
        Ok((f1(Function::Factorial, &int(n))?, g_(&ones, &[], &[], &zeros, &t)?))
    };
    Ok(match &entry.terms {
        Terms::Fixed(v) => v.clone(),
        Terms::Log1 => vec![log1(order()?)?],
        Terms::Log2 => vec![log2(order()?)?],
        Terms::Log3 => {
            let n: i64 = order()?;
            vec![log1(n)?, log2(order()?)?]
        }
        Terms::PolyLog => {
            let found: Option<&Basic> = subs.iter().find(|(k, _)| *k == w.n).map(|(_, v)| v);
            let Some(n) = found.and_then(int_value) else {
                return Err(type_error("the order of the polylogarithm must be an integer"));
            };
            let turned: Basic = m2(&t, &exp_polar(&m2(&ng(&imag())?, &pi())?)?)?;
            vec![(
                int(-1),
                g_(
                    &vec![one(); (n + 1) as usize],
                    &[],
                    &[one()],
                    &vec![zero(); n as usize],
                    &turned,
                )?,
            )]
        }
        Terms::Laguerre(alpha) => {
            let degree: Basic = unpolarified(subs, &w.m)?;
            vec![(
                d2(&one(), &f1(Function::Factorial, &degree)?)?,
                g_(&[s2(&ng(&w.m)?, alpha)?], &[], &[zero()], &[ng(alpha)?], &t)?,
            )]
        }
        Terms::Jacobi => {
            let (n, a) = (unpolarified(subs, &w.m)?, unpolarified(subs, &w.a)?);
            let constant: Basic = d2(
                &m2(&p2(&int(-1), &n)?, &gamma(&a2(&a2(&n, &a)?, &one())?)?)?,
                &f1(Function::Factorial, &n)?,
            )?;
            vec![(
                constant,
                g_(
                    &[s2(&ng(&w.m)?, &w.b)?],
                    &[a2(&a2(&w.m, &w.a)?, &one())?],
                    &[zero()],
                    &[ng(&w.b)?],
                    &d2(&t, &int(2))?,
                )?,
            )]
        }
        Terms::LogShift => match bound_log_shift(subs)? {
            None => Vec::new(),
            Some((shift, slope)) => {
                let mut terms: Vec<(Basic, Basic)> = constant(&shift)?;
                let argument: Basic = m2(&slope, &p2(&w.z, &w.q)?)?;
                terms.push((one(), g_(&[one(), one()], &[], &[one()], &[zero()], &argument)?));
                terms
            }
        },
        Terms::Legendre => vec![(
            p2(&int(-1), &unpolarified(subs, &w.m)?)?,
            g_(
                &[ng(&w.m)?],
                &[a2(&w.m, &one())?],
                &[zero()],
                &[zero()],
                &d2(&t, &int(2))?,
            )?,
        )],
    })
}

pub(super) fn entry_hint(entry: &TableEntry, subs: &[(Basic, Basic)]) -> PolyResult<bool> {
    match entry.hint {
        Hint::Always => Ok(true),
        Hint::NotNonpositiveInteger => {
            // False only for an integer a <= 0
            let value: Basic = unpolarify(&subs_map(&table_symbols().a, subs)?, false)?;
            Ok(!(is_integer_node(&value) && value.as_rational().is_some_and(|q| *q <= Rat::from(Int::ZERO))))
        }
        Hint::Negative | Hint::NotNegative => {
            let value: Basic = unpolarify(&subs_map(&table_symbols().p, subs)?, false)?;
            Ok(yes(&value, Predicate::extended_negative) == (entry.hint == Hint::Negative))
        }
        Hint::StepAtOne | Hint::StepAtTwo => {
            let w: &TableSymbols = table_symbols();
            let (p, q, c) = (
                unpolarified(subs, &w.p)?,
                unpolarified(subs, &w.q)?,
                unpolarified(subs, &w.c)?,
            );
            let at: Basic = int(if entry.hint == Hint::StepAtOne { 1 } else { 2 });
            Ok(yes(&q, Predicate::positive)
                && yes(&c, Predicate::positive)
                && yes(&s2(&m2(&p, &p2(&c, &q)?)?, &at)?, Predicate::zero))
        }
        Hint::ExpOfMinus(power) => {
            let w: &TableSymbols = table_symbols();
            let e: Basic = unpolarified(subs, &w.e)?;
            let t: Basic = unpolarified(subs, &m2(&w.p, &p2(&w.z, &w.q)?)?)?;
            Ok(expand(&a2(&e, &p2(&t, &int(power))?)?)? == zero())
        }
        Hint::LogShiftExists => Ok(bound_log_shift(subs)?.is_some()),
    }
}

// ---------------------------------------------------------------------
// helpers

/// The message of the `ValueError` of [`get_coeff_exp`]
/// (`_CoeffExpValueError`).
const COEFF_EXP_ERROR: &str = "expr not of form a*x**b";

pub(super) fn is_coeff_exp_error(e: &PolyError) -> bool {
    matches!(e, PolyError::Value(m) if m.starts_with(COEFF_EXP_ERROR))
}

/// `(c, b)` for `expr = c*x**b`; a `ValueError` when it is not of that
/// form (`_get_coeff_exp`).
pub fn get_coeff_exp(expr: &Basic, x: &Basic) -> PolyResult<(Basic, Basic)> {
    let (c, m) = coeff_mul(&expand_power_base(&powsimp(expr)?)?, x)?;
    if m.is_empty() {
        return Ok((c, zero()));
    }
    if m.len() > 1 {
        return Err(value_error(&format!("{}: {}", COEFF_EXP_ERROR, expr)));
    }
    let f: &Basic = &m[0];
    if f.is_pow() {
        if f.args()[0] != *x {
            return Err(value_error(COEFF_EXP_ERROR));
        }
        return Ok((c, f.args()[1].clone()));
    }
    if f == x {
        return Ok((c, one()));
    }
    Err(value_error(&format!("{}: {}", COEFF_EXP_ERROR, expr)))
}

/// The exponents of `x` in `expr` (`_exponents`).
pub(super) fn exponents(expr: &Basic, x: &Basic) -> Vec<Basic> {
    fn walk(e: &Basic, x: &Basic, res: &mut Vec<Basic>) {
        if e == x {
            if !res.contains(&Basic::one()) {
                res.push(Basic::one());
            }
            return;
        }
        if e.is_pow() && e.args()[0] == *x {
            let ex: Basic = e.args()[1].clone();
            if !res.contains(&ex) {
                res.push(ex);
            }
            return;
        }
        for a in e.args() {
            walk(a, x, res);
        }
    }
    let mut res: Vec<Basic> = Vec::new();
    walk(expr, x, &mut res);
    res
}

/// The types of the functions of `expr` with `x` (`_functions`).
pub(super) fn functions(expr: &Basic, x: &Basic) -> HashSet<String> {
    expr.preorder()
        .iter()
        .filter(|e| is_function_node(e) && !free_of(e, x))
        .map(|e| e.class_name().to_string())
        .collect()
}

/// The numbers `a` such that the substitution `x -> x + a` would
/// (hopefully) simplify `expr` (`_find_splitting_points`).
pub fn find_splitting_points(expr: &Basic, x: &Basic) -> PolyResult<Vec<Basic>> {
    let p: Basic = Wild::new("p", vec![x.clone()], vec![], &[]).0;
    let q: Basic = Wild::new("q", vec![x.clone()], vec![], &[]).0;
    let pattern: Basic = a2(&m2(&p, x)?, &q)?;
    fn innermost(e: &Basic, pattern: &Basic, p: &Basic, q: &Basic, res: &mut Vec<Basic>) -> PolyResult<()> {
        if crate::core::logic::is_boolean(e) || is_tuple_like(e) {
            return Ok(());
        }
        let m = crate::core::matching::match_pattern(e, pattern, &[], false)?;
        if let Some(m) = m.filter(|m| !m.is_empty()) {
            let get = |w: &Basic| m.iter().find(|(k, _)| k == w).map(|(_, v)| v.clone());
            let pv: Basic = get(p).unwrap_or_else(Basic::zero);
            if pv != Basic::zero() {
                let qv: Basic = get(q).unwrap_or_else(Basic::zero);
                let point: Basic = d2(&ng(&qv)?, &pv)?;
                if !res.contains(&point) {
                    res.push(point);
                }
                return Ok(());
            }
        }
        if e.is_atom() {
            return Ok(());
        }
        for a in e.args() {
            innermost(a, pattern, p, q, res)?;
        }
        Ok(())
    }
    let mut res: Vec<Basic> = Vec::new();
    innermost(expr, &pattern, &p, &q, &mut res)?;
    Ok(res)
}

/// Whether a node is not an `Expr` of the Python core (tuples and the
/// pairs of a `Piecewise`).
pub(super) fn is_tuple_like(e: &Basic) -> bool {
    matches!(e.head(), Head::Tuple | Head::ExprCondPair)
}

/// `f` as `fac * po * g` with `fac` constant, `po = x**s` and `g` the rest
/// (`_split_mul`).
pub fn split_mul(f: &Basic, x: &Basic) -> PolyResult<(Basic, Basic, Basic)> {
    let mut fac: Basic = one();
    let mut po: Basic = one();
    let mut g: Basic = one();
    let f: Basic = expand_power_base(f)?;
    for a in mul_args(&f) {
        if a == *x {
            po = m2(&po, x)?;
        } else if free_of(&a, x) {
            fac = m2(&fac, &a)?;
        } else {
            if a.is_pow() && free_of(&a.args()[1], x) {
                let (base, ex) = (a.args()[0].clone(), a.args()[1].clone());
                let (mut c, mut t) = coeff_mul(&base, x)?;
                if t != [x.clone()] {
                    (c, t) = coeff_mul(&expand_mul(&base)?, x)?;
                }
                if t == [x.clone()] {
                    po = m2(&po, &p2(x, &ex)?)?;
                    fac = m2(&fac, &unpolarify(&polarify(&p2(&c, &ex)?, false)?, false)?)?;
                    continue;
                }
            }
            g = m2(&g, &a)?;
        }
    }
    Ok((fac, po, g))
}

/// The factors of `f`, an integer power repeated (`_mul_args`).
pub(super) fn mul_args_repeated(f: &Basic) -> PolyResult<Vec<Basic>> {
    let mut gs: Vec<Basic> = Vec::new();
    for g in mul_args(f) {
        if g.is_pow() && is_integer_node(&g.args()[1]) {
            let Some(mut n) = int_value(&g.args()[1]) else {
                gs.push(g);
                continue;
            };
            let mut base: Basic = g.args()[0].clone();
            if n < 0 {
                n = -n;
                base = d2(&one(), &base)?;
            }
            for _ in 0..n {
                gs.push(base.clone());
            }
        } else {
            gs.push(g);
        }
    }
    Ok(gs)
}

/// All the ways to write `f` as a product of two factors; `None` when it
/// has fewer than two (`_mul_as_two_parts`).
pub(super) fn mul_as_two_parts(f: &Basic) -> PolyResult<Option<Vec<(Basic, Basic)>>> {
    let gs: Vec<Basic> = mul_args_repeated(f)?;
    if gs.len() < 2 {
        return Ok(None);
    }
    if gs.len() == 2 {
        return Ok(Some(vec![(gs[0].clone(), gs[1].clone())]));
    }
    let mut found: Vec<(Basic, Basic)> = Vec::new();
    let rest: Vec<usize> = (1..gs.len()).collect();
    for size in 0..rest.len() {
        for chosen in combinations(&rest, size) {
            let mut first: Vec<Basic> = vec![gs[0].clone()];
            first.extend(chosen.iter().map(|&i| gs[i].clone()));
            let second: Vec<Basic> = rest
                .iter()
                .filter(|i| !chosen.contains(i))
                .map(|&i| gs[i].clone())
                .collect();
            let pair: (Basic, Basic) = (mul_n(&first)?, mul_n(&second)?);
            if !found.contains(&pair) {
                found.push(pair);
            }
        }
    }
    Ok(Some(found))
}

/// `itertools.combinations(items, k)`, in its order.
pub(super) fn combinations(items: &[usize], k: usize) -> Vec<Vec<usize>> {
    let mut out: Vec<Vec<usize>> = Vec::new();
    let n: usize = items.len();
    if k > n {
        return out;
    }
    let mut idx: Vec<usize> = (0..k).collect();
    loop {
        out.push(idx.iter().map(|&i| items[i]).collect());
        let mut i: isize = k as isize - 1;
        while i >= 0 && idx[i as usize] == i as usize + n - k {
            i -= 1;
        }
        if i < 0 {
            return out;
        }
        idx[i as usize] += 1;
        for j in (i as usize + 1)..k {
            idx[j] = idx[j - 1] + 1;
        }
    }
}

/// `(C, h)` with `h` a G-function of argument `z**n` and `g = C*h`
/// ([L], page 150, equation (5)) (`_inflate_g`).
pub(super) fn inflate_g(g: &Basic, n: i64) -> PolyResult<(Basic, Basic)> {
    let nn: Basic = int(n);
    let inflate = |params: &[Basic]| -> PolyResult<Vec<Basic>> {
        let mut out: Vec<Basic> = Vec::new();
        for a in params {
            for i in 0..n {
                out.push(d2(&a2(a, &int(i))?, &nn)?);
            }
        }
        Ok(out)
    };
    let v: Basic = int(g_ap(g).len() as i64 - g_bq(g).len() as i64);
    let mut c: Basic = p2(&nn, &a2(&a2(&one(), &meijerg_nu(g)?)?, &d2(&v, &int(2))?)?)?;
    c = d2(&c, &p2(&m2(&int(2), &pi())?, &m2(&int(n - 1), &meijerg_delta(g)?)?)?)?;
    let h: Basic = g_(
        &inflate(&g_an(g))?,
        &inflate(&g_aother(g))?,
        &inflate(&g_bm(g))?,
        &inflate(&g_bother(g))?,
        &m2(&p2(&g_argument(g), &nn)?, &p2(&nn, &m2(&nn, &v)?)?)?,
    )?;
    Ok((c, h))
}

/// The G-function of the inverse argument ([L], section 5.2)
/// (`_flip_g`).
pub(super) fn flip_g(g: &Basic) -> R {
    let tr = |params: &[Basic]| -> PolyResult<Vec<Basic>> { params.iter().map(|a| s2(&one(), a)).collect() };
    g_(
        &tr(&g_bm(g))?,
        &tr(&g_bother(g))?,
        &tr(&g_an(g))?,
        &tr(&g_aother(g))?,
        &d2(&one(), &g_argument(g))?,
    )
}

pub(super) fn dummies() -> &'static Mutex<HashMap<(String, String), Basic>> {
    static D: OnceLock<Mutex<HashMap<(String, String), Basic>>> = OnceLock::new();
    D.get_or_init(|| Mutex::new(HashMap::new()))
}

pub(super) fn new_dummy(name: &str, positive: bool) -> Basic {
    if positive {
        Dummy::new(name, &[(Predicate::positive, true)]).0
    } else {
        Dummy::new(name, &[]).0
    }
}

/// The dummy of `name` and `token` (the same one each time), a new one
/// when it is in `expr` (`_dummy`).
pub(super) fn dummy(name: &str, token: &str, expr: &Basic, positive: bool) -> Basic {
    let d: Basic = dummy_(name, token, positive);
    if expr.free_symbols().contains(&d) {
        return new_dummy(name, positive);
    }
    d
}

pub(super) fn dummy_(name: &str, token: &str, positive: bool) -> Basic {
    let key: (String, String) = (
        name.to_string(),
        format!("{}{}", token, if positive { ":positive" } else { "" }),
    );
    let mut map = dummies().lock().unwrap_or_else(|e| e.into_inner());
    map.entry(key).or_insert_with(|| new_dummy(name, positive)).clone()
}

/// Whether `f`, written by G-functions on the positive reals, agrees with
/// them almost everywhere (`_is_analytic`).
pub(super) fn is_analytic(f: &Basic, x: &Basic) -> bool {
    !atoms_where(f, &|n| is_fn(n, &[Function::Heaviside, Function::Abs]))
        .iter()
        .any(|e| !free_of(e, x))
}

// ---------------------------------------------------------------------
// the simplification of the conditions

pub(super) fn is_relational(e: &Basic) -> bool {
    matches!(e.head(), Head::Relational(_))
}
pub(super) fn rel_op(e: &Basic) -> RelOp {
    match e.head() {
        Head::Relational(op) => *op,
        _ => unreachable!("a relation"),
    }
}
/// `And`, `Or`, `Not`, ... (`BooleanFunction`).
pub(super) fn is_boolean_function(e: &Basic) -> bool {
    crate::core::logic::is_boolean(e)
        && !is_relational(e)
        && !matches!(e.head(), Head::BooleanTrue | Head::BooleanFalse)
}
pub(super) fn rebuild(e: &Basic, args: Vec<Basic>) -> R {
    crate::core::function::rebuild_evaluated(e, args)
}
pub(super) fn replace_relations(e: &Basic, f: &dyn Fn(&Basic) -> R) -> R {
    crate::core::function::replace_where(e, &is_relational, f)
}

/// `-2*x + 1 < 0` as `x > 1/2` (`_canonical_coeff`).
pub(super) fn canonical_coeff(node: &Basic) -> R {
    if !is_relational(node) {
        return Ok(node.clone());
    }
    let rel: Basic = crate::core::relational::canonical(node)?;
    let (lhs, rhs) = (&rel.args()[0], &rel.args()[1]);
    let (b, rest) = {
        let (c, rest) = crate::core::expr::as_coeff_add(lhs);
        if c.as_rational().is_some() {
            (c, rest)
        } else {
            (zero(), lhs.clone())
        }
    };
    let (m, lhs) = crate::functions::elementary::piecewise::as_coeff_mul_rational(&rest);
    if m == zero() || !is_rational(&m) {
        return Ok(rel);
    }
    let rhs: Basic = d2(&s2(rhs, &b)?, &m)?;
    let mut op: RelOp = rel_op(&rel);
    if yes(&m, Predicate::negative) {
        op = op.reversed();
    }
    crate::core::relational::evaluate_relation(op, &lhs, &rhs)
}

/// The exponents of `e` when it is a product of rational powers of positive
/// symbols (at least one), `None` otherwise (`_positive_monomial`).
fn positive_monomial(e: &Basic) -> Option<Vec<(Basic, Rat)>> {
    let mut exponents: Vec<(Basic, Rat)> = Vec::new();
    for factor_ in mul_args(e) {
        let (base, exponent): (Basic, Basic) = if factor_.is_pow() {
            (factor_.args()[0].clone(), factor_.args()[1].clone())
        } else {
            (factor_, one())
        };
        if !base.is_symbol() || !yes(&base, Predicate::positive) {
            return None;
        }
        let q: Rat = rat_of(&exponent)?;
        match exponents.iter_mut().find(|(s, _)| *s == base) {
            Some(entry) => entry.1 = &entry.1 + &q,
            None => exponents.push((base, q)),
        }
    }
    (!exponents.is_empty()).then_some(exponents)
}

/// A relation of the conditions in a readable form: the rational content of a
/// sum divided out (`re(a)/2 + re(b)/2 > 0` as `re(a) + re(b) > 0`), a
/// difference as a comparison (`re(a) - re(b) > 0` as `re(a) > re(b)`), and a
/// monomial in positive symbols compared with a positive number by its lowest
/// root, the negative powers multiplied out (`b**2/a**2 < 1` as `b < a`, which
/// holds for `a, b > 0` only) (`_readable_relation`).
fn readable_relation(node: &Basic) -> R {
    use crate::core::relational::evaluate_relation;
    if !is_relational(node) {
        return Ok(node.clone());
    }
    let op: RelOp = rel_op(node);
    let (mut lhs, mut rhs) = (node.args()[0].clone(), node.args()[1].clone());
    let Some(bound) = rat_of(&rhs) else {
        return Ok(node.clone());
    };
    if lhs.is_add() {
        let (content, primitive) = crate::core::expr::primitive(&lhs)?;
        if rat_of(&content).is_some_and(|c| c > Rat::ZERO && c != Rat::ONE) {
            rhs = d2(&rhs, &content)?;
            lhs = primitive;
        }
        if rhs == zero() && lhs.is_add() && lhs.args().len() == 2 {
            let first: (Basic, Basic) = crate::core::expr::as_coeff_mul(&lhs.args()[0]);
            let second: (Basic, Basic) = crate::core::expr::as_coeff_mul(&lhs.args()[1]);
            if first.0 != zero() && first.0 == ng(&second.0)? {
                let (bigger, smaller) = if yes(&first.0, Predicate::positive) {
                    (first.1, second.1)
                } else {
                    (second.1, first.1)
                };
                return evaluate_relation(op, &bigger, &smaller);
            }
        }
        return evaluate_relation(op, &lhs, &rhs);
    }
    let Some(exponents_) = positive_monomial(&lhs) else {
        return Ok(node.clone());
    };
    if bound <= Rat::ZERO || (exponents_.len() == 1 && exponents_[0].1 == Rat::ONE) {
        return Ok(node.clone());
    }
    let mut step: Rat = Rat::ZERO;
    for (_, e) in &exponents_ {
        step = gcd_fraction(&step, e);
    }
    if step == Rat::ZERO {
        // (every exponent zero: never of an evaluated product)
        return Ok(node.clone());
    }
    let mut above: Basic = one();
    let mut below: Basic = one();
    for (symbol, e) in &exponents_ {
        let quotient: Rat = e / &step;
        if *e > Rat::ZERO {
            above = m2(&above, &p2(symbol, &Basic::from_rational(quotient))?)?;
        } else if *e < Rat::ZERO {
            below = m2(&below, &p2(symbol, &Basic::from_rational(-quotient))?)?;
        }
    }
    let bound: Basic = p2(&rhs, &d2(&one(), &Basic::from_rational(step))?)?;
    canonical_coeff(&evaluate_relation(op, &above, &m2(&bound, &below)?)?)
}

/// The greatest common divisor of two rationals (of their absolute values)
/// (`_gcd_fraction`).
fn gcd_fraction(a: &Rat, b: &Rat) -> Rat {
    use crate::numbers::{denom, numer};
    let positive = |i: Int| if i < Int::ZERO { -i } else { i };
    let (an, ad, bn, bd) = (positive(numer(a)), denom(a), positive(numer(b)), denom(b));
    let n: Int = gcd_i(&an * &bd, &bn * &ad);
    if n == Int::ZERO {
        return Rat::ZERO;
    }
    Rat::from(n) / Rat::from(ad * bd)
}

/// A bound of a relation `lhs > c` (or `<`): its value and whether it is
/// strict (`_Bound`).
type Bound = (Basic, bool);

/// Whether the lower (`lower`) or upper bound `u` implies `v`
/// (`_stronger_lower`, `_stronger_upper`).
fn stronger(u: &Bound, v: &Bound, lower: bool) -> PolyResult<bool> {
    if u.0 == v.0 {
        return Ok(u.1 || !v.1);
    }
    Ok(is_true(&if lower { gt(&u.0, &v.0)? } else { lt(&u.0, &v.0)? }))
}

/// `(lhs, is_lower, bound)` of `lhs > c`, `lhs >= c`, `lhs < c` or `lhs <= c`
/// with a real number `c` (`_bound_of`).
fn bound_of(node: &Basic) -> Option<(Basic, bool, Bound)> {
    if !is_relational(node) {
        return None;
    }
    let op: RelOp = rel_op(node);
    if !matches!(op, RelOp::Lt | RelOp::Le | RelOp::Gt | RelOp::Ge) {
        return None;
    }
    let number = |e: &Basic| e.as_rational().is_some() || e.is_float();
    let (lhs, rhs) = (&node.args()[0], &node.args()[1]);
    if !number(rhs) || number(lhs) {
        return None;
    }
    Some((
        lhs.clone(),
        matches!(op, RelOp::Gt | RelOp::Ge),
        (rhs.clone(), matches!(op, RelOp::Gt | RelOp::Lt)),
    ))
}

/// The bounds on the same expression merged: in a conjunction the strongest
/// lower and upper bounds are kept (`re(s) > -2` and `re(s) > -1` as `re(s) >
/// -1`; an empty interval is `false`), in a disjunction the weakest of each
/// direction (`_merged_bounds`).
fn merged_bounds(cond: &Basic) -> R {
    if !matches!(cond.head(), Head::And | Head::Or) {
        return Ok(cond.clone());
    }
    let conjunction: bool = matches!(cond.head(), Head::And);
    let mut kept: Vec<((Basic, bool), Bound)> = Vec::new();
    let mut others: Vec<Basic> = Vec::new();
    for a in cond.args() {
        let a: Basic = merged_bounds(a)?;
        let Some((lhs, lower, bound)) = bound_of(&a) else {
            others.push(a);
            continue;
        };
        let key: (Basic, bool) = (lhs, lower);
        let Some(entry) = kept.iter_mut().find(|(k, _)| *k == key) else {
            kept.push((key, bound));
            continue;
        };
        let is_stronger: bool = stronger(&bound, &entry.1, lower)?;
        let is_weaker: bool = stronger(&entry.1, &bound, lower)?;
        if (conjunction && is_stronger) || (!conjunction && is_weaker) {
            entry.1 = bound;
        } else if !(is_stronger || is_weaker) {
            others.push(a);
        }
    }
    for ((lhs, lower), (value, strict)) in &kept {
        if conjunction && *lower {
            if let Some((_, (top, top_strict))) = kept.iter().find(|((l, low), _)| l == lhs && !low) {
                if is_true(&ge(value, top)?) && (value != top || *strict || *top_strict) {
                    return Ok(false_());
                }
            }
        }
        let op: RelOp = match (*lower, *strict) {
            (true, true) => RelOp::Gt,
            (true, false) => RelOp::Ge,
            (false, true) => RelOp::Lt,
            (false, false) => RelOp::Le,
        };
        others.push(crate::core::relational::evaluate_relation(op, lhs, value)?);
    }
    Ok(if conjunction { and_(&others) } else { or_(&others) })
}

/// The last passes of [`condsimp`]: `Eq(arg(p), 0)` as `p > 0`
/// ([`rel_touchup`]), the sectors of the principal argument as half planes
/// ([`argument_relation`]), the relations in readable forms
/// ([`readable_relation`]), the common conjuncts of a disjunction taken out
/// ([`factored`]) and the bounds merged ([`merged_bounds`]) (`_readable`).
fn readable(cond: &Basic) -> R {
    let mut cond: Basic = replace_relations(cond, &rel_touchup)?;
    cond = replace_relations(&cond, &argument_relation)?;
    cond = replace_relations(&cond, &canonical_coeff)?;
    cond = replace_relations(&cond, &readable_relation)?;
    merged_bounds(&factored(&cond))
}

/// A sector of the principal argument of a number `p` which is not polar as a
/// half plane: `Abs(arg(p)) < pi/2` as `re(p) > 0`, `Abs(arg(p)) <= pi/2` as
/// `re(p) >= 0` and `p != 0`, `Eq(Abs(arg(p)), 0)` as `p > 0` and
/// `Eq(Abs(arg(p)), pi/2)` as `Eq(re(p), 0)` and `p != 0` (`arg(0)` is not
/// defined: the conditions exclude `p = 0`) (`_argument_relation`).
fn argument_relation(node: &Basic) -> R {
    let op: RelOp = match node.head() {
        Head::Relational(op @ (RelOp::Lt | RelOp::Le | RelOp::Eq)) => *op,
        _ => return Ok(node.clone()),
    };
    let (lhs, rhs) = (&node.args()[0], &node.args()[1]);
    if !is_fn(lhs, &[Function::Abs]) || !is_fn(&lhs.args()[0], &[Function::Arg]) {
        return Ok(node.clone());
    }
    let p: &Basic = &lhs.args()[0].args()[0];
    if yes(p, Predicate::polar) || has_heads(p, &[Function::ExpPolar, Function::PolarLift]) {
        return Ok(node.clone());
    }
    if *rhs == d2(&pi(), &int(2))? {
        return match op {
            RelOp::Lt => gt(&re(p)?, &zero()),
            RelOp::Le => Ok(and_(&[ge(&re(p)?, &zero())?, ne(p, &zero())?])),
            _ => Ok(and_(&[eq(&re(p)?, &zero())?, ne(p, &zero())?])),
        };
    }
    if *rhs == zero() && op == RelOp::Eq {
        return gt(p, &zero());
    }
    Ok(node.clone())
}

/// `cond` with the absorbed terms left out (`A | (A & B)` as `A`, `A & (A |
/// B)` as `A`) and the conjuncts common to all the terms of a disjunction
/// taken out (`(A & B) | (A & C)` as `A & (B | C)`) (`_factored`).
fn factored(cond: &Basic) -> Basic {
    if !matches!(cond.head(), Head::And | Head::Or) {
        return cond.clone();
    }
    let conjunction: bool = matches!(cond.head(), Head::And);
    let args: Vec<Basic> = cond.args().iter().map(factored).collect();
    let is_dual = |a: &Basic| {
        if conjunction {
            matches!(a.head(), Head::Or)
        } else {
            matches!(a.head(), Head::And)
        }
    };
    let kept: Vec<Basic> = args
        .iter()
        .enumerate()
        .filter(|(i, a)| !(is_dual(a) && args.iter().enumerate().any(|(j, b)| j != *i && a.args().contains(b))))
        .map(|(_, a)| a.clone())
        .collect();
    if conjunction {
        return and_(&kept);
    }
    if kept.len() > 1 && kept.iter().all(|a| matches!(a.head(), Head::And)) {
        let common: Vec<Basic> = kept[0]
            .args()
            .iter()
            .filter(|c| kept[1..].iter().all(|a| a.args().contains(c)))
            .cloned()
            .collect();
        if !common.is_empty() {
            let rest: Vec<Basic> = kept
                .iter()
                .map(|a| {
                    let left: Vec<Basic> = a.args().iter().filter(|c| !common.contains(c)).cloned().collect();
                    and_(&left)
                })
                .collect();
            let mut conjuncts_: Vec<Basic> = common;
            conjuncts_.push(factored(&or_(&rest)));
            return and_(&conjuncts_);
        }
    }
    or_(&kept)
}

/// The rewriting rules of [`condsimp`], `(from, to)`.
pub(super) fn condsimp_rules() -> PolyResult<&'static Vec<(Basic, Basic)>> {
    static RULES: OnceLock<Vec<(Basic, Basic)>> = OnceLock::new();
    if let Some(r) = RULES.get() {
        return Ok(r);
    }
    let rules = make_condsimp_rules()?;
    Ok(RULES.get_or_init(|| rules))
}

pub(super) fn cond_wild_p() -> &'static Basic {
    static P: OnceLock<Basic> = OnceLock::new();
    P.get_or_init(|| Wild::new("p", vec![], vec![], &[]).0)
}
pub(super) fn cond_wild_q() -> &'static Basic {
    static Q: OnceLock<Basic> = OnceLock::new();
    Q.get_or_init(|| Wild::new("q", vec![], vec![], &[]).0)
}

pub(super) fn make_condsimp_rules() -> PolyResult<Vec<(Basic, Basic)>> {
    use crate::core::relational::rel;
    let p: &Basic = cond_wild_p();
    let q: &Basic = cond_wild_q();
    let and = |v: Vec<Basic>| Basic::new(Head::And, v);
    let or = |v: Vec<Basic>| Basic::new(Head::Or, v);
    let lt_ = |a: &Basic, b: &Basic| rel(RelOp::Lt, a, b);
    let le_ = |a: &Basic, b: &Basic| rel(RelOp::Le, a, b);
    let gt_ = |a: &Basic, b: &Basic| rel(RelOp::Gt, a, b);
    let eq_ = |a: &Basic, b: &Basic| rel(RelOp::Eq, a, b);
    let ne_ = |a: &Basic, b: &Basic| rel(RelOp::Ne, a, b);
    let pi: Basic = pi();
    let pi_2: Basic = d2(&pi, &int(2))?;
    let ap: Basic = arg_(p)?;
    let abs_ap: Basic = abs_(&ap)?;
    let two_ap: Basic = m2(&int(2), &ap)?;
    let p2_1: Basic = a2(&d2(&p2(p, &int(2))?, &int(2))?, &one())?;
    let ua = |e: &Basic| unbranched_argument(e);
    let i: Basic = imag();
    Ok(vec![
        // 0
        (or(vec![lt_(p, q), eq_(p, q)]), le(p, q)?),
        // 1
        (
            and(vec![le_(&abs_ap, &pi), le_(&abs_(&s2(&ap, &m2(&int(2), &pi)?)?)?, &pi)]),
            eq(&s2(&ap, &pi)?, &zero())?,
        ),
        // 2
        (
            and(vec![
                le_(&abs_(&a2(&two_ap, &pi)?)?, &pi),
                le_(&abs_(&s2(&two_ap, &pi)?)?, &pi),
            ]),
            eq(&ap, &zero())?,
        ),
        // 3
        (
            and(vec![
                lt_(&abs_(&a2(&two_ap, &pi)?)?, &pi),
                le_(&abs_(&s2(&two_ap, &pi)?)?, &pi),
            ]),
            false_(),
        ),
        // 4
        (
            and(vec![
                le_(&abs_(&s2(&ap, &pi_2)?)?, &pi_2),
                le_(&abs_(&a2(&ap, &pi_2)?)?, &pi_2),
            ]),
            eq(&ap, &zero())?,
        ),
        // 5
        (
            and(vec![
                le_(&abs_(&s2(&ap, &pi_2)?)?, &pi_2),
                lt_(&abs_(&a2(&ap, &pi_2)?)?, &pi_2),
            ]),
            false_(),
        ),
        // (SymPy's rule 6 gives true, its rules 12, 13 and 14 the half
        // plane re(p) > c as abs(p) > c and p**2 > 1, which hold at p = -3:
        // divergent integrals got a value)
        // 6
        (and(vec![lt_(&abs_ap, &pi), ne_(&abs_ap, &pi)]), lt(&abs_ap, &pi)?),
        // 7
        (
            or(vec![lt_(&abs_(&arg_(&p2_1)?)?, &pi), ne_(&d2(&one(), &p2_1)?, &zero())]),
            true_(),
        ),
        // 8
        (
            and(vec![
                le_(&abs_(&ua(p)?)?, &pi),
                le_(&abs_(&ua(&m2(&exp_polar(&m2(&m2(&int(-2), &pi)?, &i)?)?, p)?)?)?, &pi),
            ]),
            eq(&ua(&m2(&exp_polar(&m2(&ng(&i)?, &pi)?)?, p)?)?, &zero())?,
        ),
        // 9
        (
            and(vec![
                le_(&abs_(&ua(p)?)?, &pi_2),
                le_(&abs_(&ua(&m2(&exp_polar(&m2(&ng(&pi)?, &i)?)?, p)?)?)?, &pi_2),
            ]),
            eq(&ua(&m2(&exp_polar(&d2(&m2(&ng(&i)?, &pi)?, &int(2))?)?, p)?)?, &zero())?,
        ),
        // 11
        (
            and(vec![ne_(&p2(p, &int(2))?, &one()), gt_(&p2(p, &int(2))?, &one())]),
            gt(&p2(p, &int(2))?, &one())?,
        ),
        // 12
        (
            and(vec![
                ne_(&d2(&one(), p)?, &one()),
                gt_(&m2(&cos(&abs_ap)?, &abs_(p)?)?, &one()),
            ]),
            gt(&re(p)?, &one())?,
        ),
        // 13
        (
            and(vec![ne_(p, &int(2)), gt_(&m2(&cos(&abs_ap)?, &abs_(p)?)?, &int(2))]),
            gt(&re(p)?, &int(2))?,
        ),
        // 14
        (
            and(vec![
                lt_(&abs_ap, &pi_2),
                gt_(&m2(&cos(&abs_ap)?, &sqrt(&abs_(&p2(p, &int(2))?)?)?)?, &one()),
            ]),
            gt(&re(p)?, &one())?,
        ),
    ])
    // rule 10 of SymPy, Or(p <= q, And(p < q, r)) -> p <= q, has a boolean
    // wild, which the matcher of the core does not take: left out
}

/// `Eq(arg(p)**q, 0)` (or of the unbranched argument) as `p > 0`
/// (`_rel_touchup`).
pub(super) fn rel_touchup(node: &Basic) -> R {
    if !matches!(node.head(), Head::Relational(RelOp::Eq)) || node.args()[1] != zero() {
        return Ok(node.clone());
    }
    let lhs: &Basic = &node.args()[0];
    let p: &Basic = cond_wild_p();
    let q: &Basic = cond_wild_q();
    let mut m = crate::core::matching::match_pattern(lhs, &p2(&arg_(p)?, q)?, &[], false)?.filter(|m| !m.is_empty());
    if m.is_none() {
        m = crate::core::matching::match_pattern(lhs, &unbranched_argument(&p2(&polar_lift(p)?, q)?)?, &[], false)?
            .filter(|m| !m.is_empty());
    }
    let Some(m) = m else {
        if is_fn(lhs, &[Function::PeriodicArgument])
            && is(&lhs.args()[0], Predicate::polar) != Some(true)
            && lhs.args()[1] == oo()
        {
            return gt(&lhs.args()[0], &zero());
        }
        return Ok(node.clone());
    };
    let value: Basic = m
        .iter()
        .find(|(k, _)| k == p)
        .map(|(_, v)| v.clone())
        .unwrap_or_else(zero);
    gt(&value, &zero())
}

/// Naive simplifications of `cond` (`_condsimp`).
pub fn condsimp(cond: &Basic, first: bool) -> R {
    let mut cond: Basic = cond.clone();
    if first {
        cond = replace_relations(&cond, &canonical_coeff)?;
    }
    if !is_boolean_function(&cond) {
        return if first { readable(&cond) } else { Ok(cond) };
    }
    let args: Vec<Basic> = cond
        .args()
        .iter()
        .map(|a| condsimp(a, false))
        .collect::<PolyResult<_>>()?;
    cond = rebuild(&cond, args)?;
    let rules = condsimp_rules()?;
    let mut change: bool = true;
    while change {
        change = false;
        for (fro, to) in rules.iter() {
            if !fro.head().same_head(cond.head()) {
                continue;
            }
            let cargs: Vec<Basic> = cond.args().to_vec();
            for (n, arg1) in cargs.iter().enumerate() {
                let Some(m) =
                    crate::core::matching::match_pattern(arg1, &fro.args()[0], &[], false)?.filter(|m| !m.is_empty())
                else {
                    continue;
                };
                let otherargs: Vec<Basic> = fro.args()[1..]
                    .iter()
                    .map(|x| subs_map(x, &m))
                    .collect::<PolyResult<_>>()?;
                let mut otherlist: Vec<usize> = vec![n];
                for arg2 in &otherargs {
                    for (k, arg3) in cargs.iter().enumerate() {
                        if otherlist.contains(&k) {
                            continue;
                        }
                        if arg2 == arg3 {
                            otherlist.push(k);
                            break;
                        }
                    }
                }
                if otherlist.len() != otherargs.len() + 1 {
                    continue;
                }
                let mut newargs: Vec<Basic> = cargs
                    .iter()
                    .enumerate()
                    .filter(|(k, _)| !otherlist.contains(k))
                    .map(|(_, a)| a.clone())
                    .collect();
                newargs.push(subs_map(to, &m)?);
                cond = rebuild(&cond, newargs)?;
                change = true;
                break;
            }
            if !is_boolean_function(&cond) {
                break;
            }
        }
        if !is_boolean_function(&cond) {
            break;
        }
    }
    if first {
        return readable(&cond);
    }
    replace_relations(&cond, &rel_touchup)
}

/// The conditions evaluated again (`_eval_cond`).
pub(super) fn eval_cond(cond: &Basic) -> R {
    condsimp(&crate::core::function::doit(cond)?, true)
}

/// `f` without polar numbers, the relations of its `Piecewise` in the
/// canonical coefficient form; the polar arguments of branched functions which
/// are on the principal sheet are plain numbers ([`principal_arguments`])
/// (`_my_unpolarify`).
pub(super) fn my_unpolarify(f: &Basic) -> R {
    let mut e: Basic = crate::core::function::doit(&unpolarify(f, false)?)?;
    if has_exp_polar(&e) {
        e = principal_arguments(&e)?;
    }
    if e.preorder().iter().any(|n| is_fn(n, &[Function::LowerGamma])) {
        e = upper_gamma_sums(&e)?;
    }
    replace_relations(&e, &canonical_coeff)
}

/// `e` with the orders of the incomplete gamma functions which are polar
/// numbers made plain (both functions are single valued in the order:
/// `lowergamma(exp_polar(I*pi)*v, a)` is `lowergamma(-v, a)`), and the sums
/// `c*gamma(s) - c*lowergamma(s, z)` written `c*uppergamma(s, z)` (DLMF
/// 8.2.3), which is defined at the poles of `gamma(s)` too
/// (`upper_gamma_sums`).
///
/// Not in SymPy (integration round 32, MG1): the integral of
/// `exp(-a*exp(u))*exp(-u*v)` over `(0, oo)` (census `maxima/laplace:43`)
/// came out as `a**v*gamma(-v) - a**v*lowergamma(v*exp_polar(I*pi), a)`,
/// with a polar number which no later step accepted, undefined at the
/// integers `v` where the integral is `a**v*uppergamma(-v, a)`.
pub fn upper_gamma_sums(e: &Basic) -> R {
    use crate::functions::special::gamma_functions::{gamma, lowergamma, uppergamma};
    let polar_order = |node: &Basic| -> bool {
        is_fn(node, &[Function::LowerGamma, Function::UpperGamma]) && has_exp_polar(&node.args()[0])
    };
    let plain_order = |node: &Basic| -> R {
        let order: Basic = unpolarify(&node.args()[0], false)?;
        let argument: &Basic = &node.args()[1];
        if is_fn(node, &[Function::LowerGamma]) {
            lowergamma(&order, argument)
        } else {
            uppergamma(&order, argument)
        }
    };
    let e: Basic = crate::core::function::replace_where(e, &polar_order, &plain_order)?;
    let mut terms: Vec<Basic> = crate::core::expr::terms_of(&e);
    for i in 0..terms.len() {
        let term: Basic = terms[i].clone();
        let lowers: Vec<Basic> = crate::core::expr::factors_of(&term)
            .into_iter()
            .filter(|node| is_fn(node, &[Function::LowerGamma]))
            .collect();
        let [node] = lowers.as_slice() else {
            continue;
        };
        let (order, argument) = (&node.args()[0], &node.args()[1]);
        let coefficient: Basic = d2(&term, node)?;
        for j in 0..terms.len() {
            if j == i
                || !crate::core::expr::factors_of(&terms[j])
                    .iter()
                    .any(|factor| is_fn(factor, &[Function::Gamma]) && factor.args()[0] == *order)
            {
                continue;
            }
            let constant: Basic = d2(&terms[j], &gamma(order)?)?;
            if constant.preorder().iter().any(|n| is_fn(n, &[Function::LowerGamma]))
                || gammasimp(&a2(&coefficient, &constant)?)? != zero()
            {
                continue;
            }
            terms[j] = m2(&constant, &uppergamma(order, argument)?)?;
            terms[i] = zero();
            break;
        }
    }
    crate::core::add::add(&terms)
}

fn has_exp_polar(e: &Basic) -> bool {
    e.preorder().iter().any(|n| is_fn(n, &[Function::ExpPolar]))
}

/// The argument of `e`, a product of a positive factor and powers of
/// `exp_polar(I*t)` with numerical `t`, on the Riemann surface of the logarithm:
/// the sum of the `t` times their exponents; `None` for another expression
/// (`_polar_angle`).
fn polar_angle(e: &Basic) -> PolyResult<Option<Basic>> {
    let number = |t: &Basic| yes(t, Predicate::extended_real) && crate::core::assumptions::is_number(t);
    let mut angle: Basic = zero();
    for term in crate::core::expr::factors_of(e) {
        // (not as_base_exp, which writes exp_polar(I*t) as exp_polar(1)**(I*t))
        let (base, exponent): (Basic, Basic) = if term.is_pow() {
            (term.args()[0].clone(), term.args()[1].clone())
        } else {
            (term.clone(), one())
        };
        if is_fn(&base, &[Function::ExpPolar]) {
            let t: Basic = d2(&base.args()[0], &Basic::imaginary_unit())?;
            if !number(&t) || !number(&exponent) {
                return Ok(None);
            }
            angle = a2(&angle, &m2(&t, &exponent)?)?;
        } else if !yes(&term, Predicate::extended_positive) {
            return Ok(None);
        }
    }
    Ok(Some(angle))
}

/// `e` with each argument of a function which is a polar number of argument in
/// `(-pi, pi)` written as the plain number: the same point of the principal
/// sheet (the bug: `cos(x**2)*besselj(0, x)` over `(0, oo)` had `besseli(1/2,
/// exp_polar(I*pi/2)/8)` in its value, which `unpolarify` keeps in a branched
/// function). A polar number on another sheet (`exp_polar(3*I*pi/2)`) or on the
/// cut (`exp_polar(I*pi)`, a side of it) stays (`_principal_arguments`).
pub fn principal_arguments(e: &Basic) -> R {
    let principal = |argument: &Basic| -> R {
        if !has_exp_polar(argument) {
            return Ok(argument.clone());
        }
        let Some(angle) = polar_angle(argument)? else {
            return Ok(argument.clone());
        };
        let inside: Basic = and_(&[lt(&ng(&pi())?, &angle)?, lt(&angle, &pi())?]);
        if inside == true_() {
            unpolarify(argument, false)
        } else {
            Ok(argument.clone())
        }
    };
    let query = |n: &Basic| {
        matches!(n.head(), Head::Function(f) if *f != Function::ExpPolar) && n.args().iter().any(has_exp_polar)
    };
    crate::core::function::replace_where(e, &query, &|node| {
        let arguments: Vec<Basic> = node.args().iter().map(principal).collect::<PolyResult<_>>()?;
        if arguments.as_slice() == node.args() {
            return Ok(node.clone());
        }
        // (not evaluated, as the classes of Python: besselj(1/3, -I*u) stays)
        Ok(node.rebuild(arguments))
    })
}

pub(super) fn my_unpolarify_cond(cond: &Basic) -> R {
    eval_cond(&unpolarify(cond, false)?)
}

// ---------------------------------------------------------------------
// the theorems

/// `expr` brought nearer to its principal branch by removing superfluous
/// factors (to the principal branch with `full_pb`)
/// (`_my_principal_branch`).
///
/// For a G-function of period `2*pi` (single valued, `exp(-z)`) a coefficient
/// whose sheet is not known is written as the plain number `unpolarify(expr)`,
/// the point of the principal sheet: the function is the same on every sheet
/// (not in SymPy, which keeps `exp_polar(I*pi)*polar_lift(3 - p)`: the integral
/// of `exp(-p*t)*sinh(t)**3` over `(0, oo)` had the condition `Abs(arg(3 - p) +
/// pi) < pi/2`, false for every real `p`, where `re(p) > 3` is the condition of
/// the integral of `exp(-(p - 3)*t)`).
pub(super) fn my_principal_branch(expr: &Basic, period: &Basic, full_pb: bool) -> R {
    let res: Basic = crate::functions::elementary::polar::principal_branch(expr, period)?;
    if has_heads(&res, &[Function::PrincipalBranch]) && *period == m2(&int(2), &pi())? {
        return crate::functions::elementary::polar::unpolarify(expr, false);
    }
    if full_pb {
        return Ok(res);
    }
    crate::core::function::replace_where(&res, &|n| is_fn(n, &[Function::PrincipalBranch]), &|n| {
        Ok(n.args()[0].clone())
    })
}

pub(super) fn shifted(params: &[Basic], by: &dyn Fn(&Basic) -> R) -> PolyResult<Vec<Basic>> {
    params.iter().map(by).collect()
}

/// The integral of `fac*po*g` over `(0, oo)` as that of `C*G`, `G` with
/// argument `a*x` (`_rewrite_saxena_1`).
pub(super) fn rewrite_saxena_1(fac: &Basic, po: &Basic, g: &Basic, x: &Basic) -> PolyResult<(Basic, Basic)> {
    let (_, s) = get_coeff_exp(po, x)?;
    let (a, b) = get_coeff_exp(&g_argument(g), x)?;
    let a: Basic = my_principal_branch(&a, &meijerg_get_period(g)?, false)?;
    let c: Basic = d2(
        fac,
        &m2(&abs_(&b)?, &p2(&a, &s2(&d2(&a2(&s, &one())?, &b)?, &one())?)?)?,
    )?;
    let shift: Basic = d2(&a2(&one(), &s)?, &b)?;
    let tr = |c: &Basic| -> R { s2(&a2(c, &shift)?, &one()) };
    Ok((
        c,
        g_(
            &shifted(&g_an(g), &tr)?,
            &shifted(&g_aother(g), &tr)?,
            &shifted(&g_bm(g), &tr)?,
            &shifted(&g_bother(g), &tr)?,
            &m2(&a, x)?,
        )?,
    ))
}

pub(super) fn abs_ua(e: &Basic) -> R {
    abs_(&unbranched_argument(e)?)
}

/// The condition under which the integral of `g` over `(0, oo)` exists
/// ([L], section 5.6.1); with `helper` whether the integral over
/// `(1, oo)` exists (`_check_antecedents_1`).
pub(super) fn check_antecedents_1(g: &Basic, x: &Basic, helper: bool) -> R {
    let delta: Basic = meijerg_delta(g)?;
    let (eta, _) = get_coeff_exp(&g_argument(g), x)?;
    let (m, n, p, q) = (g_bm(g).len(), g_an(g).len(), g_ap(g).len(), g_bq(g).len());
    if p > q {
        // the integral of G(eta*x) is that of x**(-2)*G'(x/eta), G' the
        // flipped function, and x**(-2) lowers its parameters by 2 (SymPy
        // leaves the factor out: exp(-1/x)/sqrt(x) had the integral
        // -2*sqrt(pi) over (0, oo), where it diverges)
        let tr = |c: &Basic| -> R { s2(&int(-1), c) };
        let flipped: Basic = g_(
            &shifted(&g_bm(g), &tr)?,
            &shifted(&g_bother(g), &tr)?,
            &shifted(&g_an(g), &tr)?,
            &shifted(&g_aother(g), &tr)?,
            &d2(x, &eta)?,
        )?;
        return check_antecedents_1(&flipped, x, false);
    }
    let mut tmp: Vec<Basic> = Vec::new();
    for b in g_bm(g) {
        tmp.push(lt(&ng(&re(&b)?)?, &one())?);
    }
    for a in g_an(g) {
        tmp.push(lt(&one(), &s2(&one(), &re(&a)?)?)?);
    }
    let cond_3: Basic = and_(&tmp);
    let (pi_, qi) = (p as i64, q as i64);
    let cond_4: Basic = gt(
        &a2(&ng(&re(&meijerg_nu(g)?)?)?, &rational(qi + 1 - pi_, 2))?,
        &int(qi - pi_),
    )?;
    let mut conds: Vec<Basic> = Vec::new();
    // case 1
    let tmp1: Vec<Basic> = vec![boolean(1 <= n), boolean(p < q), boolean(1 <= m)];
    let tmp2: Vec<Basic> = vec![
        boolean(1 <= p),
        boolean(1 <= m),
        boolean(q == p + 1),
        boolean(!(n == 0 && m == p + 1)),
    ];
    let mut tmp3: Vec<Basic> = vec![boolean(1 <= p), boolean(q == p)];
    let dq: Rat = rat_of(&delta).ok_or_else(|| type_error("delta is rational"))?;
    // ceiling(delta/2)
    let ceil: i64 = {
        let to = |i: Int| i64::try_from(i).map_err(|_| type_error("delta too large"));
        let num: i64 = to(crate::numbers::numer(&dq))?;
        let den: i64 = 2 * to(crate::numbers::denom(&dq))?;
        -((-num).div_euclid(den))
    };
    let ua_eta: Basic = abs_ua(&eta)?;
    for k in 0..(ceil + 1).max(0) {
        tmp3.push(ne(&ua_eta, &m2(&s2(&delta, &int(2 * k))?, &pi())?)?);
    }
    let delta_pi: Basic = m2(&delta, &pi())?;
    let common: Vec<Basic> = vec![gt(&delta, &zero())?, lt(&ua_eta, &delta_pi)?];
    let extra: Vec<Basic> = if helper {
        Vec::new()
    } else {
        vec![ne(&eta, &zero())?, cond_3.clone()]
    };
    for t in [tmp1, tmp2, tmp3] {
        let mut all: Vec<Basic> = t;
        all.extend(common.iter().cloned());
        all.extend(extra.iter().cloned());
        conds.push(and_(&all));
    }
    // case 2
    let extra: Vec<Basic> = if helper { Vec::new() } else { vec![cond_3.clone()] };
    let mut c: Vec<Basic> = vec![
        boolean(n == 0),
        boolean(p < m),
        boolean(m <= q),
        lt(&ua_eta, &delta_pi)?,
    ];
    c.extend(extra);
    conds.push(and_(&c));
    // case 3
    let extra: Vec<Basic> = if helper {
        Vec::new()
    } else {
        vec![cond_3.clone(), cond_4]
    };
    let mut c: Vec<Basic> = vec![
        boolean(p < q),
        boolean(1 <= m),
        gt(&delta, &zero())?,
        eq(&ua_eta, &delta_pi)?,
    ];
    c.extend(extra.iter().cloned());
    conds.push(and_(&c));
    let mut c: Vec<Basic> = vec![boolean(pi_ <= qi - 2), eq(&delta, &zero())?, eq(&ua_eta, &zero())?];
    c.extend(extra);
    conds.push(and_(&c));
    // the extra case from the Wolfram functions site
    let mut case_extra: Vec<Basic> = vec![
        boolean(p == q),
        eq(&delta, &zero())?,
        eq(&unbranched_argument(&eta)?, &zero())?,
        ne(&eta, &zero())?,
    ];
    if !helper {
        case_extra.push(cond_3.clone());
    }
    let mut total: Basic = zero();
    for (a, b) in g_ap(g).iter().zip(g_bq(g).iter()) {
        total = a2(&total, &s2(b, a)?)?;
    }
    case_extra.push(lt(&re(&total)?, &zero())?);
    conds.push(and_(&case_extra));
    let mut case_extra_2: Vec<Basic> = vec![and_(&[gt(&delta, &zero())?, lt(&ua_eta, &delta_pi)?])];
    if !helper {
        case_extra_2.push(cond_3);
    }
    conds.push(and_(&case_extra_2));
    Ok(or_(&conds))
}

/// The integral of `g` over `(0, oo)`, the conditions assumed
/// (`_int0oo_1`).
pub(super) fn int0oo_1(g: &Basic, x: &Basic) -> R {
    let (eta, _) = get_coeff_exp(&g_argument(g), x)?;
    let mut res: Basic = d2(&one(), &eta)?;
    for b in g_bm(g) {
        res = m2(&res, &gamma(&a2(&b, &one())?)?)?;
    }
    for a in g_an(g) {
        res = m2(&res, &gamma(&s2(&s2(&one(), &a)?, &one())?)?)?;
    }
    for b in g_bother(g) {
        res = d2(&res, &gamma(&s2(&s2(&one(), &b)?, &one())?)?)?;
    }
    for a in g_aother(g) {
        res = d2(&res, &gamma(&a2(&a, &one())?)?)?;
    }
    gammasimp(&unpolarify(&res, false)?)
}

pub(super) fn gcd_i128(a: i128, b: i128) -> i128 {
    if b == 0 {
        a.abs()
    } else {
        gcd_i128(b, a % b)
    }
}

/// The integral of `fac*po*g1*g2` over `(0, oo)` as that of `C*f1*f2`
/// with G-functions of arguments `c*x`; `None` when the exponents are not
/// rational (`_rewrite_saxena`).
pub(super) fn rewrite_saxena(
    fac: &Basic,
    po: &Basic,
    g1: &Basic,
    g2: &Basic,
    x: &Basic,
    full_pb: bool,
) -> PolyResult<Option<(Basic, Basic, Basic)>> {
    let pb = |g: &Basic| -> R {
        let (a, b) = get_coeff_exp(&g_argument(g), x)?;
        let [an, aother, bm, bother] = lists(g);
        g_(
            &an,
            &aother,
            &bm,
            &bother,
            &m2(&my_principal_branch(&a, &meijerg_get_period(g)?, full_pb)?, &p2(x, &b)?)?,
        )
    };
    let (_, s) = get_coeff_exp(po, x)?;
    let (_, mut b1) = get_coeff_exp(&g_argument(g1), x)?;
    let (_, mut b2) = get_coeff_exp(&g_argument(g2), x)?;
    let mut g1: Basic = g1.clone();
    let mut g2: Basic = g2.clone();
    if is_true(&lt(&b1, &zero())?) {
        b1 = ng(&b1)?;
        g1 = flip_g(&g1)?;
    }
    if is_true(&lt(&b2, &zero())?) {
        b2 = ng(&b2)?;
        g2 = flip_g(&g2)?;
    }
    let (Some(r1q), Some(r2q)) = (rat_of(&b1), rat_of(&b2)) else {
        return Ok(None);
    };
    if b1 == zero() || b2 == zero() {
        return Ok(None);
    }
    let to = |i: Int| -> PolyResult<i128> { i128::try_from(i).map_err(|_| type_error("exponent too large")) };
    let (m1, n1) = (to(crate::numbers::numer(&r1q))?, to(crate::numbers::denom(&r1q))?);
    let (m2_, n2) = (to(crate::numbers::numer(&r2q))?, to(crate::numbers::denom(&r2q))?);
    let (u, v) = (m1 * n2, m2_ * n1);
    let tau: i128 = u / gcd_i128(u, v) * v;
    let r1: i64 = (tau / u) as i64;
    let r2: i64 = (tau / v) as i64;
    let (c1, g1) = inflate_g(&g1, r1)?;
    let (c2, g2) = inflate_g(&g2, r2)?;
    let g1: Basic = pb(&g1)?;
    let g2: Basic = pb(&g2)?;
    let mut fac: Basic = m2(&m2(fac, &c1)?, &c2)?;
    let (a1, b) = get_coeff_exp(&g_argument(&g1), x)?;
    let (a2_, _) = get_coeff_exp(&g_argument(&g2), x)?;
    // arbitrarily the x**s part goes to g1
    let exponent: Basic = s2(&d2(&a2(&s, &one())?, &b)?, &one())?;
    fac = d2(&fac, &m2(&abs_(&b)?, &p2(&a1, &exponent)?)?)?;
    let tr = |c: &Basic| -> R { a2(c, &exponent) };
    let f1: Basic = g_(
        &shifted(&g_an(&g1), &tr)?,
        &shifted(&g_aother(&g1), &tr)?,
        &shifted(&g_bm(&g1), &tr)?,
        &shifted(&g_bother(&g1), &tr)?,
        &m2(&a1, x)?,
    )?;
    let [an, aother, bm, bother] = lists(&g2);
    let f2: Basic = g_(&an, &aother, &bm, &bother, &m2(&a2_, x)?)?;
    Ok(Some((powdenest_polar(&fac)?, f1, f2)))
}

pub(super) fn positive(e: &Basic) -> Basic {
    boolean(yes(e, Predicate::positive))
}
pub(super) fn negative(e: &Basic) -> Basic {
    boolean(yes(e, Predicate::negative))
}

/// Whether `g` is a `G^{p,0}_{p,p}`, which vanishes for `|z| > 1` (no poles to
/// the left of the contour: [L], section 5.2; `H(1 - z)`, `(1 - z)**a*H(1 -
/// z)`) (`_left_supported`).
fn left_supported(g: &Basic) -> bool {
    let [an, aother, bm, bother] = meijerg_lists(g);
    an.is_empty() && bother.is_empty() && bm.len() == aother.len() && !bm.is_empty()
}

/// Whether `g` is a `G^{0,p}_{p,p}`, which vanishes for `|z| < 1` (`H(z - 1)`,
/// `(z - 1)**a*H(z - 1)`) (`_right_supported`).
fn right_supported(g: &Basic) -> bool {
    let [an, aother, bm, bother] = meijerg_lists(g);
    bm.is_empty() && aother.is_empty() && an.len() == bother.len() && !an.is_empty()
}

/// The pair of G-functions of the same integral after the substitution `x ->
/// 1/x`: `Integral(G_1(sigma*x)*G_2(omega*x), (x, 0, oo)) =
/// sigma**(-2)*Integral(G_1'(x/sigma)*G_2'(x/omega), (x, 0, oo))`, the
/// G-functions flipped ([L], section 5.2) and the factor `x**(-2)` of the
/// Jacobian taken into the first one (its parameters lowered by 2)
/// (`_inverted`).
fn inverted(g1: &Basic, g2: &Basic, x: &Basic) -> PolyResult<(Basic, Basic)> {
    let lowered = |c: &Basic| -> R { s2(c, &int(2)) };
    let reciprocal: Basic = d2(&one(), x)?;
    let f1_: Basic = replace_symbol(&flip_g(g1)?, x, &reciprocal)?;
    let f1_: Basic = g_(
        &shifted(&g_an(&f1_), &lowered)?,
        &shifted(&g_aother(&f1_), &lowered)?,
        &shifted(&g_bm(&f1_), &lowered)?,
        &shifted(&g_bother(&f1_), &lowered)?,
        &g_argument(&f1_),
    )?;
    Ok((f1_, replace_symbol(&flip_g(g2)?, x, &reciprocal)?))
}

/// A sufficient condition for the theorem of [`int0oo`] when `gl` is a
/// `G^{u,0}_{u,u}(sigma*x)`, which vanishes for `x > 1/sigma` (`valid`: the
/// parameters of both functions do not differ by positive integers, condition
/// (1) of [P]).
///
/// The integral is over `(0, 1/sigma)` only, so nothing at infinity matters,
/// and [P] (section 2.24.1) has no case for it when the other function `go`
/// (of argument `omega*x`) is outside the sector of its Mellin–Barnes
/// integral: `exp(x)`, `besseli(0, x)`, `sqrt(2 - x)` or `elliptic_k(x)` times
/// `heaviside(1 - x)` were refused. The theorem holds for them: for `p < q`
/// the residue series of `go` (the poles of its `b_j`, `j <= m`) converges for
/// every `x`, uniformly on `[0, 1/sigma]`, and its integral term by term
/// against the Mellin transform of `gl` is the residue series of the
/// G-function of the result ([L], section 5.6, Slater's theorem); for `p = q`
/// the series converges for `|omega*x| < 1`, so for `|omega| < sigma`, and up
/// to `|omega| = sigma` by Abel's theorem when the product is integrable at `x
/// = 1/sigma`: `gl` behaves there as `(1 - sigma*x)**(-rho)` and `go`, on the
/// ray `|arg(omega)| = c^* pi` of its singular point, as a function regular
/// there plus `(1 - omega*x)**(-mu)` times one (the exponents of its
/// differential equation at the singular point are `0, 1, ..., p - 2` and
/// `-mu`).
///
/// The conditions: `sigma > 0`, `Re(rho) < 1` (`gl` integrable at its end),
/// `Re(1 + d_h + b_j) > 0` (condition (2) of [P]: the product integrable at
/// 0), and `p < q, m >= 1`, or `p = q` and `|omega| < sigma` or (`|omega| =
/// sigma`, `|arg(omega)| = c^* pi`, `Re(mu + rho) < 1`). For `p > q` (`go`
/// only has an asymptotic expansion at 0) the cases 2 and 10 of [P] are
/// complete. Sufficient, not necessary: an integral over a range where `go`
/// has its singular point inside is left to the cases of [P]
/// (`_truncated_conditions`).
fn truncated_conditions(gl: &Basic, go: &Basic, x: &Basic, valid: &Basic) -> R {
    let (sigma, _) = get_coeff_exp(&g_argument(gl), x)?;
    let (omega, _) = get_coeff_exp(&g_argument(go), x)?;
    let (m, n, p, q) = (g_bm(go).len(), g_an(go).len(), g_ap(go).len(), g_bq(go).len());
    let rho: Basic = a2(&meijerg_nu(gl)?, &one())?;
    let mu: Basic = a2(&a2(&meijerg_nu(go)?, &rational(p as i64 - q as i64, 2))?, &one())?;
    if !yes(&sigma, Predicate::positive) || p > q || (p < q && m == 0) {
        return Ok(false_());
    }
    let mut conds: Vec<Basic> = vec![valid.clone(), lt(&re(&rho)?, &one())?];
    for d in g_bm(gl) {
        for b in g_bm(go) {
            conds.push(gt(&re(&a2(&a2(&one(), &d)?, &b)?)?, &zero())?);
        }
    }
    if p == q {
        let cstar: i64 = m as i64 + n as i64 - p as i64;
        conds.push(or_(&[
            lt(&abs_(&omega)?, &sigma)?,
            and_(&[
                eq(&abs_(&omega)?, &sigma)?,
                eq(&abs_ua(&omega)?, &m2(&int(cstar), &pi())?)?,
                lt(&re(&a2(&mu, &rho)?)?, &one())?,
            ]),
        ]));
    }
    Ok(and_(&conds))
}

/// The conditions of [`truncated_conditions`] for whichever of `g1` and `g2`
/// vanishes on one side of a point: for `x > 1/sigma` directly, for `x <
/// 1/sigma` after the substitution `x -> 1/x` ([`inverted`]), which turns a
/// `G^{0,u}_{u,u}` into a `G^{u,0}_{u,u}` (`_truncation_cases`).
fn truncation_cases(g1: &Basic, g2: &Basic, x: &Basic, valid: &Basic) -> R {
    let mut conds: Vec<Basic> = Vec::new();
    if left_supported(g1) {
        conds.push(truncated_conditions(g1, g2, x, valid)?);
    }
    if left_supported(g2) {
        conds.push(truncated_conditions(g2, g1, x, valid)?);
    }
    if right_supported(g1) || right_supported(g2) {
        let (h1, h2) = inverted(g1, g2, x)?;
        if left_supported(&h1) {
            conds.push(truncated_conditions(&h1, &h2, x, valid)?);
        }
        if left_supported(&h2) {
            conds.push(truncated_conditions(&h2, &h1, x, valid)?);
        }
    }
    Ok(or_(&conds))
}

/// The condition under which the theorem for the integral of the product
/// of two G-functions applies: the cases of [P], section 2.24.1, and four
/// of [L] (`_check_antecedents`).
pub(super) fn check_antecedents(g1: &Basic, g2: &Basic, x: &Basic) -> R {
    let (sigma, _) = get_coeff_exp(&g_argument(g1), x)?;
    let (omega, _) = get_coeff_exp(&g_argument(g2), x)?;
    let len = |v: Vec<Basic>| int(v.len() as i64);
    let (s, t, u, v) = (len(g_bm(g1)), len(g_an(g1)), len(g_ap(g1)), len(g_bq(g1)));
    let (m, n, p, q) = (len(g_bm(g2)), len(g_an(g2)), len(g_ap(g2)), len(g_bq(g2)));
    let bstar: Basic = s2(&a2(&s, &t)?, &d2(&a2(&u, &v)?, &int(2))?)?;
    let cstar: Basic = s2(&a2(&m, &n)?, &d2(&a2(&p, &q)?, &int(2))?)?;
    let rho: Basic = a2(&a2(&meijerg_nu(g1)?, &d2(&s2(&u, &v)?, &int(2))?)?, &one())?;
    let mu: Basic = a2(&a2(&meijerg_nu(g2)?, &d2(&s2(&p, &q)?, &int(2))?)?, &one())?;
    let q_p: Basic = s2(&q, &p)?;
    let v_u: Basic = s2(&v, &u)?;
    let phi: Basic = s2(&q_p, &v_u)?;
    let eta: Basic = s2(&s2(&s2(&one(), &v_u)?, &mu)?, &rho)?;
    let ua_omega: Basic = abs_ua(&omega)?;
    let ua_sigma: Basic = abs_ua(&sigma)?;
    let psi: Basic = d2(&a2(&m2(&pi(), &s2(&s2(&q, &m)?, &n)?)?, &ua_omega)?, &q_p)?;
    let theta: Basic = d2(&a2(&m2(&pi(), &s2(&s2(&v, &s)?, &t)?)?, &ua_sigma)?, &v_u)?;

    let c1: bool = {
        let mut ok: bool = true;
        'outer: for g in [g1, g2] {
            for i in g_an(g) {
                for j in g_bm(g) {
                    let diff: Basic = s2(&i, &j)?;
                    if yes(&diff, Predicate::integer) && yes(&diff, Predicate::positive) {
                        ok = false;
                        break 'outer;
                    }
                }
            }
        }
        ok
    };
    let c1: Basic = boolean(c1);
    let mut c2v: Vec<Basic> = Vec::new();
    for i in g_bm(g1) {
        for j in g_bm(g2) {
            c2v.push(gt(&re(&a2(&a2(&one(), &i)?, &j)?)?, &zero())?);
        }
    }
    let c2: Basic = and_(&c2v);
    let mut c3v: Vec<Basic> = Vec::new();
    for i in g_an(g1) {
        for j in g_an(g2) {
            c3v.push(lt(&re(&a2(&a2(&one(), &i)?, &j)?)?, &int(2))?);
        }
    }
    let c3: Basic = and_(&c3v);
    let m32: Basic = rational(-3, 2);
    let p_q: Basic = s2(&p, &q)?;
    let u_v: Basic = s2(&u, &v)?;
    let cn = |params: Vec<Basic>, k: &Basic, w: &Basic, minus_one: bool| -> R {
        let mut out: Vec<Basic> = Vec::new();
        for i in params {
            let mut inner: Basic = a2(&one(), &i)?;
            if minus_one {
                inner = s2(&inner, &one())?;
            }
            out.push(gt(&s2(&m2(k, &re(&inner)?)?, &re(w)?)?, &m32)?);
        }
        Ok(and_(&out))
    };
    let c4: Basic = cn(g_an(g1), &p_q, &mu, true)?;
    let c5: Basic = cn(g_bm(g1), &p_q, &mu, false)?;
    let c6: Basic = cn(g_an(g2), &u_v, &rho, true)?;
    let c7: Basic = cn(g_bm(g2), &u_v, &rho, false)?;
    let inner: Basic = a2(
        &a2(&m2(&s2(&rho, &one())?, &q_p)?, &m2(&v_u, &q_p)?)?,
        &m2(&s2(&mu, &one())?, &v_u)?,
    )?;
    let two_re: Basic = m2(&int(2), &re(&inner)?)?;
    let c8: Basic = gt(&a2(&abs_(&phi)?, &two_re)?, &zero())?;
    let c9: Basic = gt(&s2(&abs_(&phi)?, &two_re)?, &zero())?;
    let bstar_pi: Basic = m2(&bstar, &pi())?;
    let cstar_pi: Basic = m2(&cstar, &pi())?;
    let c10: Basic = lt(&ua_sigma, &bstar_pi)?;
    let c11: Basic = eq(&ua_sigma, &bstar_pi)?;
    let c12: Basic = lt(&ua_omega, &cstar_pi)?;
    let c13: Basic = eq(&ua_omega, &cstar_pi)?;

    // the condition c14 as other people have read [P]
    let z0: Basic = exp(&m2(&m2(&ng(&a2(&bstar, &cstar)?)?, &pi())?, &imag())?)?;
    let zos: Basic = unpolarify(&d2(&m2(&z0, &omega)?, &sigma)?, false)?;
    let zso: Basic = unpolarify(&d2(&m2(&z0, &sigma)?, &omega)?, false)?;
    let mrvu: Basic = s2(&a2(&a2(&mu, &rho)?, &v)?, &u)?;
    let mrqp: Basic = s2(&a2(&a2(&mu, &rho)?, &q)?, &p)?;
    let c14: Basic = if zos == d2(&one(), &zso)? {
        and_(&[
            eq(&phi, &zero())?,
            le(&a2(&bstar, &cstar)?, &one())?,
            or_(&[ne(&zos, &one())?, lt(&re(&mrvu)?, &one())?, lt(&re(&mrqp)?, &one())?]),
        ])
    } else {
        let cond = |w: &Basic| -> R {
            // abs(arg(1 - w)) < pi, avoiding arg(0)
            if *w == one() {
                return Ok(false_());
            }
            lt(&abs_(&arg_(&s2(&one(), w)?)?)?, &pi())
        };
        let c14: Basic = and_(&[
            eq(&phi, &zero())?,
            le(&a2(&s2(&bstar, &one())?, &cstar)?, &zero())?,
            or_(&[
                and_(&[ne(&zos, &one())?, cond(&zos)?]),
                and_(&[lt(&re(&mrvu)?, &one())?, eq(&zos, &one())?]),
            ]),
        ]);
        let c14_alt: Basic = and_(&[
            eq(&phi, &zero())?,
            le(&a2(&s2(&cstar, &one())?, &bstar)?, &zero())?,
            or_(&[
                and_(&[ne(&zso, &one())?, cond(&zso)?]),
                and_(&[lt(&re(&mrqp)?, &one())?, eq(&zso, &one())?]),
            ]),
        ]);
        or_(&[c14, c14_alt])
    };

    let c15_attempt = || -> R {
        let aw: Basic = p2(&abs_(&omega)?, &d2(&one(), &q_p)?)?;
        let asg: Basic = p2(&abs_(&sigma)?, &d2(&one(), &v_u)?)?;
        let lambda_c: Basic = a2(
            &m2(&m2(&q_p, &aw)?, &cos(&psi)?)?,
            &m2(&m2(&v_u, &asg)?, &cos(&theta)?)?,
        )?;
        if !is_false(&eval_cond(&gt(&lambda_c, &zero())?)?) {
            return gt(&lambda_c, &zero());
        }
        let lambda_s0 = |k1: &Basic, k2: &Basic| -> R {
            a2(
                &m2(&m2(&m2(k1, &q_p)?, &aw)?, &sin(&psi)?)?,
                &m2(&m2(&m2(k2, &v_u)?, &asg)?, &sin(&theta)?)?,
            )
        };
        let us: Basic = unbranched_argument(&sigma)?;
        let uo: Basic = unbranched_argument(&omega)?;
        let (o, mo) = (one(), int(-1));
        let lambda_s: Basic = piecewise(&[
            (
                m2(&lambda_s0(&o, &o)?, &lambda_s0(&mo, &mo)?)?,
                and_(&[eq(&us, &zero())?, eq(&uo, &zero())?]),
            ),
            (
                m2(&lambda_s0(&sign(&uo)?, &o)?, &lambda_s0(&sign(&uo)?, &mo)?)?,
                and_(&[eq(&us, &zero())?, ne(&uo, &zero())?]),
            ),
            (
                m2(&lambda_s0(&o, &sign(&us)?)?, &lambda_s0(&mo, &sign(&us)?)?)?,
                and_(&[ne(&us, &zero())?, eq(&uo, &zero())?]),
            ),
            (lambda_s0(&sign(&uo)?, &sign(&us)?)?, true_()),
        ])?;
        Ok(or_(&[
            gt(&lambda_c, &zero())?,
            and_(&[
                eq(&lambda_c, &zero())?,
                ne(&lambda_s, &zero())?,
                gt(&re(&eta)?, &int(-1))?,
            ]),
            and_(&[
                eq(&lambda_c, &zero())?,
                eq(&lambda_s, &zero())?,
                gt(&re(&eta)?, &zero())?,
            ]),
        ]))
    };
    let c15: Basic = match c15_attempt() {
        Ok(c) => c,
        Err(PolyError::Type(_)) => false_(),
        Err(e) => return Err(e),
    };

    let b = |v: bool| boolean(v);
    let s_pos = positive(&s);
    let t_pos = positive(&t);
    let m_pos = positive(&m);
    let n_pos = positive(&n);
    let bs_pos = positive(&bstar);
    let cs_pos = positive(&cstar);
    let sig_pos = positive(&sigma);
    let om_pos = positive(&omega);
    let mut conds: Vec<Basic> = Vec::new();
    let mn_st: bool = m2(&m2(&m2(&m, &n)?, &s)?, &t)? != zero();
    let (e0, z_) = (|a: &Basic, b: &Basic| eq(a, b), zero());
    let re_rho_1: Basic = lt(&re(&rho)?, &one())?;
    let re_mu_1: Basic = lt(&re(&mu)?, &one())?;
    // 1
    conds.push(and_(&[
        b(mn_st),
        bs_pos.clone(),
        cs_pos.clone(),
        c1.clone(),
        c2.clone(),
        c3.clone(),
        c10.clone(),
        c12.clone(),
    ]));
    // 2
    conds.push(and_(&[
        e0(&u, &v)?,
        e0(&bstar, &z_)?,
        cs_pos.clone(),
        sig_pos.clone(),
        re_rho_1.clone(),
        c1.clone(),
        c2.clone(),
        c3.clone(),
        c12.clone(),
    ]));
    // 3
    conds.push(and_(&[
        e0(&p, &q)?,
        e0(&cstar, &z_)?,
        bs_pos.clone(),
        om_pos.clone(),
        re_mu_1.clone(),
        c1.clone(),
        c2.clone(),
        c3.clone(),
        c10.clone(),
    ]));
    // 4
    conds.push(and_(&[
        e0(&p, &q)?,
        e0(&u, &v)?,
        e0(&bstar, &z_)?,
        e0(&cstar, &z_)?,
        sig_pos.clone(),
        om_pos.clone(),
        re_mu_1.clone(),
        re_rho_1.clone(),
        ne(&sigma, &omega)?,
        c1.clone(),
        c2.clone(),
        c3.clone(),
    ]));
    // case 5 of [P] (Re(mu + rho) < 1 for sigma != omega) is left out: it
    // gave (1 - 2*x)**(-3/2)*(1 - x)**2 over (0, 1/2), which diverges, the
    // value -1/(12*sqrt(pi)); its integrals are those of
    // truncation_cases (the singular point of the one at the end of the
    // range of the other, for sigma == omega)
    conds.push(truncation_cases(g1, g2, x, &c1)?);
    let cs_ge0: Basic = ge(&cstar, &z_)?;
    let bs_ge0: Basic = ge(&bstar, &z_)?;
    // 6
    conds.push(and_(&[
        gt(&p, &q)?,
        s_pos.clone(),
        bs_pos.clone(),
        cs_ge0.clone(),
        c1.clone(),
        c2.clone(),
        c3.clone(),
        c5.clone(),
        c10.clone(),
        c13.clone(),
    ]));
    // 7
    conds.push(and_(&[
        lt(&p, &q)?,
        t_pos.clone(),
        bs_pos.clone(),
        cs_ge0.clone(),
        c1.clone(),
        c2.clone(),
        c3.clone(),
        c4.clone(),
        c10.clone(),
        c13.clone(),
    ]));
    // 8
    conds.push(and_(&[
        gt(&u, &v)?,
        m_pos.clone(),
        cs_pos.clone(),
        bs_ge0.clone(),
        c1.clone(),
        c2.clone(),
        c3.clone(),
        c7.clone(),
        c11.clone(),
        c12.clone(),
    ]));
    // 9
    conds.push(and_(&[
        lt(&u, &v)?,
        n_pos.clone(),
        cs_pos.clone(),
        bs_ge0.clone(),
        c1.clone(),
        c2.clone(),
        c3.clone(),
        c6.clone(),
        c11.clone(),
        c12.clone(),
    ]));
    // 10
    conds.push(and_(&[
        gt(&p, &q)?,
        e0(&u, &v)?,
        e0(&bstar, &z_)?,
        cs_ge0.clone(),
        sig_pos.clone(),
        re_rho_1.clone(),
        c1.clone(),
        c2.clone(),
        c3.clone(),
        c5.clone(),
        c13.clone(),
    ]));
    // 11
    conds.push(and_(&[
        lt(&p, &q)?,
        e0(&u, &v)?,
        e0(&bstar, &z_)?,
        cs_ge0.clone(),
        sig_pos.clone(),
        re_rho_1.clone(),
        c1.clone(),
        c2.clone(),
        c3.clone(),
        c4.clone(),
        c13.clone(),
    ]));
    // 12
    conds.push(and_(&[
        e0(&p, &q)?,
        gt(&u, &v)?,
        bs_ge0.clone(),
        e0(&cstar, &z_)?,
        om_pos.clone(),
        re_mu_1.clone(),
        c1.clone(),
        c2.clone(),
        c3.clone(),
        c7.clone(),
        c11.clone(),
    ]));
    // 13
    conds.push(and_(&[
        e0(&p, &q)?,
        lt(&u, &v)?,
        bs_ge0.clone(),
        e0(&cstar, &z_)?,
        om_pos.clone(),
        re_mu_1.clone(),
        c1.clone(),
        c2.clone(),
        c3.clone(),
        c6.clone(),
        c11.clone(),
    ]));
    // 14
    conds.push(and_(&[
        lt(&p, &q)?,
        gt(&u, &v)?,
        bs_ge0.clone(),
        cs_ge0.clone(),
        c1.clone(),
        c2.clone(),
        c3.clone(),
        c4.clone(),
        c7.clone(),
        c11.clone(),
        c13.clone(),
    ]));
    // 15
    conds.push(and_(&[
        gt(&p, &q)?,
        lt(&u, &v)?,
        bs_ge0.clone(),
        cs_ge0.clone(),
        c1.clone(),
        c2.clone(),
        c3.clone(),
        c5.clone(),
        c6.clone(),
        c11.clone(),
        c13.clone(),
    ]));
    // condition (14) of cases 16 and 17 is for phi = 0, where the phases of
    // the oscillations at the end (infinity for 17) are of the same order
    // and may cancel; for phi != 0 the integral converges when the
    // oscillating terms do (condition 9 for 17, |phi| in it: the amplitude
    // x**(alpha - 1 + (rho - 1/2)/(v - u) + (mu - 1/2)/(q - p)) against the
    // faster phase), the algebraic terms of the one against the oscillating
    // terms of the other (conditions 4 and 6) and the algebraic ones
    // together (condition 3); as SymPy read it (14) required phi = 0, and
    // cos(x**2)*besselj(0, x) over (0, oo) was refused. (REDUCE's tst14
    // takes Re(mu + rho + v - u) < 1 for phi != 0, which depends on the
    // factor the power of x is put in.)
    let c14_16_17: Basic = or_(&[c14.clone(), ne(&phi, &z_)?]);
    // 16
    conds.push(and_(&[
        gt(&p, &q)?,
        gt(&u, &v)?,
        bs_ge0.clone(),
        cs_ge0.clone(),
        c1.clone(),
        c2.clone(),
        c3.clone(),
        c5.clone(),
        c7.clone(),
        c8,
        c11.clone(),
        c13.clone(),
        c14_16_17.clone(),
    ]));
    // 17
    conds.push(and_(&[
        lt(&p, &q)?,
        lt(&u, &v)?,
        bs_ge0.clone(),
        cs_ge0.clone(),
        c1.clone(),
        c2.clone(),
        c3.clone(),
        c4.clone(),
        c6.clone(),
        c9,
        c11.clone(),
        c13.clone(),
        c14_16_17.clone(),
    ]));
    let phi_pos = positive(&phi);
    let phi_neg = negative(&phi);
    let bs_neg = negative(&bstar);
    let cs_neg = negative(&cstar);
    // 18
    conds.push(and_(&[
        e0(&t, &z_)?,
        s_pos.clone(),
        bs_pos.clone(),
        phi_pos.clone(),
        c1.clone(),
        c2.clone(),
        c10.clone(),
    ]));
    // 19
    conds.push(and_(&[
        e0(&s, &z_)?,
        t_pos.clone(),
        bs_pos.clone(),
        phi_neg.clone(),
        c1.clone(),
        c3.clone(),
        c10.clone(),
    ]));
    // 20
    conds.push(and_(&[
        e0(&n, &z_)?,
        m_pos.clone(),
        cs_pos.clone(),
        phi_neg,
        c1.clone(),
        c2.clone(),
        c12.clone(),
    ]));
    // 21
    conds.push(and_(&[
        e0(&m, &z_)?,
        n_pos.clone(),
        cs_pos.clone(),
        phi_pos,
        c1.clone(),
        c3.clone(),
        c12.clone(),
    ]));
    // 22
    conds.push(and_(&[
        e0(&m2(&s, &t)?, &z_)?,
        bs_pos.clone(),
        cs_pos.clone(),
        c1.clone(),
        c2.clone(),
        c3.clone(),
        c10.clone(),
        c12.clone(),
    ]));
    // 23
    conds.push(and_(&[
        e0(&m2(&m, &n)?, &z_)?,
        bs_pos.clone(),
        cs_pos.clone(),
        c1.clone(),
        c2.clone(),
        c3.clone(),
        c10.clone(),
        c12.clone(),
    ]));

    // the cases of [Luke1969], not covered by Prudnikov's: the integral
    // exists from 0 to a > 0, G1 decays exponentially at infinity and the
    // Mellin transform of G2 exists (E1; E2 to E4 by symmetry). The other
    // function may oscillate at the end where the first one does not
    // decay (on the edge of its sector, p > q for G2 at 0 in E1): its
    // oscillations against the powers of the first one there are
    // conditions 5, 4, 7 and 6 of [P] (SymPy leaves them out, and gave
    // x*exp(-3/(2*x))*besselj(1/3, x), which grows as x**(1/2)*cos(x), a
    // value over (0, oo))
    let mt1_exists: Basic = check_antecedents_1(g1, x, true)?;
    let mt2_exists: Basic = check_antecedents_1(g2, x, true)?;
    conds.push(and_(&[
        mt2_exists.clone(),
        e0(&t, &z_)?,
        lt(&u, &s)?,
        bs_pos.clone(),
        c10.clone(),
        c1.clone(),
        c2.clone(),
        c3.clone(),
        or_(&[le(&p, &q)?, c12.clone(), c5]),
    ]));
    conds.push(and_(&[
        mt2_exists,
        e0(&s, &z_)?,
        lt(&v, &t)?,
        bs_pos.clone(),
        c10.clone(),
        c1.clone(),
        c2.clone(),
        c3.clone(),
        or_(&[ge(&p, &q)?, c12.clone(), c4]),
    ]));
    conds.push(and_(&[
        mt1_exists.clone(),
        e0(&n, &z_)?,
        lt(&p, &m)?,
        cs_pos.clone(),
        c12.clone(),
        c1.clone(),
        c2.clone(),
        c3.clone(),
        or_(&[le(&u, &v)?, c10.clone(), c7]),
    ]));
    conds.push(and_(&[
        mt1_exists,
        e0(&m, &z_)?,
        lt(&q, &n)?,
        cs_pos.clone(),
        c12.clone(),
        c1.clone(),
        c2.clone(),
        c3.clone(),
        or_(&[ge(&u, &v)?, c10.clone(), c6]),
    ]));

    // a short cut when one of these holds: the rest are corner cases
    let r: Basic = or_(&conds);
    if !is_false(&eval_cond(&r)?) {
        return Ok(r);
    }

    let phi0: Basic = e0(&phi, &z_)?;
    let lt_ua = |a: &Basic, k: &Basic| -> R { lt(a, &m2(k, &pi())?) };
    let mnp1: Basic = a2(&s2(&a2(&m, &n)?, &p)?, &one())?;
    let mnq1: Basic = a2(&s2(&a2(&m, &n)?, &q)?, &one())?;
    let stu1: Basic = a2(&s2(&a2(&s, &t)?, &u)?, &one())?;
    let stv1: Basic = a2(&s2(&a2(&s, &t)?, &v)?, &one())?;
    // 24
    conds.push(and_(&[
        gt(&a2(&m, &n)?, &p)?,
        e0(&t, &z_)?,
        phi0.clone(),
        s_pos.clone(),
        bs_pos.clone(),
        cs_neg.clone(),
        lt_ua(&ua_omega, &mnp1)?,
        c1.clone(),
        c2.clone(),
        c10.clone(),
        c14.clone(),
        c15.clone(),
    ]));
    // 25
    conds.push(and_(&[
        gt(&a2(&m, &n)?, &q)?,
        e0(&s, &z_)?,
        phi0.clone(),
        t_pos.clone(),
        bs_pos.clone(),
        cs_neg.clone(),
        lt_ua(&ua_omega, &mnq1)?,
        c1.clone(),
        c3.clone(),
        c10.clone(),
        c14.clone(),
        c15.clone(),
    ]));
    // the upper bound (c* + 1)*pi of cases 26 and 27 (that of the symmetric
    // cases 32 and 33) was missing, as in SymPy
    let cs1: Basic = a2(&cstar, &one())?;
    // 26
    conds.push(and_(&[
        e0(&p, &s2(&q, &one())?)?,
        e0(&t, &z_)?,
        phi0.clone(),
        s_pos.clone(),
        bs_pos.clone(),
        cs_ge0.clone(),
        lt(&cstar_pi, &ua_omega)?,
        lt_ua(&ua_omega, &cs1)?,
        c1.clone(),
        c2.clone(),
        c10.clone(),
        c14.clone(),
        c15.clone(),
    ]));
    // 27
    conds.push(and_(&[
        e0(&p, &a2(&q, &one())?)?,
        e0(&s, &z_)?,
        phi0.clone(),
        t_pos.clone(),
        bs_pos.clone(),
        cs_ge0.clone(),
        lt(&cstar_pi, &ua_omega)?,
        lt_ua(&ua_omega, &cs1)?,
        c1.clone(),
        c3.clone(),
        c10.clone(),
        c14.clone(),
        c15.clone(),
    ]));
    // 28
    conds.push(and_(&[
        lt(&p, &s2(&q, &one())?)?,
        e0(&t, &z_)?,
        phi0.clone(),
        s_pos.clone(),
        bs_pos.clone(),
        cs_ge0.clone(),
        lt(&cstar_pi, &ua_omega)?,
        lt_ua(&ua_omega, &mnp1)?,
        c1.clone(),
        c2.clone(),
        c10.clone(),
        c14.clone(),
        c15.clone(),
    ]));
    // 29
    conds.push(and_(&[
        gt(&p, &a2(&q, &one())?)?,
        e0(&s, &z_)?,
        phi0.clone(),
        t_pos.clone(),
        bs_pos.clone(),
        cs_ge0.clone(),
        lt(&cstar_pi, &ua_omega)?,
        lt_ua(&ua_omega, &mnq1)?,
        c1.clone(),
        c3.clone(),
        c10.clone(),
        c14.clone(),
        c15.clone(),
    ]));
    // [P] has s + t > u (as in the symmetric case 24): with the bound on
    // arg(sigma) this differs from SymPy's s + t > 0 for s + t = u only,
    // whose values agree with quadrature (G^{1,0}_{1,2}, G^{2,0}_{2,3},
    // G^{1,1}_{2,3} times exp(-x)*x**d at random parameters)
    // 30
    conds.push(and_(&[
        e0(&n, &z_)?,
        phi0.clone(),
        gt(&a2(&s, &t)?, &z_)?,
        m_pos.clone(),
        cs_pos.clone(),
        bs_neg.clone(),
        lt_ua(&ua_sigma, &stu1)?,
        c1.clone(),
        c2.clone(),
        c12.clone(),
        c14.clone(),
        c15.clone(),
    ]));
    // 31
    conds.push(and_(&[
        e0(&m, &z_)?,
        phi0.clone(),
        gt(&a2(&s, &t)?, &v)?,
        n_pos.clone(),
        cs_pos.clone(),
        bs_neg.clone(),
        lt_ua(&ua_sigma, &stv1)?,
        c1.clone(),
        c3.clone(),
        c12.clone(),
        c14.clone(),
        c15.clone(),
    ]));
    let bs1: Basic = a2(&bstar, &one())?;
    // 32
    conds.push(and_(&[
        e0(&n, &z_)?,
        phi0.clone(),
        e0(&u, &s2(&v, &one())?)?,
        m_pos.clone(),
        cs_pos.clone(),
        bs_ge0.clone(),
        lt(&bstar_pi, &ua_sigma)?,
        lt_ua(&ua_sigma, &bs1)?,
        c1.clone(),
        c2.clone(),
        c12.clone(),
        c14.clone(),
        c15.clone(),
    ]));
    // 33
    conds.push(and_(&[
        e0(&m, &z_)?,
        phi0.clone(),
        e0(&u, &a2(&v, &one())?)?,
        n_pos.clone(),
        cs_pos.clone(),
        bs_ge0.clone(),
        lt(&bstar_pi, &ua_sigma)?,
        lt_ua(&ua_sigma, &bs1)?,
        c1.clone(),
        c3.clone(),
        c12.clone(),
        c14.clone(),
        c15.clone(),
    ]));
    // 34
    conds.push(and_(&[
        e0(&n, &z_)?,
        phi0.clone(),
        lt(&u, &s2(&v, &one())?)?,
        m_pos,
        cs_pos.clone(),
        bs_ge0.clone(),
        lt(&bstar_pi, &ua_sigma)?,
        lt_ua(&ua_sigma, &stu1)?,
        c1.clone(),
        c2,
        c12.clone(),
        c14.clone(),
        c15.clone(),
    ]));
    // 35
    conds.push(and_(&[
        e0(&m, &z_)?,
        phi0,
        gt(&u, &a2(&v, &one())?)?,
        n_pos,
        cs_pos,
        bs_ge0,
        lt(&bstar_pi, &ua_sigma)?,
        lt_ua(&ua_sigma, &stv1)?,
        c1,
        c3,
        c12,
        c14,
        c15,
    ]));
    Ok(or_(&conds))
}

/// The integral of `g1*g2` over `(0, oo)` as a G-function, the conditions
/// assumed ([L], section 5.6.2, equation (1)). With `polar` (not in SymPy) the
/// argument is the quotient of the polar coefficients, on its sheet: the
/// coefficients of the single valued G-functions are plain numbers
/// ([`my_principal_branch`]), and `a*c`, the quotient for `exp(-a*x)/(x +
/// c)`, is on the principal sheet where `arg(a) + arg(c)` is beyond `pi`
/// (sympy/sympy#32178 MD2) (`_int0oo`).
pub(super) fn int0oo(g1: &Basic, g2: &Basic, x: &Basic, polar: bool) -> R {
    let (eta, _) = get_coeff_exp(&g_argument(g1), x)?;
    let (omega, _) = get_coeff_exp(&g_argument(g2), x)?;
    let negs = |params: Vec<Basic>| -> PolyResult<Vec<Basic>> { params.iter().map(ng).collect() };
    let mut a1: Vec<Basic> = negs(g_bm(g1))?;
    a1.extend(g_an(g2));
    let mut a2_: Vec<Basic> = g_aother(g2);
    a2_.extend(negs(g_bother(g1))?);
    let mut b1: Vec<Basic> = negs(g_an(g1))?;
    b1.extend(g_bm(g2));
    let mut b2: Vec<Basic> = g_bother(g2);
    b2.extend(negs(g_aother(g1))?);
    let argument: Basic = if polar {
        d2(&polar_lift(&omega)?, &polar_lift(&eta)?)?
    } else {
        d2(&omega, &eta)?
    };
    d2(&g_(&a1, &a2_, &b1, &b2, &argument)?, &eta)
}

// ---------------------------------------------------------------------
// the rewriting as G-functions

/// A term `C * x**s * G` of a rewriting: `(C, s, G)`.
pub type GTerm = (Basic, Basic, Basic);
/// The terms of a rewriting and the condition under which they hold.
pub type Rewriting = (Vec<GTerm>, Basic);

/// Whether a caught error is one of Python's `except` classes and not a
/// part which is not ported (which passes through).
pub(super) fn not_ported(e: &PolyError) -> bool {
    matches!(e, PolyError::NotImplemented(m) if m.starts_with(crate::error::NOT_PORTED_PREFIX))
}

/// A binding with its numbers lifted to polar ones and its exponents
/// unpolarified (`_polar_binding`).
pub(super) fn polar_binding(value: &Basic) -> R {
    if crate::core::logic::is_boolean(value) || is_tuple_like(value) {
        return Ok(value.clone());
    }
    unpolarify(&polarify(value, true)?, true)
}

/// `f` as a sum of G-functions by the table (`_rewrite_table`).
pub(super) fn rewrite_table(f: &Basic, x: &Basic) -> PolyResult<Option<Rewriting>> {
    let z: &Basic = &table_symbols().z;
    let fz: Basic = subs(f, x, z)?;
    let table = lookup_table()?;
    let Some(entries) = table.get(&mytype(&fz, z)) else {
        return rewrite_by_rule(f, x);
    };
    for entry in entries {
        let Some(matched) =
            crate::core::matching::match_pattern(&fz, &entry.formula, &[], false)?.filter(|m| !m.is_empty())
        else {
            continue;
        };
        let sb: Vec<(Basic, Basic)> = matched
            .iter()
            .map(|(k, v)| Ok((k.clone(), polar_binding(v)?)))
            .collect::<PolyResult<_>>()?;
        match entry_hint(entry, &sb) {
            Ok(true) => {}
            Ok(false) | Err(PolyError::Type(_)) => continue,
            Err(e) => return Err(e),
        }
        let cond: Basic = match subs_map(&entry.cond, &sb).and_then(|c| unpolarify(&c, false)) {
            Ok(c) => c,
            // a condition b > 0 of a number which is not real
            Err(PolyError::Type(_)) => continue,
            Err(e) => return Err(e),
        };
        if is_false(&eval_cond(&cond)?) {
            continue;
        }
        if let Some(res) = matched_terms(entry, &sb, x)?.filter(|r| !r.is_empty()) {
            return Ok(Some((res, cond)));
        }
    }
    rewrite_by_rule(f, x)
}

/// The terms of a matched formula in `x`; `None` when one of them fails: the
/// other terms alone are not the function (SymPy drops the term and returns
/// the others) (`_entry_terms`).
fn matched_terms(entry: &TableEntry, sb: &[(Basic, Basic)], x: &Basic) -> PolyResult<Option<Vec<GTerm>>> {
    let z: &Basic = &table_symbols().z;
    let mut res: Vec<GTerm> = Vec::new();
    for (fac, g) in entry_terms(entry, sb)? {
        let attempt = || -> PolyResult<(Basic, Basic, Basic)> {
            let value: Basic = unpolarify(&subs(&subs_map(&fac, sb)?, z, x)?, true)?;
            let (coeff, power) = get_coeff_exp(&value, x)?;
            let h: Basic = replace_symbol(&subs_g(&g, sb)?, z, x)?;
            Ok((coeff, power, h))
        };
        let (coeff, power, h) = match attempt() {
            Ok(v) => v,
            Err(e) if is_value_error(&e) => return Ok(None),
            Err(e) => return Err(e),
        };
        if has_infinity(&coeff) || has_infinity(&power) || has_infinity(&h) {
            return Ok(None);
        }
        let [an, aother, bm, bother] = lists(&h);
        let h: Basic = g_(&an, &aother, &bm, &bother, &unpolarify(&g_argument(&h), true)?)?;
        res.push((coeff, power, h));
    }
    Ok(Some(res))
}

/// Whether exactly one argument of `f` has `x`, and it is `c*x**r` with a
/// nonzero rational `r` (`_monomial_argument`).
fn monomial_argument(f: &Basic, x: &Basic) -> PolyResult<bool> {
    let dependent: Vec<&Basic> = f.args().iter().filter(|a| a.has(x)).collect();
    let [argument] = dependent.as_slice() else {
        return Ok(false);
    };
    match get_coeff_exp(argument, x) {
        Ok((_, power)) => Ok(is_rational(&power) && power != zero()),
        Err(e) if is_value_error(&e) => Ok(false),
        Err(e) => Err(e),
    }
}

/// `pFq(a; b; w)`, `w = c*x**r`, as `prod gamma(b)/prod gamma(a)
/// G^{1,p}_{p,q+1}(-w | 1 - a; 0, 1 - b)` ([L] 5.6 (6), [P] 8.4.51.1): for `p
/// <= q` (an entire function of `w`), and for `p = q + 1` when `-c` is positive
/// (the argument off the cut `w > 1`). `None` at the parameters where the
/// formula fails (an `a_j` or `b_j` a nonpositive integer: a polynomial, or an
/// undefined function); symbolic parameters are taken generic, as the formulas
/// of the table do (`_hyper_as_g`).
fn hyper_as_g(f: &Basic, x: &Basic) -> PolyResult<Option<Basic>> {
    use crate::functions::special::hyper::{hyper_ap, hyper_bq};
    let (ap, bq): (Vec<Basic>, Vec<Basic>) = (hyper_ap(f).to_vec(), hyper_bq(f).to_vec());
    let nonpositive = |c: &Basic| is_integer_node(c) && c.as_rational().is_some_and(|q| *q <= Rat::ZERO);
    if ap.len() > bq.len() + 1 || ap.iter().chain(&bq).any(nonpositive) {
        return Ok(None);
    }
    let w: &Basic = &f.args()[2];
    let (scale, _) = get_coeff_exp(w, x)?;
    let negative_scale: bool = yes(&ng(&scale)?, Predicate::extended_positive);
    if ap.len() == bq.len() + 1 && !negative_scale {
        return Ok(None);
    }
    let gammas = |v: &[Basic]| -> R { mul_n(&v.iter().map(gamma).collect::<PolyResult<Vec<Basic>>>()?) };
    let complement = |c: &Basic| -> R { s2(&one(), c) };
    let argument: Basic = if negative_scale {
        ng(w)?
    } else {
        m2(&exp_polar(&m2(&imag(), &pi())?)?, w)?
    };
    let g: Basic = g_(
        &shifted(&ap, &complement)?,
        &[],
        &[zero()],
        &shifted(&bq, &complement)?,
        &argument,
    )?;
    Ok(Some(m2(&d2(&gammas(&bq)?, &gammas(&ap)?)?, &g)?))
}

/// Values of the parameters of `f` (its symbols but `x`) for a numerical
/// check: distinct rationals, integers for the integer ones
/// (`_sample_values`).
fn sample_values(f: &Basic, x: &Basic) -> Vec<(Basic, Basic)> {
    sorted(f.free_symbols().into_iter().filter(|s| s != x).collect())
        .into_iter()
        .enumerate()
        .map(|(k, s)| {
            let k: i64 = k as i64;
            let value: Basic = if yes(&s, Predicate::integer) {
                int(k + 2)
            } else {
                rational(10 + 7 * k, 13)
            };
            (s, value)
        })
        .collect()
}

/// Whether `f` and the sum of the terms agree numerically at a few points `x >
/// 0` (with sample values of the parameters); not when a value cannot be
/// computed reliably (`_agrees`).
fn agrees(f: &Basic, terms: &[GTerm], x: &Basic) -> PolyResult<bool> {
    let mut parts: Vec<Basic> = Vec::new();
    for (c, s, g) in terms {
        parts.push(m2(&m2(c, &p2(x, s)?)?, g)?);
    }
    let represented: Basic = add_n(&parts)?;
    let fixed: Vec<(Basic, Basic)> = sample_values(f, x);
    for point in [rational(7, 10), rational(17, 10), int(3)] {
        let mut values: Vec<(Basic, Basic)> = fixed.clone();
        values.push((x.clone(), point));
        let first = crate::numeric::reliable_complex(&my_unpolarify(&xreplace(f, &values)?)?, 15, &[]);
        let second = crate::numeric::reliable_complex(&my_unpolarify(&xreplace(&represented, &values)?)?, 15, &[]);
        let (Some(a), Some(b)) = (first, second) else {
            return Ok(false);
        };
        if (a.0 - b.0).hypot(a.1 - b.1) > 1e-9 * a.0.hypot(a.1).max(1.0) {
            return Ok(false);
        }
    }
    Ok(true)
}

/// The G-function form of `f` in the result of its rewrite rule and the
/// condition under which it holds: the result itself, or for a
/// `Piecewise((v1, c1), ..., (generic, True))` (the isolated values of the
/// parameters where the generic form fails first) its last case written with
/// G-functions and not with `f`, under its condition and the negations of the
/// conditions before it; `None` when there is no such form (`_g_form_case`).
fn g_form_case(result: &Basic, f: &Basic) -> Option<ConditionalExpr> {
    let usable =
        |e: &Basic| -> bool { e != f && has_any(e, &is_meijerg) && !has_any(e, &|n| n.head().same_head(f.head())) };
    if !matches!(result.head(), Head::Piecewise) {
        return usable(result).then(|| (result.clone(), true_()));
    }
    let pairs: &[Basic] = result.args();
    for (k, pair) in pairs.iter().enumerate().rev() {
        let (value, condition) = (&pair.args()[0], &pair.args()[1]);
        if usable(value) {
            let mut conditions: Vec<Basic> = vec![condition.clone()];
            conditions.extend(pairs[..k].iter().map(|p| crate::core::logic::not_(&p.args()[1])));
            return Some((value.clone(), and_(&conditions)));
        }
    }
    None
}

/// `f`, a function of a monomial `c*x**r` (its other arguments free of `x`)
/// which the table does not hold, as G-functions by its own formula: its
/// rewrite rule to `meijerg` for a positive `x` (of a `Piecewise` the last case
/// written with G-functions, [`g_form_case`]), or for a generalized
/// hypergeometric function the formula of [`hyper_as_g`]. The terms must be
/// `C*x**s*G(a*x**b)` or constants (written as the two G-functions of the
/// table), and the representation is checked numerically at three points, the
/// parameters at sample values: a rule holding only on part of the parameters'
/// range is refused rather than trusted (`_rewrite_by_rule`).
fn rewrite_by_rule(f: &Basic, x: &Basic) -> PolyResult<Option<Rewriting>> {
    if !matches!(f.head(), Head::Hyper | Head::Function(_)) || !monomial_argument(f, x)? {
        return Ok(None);
    }
    let mut cond: Basic = true_();
    let mut rewritten: Option<Basic> = None;
    if matches!(f.head(), Head::Hyper) {
        rewritten = match hyper_as_g(f, x) {
            Ok(found) => found,
            Err(e) if is_value_error(&e) => return Ok(None),
            Err(e) => return Err(e),
        };
    } else {
        // the variable is positive, as everywhere in the table (a rule
        // continues its form off the positive axis by polar_lift)
        let positive_: Basic = new_dummy("x", true);
        let result: Basic = crate::core::rewriting::rewrite(
            &xreplace(f, &[(x.clone(), positive_.clone())])?,
            &[],
            "meijerg",
            &crate::core::rewriting::RewriteHints::default(),
        )?;
        if let Some((value, condition)) = g_form_case(&xreplace(&result, &[(positive_, x.clone())])?, f) {
            rewritten = Some(value);
            cond = condition;
        }
    }
    let Some(rewritten) = rewritten.filter(|r| has_any(r, &is_meijerg)) else {
        return Ok(None);
    };
    let mut terms: Vec<GTerm> = Vec::new();
    for term in add_args(&expand_mul(&rewritten)?) {
        if !term.has(x) {
            terms.push((term.clone(), zero(), g_(&[one()], &[], &[], &[zero()], x)?));
            terms.push((term, zero(), g_(&[], &[one()], &[zero()], &[], x)?));
            continue;
        }
        let (c, dependent) = coeff_mul(&term, x)?;
        let (gs, others): (Vec<Basic>, Vec<Basic>) = dependent.into_iter().partition(is_meijerg);
        let [g] = gs.as_slice() else { return Ok(None) };
        let split = get_coeff_exp(&mul_n(&others)?, x).and_then(|v| get_coeff_exp(&g_argument(g), x).map(|_| v));
        let (coeff, power) = match split {
            Ok(v) => v,
            Err(e) if is_value_error(&e) => return Ok(None),
            Err(e) => return Err(e),
        };
        let coefficient: Basic = m2(&c, &coeff)?;
        if has_infinity(&coefficient) || has_infinity(&power) {
            return Ok(None);
        }
        terms.push((coefficient, power, g.clone()));
    }
    if !agrees(f, &terms, x)? {
        return Ok(None);
    }
    Ok(Some((terms, cond)))
}

/// `f` as one G-function by its Mellin transform in the table of
/// [`crate::integrals::mellin`] (one kernel), inverted as a Mellin–Barnes
/// integral, checked at a sample point when `f` has no parameters
/// (`_rewrite_mellin`).
pub(super) fn rewrite_mellin(f: &Basic, x: &Basic) -> PolyResult<Option<Rewriting>> {
    use crate::integrals::mellin::{decompose_integrand, poles_separated, GammaQuotient};
    let Some(product) = decompose_integrand(f, x, None)? else {
        return Ok(None);
    };
    if product.one_minus_power != 0 || product.log_power != 0 || product.matches.len() != 1 {
        return Ok(None);
    }
    let quotient: Option<GammaQuotient> = match product.quotient(&[]) {
        Ok(q) => q,
        Err(e) if is_value_error(&e) => return Ok(None),
        Err(e) => return Err(e),
    };
    let Some(quotient) = quotient.filter(|q| q.is_gamma_quotient()) else {
        return Ok(None);
    };
    if !is_true(&lt(&quotient.lower, &quotient.upper)?) || poles_separated(&quotient)? != Some(true) {
        return Ok(None);
    }
    let mut inverse: GammaQuotient = quotient.clone();
    inverse.bases.push((x.clone(), int(-1)));
    let Some(barnes) = crate::integrals::slater::mellin_barnes(&inverse)? else {
        return Ok(None);
    };
    let attempt = || -> PolyResult<(Basic, Basic, Basic)> {
        let g: Basic = g_(&barnes.an, &barnes.ap, &barnes.bm, &barnes.bq, &barnes.z)?;
        let (coeff, power) = get_coeff_exp(&barnes.prefactor, x)?;
        get_coeff_exp(&g_argument(&g), x)?;
        Ok((coeff, power, g))
    };
    let (coeff, power, g) = match attempt() {
        Ok(v) => v,
        Err(e) if is_value_error(&e) => return Ok(None),
        Err(e) => return Err(e),
    };
    if has_infinity(&coeff) || has_infinity(&g) {
        return Ok(None);
    }
    let free = f.free_symbols();
    if free.len() == 1 && free.contains(x) {
        let point: Basic = rational(7, 10);
        let value = crate::numeric::reliable_complex(&subs(f, x, &point)?, 15, &[]);
        let represented =
            crate::numeric::reliable_complex(&subs(&m2(&m2(&coeff, &p2(x, &power)?)?, &g)?, x, &point)?, 15, &[]);
        let (Some(v), Some(r)) = (value, represented) else {
            return Ok(None);
        };
        let diff: f64 = ((v.0 - r.0).powi(2) + (v.1 - r.1).powi(2)).sqrt();
        let size: f64 = (v.0 * v.0 + v.1 * v.1).sqrt();
        if diff > 1e-8 * size.max(1.0) {
            return Ok(None);
        }
    }
    Ok(Some((vec![(coeff, power, g)], quotient.condition.clone())))
}

// the recursive Mellin transform: the transform of a product of two
// G-functions by the theorem, written as gamma functions and inverted

pub(super) fn disjuncts(b: &Basic) -> Vec<Basic> {
    if matches!(b.head(), Head::Or) {
        b.args().to_vec()
    } else {
        vec![b.clone()]
    }
}
pub(super) fn conjuncts(b: &Basic) -> Vec<Basic> {
    if matches!(b.head(), Head::And) {
        b.args().to_vec()
    } else {
        vec![b.clone()]
    }
}

/// `e.as_real_imag()[0]`.
pub(super) fn real_part(e: &Basic) -> R {
    match crate::functions::elementary::complexes::as_real_imag(e, true, None)? {
        Some((r, _)) => Ok(r),
        None => re(e),
    }
}

/// A strip `a < re(s) < b` and the auxiliary conditions.
type Strip = (Basic, Basic, Basic);

/// `cond` (a conjunction) as a strip `a < re(s) < b` and the auxiliary
/// conditions (`_strip`).
pub(super) fn strip_of(cond: &Basic, s: &Basic) -> PolyResult<Strip> {
    let max_ = |a: &Basic, b: &Basic| apply(Function::Max, &[a.clone(), b.clone()]);
    let min_ = |a: &Basic, b: &Basic| apply(Function::Min, &[a.clone(), b.clone()]);
    let mut a: Basic = neg_oo();
    let mut b: Basic = oo();
    let mut aux: Basic = true_();
    let t: Basic = Dummy::new("t", &[(Predicate::real, true)]).0;
    let re_s: Basic = re(s)?;
    for c in conjuncts(cond) {
        let mut a_: Basic = oo();
        let mut b_: Basic = neg_oo();
        let mut aux_: Vec<Basic> = Vec::new();
        for d in disjuncts(&c) {
            let replaced: Basic =
                crate::core::function::replace_where(&d, &|n| is_fn(n, &[Function::Re]), &|n| real_part(&n.args()[0]))?;
            let d_: Basic = subs(&replaced, &re_s, &t)?;
            if !is_relational(&d) || matches!(rel_op(&d), RelOp::Eq | RelOp::Ne) || d_.has(s) || !d_.has(&t) {
                aux_.push(d);
                continue;
            }
            let soln: Basic = match crate::solvers::inequalities::solve_inequality(&d_, &t) {
                Ok(v) => v,
                Err(e)
                    if !not_ported(&e)
                        && matches!(
                            e,
                            PolyError::NotImplemented(_) | PolyError::Value(_) | PolyError::Type(_)
                        ) =>
                {
                    aux_.push(d);
                    continue;
                }
                Err(e) => return Err(e),
            };
            if !is_relational(&soln) || matches!(rel_op(&soln), RelOp::Eq | RelOp::Ne) {
                aux_.push(d);
                continue;
            }
            let (smaller, greater) = if matches!(rel_op(&soln), RelOp::Lt | RelOp::Le) {
                (soln.args()[0].clone(), soln.args()[1].clone())
            } else {
                (soln.args()[1].clone(), soln.args()[0].clone())
            };
            if smaller == t {
                b_ = max_(&greater, &b_)?;
            } else if greater == t {
                a_ = min_(&smaller, &a_)?;
            } else {
                aux_.push(d);
            }
        }
        if !matches!(a_.head(), Head::Infinity) && a_ != b {
            a = max_(&a_, &a)?;
        } else if !matches!(b_.head(), Head::NegativeInfinity) && b_ != a {
            b = min_(&b_, &b)?;
        } else {
            aux = and_(&[aux, or_(&aux_)]);
        }
    }
    Ok((a, b, aux))
}

/// The Mellin transform of `f` by the theorem for two G-functions, with
/// its strip (`_mellin_of_product`).
pub(super) fn mellin_of_product(f: &Basic, x: &Basic, s: &Basic) -> PolyResult<Option<(Basic, Strip)>> {
    let Some((res, cond)) = meijerint_definite_4(&m2(&p2(x, &s2(s, &one())?)?, f)?, x, true)? else {
        return Ok(None);
    };
    if is_false(&cond) {
        return Ok(None);
    }
    let expanded: Basic = crate::simplify::hyperexpand::hyperexpand(
        &res,
        false,
        crate::simplify::hyperexpand::Rewrite::NonRepSmall,
        None,
    )?;
    let mut big_f: Basic = my_unpolarify(&expanded)?;
    // (the value of a G-function at 1 under the condition of its continuity there, re(nu) < -1, which
    // hyperexpand keeps when it is not decided, sympy/sympy#32178 HG5: a condition on the strip)
    let mut extra: Basic = true_();
    let pieces: Vec<Basic> = big_f
        .preorder()
        .into_iter()
        .filter(|p| matches!(p.head(), Head::Piecewise))
        .collect();
    for p in pieces {
        if p.args().len() != 2 {
            continue;
        }
        let (first, last) = (p.args()[0].args(), p.args()[1].args());
        if !has_any(&first[0], &is_meijerg) && is_true(&last[1]) && has_any(&last[0], &is_meijerg) {
            extra = and_(&[extra, first[1].clone()]);
            big_f = xreplace(&big_f, &[(p.clone(), first[0].clone())])?;
        }
    }
    let mut strips: Vec<Strip> = Vec::new();
    for c in disjuncts(&cond) {
        let st: Strip = strip_of(&and_(&[c, extra.clone()]), s)?;
        if !is_false(&st.2) {
            strips.push(st);
        }
    }
    if strips.is_empty() {
        return Ok(None);
    }
    let mut keyed: Vec<((crate::core::sorting::SortKey, i64), Strip)> = Vec::new();
    for st in strips {
        let ops: i64 = crate::core::function::count_ops(&st.2)?;
        keyed.push(((sort_key(&s2(&st.0, &st.1)?), ops), st));
    }
    keyed.sort_by(|a, b| a.0.cmp(&b.0));
    Ok(Some((big_f, keyed.swap_remove(0).1)))
}

/// `sin(m*s + n)` as `fac/(gamma1*gamma2)`, the gammas on the right side
/// of the strip `(a, b)`: `(gamma1, gamma2, fac)`.
///
/// For `m < 0` the poles of `gamma1` go right: the first one is put at or right
/// of `b` (SymPy puts it at or right of `a`, on the strip for `cos(pi*s/2)`
/// over `(-1, 1)`: 'Gammas partially over the strip') (`_rewrite_sin`).
pub(super) fn rewrite_sin(
    m: &Basic,
    n: &Basic,
    s: &Basic,
    a: Option<&Basic>,
    b: Option<&Basic>,
) -> PolyResult<(Basic, Basic, Basic)> {
    let m_: Basic = expand_mul(&d2(m, &pi())?)?;
    let n_: Basic = expand_mul(&d2(n, &pi())?)?;
    let a: Basic = match b {
        Some(b) if yes(&m_, Predicate::negative) && yes(b, Predicate::finite) => b.clone(),
        _ => a.cloned().unwrap_or_else(zero),
    };
    let r: Basic = f1(Function::Ceiling, &s2(&m2(&ng(&m_)?, &a)?, &real_part(&n_)?)?)?;
    Ok((
        gamma(&a2(&a2(&m2(&m_, s)?, &n_)?, &r)?)?,
        gamma(&s2(&s2(&s2(&one(), &n_)?, &r)?, &m2(&m_, s)?)?)?,
        m2(&p2(&int(-1), &r)?, &pi())?,
    ))
}

/// The error of `_rewrite_gamma` (`_GammaRewriteError`, a `ValueError`).
pub(super) fn gamma_rewrite_error(message: &str) -> PolyError {
    value_error(message)
}

/// `e.as_poly(s)`: `None` when it is not a polynomial in `s`.
pub(super) fn as_poly(e: &Basic, s: &Basic) -> PolyResult<Option<crate::polys::polytools::Poly>> {
    use crate::error::PolysErrorKind;
    match crate::polys::polytools::Poly::new(e, std::slice::from_ref(s)) {
        Ok(p) => Ok(Some(p)),
        Err(PolyError::Polys(PolysErrorKind::PolynomialError | PolysErrorKind::GeneratorsNeeded, _)) => Ok(None),
        Err(e) => Err(e),
    }
}

pub(super) fn linear_arg(arg: &Basic, s: &Basic) -> PolyResult<(Basic, Basic)> {
    let Some(p) = as_poly(arg, s)? else {
        return Err(gamma_rewrite_error(&format!("not linear in s: {}", arg)));
    };
    if p.degree(0)? != 1 {
        return Err(gamma_rewrite_error(&format!("not linear in s: {}", arg)));
    }
    let c: Vec<Basic> = p.all_coeffs()?;
    Ok((c[0].clone(), c[1].clone()))
}

pub(super) fn sin_node(a: &Basic) -> Basic {
    Basic::new(Head::Function(Function::Sin), vec![a.clone()])
}

pub(super) fn gcd_i(a: Int, b: Int) -> Int {
    crate::numbers::gcd(&a, &b)
}

/// The parameters, the argument, the exponent and the factor of an
/// inverse Mellin transform.
type GammaRewriting = (Vec<Basic>, Vec<Basic>, Vec<Basic>, Vec<Basic>, Basic, Basic, Basic);

/// `f(s)` as a product of gamma functions: `(an, ap, bm, bq, arg,
/// exponent, fac)` with `G(an, ap, bm, bq, arg/x**exponent)*fac` the
/// inverse Mellin transform of `f` over the strip `(a, b)`; a
/// `ValueError` when a factor has no such form (`_rewrite_gamma`).
pub(super) fn rewrite_gamma(f: &Basic, s: &Basic, a: Option<&Basic>, b: Option<&Basic>) -> PolyResult<GammaRewriting> {
    let mut a_: Option<Basic> = a.cloned();
    let mut b_: Option<Basic> = b.cloned();

    // 1) the constant c such that the inversion is in s' = c*s
    let mut multipliers: Vec<Basic> = Vec::new();
    let independent_part = |g: &Basic| -> R {
        let argument: Basic = g.args()[0].clone();
        if argument.is_add() {
            return Ok(crate::core::expr::as_independent(&argument, s, true)?.1);
        }
        Ok(argument)
    };
    for g in atoms_where(f, &|n| is_fn(n, &[Function::Gamma])) {
        if !g.has(s) {
            continue;
        }
        multipliers.push(coeff_mul(&independent_part(&g)?, s)?.0);
    }
    for g in atoms_where(f, &|n| {
        is_fn(n, &[Function::Sin, Function::Cos, Function::Tan, Function::Cot])
    }) {
        if !g.has(s) {
            continue;
        }
        multipliers.push(d2(&coeff_mul(&independent_part(&g)?, s)?.0, &pi())?);
    }
    let multipliers: Vec<Basic> = multipliers
        .into_iter()
        .map(|m| {
            if yes(&m, Predicate::extended_real) {
                abs_(&m)
            } else {
                Ok(m)
            }
        })
        .collect::<PolyResult<_>>()?;
    let mut common: Basic = one();
    for m in &multipliers {
        if !is_rational(m) {
            common = m.clone();
            break;
        }
    }
    let multipliers: Vec<Basic> = multipliers.iter().map(|m| d2(m, &common)).collect::<PolyResult<_>>()?;
    let rationals: Vec<Rat> = multipliers.iter().filter_map(rat_of).collect();
    if rationals.len() != multipliers.len() || !yes(&common, Predicate::extended_real) {
        return Err(gamma_rewrite_error("Nonrational multiplier"));
    }
    let mut lcm_q: Int = Int::from(1);
    for m in &rationals {
        let q: Int = crate::numbers::denom(m);
        lcm_q = lcm_q.clone() / gcd_i(lcm_q.clone(), q.clone()) * q;
    }
    let mut s_multiplier: Basic = d2(&common, &Basic::integer(lcm_q))?;
    if s_multiplier == common && !rationals.is_empty() {
        let mut g: Int = crate::numbers::numer(&rationals[0]);
        for m in &rationals[1..] {
            g = gcd_i(g, crate::numbers::numer(m));
        }
        s_multiplier = m2(&common, &Basic::integer(g))?;
    }
    let f: Basic = subs(f, s, &d2(s, &s_multiplier)?)?;
    let mut fac: Basic = d2(&one(), &s_multiplier)?;
    let exponent: Basic = d2(&one(), &s_multiplier)?;
    if let Some(v) = &a_ {
        a_ = Some(m2(v, &s_multiplier)?);
    }
    if let Some(v) = &b_ {
        b_ = Some(m2(v, &s_multiplier)?);
    }

    // whether the pole at c lies to the left of the strip
    let left = |c: &Basic, is_numer: bool| -> PolyResult<Option<bool>> {
        let c: Basic = expand(&re(c)?)?;
        if a_.is_none() && b_.as_ref().is_some_and(|b| matches!(b.head(), Head::Infinity)) {
            return Ok(Some(true));
        }
        let Some(av) = &a_ else {
            return Ok(Some(match &b_ {
                Some(bv) => is_true(&lt(&c, bv)?),
                None => false,
            }));
        };
        let Some(bv) = &b_ else {
            return Ok(Some(is_true(&le(&c, av)?)));
        };
        if is_true(&ge(&c, bv)?) {
            return Ok(Some(false));
        }
        if is_true(&le(&c, av)?) {
            return Ok(Some(true));
        }
        if is_numer {
            return Ok(None);
        }
        if !av.free_symbols().is_empty() || !bv.free_symbols().is_empty() || !c.free_symbols().is_empty() {
            return Ok(None);
        }
        Err(gamma_rewrite_error("Pole inside critical strip?"))
    };

    // 2) the factors as gamma functions of s and exponentials of s
    let (numer, denom) = crate::simplify::radsimp::fraction(&f)?;
    let mut pending: Vec<(Basic, bool)> = mul_args(&numer).into_iter().map(|e| (e, true)).collect();
    pending.extend(mul_args(&denom).into_iter().map(|e| (e, false)));
    let mut facs: Vec<Basic> = Vec::new();
    let mut dfacs: Vec<Basic> = Vec::new();
    let mut numer_gammas: Vec<(Basic, Basic)> = Vec::new();
    let mut denom_gammas: Vec<(Basic, Basic)> = Vec::new();
    let mut exponentials: Vec<Basic> = Vec::new();
    while let Some((fact, is_numer)) = pending.pop() {
        let has_s: bool = fact.has(s);
        let poly = if has_s { as_poly(&fact, s)? } else { None };
        macro_rules! ufacs {
            () => {
                if is_numer {
                    &mut facs
                } else {
                    &mut dfacs
                }
            };
        }
        macro_rules! gammas {
            ($upper:expr, $v:expr) => {
                if is_numer == $upper {
                    numer_gammas.push($v)
                } else {
                    denom_gammas.push($v)
                }
            };
        }
        if !has_s {
            ufacs!().push(fact);
        } else if fact.is_pow() || is_fn(&fact, &[Function::Exp]) {
            let (mut base, exp_) = if fact.is_pow() {
                (fact.args()[0].clone(), fact.args()[1].clone())
            } else {
                (exp_polar(&one())?, fact.args()[0].clone())
            };
            if is_integer_node(&exp_) {
                let k: i64 = int_value(&exp_).ok_or_else(|| gamma_rewrite_error("exponent too large"))?;
                let cond: bool = if k > 0 { is_numer } else { !is_numer };
                for _ in 0..k.abs() {
                    pending.push((base.clone(), cond));
                }
                continue;
            }
            if base.has(s) {
                return Err(gamma_rewrite_error(&format!("Unrecognised form {}", fact)));
            }
            let (ca, cb) = linear_arg(&exp_, s)?;
            if !is_numer {
                base = d2(&one(), &base)?;
            }
            exponentials.push(p2(&base, &ca)?);
            facs.push(p2(&base, &cb)?);
        } else if let Some(poly) = poly {
            if poly.degree(0)? != 1 {
                let found =
                    crate::polys::polyroots::roots(&poly.as_expr()?, std::slice::from_ref(s), true, true, None)?;
                let total: usize = found.values().sum();
                if total as i64 != poly.degree(0)? {
                    return Err(gamma_rewrite_error(&format!("the roots of {}", fact)));
                }
                ufacs!().push(poly.LC()?);
                for (root, multiplicity) in found.iter() {
                    for _ in 0..*multiplicity {
                        pending.push((s2(s, root)?, is_numer));
                    }
                }
                continue;
            }
            let (ca, cc) = linear_arg(&fact, s)?;
            ufacs!().push(ca.clone());
            let c: Basic = d2(&ng(&cc)?, &ca)?;
            if left(&c, is_numer)? == Some(true) {
                gammas!(true, (one(), a2(&ng(&c)?, &one())?));
                gammas!(false, (one(), ng(&c)?));
            } else {
                ufacs!().push(int(-1));
                gammas!(true, (int(-1), a2(&c, &one())?));
                gammas!(false, (int(-1), c));
            }
        } else if is_fn(&fact, &[Function::Gamma]) {
            let (ca, cb) = linear_arg(&fact.args()[0], s)?;
            if is_numer {
                let pole: Basic = d2(&ng(&cb)?, &ca)?;
                if (is_true(&gt(&ca, &zero())?) && left(&pole, is_numer)? == Some(false))
                    || (is_true(&lt(&ca, &zero())?) && left(&pole, is_numer)? == Some(true))
                {
                    return Err(gamma_rewrite_error("Gammas partially over the strip."));
                }
            }
            gammas!(true, (ca, cb));
        } else if is_fn(&fact, &[Function::Sin]) {
            let argument: Basic = fact.args()[0].clone();
            let (gamma1, gamma2, fac_) = if is_numer {
                (
                    gamma(&d2(&argument, &pi())?)?,
                    gamma(&s2(&one(), &d2(&argument, &pi())?)?)?,
                    pi(),
                )
            } else {
                let (m_, n_) = linear_arg(&argument, s)?;
                rewrite_sin(&m_, &n_, s, a_.as_ref(), b_.as_ref())?
            };
            pending.push((gamma1, !is_numer));
            pending.push((gamma2, !is_numer));
            ufacs!().push(fac_);
        } else if is_fn(&fact, &[Function::Tan]) {
            let argument: Basic = fact.args()[0].clone();
            pending.push((sin_node(&argument), is_numer));
            pending.push((sin_node(&s2(&d2(&pi(), &int(2))?, &argument)?), !is_numer));
        } else if is_fn(&fact, &[Function::Cos]) {
            let argument: Basic = fact.args()[0].clone();
            pending.push((sin_node(&s2(&d2(&pi(), &int(2))?, &argument)?), is_numer));
        } else if is_fn(&fact, &[Function::Cot]) {
            let argument: Basic = fact.args()[0].clone();
            pending.push((sin_node(&s2(&d2(&pi(), &int(2))?, &argument)?), is_numer));
            pending.push((sin_node(&argument), !is_numer));
        } else {
            return Err(gamma_rewrite_error(&format!("Unrecognised form {}", fact)));
        }
    }
    fac = d2(&m2(&fac, &mul_n(&facs)?)?, &mul_n(&dfacs)?)?;

    // 3) the gamma functions of argument c + s or c - s
    let mut an: Vec<Basic> = Vec::new();
    let mut ap: Vec<Basic> = Vec::new();
    let mut bm: Vec<Basic> = Vec::new();
    let mut bq: Vec<Basic> = Vec::new();
    for (mut gammas, is_numer) in [(numer_gammas, true), (denom_gammas, false)] {
        while let Some((ca, c)) = gammas.pop() {
            if ca != int(-1) && ca != one() {
                // Gauss's multiplication theorem
                if !is_integer_node(&ca) {
                    return Err(gamma_rewrite_error("a is not an integer"));
                }
                let size: i64 = int_value(&ca)
                    .ok_or_else(|| gamma_rewrite_error("a is too large"))?
                    .abs();
                let newa: Basic = d2(&ca, &int(size))?;
                for k in 0..size {
                    gammas.push((newa.clone(), a2(&d2(&c, &int(size))?, &rational(k, size))?));
                }
                let factor_: Basic = m2(
                    &p2(&m2(&int(2), &pi())?, &rational(1 - size, 2))?,
                    &p2(&int(size), &s2(&c, &half())?)?,
                )?;
                if is_numer {
                    fac = m2(
                        &m2(&fac, &p2(&m2(&int(2), &pi())?, &rational(1 - size, 2))?)?,
                        &p2(&int(size), &s2(&c, &half())?)?,
                    )?;
                    exponentials.push(p2(&int(size), &ca)?);
                } else {
                    fac = d2(&fac, &factor_)?;
                    exponentials.push(p2(&int(size), &ng(&ca)?)?);
                }
                continue;
            }
            let (plus, minus) = if is_numer {
                (&mut an, &mut bm)
            } else {
                (&mut bq, &mut ap)
            };
            if ca == one() {
                plus.push(s2(&one(), &c)?);
            } else {
                minus.push(c);
            }
        }
    }
    Ok((
        sorted(an),
        sorted(ap),
        sorted(bm),
        sorted(bq),
        mul_n(&exponentials)?,
        exponent,
        fac,
    ))
}

/// A real part, irrational, strictly inside the strip when its ends are
/// finite real numbers; `None` otherwise (`_contour_line`).
pub(super) fn contour_line(strip: &(Basic, Basic)) -> PolyResult<Option<Basic>> {
    let (a, b) = strip;
    let number = |e: &Basic| crate::core::assumptions::is_number(e) && yes(e, Predicate::finite);
    if !(number(a) && number(b) && is_true(&lt(a, b)?)) {
        return Ok(None);
    }
    Ok(Some(a2(a, &d2(&m2(&s2(b, a)?, &sqrt(&int(2))?)?, &int(2))?)?))
}

/// `F` with each `gamma(alpha*s + beta)` (`alpha` rational) whose poles lie
/// on both sides of the line `re(s) = c` written by its recurrence as a
/// gamma whose poles lie on one side times a rational function of `s`
/// (`_shift_gammas`).
pub(super) fn shift_gammas(big_f: &Basic, s: &Basic, c: &Basic) -> R {
    let mut rule: Vec<(Basic, Basic)> = Vec::new();
    for g in atoms_where(big_f, &|n| is_fn(n, &[Function::Gamma])) {
        let u: Basic = g.args()[0].clone();
        let alpha: Basic = crate::core::function::diff(&u, &[(s.clone(), 1)])?;
        let beta: Basic = expand(&s2(&u, &m2(&alpha, s)?)?)?;
        if !is_rational(&alpha)
            || alpha == zero()
            || beta.free_symbols().contains(s)
            || !crate::core::assumptions::is_number(&beta)
        {
            continue;
        }
        // the pole nearest to the side the poles do not extend to
        let p0: Basic = d2(&ng(&beta)?, &alpha)?;
        let distance: Basic = m2(&s2(&p0, c)?, &alpha)?;
        if !is_true(&gt(&distance, &zero())?) {
            continue;
        }
        let shift: Basic = f1(Function::Floor, &distance)?;
        let Some(k) = int_value(&shift) else {
            continue;
        };
        let n: i64 = k + 1;
        let mut denominator: Basic = one();
        for j in 0..n {
            denominator = m2(&denominator, &a2(&u, &int(j))?)?;
        }
        rule.push((g.clone(), d2(&gamma(&a2(&u, &int(n))?)?, &denominator)?));
    }
    if rule.is_empty() {
        return Ok(big_f.clone());
    }
    xreplace(big_f, &rule)
}

/// The inverse Mellin transform of the sum `F` term by term, all the terms
/// inverted on one line of the strip; `None` when the strip has no numeric
/// ends or a term cannot be inverted there (`_inverse_mellin_on_line`).
pub(super) fn inverse_mellin_on_line(
    big_f: &Basic,
    s: &Basic,
    x: &Basic,
    strip: &(Basic, Basic),
) -> PolyResult<Option<Basic>> {
    let Some(line) = contour_line(strip)? else {
        return Ok(None);
    };
    let on: (Basic, Basic) = (line.clone(), line.clone());
    let mut terms: Vec<Basic> = Vec::new();
    for term in big_f.args() {
        let mut found: Option<Basic> = inverse_mellin_meijerg(term, s, x, &on)?;
        if found.is_none() {
            let shifted_: Basic = shift_gammas(term, s, &line)?;
            if shifted_ != *term {
                found = inverse_mellin_meijerg(&factor(&shifted_)?, s, x, &on)?;
            }
        }
        let Some(found) = found else {
            return Ok(None);
        };
        terms.push(found);
    }
    Ok(Some(add_n(&terms)?))
}

/// The inverse Mellin transform of `F` over the strip as a sum of
/// G-functions (times constants) of `x`; `None` when a term has no gamma
/// form or the G-function is not valid (`_inverse_mellin_meijerg`).
pub(super) fn inverse_mellin_meijerg(
    big_f: &Basic,
    s: &Basic,
    x: &Basic,
    strip: &(Basic, Basic),
) -> PolyResult<Option<Basic>> {
    let big_f: Basic =
        crate::core::rewriting::rewrite(big_f, &[], "gamma", &crate::core::rewriting::RewriteHints::default())?;
    let forms: [fn(&Basic) -> R; 3] = [factor, expand_mul, expand];
    for form in forms {
        let g: Basic = match form(&big_f) {
            Ok(g) => g,
            Err(e) if is_polynomial_error(&e) => continue,
            Err(e) => return Err(e),
        };
        if g.is_add() {
            if let Some(on_line) = inverse_mellin_on_line(&g, s, x, strip)? {
                return Ok(Some(on_line));
            }
            let mut terms: Vec<Basic> = Vec::new();
            for term in g.args() {
                let Some(found) = inverse_mellin_meijerg(term, s, x, strip)? else {
                    return Ok(None);
                };
                terms.push(found);
            }
            return Ok(Some(add_n(&terms)?));
        }
        let attempt = || -> PolyResult<(Basic, Basic)> {
            let (an, ap, bm, bq, c, e, fac) = rewrite_gamma(&g, s, Some(&strip.0), Some(&strip.1))?;
            let big_g: Basic = g_(&an, &ap, &bm, &bq, &d2(&c, &p2(x, &e)?)?)?;
            Ok((big_g, fac))
        };
        match attempt() {
            Ok((big_g, fac)) => return Ok(Some(m2(&big_g, &fac)?)),
            Err(e) if matches!(e, PolyError::Value(_) | PolyError::Type(_)) || is_polynomial_error(&e) => continue,
            Err(e) => return Err(e),
        }
    }
    // a gamma function whose poles lie on both sides of the strip (gamma(s)
    // over (-1, 0)): by its recurrence, on a line of the strip
    let Some(line) = contour_line(strip)? else {
        return Ok(None);
    };
    let moved: Basic = shift_gammas(&big_f, s, &line)?;
    if moved == big_f {
        return Ok(None);
    }
    let attempt = || -> R {
        let (an, ap, bm, bq, c, e, fac) = rewrite_gamma(&factor(&moved)?, s, Some(&line), Some(&line))?;
        m2(&g_(&an, &ap, &bm, &bq, &d2(&c, &p2(x, &e)?)?)?, &fac)
    };
    match attempt() {
        Ok(found) => Ok(Some(found)),
        Err(e) if matches!(e, PolyError::Value(_) | PolyError::Type(_)) || is_polynomial_error(&e) => Ok(None),
        Err(e) => Err(e),
    }
}

/// `f` as G-functions by its Mellin transform, computed by the theorem for
/// two G-functions, then inverted as G-functions (`_rewrite_recursive`).
pub(super) fn rewrite_recursive(f: &Basic, x: &Basic) -> PolyResult<Option<Rewriting>> {
    let s: Basic = dummy("s", "rewrite-single", f, false);
    let mut g: Option<Basic> = None;
    if let Some((big_f, (a, b, _))) = mellin_of_product(f, x, &s)? {
        g = inverse_mellin_meijerg(&big_f, &s, x, &(a, b))?;
    }
    if g.is_none() {
        // by analytic continuation in a scale c of the argument, set to 1
        // at the end
        let scale: Basic = dummy_("a", "rewrite-single", false);
        if free_of(f, &scale) && is_analytic(f, x) {
            if let Some((big_f, (a, b, _))) = mellin_of_product(&subs(f, x, &m2(&scale, x)?)?, x, &s)? {
                let inverse: Option<Basic> = inverse_mellin_meijerg(&big_f, &s, x, &(a, b))?;
                g = match inverse {
                    Some(v) => Some(subs(&v, &scale, &one())?),
                    None => None,
                };
            }
        }
    }
    let Some(g) = g else {
        return Ok(None);
    };
    if has_any(&g, &|n| {
        matches!(n.head(), Head::Infinity | Head::NaN | Head::ComplexInfinity)
    }) {
        return Ok(None);
    }
    let mut res: Vec<GTerm> = Vec::new();
    for term in add_args(&g) {
        let (c, m) = coeff_mul(&term, x)?;
        if m.len() != 1 || !is_meijerg(&m[0]) {
            return Ok(None);
        }
        let h: &Basic = &m[0];
        let (coeff, power) = match get_coeff_exp(&g_argument(h), x) {
            Ok(v) => v,
            Err(e) if is_value_error(&e) => return Ok(None),
            Err(e) => return Err(e),
        };
        let lifted: Basic = unpolarify(&polarify(&coeff, true)?, true)?;
        let [an, aother, bm, bother] = lists(h);
        res.push((
            c,
            zero(),
            g_(&an, &aother, &bm, &bother, &m2(&lifted, &p2(x, &power)?)?)?,
        ));
    }
    Ok(Some((res, true_())))
}

thread_local! {
    static REWRITE_CACHE: std::cell::RefCell<HashMap<(Basic, Basic, bool), Option<Rewriting>>> =
        std::cell::RefCell::new(HashMap::new());
}

/// `f` as a sum of single G-functions `C*x**s*G(a*x**b)`, `b` rational
/// and `C` free of `x`: the terms `(C, s, G)` and the condition under
/// which they hold; `None` on failure. `recursive` allows the Mellin
/// transforms when the table has no representation (`rewrite_single`,
/// cached).
pub fn rewrite_single(f: &Basic, x: &Basic, recursive: bool) -> PolyResult<Option<Rewriting>> {
    let key: (Basic, Basic, bool) = (f.clone(), x.clone(), recursive);
    if let Some(found) = REWRITE_CACHE.with(|c| c.borrow().get(&key).cloned()) {
        return Ok(found);
    }
    let found: Option<Rewriting> = rewrite_single_uncached(f, x, recursive)?;
    REWRITE_CACHE.with(|c| {
        let mut c = c.borrow_mut();
        if c.len() > 2000 {
            c.clear();
        }
        c.insert(key, found.clone());
    });
    Ok(found)
}

pub(super) fn rewrite_single_uncached(f: &Basic, x: &Basic, recursive: bool) -> PolyResult<Option<Rewriting>> {
    if has_variable_parameters(f, x) {
        // parameters in x: not a G-function of a monomial in x (SymPy took
        // them as constants, sympy/sympy#32178 MI2: the integral of
        // meijerg([], [], [x], [], x) = x**x*exp(-x) over (1, 2) was a value
        // with its internal Dummy; hyper([x], [1], x) raised TypeError)
        return Ok(None);
    }
    if is_meijerg(f) {
        let factored: Basic = crate::polys::polytools::factor(&g_argument(f), std::slice::from_ref(x), false, true)?;
        let (coeff, m) = coeff_mul(&factored, x)?;
        if m.len() != 1 {
            return Ok(None);
        }
        let power: &Basic = &m[0];
        if power.is_pow() {
            if power.args()[0] != *x || !is_rational(&power.args()[1]) {
                return Ok(None);
            }
        } else if power != x {
            return Ok(None);
        }
        let [an, aother, bm, bother] = lists(f);
        return Ok(Some((
            vec![(one(), zero(), g_(&an, &aother, &bm, &bother, &m2(&coeff, power)?)?)],
            true_(),
        )));
    }
    if let Some(found) = rewrite_table(f, x)? {
        return Ok(Some(found));
    }
    if f.is_mul() && f.args().iter().filter(|e| e.has(x)).all(|e| is_fn(e, &[Function::Exp])) {
        // a product of exponentials is one exponential
        let mut exponent: Basic = zero();
        for e in f.args() {
            if is_fn(e, &[Function::Exp]) {
                exponent = a2(&exponent, &e.args()[0])?;
            }
        }
        let others: Vec<Basic> = f
            .args()
            .iter()
            .filter(|e| !is_fn(e, &[Function::Exp]))
            .cloned()
            .collect();
        let combined: Basic = m2(&mul_n(&others)?, &exp(&factor_terms(&exponent)?)?)?;
        if combined != *f {
            if let Some(found) = rewrite_table(&combined, x)? {
                return Ok(Some(found));
            }
        }
    }
    if !recursive {
        return Ok(None);
    }
    if let Some(found) = rewrite_recursive(f, x)? {
        return Ok(Some(found));
    }
    rewrite_mellin(f, x)
}

/// `f` as `fac*po*g`, `g` a sum of single G-functions (`_rewrite1`).
pub(super) fn rewrite1(f: &Basic, x: &Basic, recursive: bool) -> PolyResult<Option<(Basic, Basic, Vec<GTerm>, Basic)>> {
    let (fac, po, g) = split_mul(f, x)?;
    Ok(rewrite_single(&g, x, recursive)?.map(|(terms, cond)| (fac, po, terms, cond)))
}

type PairKey = (
    usize,
    usize,
    usize,
    usize,
    crate::core::sorting::SortKey,
    crate::core::sorting::SortKey,
);

pub(super) fn pair_key(pair: &(Basic, Basic), x: &Basic) -> PolyResult<PairKey> {
    let (a, b) = pair;
    Ok((
        exponents(a, x).len().max(exponents(b, x).len()),
        functions(a, x).len().max(functions(b, x).len()),
        find_splitting_points(a, x)?
            .len()
            .max(find_splitting_points(b, x)?.len()),
        node_count(a) + node_count(b),
        sort_key(a),
        sort_key(b),
    ))
}

/// `f` as `fac*po*g1*g2`, `g1` and `g2` sums of single G-functions
/// (`_rewrite2`).
pub(super) fn rewrite2(f: &Basic, x: &Basic) -> PolyResult<Option<(Basic, Basic, Vec<GTerm>, Vec<GTerm>, Basic)>> {
    let (fac, po, g) = split_mul(f, x)?;
    let factors: Vec<Basic> = mul_args_repeated(&g)?;
    // a factor which the table has only beside a step (acos(x)*Heaviside(1 - x)) counts as rewritable
    for e in &factors {
        if rewrite_single(e, x, false)?.is_some() {
            continue;
        }
        let mut beside_a_step: bool = false;
        for h in factors.iter().filter(|h| is_fn(h, &[Function::Heaviside])) {
            if rewrite_single(&m2(e, h)?, x, false)?.is_some() {
                beside_a_step = true;
                break;
            }
        }
        if !beside_a_step {
            return Ok(None);
        }
    }
    let Some(parts) = mul_as_two_parts(&g)? else {
        return Ok(None);
    };
    if parts.is_empty() {
        return Ok(None);
    }
    let mut keyed: Vec<(PairKey, (Basic, Basic))> = Vec::new();
    for pair in parts {
        keyed.push((pair_key(&pair, x)?, pair));
    }
    keyed.sort_by(|a, b| a.0.cmp(&b.0));
    for recursive in [false, true] {
        for (_, (fac1, fac2)) in &keyed {
            let g1 = rewrite_single(fac1, x, recursive)?;
            let g2 = rewrite_single(fac2, x, recursive)?;
            if let (Some(g1), Some(g2)) = (g1, g2) {
                let cond: Basic = and_(&[g1.1.clone(), g2.1.clone()]);
                if !is_false(&cond) {
                    return Ok(Some((fac.clone(), po.clone(), g1.0, g2.0, cond)));
                }
            }
        }
    }
    Ok(None)
}

// ---------------------------------------------------------------------
// indefinite integration

/// A value and the condition under which it holds.
pub type ConditionalExpr = (Basic, Basic);

/// The hyperbolic functions of `f` as exponentials
/// (`_rewrite_hyperbolics_as_exp`).
pub(super) fn rewrite_hyperbolics_as_exp(f: &Basic) -> R {
    let mut rule: Vec<(Basic, Basic)> = Vec::new();
    for h in atoms_where(f, &|n| is_fn(n, &HYPERBOLIC)) {
        let r: Basic =
            crate::core::rewriting::rewrite(&h, &[], "exp", &crate::core::rewriting::RewriteHints::default())?;
        rule.push((h, r));
    }
    xreplace(f, &rule)
}

/// `f` with the Bessel functions `J`, `Y`, `I` and `K` of an order which is
/// half an odd integer written with sines, cosines and exponentials: the
/// recurrences in the order (`expand_func`) bring them to the orders `1/2` and
/// `-1/2`, which are DLMF 10.16.1 and 10.39.2 (`besselj(1/2, z) =
/// sqrt(2)*sin(z)/(sqrt(pi)*sqrt(z))`, `besselk(1/2, z) =
/// sqrt(pi)*exp(-z)/(sqrt(2)*sqrt(z))`, principal branches)
/// (`_elementary_half_orders`).
pub fn elementary_half_orders(f: &Basic) -> R {
    use crate::functions::apply_function;
    let half_order = |node: &Basic| -> bool {
        is_fn(
            node,
            &[
                Function::BesselJ,
                Function::BesselY,
                Function::BesselI,
                Function::BesselK,
            ],
        ) && node.args()[0]
            .as_rational()
            .is_some_and(|order| crate::numbers::denom(order) == Int::from(2))
    };
    let base = |node: &Basic| -> R {
        let (order, z) = (&node.args()[0], &node.args()[1]);
        let positive: bool = *order == half();
        if !positive && *order != ng(&half())? {
            return Ok(node.clone());
        }
        let root: Basic = d2(&sqrt(&int(2))?, &m2(&sqrt(&pi())?, &sqrt(z)?)?)?;
        let (f, sign) = match node.head() {
            Head::Function(Function::BesselJ) => (if positive { Function::Sin } else { Function::Cos }, 1),
            Head::Function(Function::BesselY) => {
                if positive {
                    (Function::Cos, -1)
                } else {
                    (Function::Sin, 1)
                }
            }
            Head::Function(Function::BesselI) => (if positive { Function::Sinh } else { Function::Cosh }, 1),
            _ => return d2(&m2(&sqrt(&pi())?, &exp(&ng(z)?)?)?, &m2(&sqrt(&int(2))?, &sqrt(z)?)?),
        };
        m2(&root, &m2(&int(sign), &apply_function(f, std::slice::from_ref(z))?)?)
    };
    crate::core::function::replace_where(f, &half_order, &|node| {
        let expanded: Basic = crate::functions::expand_func::expand_func(node, true)?;
        crate::core::function::replace_where(&expanded, &half_order, &base)
    })
}

pub(super) fn ordered_first(results: Vec<ConditionalExpr>) -> ConditionalExpr {
    let key = |r: &ConditionalExpr| (node_count(&r.0) + node_count(&r.1), sort_key(&r.0), sort_key(&r.1));
    let mut best: Option<(_, ConditionalExpr)> = None;
    for r in results {
        let k = key(&r);
        if best.as_ref().map_or(true, |(bk, _)| k < *bk) {
            best = Some((k, r));
        }
    }
    best.expect("results are not empty").1
}

/// The hyperbolic integrand integrated as exponentials, the value
/// collected in the exponentials.
pub(super) fn collected(rv: ConditionalExpr) -> PolyResult<ConditionalExpr> {
    let value: Basic = factor_terms(&rv.0)?;
    let exponentials: Vec<Basic> = sorted(atoms_where(&value, &|n| is_fn(n, &[Function::Exp])));
    Ok((
        crate::simplify::radsimp::collect(&value, &exponentials, None, Some(false))?,
        rv.1,
    ))
}

/// How many times in a row [`meijerint_indefinite`] integrates by parts
/// (`erf(x)**2` needs two, `x*erf(x)**2` three) (`_PARTS_DEPTH`).
const PARTS_DEPTH: usize = 3;

/// An antiderivative of `f` by rewriting it as G-functions, with the
/// condition under which it holds; `None` when `f` cannot be rewritten
/// (`meijerint_indefinite`).
///
/// The expansions of the G-functions are written for a positive `x`. For an
/// `x` not known positive the antiderivative found is checked at negative
/// points where the integrand is real and, for an `x` not known real, at
/// complex points; the rewritings of
/// [`crate::integrals::meijer_branches::candidates`] keep its values on the
/// positive axis and change its branches off it, and the first which checks is
/// returned, `None` when none does: `lowergamma(2/3, x**6)` for `erf(x**3)`
/// becomes `x**4*(x**6)**(-2/3)*lowergamma(2/3, x**6)`, entire as the
/// integrand is, `x*Ei(x*exp_polar(I*pi)) - I*pi*x + exp(-x)` for `Ei(-x)`
/// becomes `x*Ei(-x) + exp(-x)`, with the branch of the integrand (SymPy's
/// `Piecewise((I*acosh(1/x), 1/Abs(x**2) > 1), (-asin(1/x), True))` for
/// `1/(x*sqrt(x**2 - 1))` is wrong for `x < -1`, sympy/sympy#18060,
/// sympy/sympy#30319, and stays refused). A sum, or a polynomial times
/// G-functions, is integrated term by term, and a product with a factor whose
/// derivative is a G-function (`erf`, `Si`, `Ei`, `log`, `atan`, ...) by parts
/// ([`crate::integrals::meijer_products`]); a power `x**a` with a symbolic `a`
/// gets SymPy's case `a = -1`, `Piecewise((x**(a + 1)/(a + 1), Ne(a, -1)),
/// (log(x), True))`, and the other isolated values of the parameters at which
/// an antiderivative is undefined are left to
/// [`crate::integrals::indefinite::indefinite_integral`]
/// (`docs/conventions.md`).
///
/// A piece of a `Piecewise` antiderivative is returned alone only when it is
/// right in every region of the positive axis too (the piece `0` of
/// `Piecewise((0, Abs(x**3) < 1), ...)` for `x**2*Heaviside(x**3 - 1)` is not,
/// sympy/sympy#32178 MI1), and the constant dropped from a `Piecewise` is the
/// same in all its branches, which join where they meet (SymPy dropped each
/// branch's own, MI5). A G-function or a hypergeometric function with `x` in
/// its parameters is not integrated (`None`; SymPy took the parameters as
/// constants, MI2).
pub fn meijerint_indefinite(f: &Basic, x: &Basic) -> PolyResult<Option<ConditionalExpr>> {
    let _evaluating = crate::core::parameters::evaluating();
    if variable_parameters(f, x) {
        return Ok(None);
    }
    indefinite(f, x, PARTS_DEPTH)
}

/// Whether the node `f` is a G-function or a hypergeometric function with `x`
/// in its parameters.
fn has_variable_parameters(f: &Basic, x: &Basic) -> bool {
    is_hyper_or_g(f) && f.args()[..2].iter().any(|params| params.has(x))
}

/// Whether a G-function or a hypergeometric function of `e` has `x` in its
/// parameters: no theorem of this module applies to it (SymPy took them as
/// constants, sympy/sympy#32178 MI2: the integral of `meijerg([], [], [x],
/// [], x)`, that is `x**x*exp(-x)`, over `(1, 2)` was a value with an internal
/// Dummy) (`_variable_parameters`).
fn variable_parameters(e: &Basic, x: &Basic) -> bool {
    has_any(e, &|node| has_variable_parameters(node, x))
}

/// [`meijerint_indefinite`], integrating by parts at most `depth` times in a
/// row; the factor free of `x` taken out first (`_indefinite`).
fn indefinite(e: &Basic, x: &Basic, depth: usize) -> PolyResult<Option<ConditionalExpr>> {
    let (constant, g) = crate::core::expr::as_independent(e, x, false)?;
    if constant != one() && g.has(x) {
        return match indefinite(&g, x, depth)? {
            None => Ok(None),
            Some((value, condition)) => Ok(Some((m2(&constant, &value)?, condition))),
        };
    }
    if let Some(power) = power_antiderivative(e, x)? {
        return Ok(Some((power, true_())));
    }
    if let Some(found) = substituted(e, x, depth)? {
        return match found {
            None => Ok(None),
            Some(found) => checked(found, e, x),
        };
    }
    if let Some(found) = unchecked_indefinite(e, x)? {
        if let Some(right) = checked(found, e, x)? {
            return Ok(Some(right));
        }
    }
    sums_and_products(e, x, depth)
}

/// The antiderivative of `c*x**a`, with SymPy's case `a = -1` for a symbolic
/// `a`; `None` for another integrand (`_power_antiderivative`).
fn power_antiderivative(e: &Basic, x: &Basic) -> PolyResult<Option<Basic>> {
    let (c, rest) = crate::core::expr::as_independent(e, x, false)?;
    let power: bool = rest.is_pow() && rest.args()[0] == *x;
    if power && !rest.args()[1].has(x) && !crate::core::assumptions::is_number(&rest.args()[1]) {
        let a: &Basic = &rest.args()[1];
        let a1: Basic = a2(a, &one())?;
        return piecewise(&[
            (d2(&m2(&c, &p2(x, &a1)?)?, &a1)?, ne(a, &int(-1))?),
            (m2(&c, &log(x)?)?, true_()),
        ])
        .map(Some);
    }
    if rest == one() || rest == *x || (power && crate::core::assumptions::is_number(&rest.args()[1])) {
        return super::meijer_products::power_antiderivative(e, x);
    }
    Ok(None)
}

/// `Some(found)` when the antiderivative of `e` is computed through a
/// substitution: the negative parameters written as minus positive ones, a
/// negative `x` as minus a positive one, a positive `x` with splitting points
/// as a real one; `None` otherwise (`_substituted`).
fn substituted(e: &Basic, x: &Basic, depth: usize) -> PolyResult<Option<Option<ConditionalExpr>>> {
    let (flipped, back) = positive_parameters(e, x)?;
    if !back.is_empty() {
        return with_parameters(indefinite(&flipped, x, depth)?, &back).map(Some);
    }
    if !yes(x, Predicate::extended_real) {
        return Ok(None);
    }
    // the shifts of unchecked_indefinite do not keep the sign of x, which hyperexpand
    // uses (the bug: the antiderivative of sqrt(n + 1)*(n + 2), n < 0,
    // had the derivative -sqrt(n + 1)*(n + 2) on (-1, 0))
    let negative_x: bool = yes(x, Predicate::extended_negative);
    if negative_x {
        // a negative x is -y for a positive y, the variable which the
        // expansions are written for (the bug: the antiderivative of
        // sin(x)/x, x < 0, was -Si(x), sympy/sympy#4706)
        let name: String = crate::integrals::antiderivative::symbol_name(x);
        let y: Basic = Dummy::new(&name, &[(Predicate::positive, true)]).0;
        let minus_x: Basic = ng(x)?;
        return Ok(Some(match indefinite(&subs(e, x, &ng(&y)?)?, &y, depth)? {
            None => None,
            Some((value, cond)) => Some((ng(&subs(&value, &y, &minus_x)?)?, subs(&cond, &y, &minus_x)?)),
        }));
    }
    if yes(x, Predicate::extended_positive) && find_splitting_points(e, x)?.iter().any(|p| *p != zero()) {
        let name: String = crate::integrals::antiderivative::symbol_name(x);
        let plain: Basic = Dummy::new(&name, &[(Predicate::real, true)]).0;
        return Ok(Some(match indefinite(&subs(e, x, &plain)?, &plain, depth)? {
            None => None,
            Some((value, cond)) => Some((subs(&value, &plain, x)?, subs(&cond, &plain, x)?)),
        }));
    }
    Ok(None)
}

/// `F` with `log(P**n)` written `n*log(P)`: the expansions write `log(x)` as
/// `log(x**2)/2`, which is only right for `re(x) > 0`: `x*Ci(x) - sin(x)`
/// comes as `x*Ci(x) - sin(x) + x*(log(x**2)/2 - log(x))`, whose derivative is
/// `Ci(x) - I*pi` in the second quadrant (`_logarithms_of_powers`).
fn logarithms_of_powers(big_f: &Basic, x: &Basic) -> R {
    let mut rule: Vec<(Basic, Basic)> = Vec::new();
    for node in atoms_where(big_f, &|n| is_fn(n, &[Function::Log])) {
        let argument: &Basic = &node.args()[0];
        if argument.is_pow() && argument.args()[0].has(x) && is_integer_node(&argument.args()[1]) {
            let value: Basic = m2(&argument.args()[1], &log(&argument.args()[0])?)?;
            rule.push((node.clone(), value));
        }
    }
    if rule.is_empty() {
        return Ok(big_f.clone());
    }
    subs_map(big_f, &rule)
}

/// The first of the antiderivatives rewritten from `found` which is not wrong
/// where it claims to hold ([`wrong_somewhere`], and [`wrong_for_complex_x`]
/// for an `x` not known real); `None` when none is right (`_checked`).
fn checked(found: ConditionalExpr, e: &Basic, x: &Basic) -> PolyResult<Option<ConditionalExpr>> {
    use super::meijer_branches::{candidates, tidy};
    let (mut big_f, condition) = found;
    let mut tried: Vec<Basic> = if yes(x, Predicate::extended_positive) {
        vec![tidy(&big_f, x)?]
    } else {
        // (log(1/x) written -log(x): the form continued from above the real line, right for x < 0)
        big_f = continued_from_above(&big_f, x)?;
        candidates(&big_f, e, x)?
    };
    let powers: Basic = tidy(&logarithms_of_powers(&big_f, x)?, x)?;
    if !tried.contains(&powers) {
        let tidied: Basic = tidy(&big_f, x)?;
        let place: usize = tried.iter().position(|c| *c == tidied).map_or(tried.len(), |i| i + 1);
        tried.insert(place, powers);
    }
    // a piece of a Piecewise alone holds on its region only: it is checked
    // in every region of the positive axis too (sympy/sympy#32178 MI1:
    // the piece 0 of the antiderivative of x**2*Heaviside(x**3 - 1) was
    // returned, MI5: the piece for x > 1 of that of (1 - x)**(3/2)/sqrt(x))
    let in_pieces: bool = matches!(big_f.head(), Head::Piecewise);
    let regions: Vec<Basic> = if in_pieces {
        region_points(&big_f, e, x)?
    } else {
        Vec::new()
    };
    for candidate in tried {
        let piece: bool = in_pieces && !matches!(candidate.head(), Head::Piecewise);
        let claim: ConditionalExpr = (candidate, condition.clone());
        if wrong_somewhere(&claim, e, x, if piece { &regions } else { &[] })? {
            continue;
        }
        if !yes(x, Predicate::extended_real) && wrong_for_complex_x(&claim.0, e, x)? {
            continue;
        }
        return Ok(Some(claim));
    }
    Ok(None)
}

/// The points of [`POSITIVE_POINTS`] and, for each branch of `F` taken
/// somewhere on a grid (`37/29*2**k`, from about `1/800` to `1300`, the
/// parameters at the positive values of [`parameter_values`]), the first point
/// of the grid where it is (`_region_points`).
fn region_points(big_f: &Basic, f: &Basic, x: &Basic) -> PolyResult<Vec<Basic>> {
    let parameters: Vec<Basic> = parameters_of(big_f, f, x);
    let mut at: HashMap<Basic, Basic> = parameter_values(&parameters, false)
        .unwrap_or_default()
        .into_iter()
        .collect();
    let mut points: Vec<Basic> = POSITIVE_POINTS
        .iter()
        .map(|p| point_value(*p))
        .collect::<PolyResult<_>>()?;
    let mut taken: HashSet<usize> = HashSet::new();
    for k in -10i64..=10 {
        let power: i64 = 1 << k.abs();
        let point: Basic = if k < 0 {
            rational(37, 29 * power)
        } else {
            rational(37 * power, 29)
        };
        at.insert(x.clone(), point.clone());
        for (branch, pair) in big_f.args().iter().enumerate() {
            // (as in Python, where xreplace does not evaluate the condition: a relation is never decided here)
            let holds: Basic = pair.args()[1].xreplace(&at);
            if is_false(&holds) {
                continue;
            }
            if is_true(&holds) && taken.insert(branch) {
                points.push(point);
            }
            break;
        }
    }
    Ok(points)
}

/// The antiderivative of a sum (or of a polynomial times G-functions) term by
/// term, else of a product by parts ([`crate::integrals::meijer_products`])
/// (`_sums_and_products`).
fn sums_and_products(e: &Basic, x: &Basic, depth: usize) -> PolyResult<Option<ConditionalExpr>> {
    use super::meijer_products::{expanded_terms, integrate_by_parts};
    if let Some(terms) = expanded_terms(e, x)? {
        let mut total: Basic = zero();
        let mut condition: Basic = true_();
        let mut whole: bool = true;
        for term in terms {
            let (coefficient, g) = crate::core::expr::as_independent(&term, x, false)?;
            if !g.has(x) {
                total = a2(&total, &m2(&term, x)?)?;
                continue;
            }
            let Some((value, more)) = indefinite(&g, x, depth)? else {
                whole = false;
                break;
            };
            total = a2(&total, &m2(&coefficient, &value)?)?;
            condition = and_(&[condition, more]);
        }
        if whole {
            return Ok(Some((total, condition)));
        }
    }
    if depth > 0 {
        return integrate_by_parts(e, x, &|g| indefinite(g, x, depth - 1));
    }
    Ok(None)
}

/// `F` with `log(1/x)` written `-log(x)`: the two are the same function off
/// the negative real axis, and the second is continuous from above there, as
/// the principal powers are (the expansions for `|x| > 1` have `log(1/x)`: the
/// antiderivative `-4*x**(5/4)*log(1/x)/5 - 16*x**(5/4)/25` of
/// `x**(1/4)*log(x)` was wrong at `x = -3`) (`_continued_from_above`).
pub(super) fn continued_from_above(big_f: &Basic, x: &Basic) -> R {
    let reciprocal: Basic = p2(x, &int(-1))?;
    crate::core::function::replace_where(
        big_f,
        &|node| is_fn(node, &[Function::Log]) && node.args()[0] == reciprocal,
        &|_| ng(&log(x)?),
    )
}

/// A complex rational number: the numerators and denominators of its real
/// and its imaginary part.
type Point = ((i64, i64), (i64, i64));

/// The points off the real line, and on its negative part where the integrand
/// is not real, at which the antiderivative of an integrand in an `x` not
/// known real is checked (`_OFF_LINE_POINTS`).
const OFF_LINE_POINTS: [Point; 6] = [
    ((-333, 64), (0, 1)),
    ((-1, 3), (0, 1)),
    ((1, 1), (7, 5)),
    ((-2, 1), (3, 2)),
    ((0, 1), (-1, 3)),
    ((3, 7), (-2, 1)),
];

/// The negative points at which [`meijerint_indefinite`] checks an
/// antiderivative (`_NEGATIVE_POINTS`).
const NEGATIVE_POINTS: [Point; 3] = [((-333, 64), (0, 1)), ((-3, 2), (0, 1)), ((-1, 3), (0, 1))];

/// The positive points at which it is checked for negative parameters
/// (`_POSITIVE_POINTS`).
const POSITIVE_POINTS: [Point; 3] = [((1, 3), (0, 1)), ((3, 2), (0, 1)), ((333, 64), (0, 1))];

/// The complex points at which it is checked for an `x` not known real
/// (`_COMPLEX_POINTS`).
const COMPLEX_POINTS: [Point; 4] = [((0, 1), (1, 1)), ((1, 1), (1, 1)), ((-3, 2), (2, 3)), ((1, 2), (-3, 2))];

pub(super) fn point_value(point: Point) -> R {
    let ((p, q), (r, s)) = point;
    a2(&rational(p, q), &m2(&rational(r, s), &imag())?)
}

/// The symbols of `F` and `f` but `x`, by their names.
pub(super) fn parameters_of(big_f: &Basic, f: &Basic, x: &Basic) -> Vec<Basic> {
    let mut symbols = big_f.free_symbols();
    symbols.extend(f.free_symbols());
    let mut parameters: Vec<Basic> = symbols.into_iter().filter(|s| s != x).collect();
    parameters.sort_by_key(crate::integrals::antiderivative::symbol_name);
    parameters
}

/// Whether `difference` is clearly not zero at `at`, a point where `f` is a
/// finite number (a real one with `real`).
pub(super) fn wrong_at(difference: &Basic, f: &Basic, at: &[(Basic, Basic)], real: bool) -> bool {
    let Some((a, b)) = crate::numeric::reliable_complex(f, 20, at) else {
        return false;
    };
    if real && b != 0.0 {
        return false;
    }
    let Some((re, im)) = crate::numeric::reliable_complex(difference, 20, at) else {
        return false;
    };
    re.hypot(im) > a.hypot(b).max(1.0) * 1e-12
}

/// Whether `F' - f` is clearly not zero at a point of [`OFF_LINE_POINTS`]
/// where `f` is a finite number (the parameters at small positive rational
/// values): SymPy's `lowergamma(2/3, x**6)` form for `erf(x**3)` and its
/// `acosh(x - I)` for `1/sqrt((x - I)**2 - 1)` hold on a part of the real line
/// only (`_wrong_for_complex_x`).
pub(super) fn wrong_for_complex_x(big_f: &Basic, f: &Basic, x: &Basic) -> PolyResult<bool> {
    let parameters: Vec<Basic> = parameters_of(big_f, f, x);
    let rule: Vec<(Basic, Basic)> = parameter_values(&parameters, false).unwrap_or_default();
    let difference: Basic = s2(&crate::core::function::derivative(big_f, x)?, f)?;
    for point in OFF_LINE_POINTS {
        let mut at: Vec<(Basic, Basic)> = rule.clone();
        at.push((x.clone(), off_the_circles(big_f, x, &point_value(point)?, &rule)?));
        if wrong_at(&difference, f, &at, false) {
            return Ok(true);
        }
    }
    Ok(false)
}

/// `point`, or `9/8` of it (the factor `_NUDGE`, which moves a check point off
/// the circle of convergence of a G-function) when an unexpanded G-function of
/// `F` with as many `a` as `b` parameters has an argument of modulus 1 there
/// (at most four times). Such a point is on the circle where the two
/// expansions of the G-function meet, at which its series converges slowly or
/// not at all: the check of the antiderivative of `x*log(x)` at `x = I`
/// evaluated two G-functions there at 1024 bits, 6 to 25 seconds. The value on
/// the circle is the limit of those on either side, so the point moved along
/// its ray (same quadrant, same sign when real) checks the same formula
/// (`_off_the_circles`).
pub fn off_the_circles(big_f: &Basic, x: &Basic, point: &Basic, rule: &[(Basic, Basic)]) -> R {
    let circles: Vec<Basic> = atoms_where(big_f, &|n| matches!(n.head(), Head::MeijerG))
        .iter()
        .filter(|g| {
            let [an, aother, bm, bother] = meijerg_lists(g);
            an.len() + aother.len() == bm.len() + bother.len()
        })
        .map(g_argument)
        .collect();
    let mut point: Basic = point.clone();
    if circles.is_empty() {
        return Ok(point);
    }
    for _ in 0..4 {
        let mut at: HashMap<Basic, Basic> = rule.iter().cloned().collect();
        at.insert(x.clone(), point.clone());
        let mut on_circle: bool = false;
        for z in &circles {
            if abs_(&z.xreplace(&at))? == one() {
                on_circle = true;
                break;
            }
        }
        if !on_circle {
            return Ok(point);
        }
        point = m2(&rational(9, 8), &point)?;
    }
    Ok(point)
}

/// Small rational values of `parameters`: positive ones, or with `negative`
/// the opposite ones for the parameters which may be negative (`None` when
/// none may be) (`_parameter_values`).
pub(super) fn parameter_values(parameters: &[Basic], negative: bool) -> Option<Vec<(Basic, Basic)>> {
    let mut rule: Vec<(Basic, Basic)> = Vec::new();
    let mut flipped: bool = false;
    for (k, s) in parameters.iter().enumerate() {
        let size: i64 = 2 * k as i64 + 3;
        let flip: bool = negative
            && is(s, Predicate::extended_real) != Some(false)
            && !yes(s, Predicate::extended_nonnegative)
            && !yes(s, Predicate::integer);
        flipped |= flip;
        rule.push((s.clone(), rational(if flip { -size } else { size }, 7)));
    }
    (flipped || !negative).then_some(rule)
}

/// Whether the antiderivative `found` of `f` is wrong where it claims to hold:
/// its derivative is clearly not `f` at a point of [`NEGATIVE_POINTS`] (`x` not
/// known positive) where `f` is real, at a point of [`COMPLEX_POINTS`] (`x` not
/// known real), or, the parameters which may be negative at negative values, at
/// a point of [`POSITIVE_POINTS`] (the expansions of the G-functions are written
/// for a positive `x` and positive parameters: `x/sqrt(1 + x**2/a**2)` for
/// `(a/sqrt(x**2 + a**2))**3` is wrong for `a < 0`, `erf(x**3)` gets
/// `lowergamma(2/3, x**6)`, which is wrong for a complex `x`,
/// sympy/sympy#30430); or, the parameters positive, at a point of `positive`
/// (a piece of a `Piecewise` antiderivative, [`region_points`]), where `f` need
/// not be real (`_wrong_somewhere`).
pub(super) fn wrong_somewhere(found: &ConditionalExpr, f: &Basic, x: &Basic, positive: &[Basic]) -> PolyResult<bool> {
    let (big_f, condition) = found;
    let parameters: Vec<Basic> = parameters_of(big_f, f, x);
    let difference: Basic = s2(&crate::core::function::derivative(big_f, x)?, f)?;
    for negative in [false, true] {
        let Some(rule) = parameter_values(&parameters, negative) else {
            continue;
        };
        let mut checks: Vec<(Basic, bool)> = Vec::new();
        let mut extend = |points: &[Point], real: bool| -> PolyResult<()> {
            for p in points {
                checks.push((point_value(*p)?, real));
            }
            Ok(())
        };
        if negative && !yes(x, Predicate::extended_negative) {
            extend(&POSITIVE_POINTS, true)?;
        }
        if !yes(x, Predicate::extended_positive) {
            extend(&NEGATIVE_POINTS, true)?;
        }
        if !yes(x, Predicate::extended_real) {
            extend(&COMPLEX_POINTS, false)?;
        }
        if !negative && !yes(x, Predicate::extended_negative) {
            // the positive points asked for, at which the integrand need not be real
            checks.splice(0..0, positive.iter().map(|p| (p.clone(), false)));
        }
        for (point, real) in checks {
            let mut at: Vec<(Basic, Basic)> = rule.clone();
            at.push((x.clone(), off_the_circles(big_f, x, &point, &rule)?));
            let replacements: HashMap<Basic, Basic> = at.iter().cloned().collect();
            if !is_true(&condition.xreplace(&replacements)) {
                continue;
            }
            if wrong_at(&difference, f, &at, real) {
                return Ok(true);
            }
        }
    }
    Ok(false)
}

/// [`meijerint_indefinite`] of one term, without the substitutions of
/// [`substituted`] and the checks (`_meijerint_indefinite`).
pub(super) fn unchecked_indefinite(e: &Basic, x: &Basic) -> PolyResult<Option<ConditionalExpr>> {
    let mut results: Vec<ConditionalExpr> = Vec::new();
    let mut points: Vec<Basic> = find_splitting_points(e, x)?;
    if !points.contains(&zero()) {
        points.push(zero());
    }
    for a in sorted(points) {
        let Some(found) = meijerint_indefinite_1(&subs(e, x, &a2(x, &a)?)?, x)? else {
            continue;
        };
        let res: ConditionalExpr = (subs(&found.0, x, &s2(x, &a)?)?, found.1);
        if has_where(&res.0, &is_hyper_or_g)? && (is_true(&res.1) || has_any(e, &is_hyper_or_g)) {
            results.push(res);
        } else {
            return Ok(Some(res));
        }
    }
    if has_heads(e, &HYPERBOLIC) {
        if let Some(rv) = meijerint_indefinite(&rewrite_hyperbolics_as_exp(e)?, x)? {
            return Ok(Some(collected(rv)?));
        }
    }
    if !results.is_empty() {
        return Ok(Some(ordered_first(results)));
    }
    Ok(None)
}

/// [`meijerint_indefinite`] without the substitutions
/// (`_meijerint_indefinite_1`).
pub(super) fn meijerint_indefinite_1(f: &Basic, x: &Basic) -> PolyResult<Option<ConditionalExpr>> {
    let Some((fac, po, gl, cond)) = rewrite1(f, x, true)? else {
        return Ok(None);
    };
    let mut res: Basic = zero();
    for (big_c, s, g) in gl {
        let (a, b) = get_coeff_exp(&g_argument(&g), x)?;
        let (_, c) = get_coeff_exp(&po, x)?;
        let c: Basic = a2(&c, &s)?;
        // the substitution t = a*x**b, t**rho*G(params, t) = G(params +
        // rho, t), and the integral of G(params, t) is G(1, params + 1, 0,
        // t) or the one with 1 and 0 exchanged
        let fac_: Basic = d2(&m2(&m2(&fac, &big_c)?, &p2(x, &a2(&one(), &c)?)?)?, &b)?;
        let rho: Basic = d2(&a2(&c, &one())?, &b)?;
        let t: Basic = dummy("t", "meijerint-indefinite", &one(), false);
        let mut nonpositive_integer: bool = false;
        for p in g_bm(&g) {
            let shifted_: Basic = a2(&p, &rho)?;
            if yes(&shifted_, Predicate::integer) && is_true(&le(&shifted_, &zero())?) {
                nonpositive_integer = true;
                break;
            }
        }
        let [an, aother, bm, bother] = lists(&g);
        let r: Basic = if nonpositive_integer {
            let mut ao: Vec<Basic> = aother.clone();
            ao.push(s2(&one(), &rho)?);
            let mut b2: Vec<Basic> = bm.clone();
            b2.push(ng(&rho)?);
            ng(&g_(&an, &ao, &b2, &bother, &t)?)?
        } else {
            let mut a1: Vec<Basic> = an.clone();
            a1.push(s2(&one(), &rho)?);
            let mut bo: Vec<Basic> = bother.clone();
            bo.push(ng(&rho)?);
            g_(&a1, &aother, &bm, &bo, &t)?
        };
        // the antiderivative is most often expected to be defined near 0
        let at_zero: Basic = subs(f, x, &zero())?;
        let place: Option<Basic> = if yes(&b, Predicate::extended_nonnegative) && !has_nan_zoo(&at_zero) {
            Some(zero())
        } else {
            None
        };
        let expanded: Basic = crate::simplify::hyperexpand::hyperexpand(
            &subs(&r, &t, &m2(&a, &p2(x, &b)?)?)?,
            false,
            crate::simplify::hyperexpand::Rewrite::Default,
            place.as_ref(),
        )?;
        res = a2(&res, &powdenest_polar(&m2(&fac_, &expanded)?)?)?;
    }
    let clean = |e: &Basic| -> R {
        // the superfluous powers of x multiplied out
        crate::core::function::expand_mul(&cancel(e)?, false)
    };
    let res: Basic = piecewise_fold(&res, None)?;
    let res: Basic = if matches!(res.head(), Head::Piecewise) {
        // the constant of the first branch chopped off all of them: SymPy
        // chopped each branch's own, and the antiderivative jumped where
        // the branches meet (sympy/sympy#32178 MI5: Piecewise((0, Abs(x) <
        // 1), (x*log(1/x)**2 + 2*x*log(1/x) + 2*x, 1/Abs(x) < 1), ...) for
        // log(x)**2*Heaviside(x - 1), whose second branch had lost its -2)
        let mut branches: Vec<(Basic, Basic)> = Vec::new();
        for pair in res.args() {
            branches.push((clean(&pair.args()[0])?, pair.args()[1].clone()));
        }
        let (chopped, _) = coeff_add(&branches[0].0, x)?;
        let mut pairs: Vec<Basic> = Vec::new();
        for (e, c) in &branches {
            pairs.push(crate::functions::elementary::piecewise::expr_cond_pair(
                &my_unpolarify(&s2(e, &chopped)?)?,
                c,
            ));
        }
        crate::functions::elementary::piecewise::piecewise_node(pairs)
    } else {
        // the constants chopped off
        my_unpolarify(&add_n(&coeff_add(&clean(&res)?, x)?.1)?)?
    };
    Ok(Some((res, my_unpolarify_cond(&cond)?)))
}

/// A condition `x < c`, `x <= c`, `x > c` or `x >= c` with a real number
/// `c`: `(c, below, closed)`; `None` for another condition
/// (`_breakpoint`).
pub(super) fn breakpoint(cond: &Basic, x: &Basic) -> Option<(Basic, bool, bool)> {
    if !is_relational(cond) {
        return None;
    }
    let op: RelOp = rel_op(cond);
    if !matches!(op, RelOp::Lt | RelOp::Le | RelOp::Gt | RelOp::Ge) {
        return None;
    }
    let (lhs, rhs) = (&cond.args()[0], &cond.args()[1]);
    let below_op: bool = matches!(op, RelOp::Lt | RelOp::Le);
    let (c, below) = if lhs == x && !rhs.has(x) {
        (rhs.clone(), below_op)
    } else if rhs == x && !lhs.has(x) {
        (lhs.clone(), !below_op)
    } else {
        return None;
    };
    if !(crate::core::assumptions::is_number(&c) && yes(&c, Predicate::extended_real)) {
        return None;
    }
    Some((c, below, matches!(op, RelOp::Le | RelOp::Ge)))
}

pub(super) fn float_of(c: &Basic) -> f64 {
    crate::core::evalf::numeric_value(c, 64)
        .map(|v| crate::core::evalf::parts(&v).0.to_f64().value())
        .unwrap_or(f64::NAN)
}

/// A continuous antiderivative of a `Piecewise` whose conditions are `x`
/// against real numbers, the pieces by the verified methods, each shifted
/// to join the one before at the breakpoint (`_piecewise_antiderivative`).
pub(super) fn piecewise_antiderivative(f: &Basic, x: &Basic) -> PolyResult<Option<Basic>> {
    let mut pieces: Vec<(Basic, Option<(Basic, bool, bool)>)> = Vec::new();
    for pair in f.args() {
        let (expr, cond) = (&pair.args()[0], &pair.args()[1]);
        if is_true(cond) {
            pieces.push((expr.clone(), None));
            break;
        }
        let Some(point) = breakpoint(cond, x) else {
            return Ok(None);
        };
        pieces.push((expr.clone(), Some(point)));
    }
    let mut cuts: Vec<Basic> = Vec::new();
    for (_, p) in &pieces {
        if let Some((c, _, _)) = p {
            if !cuts.contains(c) {
                cuts.push(c.clone());
            }
        }
    }
    if cuts.is_empty() {
        return Ok(None);
    }
    cuts.sort_by(|a, b| {
        float_of(a)
            .partial_cmp(&float_of(b))
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    let mut samples: Vec<Basic> = vec![s2(&cuts[0], &one())?];
    for w in cuts.windows(2) {
        samples.push(d2(&a2(&w[0], &w[1])?, &int(2))?);
    }
    samples.push(a2(&cuts[cuts.len() - 1], &one())?);
    let piece_at = |point: &Basic| -> PolyResult<Option<Basic>> {
        for (expr, cond) in &pieces {
            let Some((c, below, _)) = cond else {
                return Ok(Some(expr.clone()));
            };
            let holds: Basic = if *below { lt(point, c)? } else { gt(point, c)? };
            if is_true(&holds) {
                return Ok(Some(expr.clone()));
            }
        }
        Ok(None)
    };
    let mut total: Option<Basic> = None;
    let mut branches: Vec<(Basic, Basic)> = Vec::new();
    for (i, sample) in samples.iter().enumerate() {
        let Some(g) = piece_at(sample)? else {
            return Ok(None);
        };
        let mut big_g: Basic = if g.has(x) {
            let Some(found) = crate::integrals::indefinite::verified_antiderivative(&g, x, &[], None)? else {
                return Ok(None);
            };
            found.0
        } else {
            m2(&g, x)?
        };
        if let Some(t) = &total {
            let c: &Basic = &cuts[i - 1];
            big_g = a2(&big_g, &s2(&subs(t, x, c)?, &subs(&big_g, x, c)?)?)?;
            if has_nan_zoo(&big_g) {
                return Ok(None);
            }
        }
        total = Some(big_g.clone());
        let cond: Basic = if i < cuts.len() { le(x, &cuts[i])? } else { true_() };
        branches.push((big_g, cond));
    }
    Ok(Some(piecewise(&branches)?))
}

pub(super) fn is_unevaluated(e: &Basic) -> bool {
    has_any(e, &|n| matches!(n.head(), Head::Integral | Head::NonElementaryIntegral))
}

/// SymPy's `integrate(f, x, meijerg=True, risch=False)`: each term, its
/// constant factor out, by [`meijerint_indefinite`] when the condition is
/// `True`, else by `manualintegrate`; a lone term whose products of `sin`
/// and `cos` are sums is integrated as that sum. `None` when a term has no
/// antiderivative (`meijer_antiderivative`).
pub fn meijer_antiderivative(f: &Basic, x: &Basic) -> PolyResult<Option<Basic>> {
    let e: &Basic = f;
    if matches!(e.head(), Head::Piecewise) {
        return piecewise_antiderivative(e, x);
    }
    if !e.has(x) {
        return Ok(Some(m2(e, x)?));
    }
    let terms: Vec<Basic> = add_args(e);
    let mut parts: Vec<Basic> = Vec::new();
    for term in &terms {
        let (coeff, g) = crate::core::expr::as_independent(term, x, false)?;
        let mut h: Option<Basic> = None;
        if let Some(found) = meijerint_indefinite(&g, x)? {
            if !is_true(&found.1) {
                // SymPy's Piecewise with the unevaluated integral
                return Ok(None);
            }
            h = Some(found.0);
        } else {
            let manual: Basic = crate::integrals::manualintegrate::manualintegrate(&g, x)?;
            if !is_unevaluated(&manual) {
                h = Some(manual);
            }
        }
        if h.is_none() && terms.len() == 1 {
            let expanded: Basic = crate::core::function::expand_with(
                &crate::simplify::fu::sincos_to_sum(e)?,
                false,
                crate::core::function::Hints::DEFAULT,
            )?;
            if expanded.is_add() {
                return meijer_antiderivative(&expanded, x);
            }
        }
        let Some(h) = h else {
            return Ok(None);
        };
        parts.push(m2(&coeff, &h)?);
    }
    Ok(Some(add_n(&parts)?))
}

// ---------------------------------------------------------------------
// definite integration

pub(super) fn minus(value: Option<ConditionalExpr>) -> PolyResult<Option<ConditionalExpr>> {
    match value {
        None => Ok(None),
        Some((v, c)) => Ok(Some((ng(&v)?, c))),
    }
}

/// `f` with its negative symbols `s` other than `x` written `-t`, `t`
/// positive, and the pairs `(t, s)`. The polar lift of a negative symbol
/// has the argument `pi` beside that of its coefficient, and their sum may
/// be a turn off the principal argument: the integral of `exp(-2*I*pi*k*
/// x)/(x**2 + 1)` for `k < 0` had the value for `k > 0`, with the condition
/// `True` (`_positive_parameters`).
pub(super) fn positive_parameters(f: &Basic, x: &Basic) -> PolyResult<(Basic, Vec<(Basic, Basic)>)> {
    use crate::integrals::antiderivative::symbol_name;
    let mut negative: Vec<Basic> = f
        .free_symbols()
        .into_iter()
        .filter(|s| s != x && yes(s, Predicate::extended_negative))
        .collect();
    negative.sort_by_key(symbol_name);
    let back: Vec<(Basic, Basic)> = negative
        .into_iter()
        .map(|s| (new_dummy(&symbol_name(&s), true), s))
        .collect();
    if back.is_empty() {
        return Ok((f.clone(), back));
    }
    Ok((subs_map(f, &negated(&back, true)?)?, back))
}

/// The pairs `(s, -t)` (`forward`) or `(t, -s)` of the pairs `(t, s)`.
pub(super) fn negated(back: &[(Basic, Basic)], forward: bool) -> PolyResult<Vec<(Basic, Basic)>> {
    back.iter()
        .map(|(t, s)| {
            if forward {
                Ok((s.clone(), ng(t)?))
            } else {
                Ok((t.clone(), ng(s)?))
            }
        })
        .collect()
}

pub(super) fn with_parameters(
    found: Option<ConditionalExpr>,
    back: &[(Basic, Basic)],
) -> PolyResult<Option<ConditionalExpr>> {
    let Some((value, cond)) = found else {
        return Ok(None);
    };
    let rule: Vec<(Basic, Basic)> = negated(back, false)?;
    Ok(Some((subs_map(&value, &rule)?, subs_map(&cond, &rule)?)))
}

/// The integral of `f` over `[a, b]` by rewriting it as a product of two
/// G-functions or as one: the value and its convergence condition, `None`
/// when no theorem applies. The value has no polar numbers on the principal
/// sheet, off the cut, inside branched functions ([`principal_arguments`]);
/// those on other sheets stay (`docs/conventions.md`) (`meijerint_definite`).
///
/// The integral is brought to `(0, oo)` (by translations, reflections and
/// Heaviside factors), the integrand written in several forms
/// ([`guess_expansion`]), and each form rewritten as G-functions. Not in SymPy
/// ([`crate::integrals::meijer_substitutions`]): a finite range is split at the
/// points where the arguments vanish into ranges `(0, d)`, where one G-function
/// has a closed integral (`elliptic_k(x**2)*x` over `(0, 1)`, the singular
/// point of `K` at the end); a half line `(c, oo)` is also inverted, `x = 1/u`;
/// and arguments which are not monomials are made monomials by the
/// substitutions `u = (x - x0)**2 + d`, `u = 1/(x - x1)` and `u = exp(-k*x)`;
/// and the Bessel functions of an order which is half an odd integer are
/// written with sines, cosines and exponentials when the theorems fail on them
/// ([`elementary_half_orders`]).
///
/// The isolated values of the parameters where the condition fails or the
/// value keeps a G-function of argument 1 are integrated at the point and come
/// first, `Eq(a, b)`, and a real parameter for whose one sign only the
/// condition holds gets the value at 0 and on the other side
/// ([`crate::integrals::meijer_substitutions::isolated_value_cases`],
/// [`crate::integrals::meijer_substitutions::sign_cases`]; see
/// `docs/conventions.md`); each case is kept when its integral is found within
/// a tenth of the time limit. [`meijerint_definite_with`] without `cases` gives
/// the generic value with its condition.
///
/// Not in SymPy (sympy/sympy#32178 MD1, MD2): the expansion of the G-functions
/// by `hyperexpand` is written with principal functions, right for positive
/// parameters; it is compared with the G-functions at samples of complex
/// parameters and, where they differ, its condition is restricted to the sector
/// of its cuts, the principal sheets of the G-functions or the positive
/// parameters ([`crate::integrals::meijer_sheets::sheet_condition`],
/// `docs/conventions.md`): `exp(a*c)*expint(1, a*c)`, the integral of
/// `exp(-a*x)/(x + c)`, holds for `|arg(a) + arg(c)| < pi`.
pub fn meijerint_definite(f: &Basic, x: &Basic, a: &Basic, b: &Basic) -> PolyResult<Option<ConditionalExpr>> {
    let _evaluating = crate::core::parameters::evaluating();
    meijerint_definite_with(f, x, a, b, true)
}

/// [`meijerint_definite`] with the option `cases` of the Python function.
pub fn meijerint_definite_with(
    f: &Basic,
    x: &Basic,
    a: &Basic,
    b: &Basic,
    cases: bool,
) -> PolyResult<Option<ConditionalExpr>> {
    let _evaluating = crate::core::parameters::evaluating();
    use super::meijer_substitutions::{isolated_value_cases, sign_cases};
    if variable_parameters(f, x) {
        return Ok(None);
    }
    let Some(found) = definite(f, x, a, b, true)? else {
        return Ok(None);
    };
    if !cases || (is_true(&found.1) && !has_any(&found.0, &is_meijerg)) {
        return Ok(Some(found));
    }
    let integrate = |rule: &[(Basic, Basic)]| -> PolyResult<Option<ConditionalExpr>> {
        definite(&subs_map(f, rule)?, x, &subs_map(a, rule)?, &subs_map(b, rule)?, true)
    };
    let mut symbols: HashSet<Basic> = f.free_symbols().into_iter().collect();
    symbols.extend(a.free_symbols());
    symbols.extend(b.free_symbols());
    let parameters: Vec<Basic> = sorted(symbols.into_iter().filter(|s| s != x).collect());
    let found: ConditionalExpr = isolated_value_cases(found, &parameters, &integrate)?;
    sign_cases(found, &parameters, &integrate).map(Some)
}

fn is_infinity(e: &Basic) -> bool {
    matches!(e.head(), Head::Infinity)
}
fn is_negative_infinity(e: &Basic) -> bool {
    matches!(e.head(), Head::NegativeInfinity)
}

/// `res` when it has no G-function left (the answer), else `None`, `res` kept
/// for the end (`keep`).
fn keep(res: Option<ConditionalExpr>, results: &mut Vec<ConditionalExpr>) -> PolyResult<Option<ConditionalExpr>> {
    let Some(res) = res.filter(|r| !is_false(&r.1)) else {
        return Ok(None);
    };
    if has_where(&res.0, &is_meijerg)? {
        results.push(res);
        return Ok(None);
    }
    Ok(Some(res))
}

/// [`meijerint_definite`], with `substitute` the changes of variable of
/// [`crate::integrals::meijer_substitutions::substitutions`] (made once)
/// (`_meijerint_definite`).
fn definite(
    f: &Basic,
    x: &Basic,
    lower: &Basic,
    upper: &Basic,
    substitute: bool,
) -> PolyResult<Option<ConditionalExpr>> {
    use super::meijer_substitutions::{finite_integral, half_line_integral, substitutions};
    if has_heads(f, &[Function::DiracDelta, Function::SingularityFunction]) {
        return Ok(None);
    }
    let (flipped, back) = positive_parameters(f, x)?;
    if !back.is_empty() {
        let forward: Vec<(Basic, Basic)> = negated(&back, true)?;
        let found = definite(
            &flipped,
            x,
            &subs_map(lower, &forward)?,
            &subs_map(upper, &forward)?,
            substitute,
        )?;
        return with_parameters(found, &back);
    }
    let given: &Basic = x;
    // a dummy in case a bound has x
    let d: Basic = Dummy::new("x", &[]).0;
    let e: Basic = subs(f, x, &d)?;
    let x: &Basic = &d;
    if lower == upper {
        return Ok(Some((zero(), true_())));
    }
    let mut results: Vec<ConditionalExpr> = Vec::new();
    if is_negative_infinity(lower) && !is_infinity(upper) {
        return definite(&subs(&e, x, &ng(x)?)?, x, &ng(upper)?, &ng(lower)?, substitute);
    } else if is_negative_infinity(lower) {
        // over (-oo, oo): split at a sensible point
        let mut innermost: Vec<Basic> = sorted(find_splitting_points(&e, x)?);
        innermost.reverse();
        innermost.push(zero());
        for c in innermost {
            if !yes(&c, Predicate::extended_real) {
                continue;
            }
            let Some(res1) = meijerint_definite_2(&subs(&e, x, &a2(x, &c)?)?, x)? else {
                continue;
            };
            // (not in SymPy: the same integral when f is even about c)
            let reflected: Basic = subs(&e, x, &s2(&c, x)?)?;
            let res2 = if reflected == subs(&e, x, &a2(&c, x)?)? {
                Some(res1.clone())
            } else {
                meijerint_definite_2(&reflected, x)?
            };
            let Some(res2) = res2 else { continue };
            let cond: Basic = condsimp(&and_(&[res1.1.clone(), res2.1.clone()]), true)?;
            if is_false(&cond) {
                continue;
            }
            return Ok(Some((a2(&res1.0, &res2.0)?, cond)));
        }
    } else if is_infinity(lower) {
        return minus(definite(&e, x, upper, &oo(), substitute)?);
    } else if *lower == zero() && is_infinity(upper) {
        if let Some(res) = keep(meijerint_definite_2(&e, x)?, &mut results)? {
            return Ok(Some(res));
        }
        // (not in SymPy) translations: (0, oo) is (c, oo) of f(x + c)
        if let Some(res) = heaviside_splits(&e, x, lower, true, &mut results)? {
            return Ok(Some(res));
        }
        let points: Vec<Basic> = find_splitting_points(&e, x)?;
        if let Some(res) = keep(half_line_integral(&e, x, lower, &points)?, &mut results)? {
            return Ok(Some(res));
        }
    } else if is_infinity(upper) {
        if let Some(res) = heaviside_splits(&e, x, lower, false, &mut results)? {
            return Ok(Some(res));
        }
        let moved: Basic = subs(&e, x, &a2(x, lower)?)?;
        if let Some(res) = keep(meijerint_definite_2(&moved, x)?, &mut results)? {
            return Ok(Some(res));
        }
        if yes(lower, Predicate::extended_real) {
            // (not in SymPy) the inversion x = c + 1/u, and the sum over
            // (c, oo) and (lower, c)
            let points: Vec<Basic> = find_splitting_points(&e, x)?;
            if let Some(res) = keep(half_line_integral(&e, x, lower, &points)?, &mut results)? {
                return Ok(Some(res));
            }
        }
    } else {
        let points: Vec<Basic> = find_splitting_points(&e, x)?;
        let length: Basic = s2(upper, lower)?;
        // SymPy's route: the translation by lower, a rotation onto the
        // positive axis, a Heaviside factor (first when lower is a point
        // where an argument vanishes: the arguments stay monomials)
        let rotated = || -> PolyResult<Option<ConditionalExpr>> {
            let moved: Basic = subs(&e, x, &a2(x, lower)?)?;
            let phi: Basic = exp(&m2(&imag(), &arg_(&length)?)?)?;
            let step: Basic = heaviside(&s2(&abs_(&length)?, x)?)?;
            meijerint_definite_2(&m2(&m2(&subs(&moved, x, &m2(&phi, x)?)?, &step)?, &phi)?, x)
        };
        // (not in SymPy) pieces (0, d) at the points where the
        // arguments vanish, with the integral of one G-function there
        let in_pieces = || -> PolyResult<Option<ConditionalExpr>> {
            if yes(&length, Predicate::extended_negative) {
                return minus(finite_integral(&e, x, upper, lower, &points)?);
            }
            finite_integral(&e, x, lower, upper, &points)
        };
        let mut routes: Vec<&dyn Fn() -> PolyResult<Option<ConditionalExpr>>> = vec![&rotated];
        if yes(lower, Predicate::extended_real)
            && yes(upper, Predicate::extended_real)
            && yes(&length, Predicate::extended_nonzero)
        {
            routes.push(&in_pieces);
            if !points.contains(lower) && *lower != zero() {
                routes.reverse();
            }
        }
        for route in routes {
            if let Some(res) = keep(route()?, &mut results)? {
                return Ok(Some(res));
            }
        }
    }
    if has_heads(f, &HYPERBOLIC) {
        if let Some(rv) = definite(&rewrite_hyperbolics_as_exp(f)?, given, lower, upper, false)? {
            return Ok(Some(collected(rv)?));
        }
    }
    let elementary: Basic = elementary_half_orders(f)?;
    if elementary != *f {
        // (not in SymPy) the Bessel functions of half an odd integer order as sines, cosines and exponentials:
        // the G-function of besselj(-1/2, t)**2 has parameters a1 - b1 = 1, outside the theorems, and
        // t*exp(-s*t)*besselj(-1/2, t)**2 over (0, oo) had no value (census maxima/specint:255)
        if let Some(rv) = definite(&elementary, given, lower, upper, substitute)? {
            return Ok(Some(rv));
        }
    }
    if substitute {
        // (not in SymPy) changes of variable which make the arguments monomials
        for (_, pieces) in substitutions(f, given, lower, upper)? {
            let mut total: Basic = zero();
            let mut conditions: Vec<Basic> = Vec::new();
            let mut whole: bool = true;
            for piece in &pieces {
                let found = definite(&piece.integrand, &piece.variable, &piece.lower, &piece.upper, false)?;
                let Some((value, condition)) = found.filter(|r| !is_false(&r.1)) else {
                    whole = false;
                    break;
                };
                total = a2(&total, &value)?;
                conditions.push(condition);
            }
            if whole {
                let sum: ConditionalExpr = (total, condsimp(&and_(&conditions), true)?);
                if let Some(res) = keep(Some(sum), &mut results)? {
                    return Ok(Some(res));
                }
            }
        }
    }
    if !results.is_empty() {
        return Ok(Some(ordered_first(results)));
    }
    Ok(None)
}

/// The integral of `e` over `(lower, oo)` as that of `e(x + c)*Heaviside(x + c
/// - lower)` over `(0, oo)` for the splitting points `c <= lower` (but `lower`
/// with `skip_lower`): the first value without a G-function; those with one
/// are added to `results` (`_heaviside_splits`).
fn heaviside_splits(
    e: &Basic,
    x: &Basic,
    lower: &Basic,
    skip_lower: bool,
    results: &mut Vec<ConditionalExpr>,
) -> PolyResult<Option<ConditionalExpr>> {
    for split in sorted(find_splitting_points(e, x)?) {
        if !is_true(&ge(&s2(lower, &split)?, &zero())?) || (skip_lower && split == *lower) {
            continue;
        }
        let place: Basic = a2(x, &split)?;
        let cut: Basic = m2(&subs(e, x, &place)?, &heaviside(&s2(&place, lower)?)?)?;
        if let Some(res) = keep(meijerint_definite_2(&cut, x)?, results)? {
            return Ok(Some(res));
        }
    }
    Ok(None)
}

/// Sensible rewritings of the integrand (`_guess_expansion`).
pub(super) fn guess_expansion(f: &Basic) -> PolyResult<Vec<Basic>> {
    let mut res: Vec<Basic> = vec![f.clone()];
    let mut push = |e: Basic| {
        if !res.contains(&e) {
            res.push(e);
        }
    };
    push(expand_mul(f)?);
    push(expand(f)?);
    let trig: [Function; 12] = [
        Function::Sin,
        Function::Cos,
        Function::Tan,
        Function::Cot,
        Function::Sec,
        Function::Csc,
        Function::Sinh,
        Function::Cosh,
        Function::Tanh,
        Function::Coth,
        Function::Sech,
        Function::Csch,
    ];
    if has_heads(f, &trig) {
        push(expand_mul(&expand_trig(f)?)?);
    }
    if has_heads(f, &[Function::Sin, Function::Cos]) {
        push(crate::simplify::fu::sincos_to_sum(f)?);
    }
    Ok(res)
}

/// The value and its condition with the lower parameters of its
/// hypergeometric functions defined.
pub(super) fn with_lower_parameters(found: ConditionalExpr) -> PolyResult<ConditionalExpr> {
    let mut conditions: Vec<Basic> = vec![found.1];
    conditions.extend(crate::integrals::conditions::lower_parameters_defined(&found.0)?);
    Ok((found.0, and_(&conditions)))
}

/// The integral of `f` over `(0, oo)`, the forms of [`guess_expansion`]
/// in turn (`_meijerint_definite_2`).
pub(super) fn meijerint_definite_2(f: &Basic, x: &Basic) -> PolyResult<Option<ConditionalExpr>> {
    let d: Basic = dummy("x", "meijerint-definite2", f, true);
    let f: Basic = subs(f, x, &d)?;
    let x: &Basic = &d;
    if f == zero() {
        return Ok(Some((zero(), true_())));
    }
    for g in guess_expansion(&f)? {
        if let Some(found) = meijerint_definite_3(&g, x)? {
            // (not in SymPy: its value for a Bessel function of a negative integer order is 0)
            return with_lower_parameters(found).map(Some);
        }
    }
    // (not in SymPy) a factor which is a series of exponentials (1/cosh(x),
    // 1/(exp(x) + 1), log(1 - exp(-x)), ...) integrated term by term
    if let Some(found) = super::meijer_series::meijerint_series(&f, x)? {
        return with_lower_parameters(found).map(Some);
    }
    // (not in SymPy) exponents of x which are not commensurable (x and
    // x**sqrt(2)), Wright and Mittag-Leffler functions: Fox H-functions
    if let Some(found) = super::foxh::foxh_integrate(&f, x)? {
        return with_lower_parameters(found).map(Some);
    }
    Ok(None)
}

/// The integral of `f` over `(0, oo)`, by linearity when the whole fails
/// (`_meijerint_definite_3`).
pub(super) fn meijerint_definite_3(f: &Basic, x: &Basic) -> PolyResult<Option<ConditionalExpr>> {
    if let Some(res) = meijerint_definite_4(f, x, false)? {
        if !is_false(&res.1) {
            return Ok(Some(res));
        }
    }
    if f.is_add() {
        let mut found: Vec<Option<ConditionalExpr>> = Vec::new();
        for g in f.args() {
            found.push(meijerint_definite_4(g, x, false)?);
        }
        let mut values: Vec<Basic> = Vec::new();
        let mut conds: Vec<Basic> = Vec::new();
        for r in found {
            let Some((v, c)) = r else {
                return Ok(None);
            };
            values.push(v);
            conds.push(c);
        }
        let c: Basic = and_(&conds);
        if !is_false(&c) {
            return Ok(Some((add_n(&values)?, c)));
        }
    }
    Ok(None)
}

/// The integral of `f` over `(0, oo)` by the theorems: `f` as one
/// G-function (not with `only_double`) or as a product of two
/// (`_meijerint_definite_4`).
pub(super) fn meijerint_definite_4(f: &Basic, x: &Basic, only_double: bool) -> PolyResult<Option<ConditionalExpr>> {
    if !only_double {
        if let Some((fac, po, g, mut cond)) = rewrite1(f, x, false)? {
            let mut res: Basic = zero();
            for (c, s, h) in g {
                if c == zero() {
                    continue;
                }
                let (c, h) = rewrite_saxena_1(&m2(&fac, &c)?, &m2(&po, &p2(x, &s)?)?, &h, x)?;
                res = a2(&res, &m2(&c, &int0oo_1(&h, x)?)?)?;
                cond = and_(&[cond, check_antecedents_1(&h, x, false)?]);
                if is_false(&cond) {
                    break;
                }
            }
            let cond: Basic = my_unpolarify_cond(&cond)?;
            if !is_false(&cond) {
                if let Some(found) = on_its_sheet(my_unpolarify(&hyperexpand(&res)?)?, &res, cond)? {
                    return Ok(Some(found));
                }
            }
        }
    }
    if let Some(gs2) = rewrite2(f, x)? {
        for full_pb in [false, true] {
            let (fac, po, g1, g2, mut cond) = gs2.clone();
            let mut res: Basic = zero();
            let mut exact: Basic = zero();
            let mut done: bool = false;
            for (c1, s1, f1_) in &g1 {
                for (c2, s2_, f2_) in &g2 {
                    let Some((c, f1n, f2n)) = rewrite_saxena(
                        &m2(&m2(&fac, c1)?, c2)?,
                        &m2(&po, &p2(x, &a2(s1, s2_)?)?)?,
                        f1_,
                        f2_,
                        x,
                        full_pb,
                    )?
                    else {
                        // non-rational exponents
                        return Ok(None);
                    };
                    cond = and_(&[cond, check_antecedents(&f1n, &f2n, x)?]);
                    if is_false(&cond) {
                        done = true;
                        break;
                    }
                    res = a2(&res, &m2(&c, &int0oo(&f1n, &f2n, x, false)?)?)?;
                    exact = a2(&exact, &m2(&c, &int0oo(&f1n, &f2n, x, true)?)?)?;
                }
                if done {
                    break;
                }
            }
            let cond: Basic = my_unpolarify_cond(&cond)?;
            if !is_false(&cond) {
                if only_double {
                    return Ok(Some((res, cond)));
                }
                let value: Basic = my_unpolarify(&hyperexpand(&named_g_functions(&res)?)?)?;
                if let Some(found) = on_its_sheet(value, &exact, cond)? {
                    return Ok(Some(found));
                }
            }
        }
    }
    Ok(None)
}

/// `value`, the expansion of the G-functions `res`, under `cond` and the
/// condition on the parameters which keeps `value` on the sheet of `res`
/// ([`crate::integrals::meijer_sheets::sheet_condition`]; not in SymPy, where
/// the expansion of `meijerg(..., exp_polar(2*I*pi)*polar_lift(b)**2/4)` gave
/// the integral of `exp(b*x**2 - x**4)` for `b > 0` under no condition,
/// sympy/sympy#32178 MD1); `None` when no such condition is found
/// (`_on_its_sheet`).
fn on_its_sheet(value: Basic, res: &Basic, cond: Basic) -> PolyResult<Option<ConditionalExpr>> {
    let Some(extra) = super::meijer_sheets::sheet_condition(&value, res, &cond)? else {
        return Ok(None);
    };
    if is_true(&extra) {
        return Ok(Some((value, cond)));
    }
    let cond: Basic = condsimp(&and_(&[cond, extra]), true)?;
    Ok((!is_false(&cond)).then_some((value, cond)))
}

/// `e` with each `G^{2,0}_{0,2}(z | b_1, b_2)` whose order `b_1 - b_2` is
/// symbolic written as the Bessel function `2 z^{(b_1 + b_2)/2} K_{b_1 -
/// b_2}(2 sqrt(z))` (Luke 6.4 (19), DLMF 10.32.13 by Mellin inversion), which
/// holds for every `b_1`, `b_2` and `|arg z| < pi`, where the Mellin-Barnes
/// integral converges (`named_g_functions`).
///
/// Not in SymPy (round 32, MG1): `hyperexpand` writes the G-function as the
/// sum of Slater's theorem, `gamma(-n)*besseli(n, ...) + ...`, whose terms have
/// poles at the integers `n` which cancel; for an integer symbol `n` the sum is
/// not defined and the integral of `t**(n - 1)*exp(-a/t)*exp(-s*t)` over `(0,
/// oo)` was left unevaluated (census `maxima/specint:174`), where its value is
/// `2*(a/s)**(n/2)*besselk(n, 2*sqrt(a*s))` for every `n`. A G-function whose
/// argument is not on the principal sheet stays.
pub fn named_g_functions(e: &Basic) -> R {
    let query = |node: &Basic| -> PolyResult<bool> {
        if !matches!(node.head(), Head::MeijerG) {
            return Ok(false);
        }
        let [an, aother, bm, bother] = meijerg_lists(node);
        if !an.is_empty() || !aother.is_empty() || !bother.is_empty() || bm.len() != 2 {
            return Ok(false);
        }
        if s2(&bm[0], &bm[1])?.free_symbols().is_empty() {
            return Ok(false);
        }
        let Some(angle) = polar_angle(&node.args()[2])? else {
            return Ok(false);
        };
        let below: Basic = crate::core::relational::lt(&angle, &pi())?;
        let above: Basic = crate::core::relational::lt(&crate::core::mul::neg(&pi())?, &angle)?;
        Ok(and_(&[above, below]) == crate::core::logic::true_())
    };
    let value = |node: &Basic| -> R {
        if !query(node)? {
            return Ok(node.clone());
        }
        let bm: &[Basic] = meijerg_lists(node)[2];
        let z: Basic = unpolarify(&node.args()[2], false)?;
        // K is even in its order (DLMF 10.27.3): the order without a minus sign
        let mut order: Basic = s2(&bm[0], &bm[1])?;
        if crate::core::printing::could_extract_minus_sign(&order) {
            order = crate::core::mul::neg(&order)?;
        }
        let power: Basic = p2(&z, &d2(&a2(&bm[0], &bm[1])?, &int(2))?)?;
        m2(
            &m2(&int(2), &power)?,
            &crate::functions::special::bessel::besselk(&order, &m2(&int(2), &sqrt(&z)?)?)?,
        )
    };
    crate::core::function::replace_where(e, &|node| matches!(node.head(), Head::MeijerG), &value)
}

// ---------------------------------------------------------------------
// the inverse Laplace transform

/// `(C, G)` with `C*G` the function `H` defined as `g` with the integrand
/// of its Mellin–Barnes integral divided by `Gamma(a*s)`, for a rational
/// `a` (`_inflate_fox_h`).
pub(super) fn inflate_fox_h(g: &Basic, a: &Basic) -> PolyResult<Option<(Basic, Basic)>> {
    let Some(aq) = rat_of(a).filter(|_| *a != zero()) else {
        return Ok(None);
    };
    let to = |i: Int| i64::try_from(i).map_err(|_| type_error("exponent too large"));
    let (p, q) = (to(crate::numbers::numer(&aq))?, to(crate::numbers::denom(&aq))?);
    if p < 0 {
        return inflate_fox_h(&flip_g(g)?, &ng(a)?);
    }
    // the substitution s -> q*s, then Gauss' theorem on the factor Gamma(p*s)
    let (d, g) = inflate_g(g, q)?;
    let mut argument: Basic = g_argument(&g);
    let d: Basic = d2(
        &d,
        &m2(
            &p2(&m2(&int(2), &pi())?, &rational(1 - p, 2))?,
            &p2(&int(p), &rational(-1, 2))?,
        )?,
    )?;
    argument = d2(&argument, &p2(&int(p), &int(p))?)?;
    let mut bother: Vec<Basic> = g_bother(&g);
    for n in 0..p {
        bother.push(rational(n + 1, p));
    }
    Ok(Some((d, g_(&g_an(&g), &g_aother(&g), &g_bm(&g), &bother, &argument)?)))
}

/// `fac*po*g` as `C*G`: the power `po = x**s` absorbed into `g`
/// (`_rewrite_inversion`).
pub(super) fn rewrite_inversion(fac: &Basic, po: &Basic, g: &Basic, x: &Basic) -> PolyResult<(Basic, Basic)> {
    let (_, s) = get_coeff_exp(po, x)?;
    let (a, b) = get_coeff_exp(&g_argument(g), x)?;
    let sb: Basic = d2(&s, &b)?;
    let tr = |c: &Basic| -> R { a2(c, &sb) };
    Ok((
        powdenest_polar(&d2(fac, &p2(&a, &sb)?)?)?,
        g_(
            &shifted(&g_an(g), &tr)?,
            &shifted(&g_aother(g), &tr)?,
            &shifted(&g_bm(g), &tr)?,
            &shifted(&g_bother(g), &tr)?,
            &g_argument(g),
        )?,
    ))
}

/// Half of [`statement`], on the ray of `exp(+-i*pi*re(c)/2)`
/// (`statement_half`).
pub(super) fn statement_half(a: &Basic, b: &Basic, c: &Basic, z_: &Basic, x: &Basic, plus: bool) -> R {
    let (coeff, exponent) = get_coeff_exp(z_, x)?;
    let a: Basic = m2(a, &exponent)?;
    let b: Basic = m2(b, &p2(&coeff, c)?)?;
    let c: Basic = m2(c, &exponent)?;
    let unit: Basic = if plus { imag() } else { ng(&imag())? };
    let w: Basic = m2(&b, &exp(&d2(&m2(&m2(&unit, &re(&c)?)?, &pi())?, &int(2))?)?)?;
    Ok(or_(&[
        and_(&[
            or_(&[eq(&b, &zero())?, le(&re(&c)?, &zero())?]),
            le(&re(&a)?, &int(-1))?,
        ]),
        and_(&[
            ne(&b, &zero())?,
            eq(&im(&c)?, &zero())?,
            gt(&re(&c)?, &zero())?,
            lt(&re(&w)?, &zero())?,
        ]),
        and_(&[
            ne(&b, &zero())?,
            eq(&im(&c)?, &zero())?,
            gt(&re(&c)?, &zero())?,
            le(&re(&w)?, &zero())?,
            le(&re(&a)?, &int(-1))?,
        ]),
    ]))
}

/// The convergence of the inversion integral of `z**a * exp(b*z**c)` on
/// the two rays (`statement`).
pub(super) fn statement(a: &Basic, b: &Basic, c: &Basic, z_: &Basic, x: &Basic) -> R {
    Ok(and_(&[
        statement_half(a, b, c, z_, x, true)?,
        statement_half(a, b, c, z_, x, false)?,
    ]))
}

/// The condition under which the inverse Laplace transform of `g` exists
/// and [`int_inversion`] computes it ([L], sections 5.7–5.10)
/// (`_check_antecedents_inversion`).
pub(super) fn check_antecedents_inversion(g: &Basic, x: &Basic) -> R {
    let zarg: Basic = g_argument(g);
    let (_, e) = get_coeff_exp(&zarg, x)?;
    if is_true(&lt(&e, &zero())?) {
        // the argument should grow as |x| -> oo
        return check_antecedents_inversion(&flip_g(g)?, x);
    }
    let (mi, ni, pi_, qi) = (g_bm(g).len(), g_an(g).len(), g_ap(g).len(), g_bq(g).len());
    let (m, n, p, q) = (int(mi as i64), int(ni as i64), int(pi_ as i64), int(qi as i64));
    let tau: Basic = s2(&a2(&m, &n)?, &p)?;
    let nu: Basic = s2(&s2(&q, &m)?, &n)?;
    let rho: Basic = d2(&s2(&tau, &nu)?, &int(2))?;
    let sigma: Basic = s2(&q, &p)?;
    let epsilon: Basic = if qi as i64 - pi_ as i64 == 1 {
        half()
    } else if qi > pi_ + 1 {
        one()
    } else {
        Basic::atom(Head::NaN)
    };
    let bq: Vec<Basic> = g_bq(g);
    let ap: Vec<Basic> = g_ap(g);
    let bq_sum: Basic = if bq.is_empty() { zero() } else { add_n(&bq)? };
    let ap_sum: Basic = if ap.is_empty() { zero() } else { add_n(&ap)? };
    let delta: Basic = meijerg_delta(g)?;

    // whether the computation is valid
    if !(is_true(&ge(&delta, &d2(&e, &int(2))?)?) || (pi_ >= 1 && pi_ >= qi)) {
        return Ok(false_());
    }
    // condition A: a valid G-function
    for a in g_an(g) {
        for b in g_bm(g) {
            if is(&s2(&a, &b)?, Predicate::integer) == Some(true) && is_true(&gt(&a, &b)?) {
                return Ok(false_());
            }
        }
    }
    let big_e = |zz: &Basic| -> R {
        let mut v: Vec<Basic> = Vec::new();
        for a in g_an(g) {
            v.push(statement(&s2(&a, &one())?, &zero(), &zero(), zz, x)?);
        }
        Ok(and_(&v))
    };
    // (not in SymPy) the theorems are for a positive coefficient b of the
    // argument b*x**e. For another one the Mellin-Barnes integral of the
    // G-function converges on the Bromwich line, where |arg(x)| < pi/2,
    // when |arg(b)| + e*pi/2 <= delta*pi (sympy/sympy#32178 MD5: the
    // inverse transform of exp(a**2*x**2)*erfc(a*x) was given for every a,
    // it holds for |arg(a)| <= pi/4); for p >= q, whose G-functions are
    // pieces of a function (log(b*x) = G(b*x) - G(b*x), each vanishing on
    // one side of |b*x| = 1), the coefficient positive (log(b*x)/x was
    // inverted for every b, its cut crosses the right half-plane for
    // re(b) < 0)
    let (coefficient, _) = get_coeff_exp(&zarg, x)?;
    let sector: Basic = if coefficient.free_symbols().is_empty() {
        true_()
    } else if pi_ >= qi {
        eq(&unbranched_argument(&coefficient)?, &zero())?
    } else {
        let bound: Basic = m2(&s2(&delta, &d2(&e, &int(2))?)?, &pi())?;
        le(&abs_(&unbranched_argument(&coefficient)?)?, &bound)?
    };
    // p >= q: the asymptotic Slater expansion ([L], 5.2 (11)), which holds
    // even when parameters differ by integers
    if pi_ >= qi {
        return Ok(and_(&[sector, big_e(&zarg)?]));
    }
    let theta: Basic = d2(
        &s2(&a2(&rational(1 - (qi as i64 - pi_ as i64), 2), &bq_sum)?, &ap_sum)?,
        &sigma,
    )?;
    let msigma: Basic = ng(&sigma)?;
    let isigma: Basic = d2(&one(), &sigma)?;
    let big_h = |zz: &Basic| statement(&theta, &msigma, &isigma, zz, x);
    let hp = |zz: &Basic| statement_half(&theta, &msigma, &isigma, zz, x, true);
    let hm = |zz: &Basic| statement_half(&theta, &msigma, &isigma, zz, x, false);
    let ipi: Basic = m2(&imag(), &pi())?;
    let mipi: Basic = m2(&ng(&imag())?, &pi())?;
    let pi_2: Basic = d2(&pi(), &int(2))?;
    let ge_pi_2 = |k: &Basic| -> R { ge(&s2(&m2(k, &pi())?, &delta)?, &pi_2) };
    let b = |v: bool| boolean(v);
    let mut conds: Vec<Basic> = Vec::new();
    // theorem 1
    conds.push(and_(&[
        b(1 <= ni),
        b(1 <= mi),
        ge(&s2(&m2(&rho, &pi())?, &delta)?, &pi_2)?,
        gt(&delta, &zero())?,
        big_e(&m2(&zarg, &exp(&m2(&ipi, &a2(&nu, &one())?)?)?)?)?,
    ]));
    // theorem 2, statements (2) and (3)
    let q_m: Basic = s2(&q, &m)?;
    conds.push(and_(&[
        b(pi_ < mi),
        b(mi < qi),
        gt(&delta, &zero())?,
        lt(&delta, &pi_2)?,
        b(ni == 0),
        ge_pi_2(&a2(&s2(&m, &p)?, &one())?)?,
        hp(&m2(&zarg, &exp(&m2(&ipi, &q_m)?)?)?)?,
        hm(&m2(&zarg, &exp(&m2(&mipi, &q_m)?)?)?)?,
    ]));
    // theorem 2, statement (5)
    conds.push(and_(&[
        b(mi == qi),
        b(ni == 0),
        gt(&delta, &zero())?,
        ge_pi_2(&a2(&sigma, &epsilon)?)?,
        big_h(&zarg)?,
    ]));
    // theorem 3, statements (6) and (7)
    conds.push(and_(&[
        or_(&[
            and_(&[
                b(pi_ as i64 <= qi as i64 - 2),
                le(&one(), &tau)?,
                le(&tau, &d2(&sigma, &int(2))?)?,
            ]),
            and_(&[b(pi_ < mi + ni), le(&a2(&m, &n)?, &d2(&a2(&p, &q)?, &int(2))?)?]),
        ]),
        gt(&delta, &zero())?,
        lt(&delta, &pi_2)?,
        ge_pi_2(&a2(&tau, &one())?)?,
        hp(&m2(&zarg, &exp(&m2(&ipi, &nu)?)?)?)?,
        hm(&m2(&zarg, &exp(&m2(&mipi, &nu)?)?)?)?,
    ]));
    // theorem 4, statements (10) and (11)
    conds.push(and_(&[
        b(1 <= mi),
        gt(&rho, &zero())?,
        gt(&delta, &zero())?,
        lt(&a2(&delta, &m2(&rho, &pi())?)?, &pi_2)?,
        ge_pi_2(&a2(&tau, &epsilon)?)?,
        hp(&m2(&zarg, &exp(&m2(&ipi, &nu)?)?)?)?,
        hm(&m2(&zarg, &exp(&m2(&mipi, &nu)?)?)?)?,
    ]));
    // the trivial case
    conds.push(b(mi == 0));
    Ok(and_(&[sector, or_(&conds)]))
}

/// The inverse Laplace transform of `g` (a G-function of `x`) at `t`, the
/// conditions assumed, as `(C, H)`: the transform is `C/t*H`, `H` a G-function
/// of `t` (or an H-function); `None` when the exponent of `x` is not a real
/// number (`_int_inversion`).
pub(super) fn int_inversion(g: &Basic, x: &Basic, t: &Basic) -> PolyResult<Option<(Basic, Basic)>> {
    let (b, a) = get_coeff_exp(&g_argument(g), x)?;
    let [an, aother, bm, bother] = lists(g);
    inflate_fox_h(&g_(&an, &aother, &bm, &bother, &d2(&b, &p2(t, &a)?)?)?, &ng(&a)?)
}

/// Whether a caught error is a `TypeError` or a `ValueError`.
pub(super) fn is_type_or_value_error(e: &PolyError) -> bool {
    matches!(e, PolyError::Type(_) | PolyError::Value(_))
}

/// `cond`, a condition on the positive `sigma`, as it is for all large
/// `sigma`: the condition at `sigma = oo` when that is free of `sigma` and of
/// infinities, `false` otherwise (`_eventually`).
fn eventually(cond: &Basic, sigma: &Basic) -> R {
    if free_of(cond, sigma) {
        return Ok(cond.clone());
    }
    let at_infinity: Basic = match subs(cond, sigma, &oo()).and_then(|c| my_unpolarify_cond(&c)) {
        Ok(c) => c,
        Err(e) if is_type_or_value_error(&e) => return Ok(false_()),
        Err(e) => return Err(e),
    };
    if !free_of(&at_infinity, sigma) || has_infinity(&at_infinity) || has_nan_zoo(&at_infinity) {
        return Ok(false_());
    }
    Ok(at_infinity)
}

/// Whether `first` and `second` differ at a sample point `x > 1`, the
/// parameters at sample values ([`parameter_samples`]); `false` when the values
/// are not found (`_differ_at_samples`).
fn differ_at_samples(first: &Basic, second: &Basic, x: &Basic) -> bool {
    let mut symbols: HashSet<Basic> = first.free_symbols().into_iter().collect();
    symbols.extend(second.free_symbols());
    symbols.remove(x);
    let Some(rule) = parameter_samples(symbols.into_iter().collect()) else {
        return false;
    };
    for point in [rational(13, 10), rational(37, 10)] {
        let mut values: Vec<(Basic, Basic)> = rule.clone();
        values.push((x.clone(), point));
        let a = crate::numeric::reliable_complex(first, 15, &values);
        let b = crate::numeric::reliable_complex(second, 15, &values);
        if let (Some(a), Some(b)) = (a, b) {
            return (a.0 - b.0).hypot(a.1 - b.1) > 1e-8 * a.0.hypot(a.1).max(1.0);
        }
    }
    false
}

/// A condition under which `D*H(t)/t` (`H` a G-function of `t`), which
/// [`int_inversion`] gives for `h` (a G-function of `x`), is the inverse
/// Laplace transform of `h`: that of the convergence of the forward transform
/// `Integral(exp(-sigma*t)*D*H(t)/t, (t, 0, oo))` for all large positive
/// `sigma`, by the theorem for two G-functions ([P], section 2.24.1, with
/// `exp(-sigma*t)` the G-function `G^{1,0}_{0,1}(sigma*t | 0)`). The theorem
/// then gives back, by the Mellin–Barnes integrals, `h(sigma)` (checked at
/// sample points); by Lerch's theorem (the uniqueness of the Laplace transform)
/// its inverse transform is `D*H(t)/t`. `false` when the forward transform
/// differs from `h` at a sample point.
///
/// It holds where the conditions of [L], sections 5.7–5.10, which bound the
/// inversion integral itself, do not: `1/sqrt(x + a)`, `exp(-a/x)/sqrt(x)`,
/// `(x + a)**(-b)` for `0 < b < 1` (`_forward_condition`).
fn forward_condition(d: &Basic, big_h: &Basic, t: &Basic, h: &Basic, x: &Basic) -> R {
    let sigma: Basic = new_dummy("sigma", true);
    let kernel: Basic = g_(&[], &[], &[zero()], &[], &m2(&sigma, t)?)?;
    let Some((fac, f1_, f2_)) = rewrite_saxena(d, &d2(&one(), t)?, &kernel, big_h, t, false)? else {
        return Ok(false_());
    };
    let cond: Basic = match check_antecedents(&f1_, &f2_, t).and_then(|c| my_unpolarify_cond(&c)) {
        Ok(c) => c,
        Err(e) if is_type_or_value_error(&e) => return Ok(false_()),
        Err(e) => return Err(e),
    };
    let cond: Basic = eventually(&cond, &sigma)?;
    if is_false(&cond) {
        return Ok(cond);
    }
    let forward: Basic = my_unpolarify(&m2(&fac, &int0oo(&f1_, &f2_, t, false)?)?)?;
    if differ_at_samples(&forward, &my_unpolarify(&subs(h, x, &sigma)?)?, &sigma) {
        return Ok(false_());
    }
    Ok(cond)
}

/// `(g, shift)` with `f = g*exp(shift*x)` (`_split_shift`).
pub(super) fn split_shift(f: &Basic, x: &Basic) -> PolyResult<(Basic, Basic)> {
    let mut args: Vec<Basic> = if f.is_mul() {
        f.args().to_vec()
    } else if is_fn(f, &[Function::Exp]) {
        vec![f.clone()]
    } else {
        return Ok((f.clone(), zero()));
    };
    let mut newargs: Vec<Basic> = Vec::new();
    let mut exponentials: Vec<Basic> = Vec::new();
    let coeff_exp_or_zero = |e: &Basic| -> PolyResult<(Basic, Basic)> {
        match get_coeff_exp(e, x) {
            Ok(v) => Ok(v),
            Err(err) if is_coeff_exp_error(&err) => Ok((zero(), zero())),
            Err(err) => Err(err),
        }
    };
    while let Some(arg) = args.pop() {
        if is_fn(&arg, &[Function::Exp]) {
            let arg2: Basic = expand(&arg)?;
            if arg2.is_mul() {
                args.extend(arg2.args().iter().cloned());
                continue;
            }
            let (a, b) = coeff_exp_or_zero(&arg.args()[0])?;
            if b == one() {
                exponentials.push(a);
            } else {
                newargs.push(arg);
            }
        } else if arg.is_pow() {
            let arg2: Basic = expand(&arg)?;
            if arg2.is_mul() {
                args.extend(arg2.args().iter().cloned());
                continue;
            }
            if free_of(&arg.args()[0], x) {
                let (a, b) = coeff_exp_or_zero(&arg.args()[1])?;
                if b == one() {
                    // the factor is the shift
                    exponentials.push(m2(&a, &log(&arg.args()[0])?)?);
                    continue;
                }
            }
            newargs.push(arg);
        } else {
            newargs.push(arg);
        }
    }
    Ok((
        if newargs.is_empty() { one() } else { mul_n(&newargs)? },
        if exponentials.is_empty() {
            zero()
        } else {
            add_n(&exponentials)?
        },
    ))
}

/// The inverse Laplace transform for `t > 0` of a proper rational function of
/// `u = sqrt(x)` with simple poles, by partial fractions: `1/(u - r)` is the
/// transform of `1/sqrt(pi*t) + r*exp(r**2*t)*erfc(-r*sqrt(t))` for every
/// complex `r` (sympy/sympy#31275 V130). The condition says that the poles are
/// distinct. `None` for another function (`_inversion_in_the_square_root`).
pub(super) fn inversion_in_the_square_root(f: &Basic, x: &Basic, t: &Basic) -> PolyResult<Option<ConditionalExpr>> {
    use crate::functions::special::error_functions::{erf, erfc};
    let positive = |name: &str| Dummy::new(name, &[(Predicate::positive, true)]).0;
    let u: Basic = positive("u");
    // (positive, so that sqrt(u**2) is u)
    let g: Basic = subs(f, x, &p2(&u, &int(2))?)?;
    let rational: bool = crate::core::expr::polynomial_like(
        &g,
        std::slice::from_ref(&u),
        crate::core::expr::PolynomialKind::Rational,
    ) == Some(true);
    if g.free_symbols().contains(x) || !rational {
        return Ok(None);
    }
    // (a coefficient sqrt(a) of a polynomial: the powers of a symbol whose
    // square is the parameter)
    let mut roots_of: Vec<(Basic, Basic)> = Vec::new();
    let mut back: Vec<(Basic, Basic)> = Vec::new();
    for node in g.preorder() {
        if !node.is_pow() {
            continue;
        }
        let (base, exponent) = (&node.args()[0], &node.args()[1]);
        let root: bool = *exponent == half() || *exponent == ng(&half())?;
        if base.is_symbol()
            && is(base, Predicate::positive) == Some(true)
            && root
            && roots_of.iter().all(|(k, _)| k != base)
        {
            let stand_in: Basic = positive(&base.to_string());
            roots_of.push((base.clone(), p2(&stand_in, &int(2))?));
            back.push((stand_in, sqrt(base)?));
        }
    }
    let g: Basic = crate::core::subs::subs_mapping(&g, &roots_of)?;
    let (numer, denom) = crate::core::expr::as_numer_denom(&cancel(&g)?)?;
    let v: Basic = Dummy::new("v", &[]).0;
    let numer: Basic = subs(&numer, &u, &v)?;
    let denom: Basic = subs(&factor(&denom)?, &u, &v)?;
    let roots: Vec<Basic> = match simple_poles(&numer, &denom, &v) {
        Ok(Some(roots)) => roots,
        Ok(None) | Err(PolyError::Polys(..) | PolyError::NotImplemented(_) | PolyError::Value(_)) => return Ok(None),
        Err(e) => return Err(e),
    };
    let mut conditions: Vec<Basic> = Vec::new();
    for (i, first) in roots.iter().enumerate() {
        for second in &roots[..i] {
            let difference: Basic = cancel(&s2(first, second)?)?;
            match is(&difference, Predicate::zero) {
                Some(true) => return Ok(None),
                Some(false) => {}
                None => {
                    let distinct: Basic = ne(&difference, &zero())?;
                    let opposite: Basic = ne(&cancel(&ng(&difference)?)?, &zero())?;
                    if !conditions.contains(&distinct) && !conditions.contains(&opposite) {
                        conditions.push(distinct);
                    }
                }
            }
        }
    }
    let slope: Basic = crate::core::function::derivative(&denom, &v)?;
    let root_t: Basic = sqrt(t)?;
    let mut value: Basic = zero();
    let mut total: Basic = zero();
    for root in &roots {
        let c: Basic = cancel(&d2(&subs(&numer, &v, root)?, &subs(&slope, &v, root)?)?)?;
        total = a2(&total, &c)?;
        let kernel: Basic = if is(root, Predicate::extended_positive) == Some(true) {
            a2(&int(1), &erf(&m2(root, &root_t)?)?)?
        } else {
            erfc(&m2(&ng(root)?, &root_t)?)?
        };
        let growth: Basic = exp(&m2(&expand(&p2(root, &int(2))?)?, t)?)?;
        value = a2(&value, &crate::core::mul::mul(&[c, root.clone(), growth, kernel])?)?;
    }
    let total: Basic = cancel(&total)?;
    if total != zero() {
        value = a2(&value, &d2(&total, &sqrt(&m2(&pi(), t)?)?)?)?;
    }
    Ok(Some((
        crate::core::subs::subs_mapping(&value, &back)?,
        crate::core::subs::subs_mapping(&and_(&conditions), &back)?,
    )))
}

/// The roots of the denominator of a proper fraction in `v` whose factors are
/// different and of degree at most two; `None` otherwise.
pub(super) fn simple_poles(numer: &Basic, denom: &Basic, v: &Basic) -> PolyResult<Option<Vec<Basic>>> {
    use crate::polys::polytools::Poly;
    let gens: &[Basic] = std::slice::from_ref(v);
    let (top, whole) = (Poly::new(numer, gens)?, Poly::new(denom, gens)?);
    let mut roots: Vec<Basic> = Vec::new();
    for piece in crate::core::expr::factors_of(denom) {
        if !piece.has(v) {
            continue;
        }
        if piece.is_pow() {
            return Ok(None);
        }
        match Poly::new(&piece, gens)?.all_coeffs()?.as_slice() {
            [a, b] => roots.push(cancel(&d2(&ng(b)?, a)?)?),
            [p, q, r] => {
                let discriminant: Basic = s2(
                    &p2(q, &int(2))?,
                    &crate::core::mul::mul(&[int(4), p.clone(), r.clone()])?,
                )?;
                let root: Basic = sqrt(&discriminant)?;
                let below: Basic = m2(&int(2), p)?;
                roots.push(d2(&a2(&ng(q)?, &root)?, &below)?);
                roots.push(d2(&s2(&ng(q)?, &root)?, &below)?);
            }
            _ => return Ok(None),
        }
    }
    let degree: i64 = whole.degree(0)?;
    if roots.is_empty() || top.degree(0)? >= degree || roots.len() as i64 != degree {
        return Ok(None);
    }
    Ok(Some(roots))
}

/// The depth of the rules which call the inversion again (sums, shifts, the
/// derivative rule), so that it terminates (`_MAX_INVERSION_DEPTH`).
const MAX_INVERSION_DEPTH: usize = 4;

/// Small rational values of `symbols` which respect their sign and
/// integrality; `None` when one has another assumption (parity, ...)
/// (`_parameter_samples`).
pub(super) fn parameter_samples(symbols: Vec<Basic>) -> Option<Vec<(Basic, Basic)>> {
    let mut rule: Vec<(Basic, Basic)> = Vec::new();
    for (k, s) in sorted(symbols).into_iter().enumerate() {
        let k: i64 = k as i64;
        if yes(&s, Predicate::zero) {
            rule.push((s, zero()));
            continue;
        }
        let integer: bool = yes(&s, Predicate::integer);
        let (p, q) = if integer { (k + 1, 1) } else { (2 * k + 3, 7) };
        let negative_: bool = yes(&s, Predicate::extended_negative) || yes(&s, Predicate::extended_nonpositive);
        if is(&s, Predicate::even).is_some()
            || is(&s, Predicate::prime).is_some()
            || (yes(&s, Predicate::rational) && !integer)
            || is(&s, Predicate::extended_real) == Some(false)
        {
            return None;
        }
        rule.push((s, rational(if negative_ { -p } else { p }, q)));
    }
    Some(rule)
}

/// Whether the rewriting `fac*po*sum(C*x**s*G)` of `e` differs from it at a
/// sample point, the parameters at sample values; `false` when the values are
/// not found. (The matching of the table bound `sqrt(p_)` to `-1` with `p_ =
/// 1`, which rewrote `(sqrt(x**2 + a**2) - x)**nu/sqrt(x**2 + a**2)` as the
/// function with `+ x`.) (`_rewriting_disagrees`)
fn rewriting_disagrees(e: &Basic, x: &Basic, fac: &Basic, po: &Basic, g: &[GTerm]) -> PolyResult<bool> {
    let mut rewritten: Basic = zero();
    for (c, s, h) in g {
        rewritten = a2(&rewritten, &m2(&m2(c, &p2(x, s)?)?, h)?)?;
    }
    let whole: Basic = my_unpolarify(&m2(&m2(fac, po)?, &rewritten)?)?;
    Ok(differ_at_samples(e, &whole, x))
}

/// The inverse Laplace transform of `e` (no exponential factor linear in `x`)
/// at the polar `t` by its rewriting as G-functions and [L], sections 5.7–5.10;
/// each term valid under the conditions there or under [`forward_condition`]. A
/// rewriting which differs from `e` at a sample point is refused
/// (`_inversion_by_g`).
fn inversion_by_g(e: &Basic, x: &Basic, t: &Basic) -> PolyResult<Option<ConditionalExpr>> {
    let Some((fac, po, g, mut cond)) = rewrite1(e, x, true)? else {
        return Ok(None);
    };
    if rewriting_disagrees(e, x, &fac, &po, &g)? {
        return Ok(None);
    }
    let mut value: Basic = zero();
    for (c, s, h) in &g {
        let (c, h) = rewrite_inversion(&m2(&fac, c)?, &m2(&po, &p2(x, s)?)?, h, x)?;
        let Some((d, big_h)) = int_inversion(&h, x, t)? else {
            return Ok(None);
        };
        value = a2(&value, &m2(&d2(&m2(&c, &d)?, t)?, &big_h)?)?;
        let mut term_cond: Basic = check_antecedents_inversion(&h, x)?;
        if !is_true(&term_cond) && is_meijerg(&big_h) {
            // (an H-function, Wright or Mittag-Leffler function from
            // inflate_fox_h has only the antecedents)
            term_cond = or_(&[term_cond, forward_condition(&d, &big_h, t, &h, x)?]);
        }
        cond = and_(&[cond, term_cond]);
        if is_false(&cond) {
            return Ok(None);
        }
    }
    let cond: Basic = my_unpolarify_cond(&cond)?;
    if is_false(&cond) {
        return Ok(None);
    }
    let expanded: Basic = my_unpolarify(&hyperexpand(&value)?)?;
    let value: Basic = my_unpolarify(&super::meijer_transforms::rotate_bessel(&expanded)?)?;
    Ok(Some((value, cond)))
}

/// The inverse Laplace transform of `e`, with no exponential factor linear in
/// `x`, at the polar `t`: the rules of [`crate::integrals::meijer_transforms`]
/// which come first (powers, sums of terms with different shifts), the
/// G-functions, then the other rules (`_unshifted_inversion`).
fn unshifted_inversion(e: &Basic, x: &Basic, t: &Basic, depth: usize) -> PolyResult<Option<ConditionalExpr>> {
    use super::meijer_transforms::laplace_inversion_rules;
    let invert = |h: &Basic| inversion(h, x, t, depth + 1);
    if let Some(found) = laplace_inversion_rules(e, x, t, &invert, true)? {
        return Ok(Some(found));
    }
    if let Some(found) = inversion_by_g(e, x, t)? {
        return Ok(Some(found));
    }
    laplace_inversion_rules(e, x, t, &invert, false)
}

/// The inverse Laplace transform of `e` at the polar `t`, the result with its
/// `Heaviside` factor: the exponential factors split off as shifts, then
/// [`unshifted_inversion`] (`_inversion`).
fn inversion(e: &Basic, x: &Basic, t: &Basic, depth: usize) -> PolyResult<Option<ConditionalExpr>> {
    if depth > MAX_INVERSION_DEPTH {
        return Ok(None);
    }
    // the exponentials are shifts, filtered out and applied to the result
    let (e, shift) = split_shift(e, x)?;
    // exp(-a*x) is the transform of a shift by a: a Laplace transform for
    // a real a >= 0 only (exp(2*x)/x, whose shift went the other way, was
    // given the inverse Heaviside(t + 2), whose transform is 1/x)
    let shift_cond: Basic = and_(&[eq(&im(&shift)?, &zero())?, ge(&ng(&re(&shift)?)?, &zero())?]);
    if is_false(&shift_cond) {
        return Ok(None);
    }
    let moved: Basic = a2(t, &shift)?;
    if free_of(&e, x) {
        let delta: Basic = crate::functions::special::delta_functions::dirac_delta(&moved, None)?;
        return Ok(Some((m2(&e, &delta)?, shift_cond)));
    }
    let Some((mut value, cond)) = unshifted_inversion(&e, x, t, depth)? else {
        return Ok(None);
    };
    if !has_heads(&value, &[Function::Heaviside]) {
        value = m2(&value, &heaviside(t)?)?;
    }
    let value: Basic = subs(&value, t, &moved)?;
    let cond: Basic = and_(&[subs(&cond, t, &moved)?, shift_cond]);
    if is_false(&cond) {
        return Ok(None);
    }
    Ok(Some((value, cond)))
}

/// The inverse Laplace transform of `f(x)` at `t` by rewriting `f` as
/// G-functions, with the condition under which it holds; `None` when `f`
/// cannot be rewritten or the condition is false (`meijerint_inversion`).
///
/// The exponential factors `exp(-a*x)` are shifts `t -> t - a` of the result,
/// for a real `a >= 0` (the condition says so; `exp(a*x)` with `a > 0` is no
/// Laplace transform); a constant times them gives a `DiracDelta`. A
/// G-function is inverted by [L], sections 5.7–5.10, under the conditions
/// there, or under those of the convergence of the forward transform of the
/// result (by Lerch's theorem the inverse is then right): `1/sqrt(x + a)` and
/// `exp(-a/x)/sqrt(x)`, which the conditions of [L] refuse, are inverted. When
/// the rewriting fails, the rules of
/// [`crate::integrals::meijer_transforms::laplace_inversion_rules`] (powers,
/// sums term by term, completed squares, partial fractions, quotients of gamma
/// functions, the derivative rule for logarithms) and the rational functions of
/// `sqrt(x)` are tried.
///
/// Not in SymPy (sympy/sympy#32178 MD5): the theorems of [L] 5.10 are for a
/// positive coefficient `b` of the argument `b*x**e` of the G-function; another
/// one is accepted where the Mellin-Barnes integral converges on the Bromwich
/// line, `|arg(b)| + e*pi/2 <= delta*pi`, and a G-function with `p >= q` (a
/// piece of a logarithm) needs `b > 0` (`docs/conventions.md`):
/// `exp(a**2*x**2)*erfc(a*x)` is inverted for `|arg(a)| <= pi/4`, `log(b*x)/x`
/// for `b > 0`.
pub fn meijerint_inversion(f: &Basic, x: &Basic, t: &Basic) -> PolyResult<Option<ConditionalExpr>> {
    // a polar t: no sqrt(t**2) = abs(t)
    let tp: Basic = Dummy::new("t", &[(Predicate::polar, true)]).0;
    let e: Basic = subs(f, t, &tp)?;
    if !is_analytic(&e, x) {
        return Ok(None);
    }
    let Some((value, cond)) = inversion(&e, x, &tp, 0)? else {
        return Ok(None);
    };
    Ok(Some((
        powers_distributed(&subs(&value, &tp, t)?, t)?,
        subs(&cond, &tp, t)?,
    )))
}

/// Whether `b` is `t` or a polynomial of degree one in `t` (`_linear_base`).
fn linear_base(b: &Basic, t: &Basic) -> PolyResult<bool> {
    use crate::core::expr::{polynomial_like, PolynomialKind};
    if b == t {
        return Ok(true);
    }
    Ok(b.is_add()
        && b.has(t)
        && polynomial_like(b, std::slice::from_ref(t), PolynomialKind::Polynomial) == Some(true)
        && !crate::core::function::expand_default(&crate::core::function::derivative(b, t)?)?.has(t))
}

/// The integer exponent of `base` as a factor of `term` (`0` when it is none)
/// (`_power_in`).
fn power_in(term: &Basic, base: &Basic) -> Int {
    let mut total: Int = Int::ZERO;
    let single: [Basic; 1] = [term.clone()];
    let factors: &[Basic] = if term.is_mul() { term.args() } else { &single };
    for g in factors {
        if g == base {
            total += Int::ONE;
        } else if g.is_pow() && g.args()[0] == *base {
            if let Some(n) = g.args()[1].as_rational().filter(|n| n.is_int()) {
                total += crate::numbers::numer(n);
            }
        }
    }
    total
}

/// The product `node` with one integer power `(t - c)**n` multiplied into a sum
/// among its factors, when this cancels powers of `t - c` (`spread` in
/// [`powers_distributed`]).
fn power_spread(node: &Basic, t: &Basic) -> PolyResult<Option<Basic>> {
    let factors: &[Basic] = node.args();
    for (k, power) in factors.iter().enumerate() {
        let (base, exponent): (Basic, Basic) = if power.is_pow() {
            (power.args()[0].clone(), power.args()[1].clone())
        } else {
            (power.clone(), one())
        };
        let Some(n) = exponent
            .as_rational()
            .filter(|n| n.is_int() && !n.is_zero())
            .map(crate::numbers::numer)
        else {
            continue;
        };
        if !linear_base(&base, t)? {
            continue;
        }
        for (j, summand) in factors.iter().enumerate() {
            if j == k || !summand.is_add() {
                continue;
            }
            let mut terms: Vec<Basic> = summand.args().to_vec();
            if n > Int::ZERO && !terms.iter().any(|term| power_in(term, &base) < Int::ZERO) {
                continue;
            }
            if n < Int::ZERO {
                let expanded: Basic = crate::core::function::expand_mul(summand, true)?;
                terms = if expanded.is_add() {
                    expanded.args().to_vec()
                } else {
                    vec![expanded]
                };
                let needed: Int = -n.clone();
                if !terms.iter().all(|term| power_in(term, &base) >= needed) {
                    continue;
                }
            }
            let mut products: Vec<Basic> = Vec::new();
            for term in &terms {
                products.push(m2(power, term)?);
            }
            let mut rest: Vec<Basic> = vec![crate::core::add::add(&products)?];
            rest.extend(
                factors
                    .iter()
                    .enumerate()
                    .filter(|(i, _)| *i != j && *i != k)
                    .map(|(_, g)| g.clone()),
            );
            return crate::core::mul::mul(&rest).map(Some);
        }
    }
    Ok(None)
}

/// The most rounds of [`powers_distributed`] (`_MAX_SPREAD`).
const MAX_SPREAD: usize = 8;

/// `e` with each integer power `(t - c)**n` in a product with a sum multiplied
/// into that sum when this cancels powers of `t - c`: for a positive `n` when a
/// term of the sum has a negative power of it, for a negative `n` when every term
/// of the sum, its products distributed, has `(t - c)**(-n)` as a factor.
/// `t**2*(cos(t)/t + sin(t)/t**2)` is `t*cos(t) + sin(t)`, `(t**2*sin(t) + t)/t`
/// is `t*sin(t) + 1`, defined at `t = 0` (known bugs, batch 39: the inverse
/// Laplace transform of `1/(s**2 + s + 1)**2` was `2*t*(-3*cos(sqrt(3)*t/2) +
/// 2*sqrt(3)*sin(sqrt(3)*t/2)/t)*exp(-t/2)*Heaviside(t)/9`, nan at `t = 0`, where
/// the transform is `0`). A quotient which is `0/0` at `t = c` otherwise
/// (`sin(t)/t`) stays (`_powers_distributed`).
fn powers_distributed(e: &Basic, t: &Basic) -> R {
    let mut e: Basic = e.clone();
    for _ in 0..MAX_SPREAD {
        if !e.has(t) {
            return Ok(e);
        }
        let mut rule: HashMap<Basic, Basic> = HashMap::new();
        for node in e.preorder() {
            if node.is_mul() && !rule.contains_key(&node) {
                if let Some(found) = power_spread(&node, t)? {
                    rule.insert(node, found);
                }
            }
        }
        if rule.is_empty() {
            return Ok(e);
        }
        e = crate::core::function::xreplace_evaluated(&e, &rule)?;
    }
    Ok(e)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn check_points_leave_the_unit_circle() {
        let x: Basic = crate::core::symbol::Symbol::new("x", &[]).0;
        let list = |v: &[i64]| -> Vec<Basic> { v.iter().map(|k| int(*k)).collect() };
        let g = |aother: &[i64], bm: &[i64]| -> Basic {
            crate::functions::special::hyper::meijerg(&[], &list(aother), &list(bm), &[], &x).expect("a G-function")
        };
        let moved = |e: &Basic, point: Point| -> Basic {
            off_the_circles(e, &x, &point_value(point).expect("a point"), &[]).expect("a point")
        };
        let nudged: Basic = point_value(((0, 1), (9, 8))).expect("a point");
        assert_eq!(moved(&g(&[1, 1, 2], &[0, 0, 1]), ((0, 1), (1, 1))), nudged);
        // (p != q: a series which converges everywhere)
        assert_eq!(moved(&g(&[], &[0]), ((0, 1), (1, 1))), imag());
    }

    #[test]
    fn values_of_the_parameters() {
        let real: Basic = crate::core::symbol::Symbol::new("a", &[]).0;
        let positive: Basic = crate::core::symbol::Symbol::new("p", &[(Predicate::positive, true)]).0;
        let both: [Basic; 2] = [real.clone(), positive.clone()];
        let expected: Vec<(Basic, Basic)> = vec![(real, rational(-3, 7)), (positive, rational(5, 7))];
        assert_eq!(parameter_values(&both, true), Some(expected));
        assert_eq!(parameter_values(&both[1..], true), None);
    }

    #[test]
    fn polar_numbers_on_the_principal_sheet_are_plain() {
        // Python: test_no_polar_numbers_in_meijerint_values
        let a: Basic = crate::core::symbol::Symbol::new("a", &[(Predicate::positive, true)]).0;
        let third: Basic = Basic::from_rational(crate::numbers::rat(1, 3));
        let turned = |p: i64, q: i64, factor: &Basic| -> Basic {
            let angle: Basic = m2(
                &m2(&Basic::imaginary_unit(), &pi()).unwrap(),
                &Basic::from_rational(crate::numbers::rat(p, q)),
            )
            .unwrap();
            let z: Basic = m2(&exp_polar(&angle).unwrap(), factor).unwrap();
            apply(Function::BesselJ, &[third.clone(), z]).unwrap()
        };
        let x: Basic = crate::core::symbol::Symbol::new("x", &[]).0;
        for e in [turned(1, 1, &a), turned(-1, 1, &a), turned(1, 2, &x)] {
            assert_eq!(principal_arguments(&e).unwrap(), e);
        }
        let plain: Basic = m2(&Basic::imaginary_unit(), &a).unwrap();
        let expected: Basic = apply(Function::BesselJ, &[third.clone(), plain]).unwrap();
        assert_eq!(principal_arguments(&turned(1, 2, &a)).unwrap(), expected);
    }

    #[test]
    fn a_step_of_one_minus_c_x() {
        // Python: test_heaviside_of_one_minus_c_x (the integrals of the other tests of test_known_bugs_28.py take
        // minutes without optimisation: tests/concrete/test_sum_round_special_agree.py)
        let read = |text: &str| crate::core::parsing::parse(text, true).unwrap();
        let (f, x): (Basic, Basic) = (read("cos(x)*Heaviside(1 - 2*x)"), read("x"));
        let (value, _) = meijerint_definite(&f, &x, &zero(), &oo()).unwrap().expect("a value");
        let gap = crate::numeric::reliable_complex(&s2(&value, &read("sin(1/2)")).unwrap(), 10, &[]);
        assert!(
            gap.is_some_and(|(re, im)| re.hypot(im) < 1e-12) || value == read("sin(1/2)"),
            "{value}"
        );
    }
}
