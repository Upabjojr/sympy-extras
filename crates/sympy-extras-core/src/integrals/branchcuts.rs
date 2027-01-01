//! Port of `sympy_extras/integrals/branchcuts.py`: definite integrals over
//! a real range of functions with complex values, by an antiderivative made
//! continuous along the range.
//!
//! The fundamental theorem of calculus, `Integral(f, (x, a, b)) = F(b) -
//! F(a)`, needs an antiderivative `F` continuous on the closed range. An
//! antiderivative of a function with complex coefficients is built from
//! logarithms, fractional powers and inverse functions of complex arguments;
//! as `x` moves along the real range such an argument may cross the branch
//! cut of its function, where the principal branch jumps, and so does `F`:
//! `x*log(I*x - 1) - x + I*log(x + I)` for `log(I*x - 1)` is continuous, but
//! `-2*I*(I*x - 1)**(3/2)/3` for `sqrt(I*x - 1)` jumps by `4/3` at `x = 0`,
//! where `I*x - 1` crosses the negative real axis. Jeffrey's rectifying
//! method \[Jeffrey93\] (and \[JeffreyRich94\] for the trigonometric
//! substitutions) makes `F` continuous by adding the jumps; for a definite
//! integral the same is done by cutting the range at every point where `F`
//! may jump and adding the one-sided limits `sum_i (lim F(x), x -> c_{i+1}^-)
//! - (lim F(x), x -> c_i^+)`, with `a = c_0 < c_1 < ... < c_n = b`. A point
//! which is not a jump contributes nothing (its two limits cancel), so what
//! is needed is an exact *finite superset* of the jumps: [`cut_points`].
//!
//! **The points.** Every function of `F` with a branch cut is reduced to a
//! *cut argument* `u`, an expression with the property that the function is
//! analytic wherever its argument `v` is finite and `u` is off the closed
//! negative real axis: `u = v` for `log(v)`, `v**c` (`c` not an integer),
//! `Ei(v)`, `Ci(v)`, `Chi(v)`, `arg(v)`; `u = 1 - v**2` for `asin`, `acos`,
//! `atanh` (cut on the reals outside `(-1, 1)`); `u = 1 + v**2` for `atan`,
//! `asinh` (cut on the imaginary axis outside `(-I, I)`); `u = v - 1` for
//! `acosh` (cut `(-oo, 1]`); `u = 1 - 1/v**2` for `acoth`, `asec`, `acsc`;
//! `u = 1 + 1/v**2` for `acot` and `acsch`; `u = 1/v - 1` for `asech`; `u = 1
//! - v` for `polylog(s, v)`. The poles of the meromorphic functions (`tan`,
//! `sec`, `cot`, ..., and the negative integer powers) are the zeros of an
//! expression (`cos(v)`, the base), the *zero targets*; the entire functions
//! (`exp`, `sin`, `erf`, `Si`, ...) and the continuous ones (`re`, `im`,
//! `conjugate`, `Abs`) give no point. Other functions are refused.
//!
//! The points of a cut argument `u` which is an algebraic function of `x`
//! (radicals and rational operations with Gaussian rational coefficients)
//! are found exactly by elimination: the radicals `y_k = b_k**(1/q_k)` and
//! the imaginary unit `i` (a root of `i**2 + 1`) are eliminated by resultants
//! from `T*den(u) - num(u)`, which gives a polynomial `S(x, T)` with
//! *rational* coefficients (the elimination of `i` multiplies by the
//! conjugate) vanishing at `T = u(x)`. On an interval of the real line where
//! `lc_T(S)`, `S(x, 0)` and the discriminant of each factor of `S` in `T` do
//! not vanish, the roots of `S(x, .)` are distinct, finite and nonzero, and a
//! real root stays real (the roots of a real polynomial leave the real axis
//! in conjugate pairs, through a double root). By induction on the depth of
//! the nodes `u` is analytic there, so it follows one root of one factor (the
//! real-analytic functions on an interval form an integral domain): it is
//! either never real, and keeps the sign of its imaginary part, or real of
//! one sign. In both cases its function does not jump on the interval (on
//! the cut itself the principal branch is continuous along the cut). The
//! real roots of those polynomials of `x` inside the range are therefore a
//! finite superset of the jumps. Other cut arguments are solved for the
//! zeros of their imaginary part on the range by the native solver (`x`
//! real), and all of `u` when it is real. The candidates at which the cut
//! argument is clearly off the cut (a numerical value at 60 digits whose
//! imaginary part, or positive real part, is far above the precision) are
//! dropped when the numerical checks are on: the function is analytic there.
//!
//! **The values.** The integral is the sum of the one-sided limits of `F` at
//! the ends of the pieces ([`crate::integrals::antiderivative::one_sided_limit`],
//! the native limits); an infinite limit is a divergence, which is left to
//! the divergence verdicts (`None`). With the numerical checks on, each
//! limit is compared with `F` near the point on its side, and the value with
//! mpmath's quadrature of `f` split at the points.
//!
//! References
//! ==========
//!
//! - \[Jeffrey93\] D. J. Jeffrey, *Integration to obtain expressions valid on
//!   domains of maximum extent*, Proceedings of ISSAC 1993, ACM, 34-41.
//! - \[JeffreyRich94\] D. J. Jeffrey, A. D. Rich, *The evaluation of
//!   trigonometric integrals avoiding spurious discontinuities*, ACM
//!   Transactions on Mathematical Software 20 (1994) 124-135.
//! - \[Kahan\] W. Kahan, *Branch cuts for complex elementary functions, or
//!   much ado about nothing's sign bit*, in The State of the Art in Numerical
//!   Analysis, Clarendon Press, 1987 (the cuts of the principal branches).

#![allow(clippy::mutable_key_type)]

use std::cmp::Ordering as Order;
use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};

use crate::core::assumptions::Predicate;
use crate::core::basic::{Basic, Function, Head};
use crate::core::evalf::{complex, complex_real, numeric_value, parts, real_int, Complex, Real};
use crate::core::expr::is;
use crate::core::symbol::Dummy;
use crate::error::{PolyError, PolyResult};
use crate::integrals::quadrature::{modulus, quad_to_degree, Point, Rule, Value};
use crate::numbers::{denom, numer, rat_from_parts, Int};
use crate::numeric::{dps_to_prec, proved_zero};
use crate::polys::polytools::{Poly, PolyOrExpr};

type R = PolyResult<Basic>;
type OptR = PolyResult<Option<Basic>>;
type OptPoints = PolyResult<Option<Vec<Basic>>>;

/// The meromorphic functions (`_POLES`; the expression whose zeros are their
/// poles is that of [`pole`]).
const POLES: [Function; 8] = [
    Function::Tan,
    Function::Sec,
    Function::Cot,
    Function::Csc,
    Function::Tanh,
    Function::Sech,
    Function::Coth,
    Function::Csch,
];

/// The functions continuous on the whole plane (entire, or `re`, `im`,
/// `Abs`, `conjugate`) (`_CONTINUOUS`).
const CONTINUOUS: [Function; 16] = [
    Function::Exp,
    Function::Sin,
    Function::Cos,
    Function::Sinh,
    Function::Cosh,
    Function::Erf,
    Function::Erfc,
    Function::Erfi,
    Function::Si,
    Function::Shi,
    Function::FresnelS,
    Function::FresnelC,
    Function::Re,
    Function::Im,
    Function::Abs,
    Function::Conjugate,
];

/// The functions with jumps at the zeros of their argument (`_STEPS`).
const STEPS: [Function; 2] = [Function::Sign, Function::Heaviside];

/// The functions with a branch cut whose singularities are logarithmic (they
/// grow like the logarithm of an algebraic argument) (`_LOGARITHMIC`).
const LOGARITHMIC: [Function; 13] = [
    Function::Log,
    Function::Asin,
    Function::Acos,
    Function::Atan,
    Function::Acot,
    Function::Asec,
    Function::Acsc,
    Function::Asinh,
    Function::Acosh,
    Function::Atanh,
    Function::Acoth,
    Function::Asech,
    Function::Acsch,
];

/// The functions which are infinite at every branch point of their cut
/// argument (`log(0)`, `atan(I)`, `atanh(1)`, `acoth(1)`, `acot(I)`, `Ei(0)`,
/// `Ci(0)`, `Chi(0)`); `asin(1)`, `asinh(I)`, `acosh(1)`, `asec(1)`, ... are
/// finite (`_INFINITE_AT_BRANCH_POINTS`).
const INFINITE_AT_BRANCH_POINTS: [Function; 8] = [
    Function::Log,
    Function::Atan,
    Function::Acot,
    Function::Atanh,
    Function::Acoth,
    Function::Ei,
    Function::Ci,
    Function::Chi,
];

/// The largest degree in `T` of an eliminated relation (`_MAX_DEGREE`).
const MAX_DEGREE: i64 = 48;
/// The largest degree of a polynomial whose real roots are taken
/// (`_MAX_ROOT_DEGREE`).
const MAX_ROOT_DEGREE: i64 = 160;

/// The digits of the numerical decisions (which candidates are off a cut,
/// the order of the points) (`_DIGITS`).
const DIGITS: usize = 60;
/// Minus the decimal exponent of the margin below which a part is a zero
/// (`_MARGIN`, `10**-40`).
const MARGIN: usize = 40;
/// The digits at which a node is evaluated next to a point (`_SIDE_DIGITS`).
const SIDE_DIGITS: usize = 90;
/// The decimal exponent of the step towards the point (`_NEAR`, `10**-64`)
/// and of the distance far out on an infinite range (`_FAR`, `10**64`): an
/// argument at a branch point of a nested radical moves by a root of the step.
const STEP: usize = 64;

static COUNTER: AtomicU64 = AtomicU64::new(0);

fn int(n: i64) -> Basic {
    Basic::int(n)
}
fn zero() -> Basic {
    Basic::zero()
}
fn one() -> Basic {
    Basic::one()
}
fn oo() -> Basic {
    Basic::atom(Head::Infinity)
}
fn neg_oo() -> Basic {
    Basic::atom(Head::NegativeInfinity)
}
fn imaginary_unit() -> Basic {
    Basic::imaginary_unit()
}
fn a2(a: &Basic, b: &Basic) -> R {
    crate::core::add::add(&[a.clone(), b.clone()])
}
fn s2(a: &Basic, b: &Basic) -> R {
    crate::core::add::sub(a, b)
}
fn m2(a: &Basic, b: &Basic) -> R {
    crate::core::mul::mul(&[a.clone(), b.clone()])
}
fn d2(a: &Basic, b: &Basic) -> R {
    crate::core::mul::div(a, b)
}
fn p2(a: &Basic, b: &Basic) -> R {
    crate::core::power::pow(a, b)
}
fn ng(a: &Basic) -> R {
    crate::core::mul::neg(a)
}
fn yes(e: &Basic, p: Predicate) -> bool {
    is(e, p) == Some(true)
}
fn expand(e: &Basic) -> R {
    crate::core::function::expand_default(e)
}
fn together(e: &Basic) -> R {
    crate::polys::rationaltools::together(e, false, true)
}
fn as_numer_denom(e: &Basic) -> PolyResult<(Basic, Basic)> {
    crate::core::expr::as_numer_denom(e)
}
fn apply(f: Function, argument: &Basic) -> R {
    crate::functions::apply_function(f, std::slice::from_ref(argument))
}
fn ops(e: &Basic) -> PolyResult<i64> {
    crate::core::function::count_ops(e)
}
fn function_of(e: &Basic) -> Option<Function> {
    match e.head() {
        Head::Function(f) => Some(*f),
        _ => None,
    }
}
fn is_fn(e: &Basic, fs: &[Function]) -> bool {
    function_of(e).is_some_and(|f| fs.contains(&f))
}
fn has_any(e: &Basic, p: &dyn Fn(&Basic) -> bool) -> bool {
    e.preorder().iter().any(p)
}
fn has_nan(e: &Basic) -> bool {
    has_any(e, &|n| matches!(n.head(), Head::NaN))
}
fn has_imaginary_unit(e: &Basic) -> bool {
    has_any(e, &|n| matches!(n.head(), Head::ImaginaryUnit))
}
/// Whether an infinity occurs in `value` (`_infinite`).
fn infinite(value: &Basic) -> bool {
    has_any(value, &|n| {
        matches!(
            n.head(),
            Head::Infinity | Head::NegativeInfinity | Head::ComplexInfinity
        )
    })
}
fn is_end_at_infinity(e: &Basic) -> bool {
    matches!(e.head(), Head::Infinity | Head::NegativeInfinity)
}
fn other_symbols(e: &Basic, x: &Basic) -> bool {
    e.free_symbols().iter().any(|s| s != x)
}
fn is_number(e: &Basic) -> bool {
    e.free_symbols().is_empty()
}
fn numerical_checks() -> bool {
    crate::settings::settings().numerical_checks
}
fn timeout() -> Option<f64> {
    crate::settings::settings().timeout
}
fn budget(share: f64) -> Option<f64> {
    timeout().map(|t| t / share)
}
fn attempt<T>(seconds: Option<f64>, f: impl FnOnce() -> PolyResult<T>) -> PolyResult<Option<T>> {
    crate::timeout::attempt_within(seconds, f)
}
/// `e.xreplace({old: new})`, the rebuilt nodes not evaluated.
fn put(e: &Basic, old: &Basic, new: &Basic) -> Basic {
    e.xreplace(&HashMap::from([(old.clone(), new.clone())]))
}
/// The items of `found` which `target` does not have, added to it.
fn note(target: &mut Vec<Basic>, found: impl IntoIterator<Item = Basic>) {
    for item in found {
        if !target.contains(&item) {
            target.push(item);
        }
    }
}

/// `10**n` at `prec` bits.
fn ten(n: usize, prec: usize) -> Real {
    real_int(&Int::from(10u8).pow(n), prec)
}
/// `10**-n` at `prec` bits.
fn tenth(n: usize, prec: usize) -> Real {
    real_int(&Int::ONE, prec) / ten(n, prec)
}
fn margin() -> Real {
    tenth(MARGIN, 64)
}
fn abs_real(r: &Real) -> Real {
    if *r < Real::ZERO {
        -r.clone()
    } else {
        r.clone()
    }
}
fn size(z: &Complex) -> Real {
    modulus(&parts(z))
}
fn distance(a: &Complex, b: &Complex) -> Real {
    let ((ar, ai), (br, bi)) = (parts(a), parts(b));
    modulus(&(ar - br, ai - bi))
}
/// `1 + abs(z)`.
fn scale_of(z: &Complex, prec: usize) -> Real {
    real_int(&Int::ONE, prec) + size(z)
}
fn is_finite(z: &Complex) -> bool {
    let (re, im) = parts(z);
    re.repr().is_finite() && im.repr().is_finite()
}

/// A dummy with a name of its own: the typed polynomials map their symbols
/// by name (`_fresh`).
fn fresh(name: &str) -> Basic {
    Dummy::new(&format!("{}_{}", name, COUNTER.fetch_add(1, Ordering::Relaxed)), &[]).0
}

/// The cut argument `u` of a function of one argument with a branch cut:
/// the function of `v` is analytic where `v` is finite and `u` is off `(-oo,
/// 0]` (the principal branches of \[Kahan\], those of mpmath); `None` for a
/// function without a rule (`_CUTS`).
fn cut_rule(f: Function, v: &Basic) -> OptR {
    let inverse_square = || d2(&one(), &p2(v, &int(2))?);
    Ok(Some(match f {
        Function::Log | Function::Arg | Function::Ei | Function::Ci | Function::Chi => v.clone(),
        Function::Asin | Function::Acos | Function::Atanh => s2(&one(), &p2(v, &int(2))?)?,
        Function::Atan | Function::Asinh => a2(&one(), &p2(v, &int(2))?)?,
        Function::Acosh => s2(v, &one())?,
        Function::Acoth | Function::Asec | Function::Acsc => s2(&one(), &inverse_square()?)?,
        Function::Acot | Function::Acsch => a2(&one(), &inverse_square()?)?,
        Function::Asech => s2(&d2(&one(), v)?, &one())?,
        _ => return Ok(None),
    }))
}

/// Whether the function has a rule in [`cut_rule`] (`type(e) in _CUTS`).
fn has_cut(f: Function) -> bool {
    LOGARITHMIC.contains(&f) || matches!(f, Function::Arg | Function::Ei | Function::Ci | Function::Chi)
}

/// The expression whose zeros are the poles of a meromorphic function of `v`
/// (`_POLES`).
fn pole(f: Function, v: &Basic) -> OptR {
    let denominator: Function = match f {
        Function::Tan | Function::Sec => Function::Cos,
        Function::Cot | Function::Csc => Function::Sin,
        Function::Tanh | Function::Sech => Function::Cosh,
        Function::Coth | Function::Csch => Function::Sinh,
        _ => return Ok(None),
    };
    apply(denominator, v).map(Some)
}

/// The cut arguments and the zero targets of an expression.
type CutArguments = (Vec<Basic>, Vec<Basic>);

/// The cut arguments of the functions of `F` with branch cuts (each function
/// analytic where its argument is finite and the cut argument is off `(-oo,
/// 0]`) and the zero targets (the poles of the meromorphic functions and of
/// the negative powers, the jumps of `sign` and `Heaviside` are among their
/// real zeros), for the nodes which contain `x`; `None` when `F` has a
/// function of `x` which is not covered (`floor`, `gamma`, `Piecewise`, ...)
/// (`cut_arguments`).
pub fn cut_arguments(big_f: &Basic, x: &Basic) -> PolyResult<Option<CutArguments>> {
    let mut found: CutArguments = (Vec::new(), Vec::new());
    Ok(walk_cuts(big_f, x, &mut found)?.then_some(found))
}

fn walk_cuts(e: &Basic, x: &Basic, found: &mut CutArguments) -> PolyResult<bool> {
    if !e.has(x) || e == x {
        return Ok(true);
    }
    if e.is_add() || e.is_mul() {
        for arg in e.args() {
            if !walk_cuts(arg, x, found)? {
                return Ok(false);
            }
        }
        return Ok(true);
    }
    if e.is_pow() {
        let (base, exponent) = (&e.args()[0], &e.args()[1]);
        if !walk_cuts(base, x, found)? || !walk_cuts(exponent, x, found)? {
            return Ok(false);
        }
        if !base.has(x) {
            // c**g(x) = exp(g(x)*log(c)): entire in g
            return Ok(true);
        }
        if exponent.is_integer_value() {
            if yes(exponent, Predicate::negative) {
                note(&mut found.1, [base.clone()]);
            }
            return Ok(true);
        }
        note(&mut found.0, [base.clone()]);
        return Ok(true);
    }
    let Some(f) = function_of(e) else {
        return Ok(false);
    };
    if f == Function::PolyLog {
        let (order, argument) = (&e.args()[0], &e.args()[1]);
        if order.has(x) || !walk_cuts(argument, x, found)? {
            return Ok(false);
        }
        note(&mut found.0, [s2(&one(), argument)?]);
        return Ok(true);
    }
    if e.args().len() != 1 {
        return Ok(false);
    }
    let v: &Basic = &e.args()[0];
    if !walk_cuts(v, x, found)? {
        return Ok(false);
    }
    if CONTINUOUS.contains(&f) {
        return Ok(true);
    }
    if let Some(u) = cut_rule(f, v)? {
        note(&mut found.0, [u]);
        return Ok(true);
    }
    if let Some(w) = pole(f, v)? {
        note(&mut found.1, [w]);
        return Ok(true);
    }
    if STEPS.contains(&f) {
        note(&mut found.1, [v.clone()]);
        return Ok(true);
    }
    Ok(false)
}

/// The radicals of an algebraic expression in `x` written as new variables
/// `y` with their relations `y**q*den(b) - num(b)`, and the imaginary unit
/// as a variable `i` with `i**2 + 1` (`_Elimination`).
struct Elimination {
    x: Basic,
    i: Basic,
    used_i: bool,
    radicals: Vec<(Basic, Basic)>,
    known: HashMap<(Basic, Int), Basic>,
}

impl Elimination {
    fn new(x: &Basic) -> Elimination {
        Elimination {
            x: x.clone(),
            i: fresh("i"),
            used_i: false,
            radicals: Vec::new(),
            known: HashMap::new(),
        }
    }

    /// `e` as a rational function of `x`, `i` and the `y`; `None` when it is
    /// not algebraic over the Gaussian rationals (`walk`).
    fn walk(&mut self, e: &Basic) -> OptR {
        if *e == self.x || e.is_rational_class() {
            return Ok(Some(e.clone()));
        }
        if matches!(e.head(), Head::ImaginaryUnit) {
            self.used_i = true;
            return Ok(Some(self.i.clone()));
        }
        if e.is_add() || e.is_mul() {
            let mut walked: Vec<Basic> = Vec::new();
            for arg in e.args() {
                let Some(part) = self.walk(arg)? else {
                    return Ok(None);
                };
                walked.push(part);
            }
            let whole: Basic = if e.is_add() {
                crate::core::add::add(&walked)?
            } else {
                crate::core::mul::mul(&walked)?
            };
            return Ok(Some(whole));
        }
        if e.is_pow() {
            let (own_base, exponent) = (&e.args()[0], &e.args()[1]);
            let Some(value) = exponent.as_rational() else {
                return Ok(None);
            };
            let Some(base) = self.walk(own_base)? else {
                return Ok(None);
            };
            if value.is_int() {
                return p2(&base, exponent).map(Some);
            }
            let (p, q): (Int, Int) = (numer(value), denom(value));
            let key: (Basic, Int) = (own_base.clone(), q.clone());
            let y: Basic = match self.known.get(&key) {
                Some(y) => y.clone(),
                None => {
                    let y: Basic = fresh("y");
                    let (numerator, denominator) = as_numer_denom(&together(&base)?)?;
                    let power: Basic = p2(&y, &Basic::integer(q))?;
                    let relation: Basic = expand(&s2(&m2(&power, &denominator)?, &numerator)?)?;
                    self.radicals.push((y.clone(), relation));
                    self.known.insert(key, y.clone());
                    y
                }
            };
            return p2(&y, &Basic::integer(p)).map(Some);
        }
        Ok(None)
    }

    /// A polynomial `S(x, T)` with rational coefficients, not zero, which
    /// vanishes at `T = u(x)`; `None` when `u` is not algebraic or the
    /// elimination degenerates (`relation`).
    fn relation(&mut self, u: &Basic, t: &Basic) -> OptR {
        let Some(walked) = self.walk(u)? else {
            return Ok(None);
        };
        let (numerator, denominator) = as_numer_denom(&together(&walked)?)?;
        let mut r: Basic = expand(&s2(&m2(t, &denominator)?, &numerator)?)?;
        let mut steps: Vec<(Basic, Basic)> = self.radicals.iter().rev().cloned().collect();
        if self.used_i {
            steps.push((self.i.clone(), a2(&p2(&self.i, &int(2))?, &one())?));
        }
        for (v, rel) in &steps {
            if !r.has(v) {
                continue;
            }
            let mut symbols: Vec<Basic> = r.free_symbols().into_iter().collect();
            note(&mut symbols, rel.free_symbols());
            symbols.retain(|s| s != v);
            let gens: Vec<Basic> = with_first(v, sorted_symbols(symbols));
            let eliminated: PolyOrExpr = Poly::new(&r, &gens)?.resultant(&Poly::new(rel, &gens)?)?;
            r = expand(&as_expression(eliminated)?)?;
            if r == zero() || !r.has(t) {
                return Ok(None);
            }
            let rest: Vec<Basic> = r.free_symbols().into_iter().filter(|s| s != t).collect();
            if Poly::new(&r, &with_first(t, sorted_symbols(rest)))?.degree(0)? > MAX_DEGREE {
                return Ok(None);
            }
        }
        if r.free_symbols().iter().any(|s| *s != self.x && s != t) {
            return Ok(None);
        }
        Ok(Some(r))
    }
}

fn as_expression(p: PolyOrExpr) -> R {
    match p {
        PolyOrExpr::Poly(p) => p.as_expr(),
        PolyOrExpr::Expr(e) => Ok(e),
    }
}

fn with_first(v: &Basic, rest: Vec<Basic>) -> Vec<Basic> {
    let mut gens: Vec<Basic> = vec![v.clone()];
    gens.extend(rest);
    gens
}

fn sorted_symbols(mut symbols: Vec<Basic>) -> Vec<Basic> {
    symbols.sort_by_key(crate::integrals::antiderivative::symbol_name);
    symbols
}

/// The distinct real roots of the polynomial `p` in `x` strictly inside `(a,
/// b)`; `None` when they cannot be had (`_real_roots_inside`).
fn real_roots_inside(p: &Basic, x: &Basic, a: &Basic, b: &Basic) -> OptPoints {
    if !p.has(x) {
        return Ok(Some(Vec::new()));
    }
    let gen: &[Basic] = std::slice::from_ref(x);
    let (_, factors) = crate::polys::polytools::factor_list(p, gen)?;
    let mut found: Vec<Basic> = Vec::new();
    for (factor, _) in &factors {
        if !factor.has(x) {
            continue;
        }
        if Poly::new(factor, gen)?.degree(0)? > MAX_ROOT_DEGREE {
            return Ok(None);
        }
        for root in crate::polys::complexrootof::real_roots(factor, Some(x), true)? {
            if !found.contains(&root) && inside(&root, a, b)? {
                found.push(root);
            }
        }
    }
    Ok(Some(found))
}

/// `e` at [`DIGITS`] digits, `None` when it has no finite value (`_number`).
fn number(e: &Basic) -> Option<Complex> {
    numeric_value(e, dps_to_prec(DIGITS)).filter(is_finite)
}

/// Whether the real number `p` lies strictly between `a` and `b` (a point
/// too close to an end to be told from it by its value is taken as inside:
/// the limits there are taken, and cancel) (`_inside`).
fn inside(p: &Basic, a: &Basic, b: &Basic) -> PolyResult<bool> {
    let Some(value) = number(p) else {
        return Ok(true);
    };
    for (end, below) in [(a, true), (b, false)] {
        if is_end_at_infinity(end) {
            continue;
        }
        if p == end {
            return Ok(false);
        }
        let Some(bound) = number(end) else {
            return Ok(true);
        };
        let difference: Real = parts(&value).0 - parts(&bound).0;
        if abs_real(&difference) < margin() {
            return Ok(!proved_zero(&s2(p, end)?));
        }
        if (difference < Real::ZERO) == below {
            return Ok(false);
        }
    }
    Ok(true)
}

/// The points of `(a, b)` outside which the algebraic `u` does not meet `(-oo,
/// 0]` from a side (or, with `vanishing`, does not vanish), by the
/// polynomial relation of [`Elimination`]; `None` when `u` is not algebraic
/// (`_algebraic_points`).
fn algebraic_points(u: &Basic, x: &Basic, a: &Basic, b: &Basic, vanishing: bool) -> OptPoints {
    let t: Basic = fresh("T");
    let Some(s) = Elimination::new(x).relation(u, &t)? else {
        return Ok(None);
    };
    let gens: [Basic; 2] = [t.clone(), x.clone()];
    let (_, factors) = crate::polys::polytools::factor_list(&s, &gens)?;
    let mut targets: Vec<Basic> = Vec::new();
    for (factor, _) in &factors {
        if !factor.has(&t) {
            // the values of x at which the relation says nothing
            targets.push(factor.clone());
            continue;
        }
        let p: Poly = Poly::new(factor, &gens)?;
        let degree: i64 = p.degree(0)?;
        let mut leading: Vec<Basic> = Vec::new();
        let mut constant: Vec<Basic> = Vec::new();
        for (powers, coefficient) in p.terms()? {
            let term = || m2(&coefficient, &p2(x, &int(i64::from(powers[1])))?);
            if i64::from(powers[0]) == degree {
                leading.push(term()?);
            }
            if powers[0] == 0 {
                constant.push(term()?);
            }
        }
        targets.push(crate::core::add::add(&leading)?);
        targets.push(crate::core::add::add(&constant)?);
        if !vanishing && degree > 1 {
            targets.push(as_expression(p.discriminant()?)?);
        }
    }
    let mut points: Vec<Basic> = Vec::new();
    for target in &targets {
        if !target.has(x) {
            continue;
        }
        let Some(found) = real_roots_inside(target, x, a, b)? else {
            return Ok(None);
        };
        note(&mut points, found);
    }
    Ok(Some(points))
}

/// `r > a` and `r < b` for the finite ends (`_facts`).
fn facts(r: &Basic, a: &Basic, b: &Basic) -> PolyResult<Vec<Basic>> {
    let mut found: Vec<Basic> = Vec::new();
    if *a != neg_oo() {
        found.push(crate::core::relational::gt(r, a)?);
    }
    if *b != oo() {
        found.push(crate::core::relational::lt(r, b)?);
    }
    Ok(found)
}

/// The real zeros of `w` in `r` inside `(a, b)` by the native solver; `None`
/// when they are not a finite set (`_solved_zeros`).
fn solved_zeros(w: &Basic, r: &Basic, a: &Basic, b: &Basic) -> OptPoints {
    let zeros: Option<Basic> = attempt(timeout(), || {
        crate::assumptions::solve::solve(
            std::slice::from_ref(w),
            Some(std::slice::from_ref(r)),
            &facts(r, a, b)?,
            Some(&crate::sets::sets::reals()),
            false,
        )
    })?;
    let Some(zeros) = zeros else {
        return Ok(None);
    };
    let Some(found) = crate::integrals::antiderivative::real_candidates(&zeros, r) else {
        return Ok(None);
    };
    let mut kept: Vec<Basic> = Vec::new();
    for p in found {
        if !p.has(r) && is_number(&p) && real_number(&p) && inside(&p, a, b)? {
            kept.push(p);
        }
    }
    Ok(Some(kept))
}

fn real_number(p: &Basic) -> bool {
    number(p).is_some_and(|value| abs_real(&parts(&value).1) < margin())
}

/// The points of `(a, b)` outside which `u` does not meet `(-oo, 0]` from a
/// side (or, with `vanishing`, does not vanish): the zeros of its imaginary
/// part for a real `x`, those of `u` itself when it is real, and its
/// singularities; `None` when they are not found (`_transcendental_points`).
fn transcendental_points(u: &Basic, x: &Basic, a: &Basic, b: &Basic, vanishing: bool) -> OptPoints {
    let r: Basic = Dummy::new("r", &[(Predicate::real, true)]).0;
    let own: Basic = put(u, x, &r);
    let target: Basic = if vanishing {
        own.clone()
    } else {
        let imaginary: Basic = crate::functions::elementary::complexes::im(&own)?;
        if has_any(&imaginary, &|n| is_fn(n, &[Function::Re, Function::Im, Function::Arg])) {
            return Ok(None);
        }
        if imaginary == zero() {
            own.clone()
        } else {
            imaginary
        }
    };
    let mut points: Vec<Basic> = Vec::new();
    let Some(found) = solved_zeros(&target, &r, a, b)? else {
        return Ok(None);
    };
    note(&mut points, found);
    let singular: Option<Option<Vec<Basic>>> = attempt(timeout(), || {
        crate::integrals::antiderivative::singularities(&own, &r, &facts(&r, a, b)?, None)
    })?;
    let Some(singular) = singular.flatten() else {
        return Ok(None);
    };
    for p in singular {
        if is_number(&p) && !points.contains(&p) && real_number(&p) && inside(&p, a, b)? {
            points.push(p);
        }
    }
    Ok(Some(points))
}

/// Whether `u` at the point is clearly off `(-oo, 0]` (or, with `vanishing`,
/// clearly not zero): its value at [`DIGITS`] digits has an imaginary part or
/// a positive real part far above the precision (`_off_the_cut`).
fn off_the_cut(u: &Basic, x: &Basic, point: &Basic, vanishing: bool) -> bool {
    let Some(value) = number(&put(u, x, point)) else {
        return false;
    };
    if vanishing {
        return size(&value) > margin();
    }
    let (re, im) = parts(&value);
    abs_real(&im) > margin() || re > margin()
}

/// The points of the real range `(a, b)`, sorted, outside which the
/// functions of `F` with branch cuts, poles or steps neither jump nor are
/// singular, as `x` moves along the range: a finite superset of the
/// discontinuities of `F`, found exactly (see the module documentation).
/// With the numerical checks on, the candidates at which no function is near
/// its cut are dropped. `None` when a function is not covered or the points
/// are not found. `F` has no parameter (`cut_points`).
pub fn cut_points(big_f: &Basic, x: &Basic, a: &Basic, b: &Basic) -> OptPoints {
    if other_symbols(big_f, x) {
        return Ok(None);
    }
    let Some((cuts, targets_of_zeros)) = cut_arguments(big_f, x)? else {
        return Ok(None);
    };
    let checks: bool = numerical_checks();
    let mut zeros: Vec<Basic> = Vec::new();
    for w in &targets_of_zeros {
        note(&mut zeros, zero_factors(w, x)?);
    }
    let mut points: Vec<Basic> = Vec::new();
    for (targets, vanishing) in [(&cuts, false), (&zeros, true)] {
        for u in targets {
            let located: Option<Vec<Basic>> = match algebraic_points(u, x, a, b, vanishing) {
                Err(PolyError::Polys(..) | PolyError::HeuristicGCDFailed(_)) => None,
                found => found?,
            };
            let located: Option<Vec<Basic>> = match located {
                Some(found) => Some(found),
                None => transcendental_points(u, x, a, b, vanishing)?,
            };
            let Some(located) = located else {
                return Ok(None);
            };
            for p in located {
                if points.contains(&p) || (checks && off_the_cut(u, x, &p, vanishing)) {
                    continue;
                }
                points.push(p);
            }
        }
    }
    // (a point dropped for one function may be kept for another: drop it
    // only when every function is off its cut there)
    if checks {
        points.retain(|p| {
            !(cuts.iter().all(|u| off_the_cut(u, x, p, false)) && zeros.iter().all(|w| off_the_cut(w, x, p, true)))
        });
    }
    sorted_points(&points)
}

/// Expressions whose real zeros include those of `w`: the factors of a
/// product, the bases of positive powers, `sin(v)` for `tan(v)`, none for the
/// functions which never vanish (`exp`, `sec`, `csc`, `sech`, `csch`: the
/// solver spent ten seconds on `sec(z - 1) = 0`) (`_zero_factors`).
fn zero_factors(w: &Basic, x: &Basic) -> PolyResult<Vec<Basic>> {
    if !w.has(x) {
        return Ok(Vec::new());
    }
    if w.is_mul() {
        let mut found: Vec<Basic> = Vec::new();
        for factor in w.args() {
            note(&mut found, zero_factors(factor, x)?);
        }
        return Ok(found);
    }
    if w.is_pow() && !w.args()[1].has(x) {
        let exponent: &Basic = &w.args()[1];
        if yes(exponent, Predicate::positive) {
            return zero_factors(&w.args()[0], x);
        }
        if yes(exponent, Predicate::negative) {
            return Ok(Vec::new());
        }
        return Ok(vec![w.clone()]);
    }
    let numerator: Function = match function_of(w) {
        Some(Function::Exp | Function::Sec | Function::Csc | Function::Sech | Function::Csch) => return Ok(Vec::new()),
        Some(Function::Tan) => Function::Sin,
        Some(Function::Cot) => Function::Cos,
        Some(Function::Tanh) => Function::Sinh,
        Some(Function::Coth) => Function::Cosh,
        _ => return Ok(vec![w.clone()]),
    };
    Ok(vec![apply(numerator, &w.args()[0])?])
}

/// The real numbers sorted by their values, equal ones once; `None` when two
/// of them cannot be told apart (`_sorted_points`).
fn sorted_points(points: &[Basic]) -> OptPoints {
    let mut valued: Vec<(Real, Basic)> = Vec::new();
    for p in points {
        let Some(value) = number(p) else {
            return Ok(None);
        };
        valued.push((parts(&value).0, p.clone()));
    }
    valued.sort_by(|u, v| u.0.partial_cmp(&v.0).unwrap_or(Order::Equal));
    let mut result: Vec<(Real, Basic)> = Vec::new();
    for (value, p) in valued {
        if let Some((last, q)) = result.last() {
            if abs_real(&(&value - last)) < margin() {
                if proved_zero(&s2(&p, q)?) {
                    continue;
                }
                return Ok(None);
            }
        }
        result.push((value, p));
    }
    Ok(Some(result.into_iter().map(|(_, p)| p).collect()))
}

// ---------------------------------------------------------------------------
// One-sided limits node by node

/// The limits at infinity of the functions which have one there whatever the
/// direction (`0` for `acoth`, an infinity, `zoo`, for `log`)
/// (`_AT_INFINITY`).
fn at_infinity(f: Function) -> OptR {
    Ok(Some(match f {
        Function::Log | Function::Asinh | Function::Acosh | Function::Asin | Function::Acos | Function::Asech => {
            Basic::zoo()
        }
        Function::Acoth | Function::Acot | Function::Acsc | Function::Acsch => zero(),
        Function::Asec => d2(&Basic::pi(), &int(2))?,
        _ => return Ok(None),
    }))
}

/// `[pi/2, -pi/2]`, times `I` when asked.
fn quarter_turns(imaginary: bool) -> PolyResult<Vec<Basic>> {
    let turn: Basic = if imaginary {
        m2(&imaginary_unit(), &Basic::pi())?
    } else {
        Basic::pi()
    };
    let half: Basic = d2(&turn, &int(2))?;
    Ok(vec![half.clone(), ng(&half)?])
}

/// The candidates of the functions whose limit at infinity depends on the
/// direction (`atan` tends to `pi/2` or `-pi/2`) (`_DIRECTIONS_AT_INFINITY`).
fn directions_at_infinity(f: Function) -> OptPoints {
    match f {
        Function::Atan => quarter_turns(false).map(Some),
        Function::Atanh => quarter_turns(true).map(Some),
        _ => Ok(None),
    }
}

/// The limits of the functions of `1/v` as `v` tends to 0 (their cut
/// arguments tend to infinity), or their candidates (`_AT_ZERO`).
fn at_zero(f: Function) -> OptPoints {
    match f {
        Function::Acoth => quarter_turns(true).map(Some),
        Function::Acot => quarter_turns(false).map(Some),
        Function::Asec | Function::Acsc | Function::Acsch | Function::Asech => Ok(Some(vec![Basic::zoo()])),
        _ => Ok(None),
    }
}

/// Whether `e` is infinite where its cut argument vanishes: the functions of
/// [`INFINITE_AT_BRANCH_POINTS`], the powers whose exponent has a negative
/// real part, `polylog(s, 1)` for `s <= 1`; `true` when undecided (the limit
/// is then refused) (`_infinite_at_branch_points`).
fn infinite_at_branch_points(e: &Basic) -> PolyResult<bool> {
    if is_fn(e, &INFINITE_AT_BRANCH_POINTS) {
        return Ok(true);
    }
    if e.is_pow() {
        let exponent: &Basic = &e.args()[1];
        return Ok(!yes(exponent, Predicate::extended_real) || !yes(exponent, Predicate::positive));
    }
    if e.is_function(Function::PolyLog) {
        let order: &Basic = &e.args()[0];
        return Ok(!(yes(order, Predicate::extended_real) && yes(&s2(order, &one())?, Predicate::positive)));
    }
    Ok(false)
}

/// The limit of an expression as `x` tends to `point` from one side (`side`
/// `1` from above, `-1` from below), computed node by node from the limits of
/// the arguments: a function continuous at the limit of its argument takes
/// its value there; a function with a branch cut whose cut argument
/// ([`cut_rule`]) tends to a point of the open negative axis takes the value
/// of one side of the cut, which is one of a few exact candidates (the
/// principal value `P`, `conjugate(P)`, `-conjugate(P)`, `P` plus a multiple
/// of `I*pi`, `P*exp(2*pi*I*c)` for a power with exponent `c`) told apart by
/// the value of the node next to the point (they differ by the jump, the
/// node by the step taken); a node whose argument tends to infinity, or a sum
/// or a product whose parts' limits do not combine (`0*oo`, `oo - oo`), falls
/// back to the native limit
/// ([`crate::integrals::antiderivative::one_sided_limit`]) of that node
/// alone, whose expression is smaller than `F`. The values are exact numbers,
/// `oo`, `-oo` or `zoo` (an infinity whose direction is not kept); `None` when
/// a limit is not found (`_SideLimit`).
struct SideLimit<'a> {
    x: &'a Basic,
    point: &'a Basic,
    direction: &'static str,
    assumptions: &'a [Basic],
    known: HashMap<Basic, Option<Basic>>,
    near: Option<Complex>,
}

impl<'a> SideLimit<'a> {
    fn new(x: &'a Basic, point: &'a Basic, side: i32, assumptions: &'a [Basic]) -> SideLimit<'a> {
        let prec: usize = dps_to_prec(SIDE_DIGITS);
        let near: Option<Real> = if *point == oo() {
            Some(ten(STEP, prec))
        } else if *point == neg_oo() {
            Some(-ten(STEP, prec))
        } else {
            numeric_value(point, prec).map(|centre| beside(&centre, side, &tenth(STEP, prec), prec))
        };
        SideLimit {
            x,
            point,
            direction: if side > 0 { "+" } else { "-" },
            assumptions,
            known: HashMap::new(),
            near: near.map(|t| complex_real(t, prec)),
        }
    }

    fn limit(&mut self, e: &Basic) -> OptR {
        if let Some(value) = self.known.get(e) {
            return Ok(value.clone());
        }
        let value: Option<Basic> = self.limit_of(e)?.filter(|v| !has_nan(v));
        self.known.insert(e.clone(), value.clone());
        Ok(value)
    }

    /// The native limit of `e` alone; `zoo` for an infinity (`_fallback`).
    fn fallback(&self, e: &Basic) -> OptR {
        crate::integrals::antiderivative::one_sided_limit(e, self.x, self.point, self.direction, self.assumptions)
    }

    fn limit_of(&mut self, e: &Basic) -> OptR {
        if !e.has(self.x) {
            return Ok(Some(e.clone()));
        }
        if e == self.x {
            return Ok(Some(self.point.clone()));
        }
        if e.is_add() {
            return self.limit_of_sum(e);
        }
        if e.is_mul() {
            return self.limit_of_product(e);
        }
        if e.is_pow() {
            let (base, exponent) = (&e.args()[0], &e.args()[1]);
            if exponent.has(self.x) {
                return self.fallback(e);
            }
            let Some(base) = self.limit(base)? else {
                return self.fallback(e);
            };
            if exponent.is_integer_value() {
                let value: Basic = p2(&base, exponent)?;
                return if has_nan(&value) {
                    self.fallback(e)
                } else {
                    Ok(Some(value))
                };
            }
            return self.branch(e, &base);
        }
        let Some(f) = function_of(e) else {
            return self.fallback(e);
        };
        let argument: &Basic = if f == Function::PolyLog {
            if e.args()[0].has(self.x) {
                return self.fallback(e);
            }
            &e.args()[1]
        } else if e.args().len() == 1 {
            &e.args()[0]
        } else {
            return self.fallback(e);
        };
        let Some(inner) = self.limit(argument)? else {
            return self.fallback(e);
        };
        if has_cut(f) || f == Function::PolyLog {
            return self.branch(e, &inner);
        }
        if infinite(&inner) {
            return self.fallback(e);
        }
        let step: bool = STEPS.contains(&f);
        if step && proved_zero(&inner) {
            return self.fallback(e);
        }
        if step || CONTINUOUS.contains(&f) || POLES.contains(&f) {
            let value: Basic = applied(e, &inner)?;
            if !has_nan(&value) {
                return Ok(Some(value));
            }
        }
        self.fallback(e)
    }

    fn limit_of_sum(&mut self, e: &Basic) -> OptR {
        // the terms with a finite limit apart, the native limit of the sum
        // of the others (two logarithms of arguments tending to 0 whose
        // difference has a limit)
        let mut finite: Vec<Basic> = Vec::new();
        let mut trouble: Vec<Basic> = Vec::new();
        for arg in e.args() {
            match self.limit(arg)? {
                Some(value) if !infinite(&value) => finite.push(value),
                _ => trouble.push(arg.clone()),
            }
        }
        let rest: Option<Basic> = match trouble.as_slice() {
            [] => Some(zero()),
            [single] => self.limit(single)?,
            _ => match self.logarithm_sum(&trouble)? {
                Some(value) => Some(value),
                None => self.fallback(&crate::core::add::add(&trouble)?)?,
            },
        };
        let Some(rest) = rest else {
            return Ok(None);
        };
        finite.push(rest);
        let combined: Basic = crate::core::add::add(&finite)?;
        Ok((!has_nan(&combined)).then_some(combined))
    }

    fn limit_of_product(&mut self, e: &Basic) -> OptR {
        let mut values: Vec<Basic> = Vec::new();
        for arg in e.args() {
            let Some(value) = self.limit(arg)? else {
                return self.fallback(e);
            };
            values.push(value);
        }
        let product: Basic = crate::core::mul::mul(&values)?;
        if !has_nan(&product) {
            return Ok(Some(product));
        }
        for (arg, value) in e.args().iter().zip(&values) {
            let known: bool = if infinite(value) {
                self.logarithmic(arg)?
            } else {
                *value != zero() || self.algebraic(arg)?
            };
            if !known {
                return self.fallback(e);
            }
        }
        // an algebraic function tending to 0, which does so like a power of
        // the distance to the point, times functions of logarithmic growth (a
        // logarithm of an algebraic function, which grows at most like a
        // power): 0
        Ok(Some(zero()))
    }

    /// Whether `e` is an algebraic function of `x` (radicals of Gaussian
    /// rational functions) (`_algebraic`).
    fn algebraic(&self, e: &Basic) -> PolyResult<bool> {
        Ok(Elimination::new(self.x).walk(e)?.is_some())
    }

    /// Whether `e`, whose limit is infinite, grows at most like a power of the
    /// logarithm of the distance to the point: a function of logarithmic
    /// growth (`log`, `asinh`, `acosh`, `asin`, `acos`) of an algebraic
    /// argument, its positive integer powers, sums and products with terms
    /// and factors of finite limit (`_logarithmic`).
    fn logarithmic(&mut self, e: &Basic) -> PolyResult<bool> {
        if is_fn(e, &LOGARITHMIC) {
            return self.algebraic(&e.args()[0]);
        }
        if is_fn(e, &[Function::Ei, Function::Ci, Function::Chi]) {
            // (at 0: at infinity Ei and Chi grow exponentially)
            let finite: bool = self.limit(&e.args()[0])?.is_some_and(|inner| !infinite(&inner));
            return Ok(finite && self.algebraic(&e.args()[0])?);
        }
        if e.is_pow() {
            let (base, exponent) = (&e.args()[0], &e.args()[1]);
            return Ok(exponent.is_integer_value() && yes(exponent, Predicate::positive) && self.logarithmic(base)?);
        }
        if e.is_add() || e.is_mul() {
            for arg in e.args() {
                let Some(value) = self.limit(arg)? else {
                    return Ok(false);
                };
                if infinite(&value) && !self.logarithmic(arg)? {
                    return Ok(false);
                }
                if e.is_mul() && value == zero() {
                    return Ok(false);
                }
            }
            return Ok(true);
        }
        Ok(false)
    }

    /// The limit of a sum of logarithms `c*n_j*log(A_j)` (`c` a number, the
    /// `n_j` integers, the `A_j` algebraic) whose terms are infinite:
    /// `c*(log(L) + 2*pi*I*k)` with `L` the limit of `prod(A_j**n_j)` and the
    /// integer `k` (`|k|` at most the sum of the `|n_j|`, the principal
    /// arguments being in `(-pi, pi]`) read from the value of the sum next to
    /// the point; `None` otherwise (`_logarithm_sum`).
    fn logarithm_sum(&mut self, terms: &[Basic]) -> OptR {
        let mut common: Option<Basic> = None;
        let mut turns: i64 = 0;
        let mut factors: Vec<Basic> = Vec::new();
        for term in terms {
            let (coefficient, rest) = crate::core::expr::as_independent(term, self.x, false)?;
            if !rest.is_function(Function::Log) || !self.algebraic(&rest.args()[0])? {
                return Ok(None);
            }
            let unit: &Basic = common.get_or_insert_with(|| coefficient.clone());
            let ratio: Basic = d2(&coefficient, unit)?;
            let Some(n) = ratio.as_rational().filter(|r| r.is_int()).map(numer) else {
                return Ok(None);
            };
            // (a number of turns beyond a machine word has no list of candidates)
            let Some(total) = i64::try_from(n).ok().and_then(|n| turns.checked_add(n.checked_abs()?)) else {
                return Ok(None);
            };
            turns = total;
            factors.push(p2(&rest.args()[0], &ratio)?);
        }
        let Some(common) = common else {
            return Ok(None);
        };
        let product: Basic = together(&crate::core::mul::mul(&factors)?)?;
        let Some(l) = self.limit(&product)? else {
            return Ok(None);
        };
        if infinite(&l) || proved_zero(&l) {
            return Ok(None);
        }
        let logarithm: Basic = apply(Function::Log, &l)?;
        let mut candidates: Vec<Basic> = Vec::new();
        for k in -turns..=turns {
            crate::timeout::check()?;
            let turn: Basic = m2(&m2(&int(2 * k), &Basic::pi())?, &imaginary_unit())?;
            candidates.push(m2(&common, &a2(&logarithm, &turn)?)?);
        }
        Ok(self.nearest(&crate::core::add::add(terms)?, &candidates))
    }

    /// The candidate picked among several, the native limit of `e` without
    /// one.
    fn picked(&self, e: &Basic, candidates: &[Basic]) -> OptR {
        match self.nearest(e, candidates) {
            Some(value) => Ok(Some(value)),
            None => self.fallback(e),
        }
    }

    /// The limit of a function with a branch cut whose argument tends to
    /// `inner` (`_branch`).
    fn branch(&self, e: &Basic, inner: &Basic) -> OptR {
        let f: Option<Function> = function_of(e);
        if infinite(inner) {
            if e.is_pow() {
                let exponent: &Basic = &e.args()[1];
                if yes(exponent, Predicate::extended_real) {
                    let grows: bool = yes(exponent, Predicate::positive);
                    return Ok(Some(if grows { Basic::zoo() } else { zero() }));
                }
                return self.fallback(e);
            }
            let Some(f) = f else {
                return self.fallback(e);
            };
            if let Some(value) = at_infinity(f)? {
                return Ok(Some(value));
            }
            return match directions_at_infinity(f)? {
                Some(directions) => self.picked(e, &directions),
                None => self.fallback(e),
            };
        }
        let principal: Basic = applied(e, inner)?;
        if has_nan(&principal) {
            return self.fallback(e);
        }
        let Some(u) = cut_argument_of(e, inner)? else {
            return self.fallback(e);
        };
        let Some(value) = number(&u) else {
            // the cut argument is infinite: the argument of acoth(v),
            // acot(v), ... tends to 0
            return match f.map(at_zero).transpose()?.flatten() {
                None => self.fallback(e),
                Some(limits) if limits.len() == 1 => Ok(limits.into_iter().next()),
                Some(limits) => self.picked(e, &limits),
            };
        };
        if size(&value) < margin() {
            // a branch point: the value there, finite or not, is the limit
            // from every direction; the logarithmic ones are infinite even
            // where the principal value is not seen to be (atan(sqrt(1 -
            // I)/sqrt(-1 + I)) is atan(I): the integral of z/((z - 1)*sqrt(1 -
            // I*z)) over (0, 1) came out finite without the numerical checks)
            let unbounded: bool = infinite(&principal) || infinite_at_branch_points(e)?;
            return Ok(Some(if unbounded { Basic::zoo() } else { principal }));
        }
        let (re, im) = parts(&value);
        if !(abs_real(&im) <= margin() && re < Real::ZERO) {
            return Ok(Some(principal));
        }
        if infinite(&principal) {
            return self.fallback(e);
        }
        match self.side_of_the_cut(e, &principal)? {
            Some(value) => Ok(Some(value)),
            None => self.fallback(e),
        }
    }

    /// The value of the side of the cut which `e` comes from: the candidate
    /// nearest to the value of `e` next to the point, when it is near and the
    /// others are not (`_side_of_the_cut`).
    fn side_of_the_cut(&self, e: &Basic, principal: &Basic) -> OptR {
        let two_pi: Basic = m2(&int(2), &Basic::pi())?;
        let mut candidates: Vec<Basic> = vec![principal.clone()];
        if e.is_pow() {
            let turn: Basic = apply(Function::Exp, &m2(&m2(&two_pi, &imaginary_unit())?, &e.args()[1])?)?;
            candidates.push(d2(principal, &turn)?);
            candidates.push(m2(principal, &turn)?);
        } else if e.is_function(Function::Arg) {
            candidates.push(s2(principal, &two_pi)?);
            candidates.push(a2(principal, &two_pi)?);
        } else {
            let conjugated: Basic = crate::functions::elementary::complexes::conjugate(principal)?;
            candidates.push(conjugated.clone());
            candidates.push(ng(&conjugated)?);
            for k in [-2, 2, -1, 1] {
                let turn: Basic = m2(&m2(&int(k), &Basic::pi())?, &imaginary_unit())?;
                candidates.push(a2(principal, &turn)?);
            }
        }
        Ok(self.nearest(e, &candidates))
    }

    /// The candidate nearest to the value of `e` next to the point, when it is
    /// near and the others are not (`_nearest`).
    fn nearest(&self, e: &Basic, candidates: &[Basic]) -> Option<Basic> {
        let prec: usize = dps_to_prec(SIDE_DIGITS);
        let target: Complex = compiled_at(e, self.x, self.near.clone()?, prec).filter(is_finite)?;
        let scale: Real = scale_of(&target, prec);
        let mut close: Vec<(Real, &Basic)> = Vec::new();
        for candidate in candidates {
            if let Some(value) = numeric_value(candidate, prec).filter(is_finite) {
                close.push((distance(&value, &target), candidate));
            }
        }
        close.sort_by(|u, v| u.0.partial_cmp(&v.0).unwrap_or(Order::Equal));
        // the nearest candidate, near, and every other value far beside it (a
        // candidate at the distance of the nearest is the same number)
        let (best, chosen) = close.first()?;
        if *best > tenth(8, prec) * &scale {
            return None;
        }
        let same: Real = best + tenth(40, prec) * &scale;
        let far: Real = ten(4, prec) * best;
        if close[1..].iter().any(|(d, _)| *d > same && *d <= far) {
            return None;
        }
        Some((*chosen).clone())
    }
}

/// The real part of `centre` moved by `step` to the `side`.
fn beside(centre: &Complex, side: i32, step: &Real, prec: usize) -> Real {
    let re: Real = parts(centre).0.with_precision(prec + 20).value();
    if side > 0 {
        re + step
    } else {
        re - step
    }
}

/// The function (or power) of `e` applied to `argument` in place of its
/// argument depending on `x`, evaluated (`_applied`).
fn applied(e: &Basic, argument: &Basic) -> R {
    if e.is_pow() {
        return p2(argument, &e.args()[1]);
    }
    match function_of(e) {
        Some(Function::PolyLog) => crate::functions::special::zeta_functions::polylog(&e.args()[0], argument),
        Some(f) => apply(f, argument),
        None => Err(PolyError::Type(format!("a function is expected, got {}", e))),
    }
}

/// The cut argument of the function of `e` at `argument` (`_cut_arguments_of`).
fn cut_argument_of(e: &Basic, argument: &Basic) -> OptR {
    if e.is_pow() {
        return Ok(Some(argument.clone()));
    }
    match function_of(e) {
        Some(Function::PolyLog) => s2(&one(), argument).map(Some),
        Some(f) => cut_rule(f, argument),
        None => Ok(None),
    }
}

/// `lim F(x)` as `x` tends to `point` from above (`side = 1`) or from below
/// (`side = -1`), node by node ([`SideLimit`]): an exact number, `oo`, `-oo`
/// or `zoo` for an infinite limit, `None` when it is not found. The side of a
/// branch cut is told by the value of the node next to the point among exact
/// candidates (`side_limit`).
pub fn side_limit(big_f: &Basic, x: &Basic, point: &Basic, side: i32, assumptions: &[Basic]) -> OptR {
    SideLimit::new(x, point, side, assumptions).limit(big_f)
}

// ---------------------------------------------------------------------------
// Numerical checks

/// Whether every node of `e` which contains `x` is a sum, a product, a power
/// or a function (the nodes for which `_compiled` has a rule; not a
/// `Piecewise`, a `Hyper` or an integral).
fn has_rules(e: &Basic, x: &Basic) -> bool {
    e == x
        || !e.has(x)
        || ((e.is_add() || e.is_mul() || e.is_pow() || function_of(e).is_some())
            && e.args().iter().all(|a| has_rules(a, x)))
}

/// `e` at `x = z` at `prec` bits by the numerical rules of the nodes; `None`
/// for a node without one or where it has no value (`_compiled(e, x)(z)`).
fn compiled_at(e: &Basic, x: &Basic, z: Complex, prec: usize) -> Option<Complex> {
    if !has_rules(e, x) {
        return None;
    }
    crate::integrals::evalf::value_at(e, x, z, prec)
}

/// Whether `F` near `point` on the `side` (`1` above, `-1` below) tends to
/// `value`: its distance to it at two steps (`10**-12` and `10**-24`, or
/// `10**12` and `10**24` far out on an infinite range) is small and does not
/// grow (`_limit_agrees`).
fn limit_agrees(big_f: &Basic, x: &Basic, point: &Basic, side: i32, value: &Basic) -> bool {
    let prec: usize = dps_to_prec(DIGITS);
    let Some(target) = numeric_value(value, prec).filter(is_finite) else {
        return false;
    };
    let distances_at = |nodes: Vec<Real>| -> Option<Vec<Real>> {
        nodes
            .into_iter()
            .map(|t| {
                let found: Complex = compiled_at(big_f, x, complex_real(t, prec), prec).filter(is_finite)?;
                Some(distance(&found, &target))
            })
            .collect()
    };
    let found: Option<Vec<Real>> = if is_end_at_infinity(point) {
        // mpmath's exponents are unbounded, those of dashu are machine words, and a sum of exponentials of the same size
        // has no value far out (`evalf::EXPONENT_BITS`): the limit of sin(z)*exp(I*pi*z)/(pi**2*exp(z) - 2*exp(z)) at oo
        // is checked at 10**16 instead of 10**24
        [24, 16].iter().find_map(|far| {
            let nodes: [Real; 2] = [ten(12, prec), ten(*far, prec)];
            distances_at(nodes.into_iter().map(|t| if *point == oo() { t } else { -t }).collect())
        })
    } else {
        let Some(centre) = numeric_value(point, prec) else {
            return false;
        };
        distances_at(
            [12, 24]
                .iter()
                .map(|k| beside(&centre, side, &tenth(*k, prec), prec))
                .collect(),
        )
    };
    let Some(distances) = found else {
        return false;
    };
    let scale: Real = scale_of(&target, prec);
    distances[1] <= tenth(6, prec) * scale && distances[1] <= &distances[0] + margin()
}

/// Whether `value` agrees with mpmath's quadrature of `f` over the pieces
/// between the `bounds`: `None` when the quadrature is not accurate enough to
/// tell (`_quadrature_agrees`).
pub(crate) fn quadrature_agrees(f: &Basic, x: &Basic, bounds: &[Basic], value: &Basic) -> Option<bool> {
    let prec: usize = dps_to_prec(30);
    if !has_rules(f, x) {
        return None;
    }
    let mut nodes: Vec<Point> = Vec::new();
    for bound in bounds {
        nodes.push(if *bound == oo() {
            Point::PosInf
        } else if *bound == neg_oo() {
            Point::NegInf
        } else {
            Point::Finite(parts(&numeric_value(bound, prec)?).0.with_precision(prec).value())
        });
    }
    let expected: Complex = numeric_value(value, prec).filter(is_finite)?;
    // (mpmath's quad evaluates the integrand at 20 bits more)
    let wp: usize = prec + 20;
    let mut h = |t: &Real| -> Option<Value> {
        crate::timeout::check_infallible();
        compiled_at(f, x, complex_real(t.clone(), wp), wp)
            .filter(is_finite)
            .map(|v| parts(&v))
    };
    let ((re, im), error) = quad_to_degree(&mut h, &nodes, prec, Rule::TanhSinh, Some(8))?;
    let total: Complex = complex(re, im);
    let scale: Real = scale_of(&total, prec);
    if !is_finite(&total) || error > tenth(12, prec) * &scale {
        return None;
    }
    Some(distance(&total, &expected) <= tenth(10, prec) * &scale)
}

// ---------------------------------------------------------------------------
// The integral

/// Whether the integrand `f` without parameters has values which are not real
/// on the finite real range `(a, b)`: `I` in `f`, or a value with an imaginary
/// part at one of three inner points (`acoth(x)` on `(0, 1)`). `false` for an
/// infinite range without `I`, and when the values are not found; a test for
/// [`continuous_definite_integral`] to be tried first (`complex_valued`).
pub fn complex_valued(f: &Basic, x: &Basic, a: &Basic, b: &Basic) -> PolyResult<bool> {
    if other_symbols(f, x) || !is_number(a) || !is_number(b) {
        return Ok(false);
    }
    if has_imaginary_unit(f) {
        return Ok(true);
    }
    if is_end_at_infinity(a) || is_end_at_infinity(b) {
        return Ok(false);
    }
    for (p, q) in [(2371, 10000), (1, 2), (7713, 10000)] {
        let t: Basic = Basic::from_rational(rat_from_parts(Int::from(p), Int::from(q)));
        let sample: Basic = a2(a, &m2(&s2(b, a)?, &t)?)?;
        if let Some(value) = number(&put(f, x, &sample)) {
            if abs_real(&parts(&value).1) > margin() * scale_of(&value, dps_to_prec(DIGITS)) {
                return Ok(true);
            }
        }
    }
    Ok(false)
}

/// `Integral(f, (x, a, b))` over a real range for an integrand without
/// parameters (complex coefficients allowed), from an antiderivative made
/// continuous along the range: the range is cut at the [`cut_points`] of the
/// antiderivative and the one-sided limits ([`side_limit`]) at the ends of the
/// pieces are added (Jeffrey's rectification, see the module documentation).
/// The `antiderivative` is computed by
/// [`crate::integrals::antiderivative::antiderivative`] unless given; when
/// there is none for a sum, the terms are integrated one by one. The value is
/// expanded or simplified when that makes it smaller.
///
/// `None` when there is no antiderivative, a point or a limit is not found, a
/// limit is infinite (the integral diverges: the divergence is not claimed
/// here, [`crate::integrals::divergence`] proves it), or, with the numerical
/// checks on, a limit or the value disagrees with the numbers (each limit with
/// the antiderivative next to its point, the value with mpmath's quadrature
/// over the pieces) (`continuous_definite_integral`).
pub fn continuous_definite_integral(
    f: &Basic,
    x: &Basic,
    a: &Basic,
    b: &Basic,
    antiderivative: Option<&Basic>,
    assumptions: &[Basic],
) -> OptR {
    if other_symbols(f, x) || !is_number(a) || !is_number(b) {
        return Ok(None);
    }
    if [a, b].iter().any(|end| !is_end_at_infinity(end) && !real_number(end)) {
        return Ok(None);
    }
    match order(a, b)? {
        None => return Ok(None),
        Some(Order::Equal) => return Ok(Some(zero())),
        Some(Order::Less) => {
            let reversed: Option<Basic> = continuous_definite_integral(f, x, b, a, antiderivative, assumptions)?;
            return reversed.map(|v| ng(&v)).transpose();
        }
        Some(Order::Greater) => {}
    }
    if attempt(budget(20.0), || has_a_pole(f, x, a, b, assumptions))? == Some(true) {
        // divergent: refused at once, before the antiderivative
        return Ok(None);
    }
    if antiderivative.is_none() {
        if let Some(pieces) = without_absolute_values(f, x, a, b)? {
            // |u| of a real polynomial u written u or -u between its zeros
            // (log(Abs(z - 1)) + 1/sqrt(z**2 + I*z - 1) over (-1, 1))
            let mut total: Basic = zero();
            for (g, lower, upper) in &pieces {
                let Some(part) = continuous_definite_integral(g, x, lower, upper, None, assumptions)? else {
                    return Ok(None);
                };
                total = a2(&total, &part)?;
            }
            return tidied(&total).map(Some);
        }
    }
    let mut found: Option<Basic> = integral(f, x, a, b, antiderivative, assumptions)?;
    if found.is_none() && antiderivative.is_none() && f.is_add() {
        // the terms one by one: an antiderivative of each, where the sum had
        // none (sqrt(z**2 - I*z - 2) + cos(z - 1))
        let mut total: Basic = zero();
        for term in f.args() {
            let Some(part) = integral(term, x, a, b, None, assumptions)? else {
                return Ok(None);
            };
            total = a2(&total, &part)?;
        }
        found = Some(total);
    }
    found.map(|v| tidied(&v)).transpose()
}

/// An integrand with its range.
type Piece = (Basic, Basic, Basic);

/// The pieces of `(a, b)` between the zeros of the arguments of the absolute
/// values in `f`, real polynomials in `x`, with `f` written on each piece
/// without them (`|u| = u` or `-u` by the sign of `u` inside the piece, where
/// it has no zero); `None` when `f` has no such absolute value, or another one
/// (`_without_absolute_values`).
fn without_absolute_values(f: &Basic, x: &Basic, a: &Basic, b: &Basic) -> PolyResult<Option<Vec<Piece>>> {
    let nodes: Vec<Basic> = f.atoms(Some(&|n: &Basic| n.is_function(Function::Abs) && n.has(x)));
    if nodes.is_empty() {
        return Ok(None);
    }
    let gen: &[Basic] = std::slice::from_ref(x);
    let mut zeros: Vec<Basic> = Vec::new();
    for node in &nodes {
        let u: &Basic = &node.args()[0];
        let polynomial: bool =
            crate::core::expr::polynomial_like(u, gen, crate::core::expr::PolynomialKind::Polynomial) == Some(true);
        if other_symbols(u, x) || !u.free_symbols().contains(x) || has_imaginary_unit(u) || !polynomial {
            return Ok(None);
        }
        let Some(found) = real_roots_inside(u, x, a, b)? else {
            return Ok(None);
        };
        note(&mut zeros, found);
    }
    let Some(between) = sorted_points(&zeros)? else {
        return Ok(None);
    };
    let bounds: Vec<Basic> = with_ends(a, &between, b);
    let mut pieces: Vec<Piece> = Vec::new();
    for w in bounds.windows(2) {
        let (lower, upper) = (&w[0], &w[1]);
        let sample: Basic = if *lower == neg_oo() {
            s2(upper, &one())?
        } else if *upper == oo() {
            a2(lower, &one())?
        } else {
            d2(&a2(lower, upper)?, &int(2))?
        };
        let mut rule: HashMap<Basic, Basic> = HashMap::new();
        for node in &nodes {
            let u: &Basic = &node.args()[0];
            let Some(value) = number(&put(u, x, &sample)) else {
                return Ok(None);
            };
            let re: Real = parts(&value).0;
            if abs_real(&re) < margin() {
                return Ok(None);
            }
            rule.insert(node.clone(), if re > Real::ZERO { u.clone() } else { ng(u)? });
        }
        pieces.push((f.xreplace(&rule), lower.clone(), upper.clone()));
    }
    Ok(Some(pieces))
}

fn with_ends(a: &Basic, points: &[Basic], b: &Basic) -> Vec<Basic> {
    let mut bounds: Vec<Basic> = vec![a.clone()];
    bounds.extend(points.iter().cloned());
    bounds.push(b.clone());
    bounds
}

/// Whether `f` has a pole of order one at a finite point `c` of `[a, b]`: `(x -
/// c)*f` with a finite nonzero limit from a side of `c` inside the range (the
/// real or the imaginary part of `f` is then of one sign and of the order of
/// `1/(x - c)` there, and the integral diverges). The candidates are the
/// [`cut_points`] of `f` and the finite ends (`_has_a_pole`).
fn has_a_pole(f: &Basic, x: &Basic, a: &Basic, b: &Basic, assumptions: &[Basic]) -> PolyResult<bool> {
    let Some(mut points) = cut_points(f, x, a, b)? else {
        return Ok(false);
    };
    points.push(a.clone());
    points.push(b.clone());
    for c in &points {
        if is_end_at_infinity(c) {
            continue;
        }
        for side in [-1, 1] {
            if (c == a && side < 0) || (c == b && side > 0) {
                continue;
            }
            let shifted: Basic = m2(&s2(x, c)?, f)?;
            let Some(value) = side_limit(&shifted, x, c, side, assumptions)? else {
                continue;
            };
            if infinite(&value) || has_nan(&value) {
                continue;
            }
            if number(&value).is_some_and(|v| size(&v) > margin()) {
                return Ok(true);
            }
        }
    }
    Ok(false)
}

/// The sign of `b - a` for real ends, `Greater` when `b > a` (`None` when
/// undecided) (`_order`).
fn order(a: &Basic, b: &Basic) -> PolyResult<Option<Order>> {
    if a == b {
        return Ok(Some(Order::Equal));
    }
    if *a == neg_oo() || *b == oo() {
        return Ok(Some(Order::Greater));
    }
    if *a == oo() || *b == neg_oo() {
        return Ok(Some(Order::Less));
    }
    let (Some(lower), Some(upper)) = (number(a), number(b)) else {
        return Ok(None);
    };
    let difference: Real = parts(&upper).0 - parts(&lower).0;
    if abs_real(&difference) < margin() {
        return Ok(proved_zero(&s2(b, a)?).then_some(Order::Equal));
    }
    Ok(Some(if difference > Real::ZERO {
        Order::Greater
    } else {
        Order::Less
    }))
}

/// [`continuous_definite_integral`] over `a < b`, without the terms one by one
/// and the tidying (`_integral`).
fn integral(f: &Basic, x: &Basic, a: &Basic, b: &Basic, known: Option<&Basic>, assumptions: &[Basic]) -> OptR {
    if !f.has(x) {
        if is_end_at_infinity(a) || is_end_at_infinity(b) {
            return Ok(None);
        }
        return m2(f, &s2(b, a)?).map(Some);
    }
    let big_f: Option<Basic> = match known {
        Some(given) => Some(given.clone()),
        None => antiderivative(f, x, assumptions, true)?,
    };
    let Some(big_f) = big_f.filter(|g| !other_symbols(g, x)) else {
        return Ok(None);
    };
    let Some(points) = cut_points(&big_f, x, a, b)? else {
        return Ok(None);
    };
    let bounds: Vec<Basic> = with_ends(a, &points, b);
    let checks: bool = numerical_checks();
    if checks && !has_rules(&big_f, x) {
        return Ok(None);
    }
    let mut total: Basic = zero();
    for w in bounds.windows(2) {
        let (lower, upper) = (&w[0], &w[1]);
        for (point, side, sign) in [(upper, -1, 1), (lower, 1, -1)] {
            let Some(value) = side_limit(&big_f, x, point, side, assumptions)? else {
                return Ok(None);
            };
            if infinite(&value) || has_nan(&value) {
                return Ok(None);
            }
            if checks && !limit_agrees(&big_f, x, point, side, &value) {
                return Ok(None);
            }
            total = a2(&total, &m2(&int(sign), &value)?)?;
        }
    }
    if checks {
        // (the jumps of the integrand, nodes of the quadrature)
        let more: Option<Vec<Basic>> = attempt(budget(10.0), || cut_points(f, x, a, b))?.flatten();
        let nodes: Vec<Basic> = match more {
            None => bounds,
            Some(more) => {
                let mut all: Vec<Basic> = points.clone();
                note(&mut all, more);
                let sorted: Option<Vec<Basic>> = sorted_points(&all)?.filter(|s| !s.is_empty());
                with_ends(a, &sorted.unwrap_or(points), b)
            }
        };
        if quadrature_agrees(f, x, &nodes, &total) != Some(true) {
            return Ok(None);
        }
    }
    Ok(Some(total))
}

/// An antiderivative of `f` by
/// [`crate::integrals::antiderivative::antiderivative`]; by the exact methods
/// of [`crate::integrals::indefinite`] when its first step, the table of
/// quadratic radicals, refuses a complex radicand by an exception
/// (`NonRealComparison` on `1/sqrt(z**2 - I)`, whose antiderivative `log(2*z +
/// 2*sqrt(z**2 - I))` the rules have), under an eighth of the time limit; with
/// `parts_too`, by parts ([`by_parts`]) when there is none
/// (`_antiderivative`).
fn antiderivative(f: &Basic, x: &Basic, assumptions: &[Basic], parts_too: bool) -> OptR {
    use crate::integrals::antiderivative as ad;
    let found: Option<Basic> = match ad::antiderivative(f, x, assumptions, false) {
        Err(error) if crate::error::is_non_real_comparison(&error) => attempt(budget(8.0), || {
            crate::integrals::indefinite::verified_antiderivative(f, x, assumptions, Some(&ad::METHODS))
        })?
        .flatten()
        .map(|(value, _)| value),
        found => found?,
    };
    match found {
        None if parts_too => by_parts(f, x, assumptions),
        found => Ok(found),
    }
}

/// Whether a function of `e` depends on `x`.
fn has_function_of(e: &Basic, x: &Basic) -> bool {
    has_any(e, &|n| function_of(n).is_some() && n.has(x))
}

/// An antiderivative of `L*A` for an inverse function or a logarithm `L` of an
/// algebraic argument and an algebraic `A`, by parts: `L*W - Integral(W*L')`
/// with `W` an antiderivative of `A` (both antiderivatives verified by
/// [`antiderivative`], so the result is right by construction).
/// `acoth(1/sqrt(z**2 - z + 1))` and `atan(z)/(z*sqrt(z*(z + 1)))` have one so,
/// where the methods of [`crate::integrals::indefinite`] find none
/// (`_by_parts`).
fn by_parts(f: &Basic, x: &Basic, assumptions: &[Basic]) -> OptR {
    let factors: Vec<Basic> = crate::core::expr::factors_of(f);
    let mut inverse = factors.iter().filter(|g| is_fn(g, &LOGARITHMIC) && g.has(x));
    let (Some(l), None) = (inverse.next(), inverse.next()) else {
        return Ok(None);
    };
    let algebraic: Basic = d2(f, l)?;
    if algebraic.has(l) || has_function_of(&algebraic, x) || has_function_of(&l.args()[0], x) {
        return Ok(None);
    }
    let Some(w) = antiderivative(&algebraic, x, assumptions, false)?.filter(|w| !w.has(l)) else {
        return Ok(None);
    };
    let slope: Basic = crate::core::function::diff(l, &[(x.clone(), 1)])?;
    let Some(g) = antiderivative(&together(&m2(&w, &slope)?)?, x, assumptions, false)? else {
        return Ok(None);
    };
    s2(&m2(l, &w)?, &g).map(Some)
}

/// `value` expanded when that makes it smaller, then simplified when that
/// halves it at least (`log(-1 + sqrt(2)) + log(1 + sqrt(2))` is `0`; a sum of
/// logarithms is not turned into the logarithm of a quotient of powers), each
/// under a twentieth of the time limit; the numbers of the forms compared when
/// the numerical checks are on (`_tidied`).
fn tidied(value: &Basic) -> R {
    let simplify = |e: &Basic| crate::simplify::simplify::simplify(e, &crate::simplify::simplify::Options::default());
    let rules: [(&dyn Fn(&Basic) -> R, f64); 2] = [(&expand, 1.0), (&simplify, 0.5)];
    let checks: bool = numerical_checks();
    let reference: Option<Complex> = if checks { number(value) } else { None };
    let mut best: Basic = value.clone();
    for (compute, ratio) in rules {
        let length: i64 = ops(&best)?;
        let Some(form) = attempt(budget(20.0), || compute(&best))? else {
            continue;
        };
        if has_nan(&form) || infinite(&form) {
            continue;
        }
        let shorter: i64 = ops(&form)?;
        if shorter as f64 > ratio * length as f64 || shorter == length {
            continue;
        }
        if checks {
            let (Some(expected), Some(found)) = (&reference, number(&form)) else {
                continue;
            };
            if distance(&found, expected) > margin() * scale_of(expected, dps_to_prec(DIGITS)) {
                continue;
            }
        }
        best = form;
    }
    Ok(best)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::symbol::Symbol;

    fn z() -> Basic {
        Symbol::new("z", &[]).0
    }

    /// `sqrt(I*z - 1)`.
    fn radical() -> Basic {
        let inner: Basic = s2(&m2(&imaginary_unit(), &z()).unwrap(), &one()).unwrap();
        p2(&inner, &Basic::half()).unwrap()
    }

    #[test]
    fn the_cut_of_a_radical_is_found() {
        assert_eq!(
            cut_points(&radical(), &z(), &int(-1), &one()).unwrap(),
            Some(vec![zero()])
        );
        assert_eq!(cut_points(&radical(), &z(), &one(), &int(2)).unwrap(), Some(Vec::new()));
    }

    #[test]
    fn the_sides_of_a_cut_are_told_apart() {
        let i: Basic = imaginary_unit();
        assert_eq!(side_limit(&radical(), &z(), &zero(), 1, &[]).unwrap(), Some(i.clone()));
        assert_eq!(
            side_limit(&radical(), &z(), &zero(), -1, &[]).unwrap(),
            Some(ng(&i).unwrap())
        );
    }

    #[test]
    fn points_are_sorted_and_distinct() {
        let points: [Basic; 3] = [one(), int(-3), Basic::half()];
        assert_eq!(
            sorted_points(&points).unwrap(),
            Some(vec![int(-3), Basic::half(), one()])
        );
    }
}
