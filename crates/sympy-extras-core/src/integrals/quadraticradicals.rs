//! Definite integrals with the square root of a quadratic, in real forms:
//! port of `sympy_extras/integrals/quadraticradicals.py`.
//!
//! `R(x)*Q(x)**(n/2)` over a range, for a rational function `R` and a
//! polynomial `Q` of degree one or two, or the product of such half-integer
//! powers of polynomials whose product has a degree of at most two, is
//! evaluated directly between the ends. The range is cut at the real zeros
//! of the radicands. On a piece each radicand `u` keeps its sign, and its
//! principal half power `u**(n/2)` is `Abs(u)**(n/2)`, times `I**n` where
//! `u < 0`, so that the integrand is a constant power of `I` times
//! `R1(x)/sqrt(Q)` with `Q > 0` on the piece. The partial fractions of `R1`
//! are reduced to first powers (Gradshteyn–Ryzhik 2.263, 2.264, 2.268), and
//! the integrals which are left are, for `Q = A*x**2 + B*x + C` and a pole
//! `s` outside the range (2.261, 2.266), `W = Q(s)`,
//!
//! - `1/sqrt(Q)`: `log|2*sqrt(A*Q) + Q'|/sqrt(A)` for `A > 0`,
//!   `-asin(Q'/sqrt(B**2 - 4*A*C))/sqrt(-A)` for `A < 0`;
//! - `1/((x - s)*sqrt(Q))`: `-log|(2*W + Q'(s)*(x - s) + 2*sqrt(W*Q))/(x -
//!   s)|/sqrt(W)` for `W > 0`, `atan((2*W + Q'(s)*(x - s))/(2*sqrt(-W*Q)))/
//!   sqrt(-W)` for `W < 0`;
//! - a pair of simple complex poles `p +- I*q`, by the two linear
//!   polynomials `xi`, `eta` whose squares are in the pencil of `Q` and
//!   `(x - p)**2 + q**2`: `atan(eta/sqrt(Q))` and `log|sqrt(Q) + xi|`.
//!
//! A multiple pair, `(b*y + c)/(D**k*sqrt(Q))`, is first reduced to a
//! simple one by the derivatives of `(g*y + h)*sqrt(Q)/D**j`, `j < k`: with
//! `m = q**2`, the reduction has rational coefficients in the coefficients
//! of `Q` and `D`, and holds for a pair of real poles (`m < 0`) too, which
//! it treats without their square roots.
//!
//! Every term is continuous on a piece, and its form does not change with
//! the parameters while the signs on which it depends do not: they are read
//! at a sample of the parameters.

use std::cell::RefCell;
use std::collections::HashMap;

use super::dilogarithms::{is_infinite, is_polynomial_in_all, is_zero, normal_form, undecided, Number, RangeValues};
use super::expression::{ex, E};
use super::logarithmic::{
    atan, cancel, expand, has_infinities, int, is_fn, is_rational_function, mul_args, partial_fraction_terms,
    polynomial_in, rational, rational_antiderivative, soft, subs, Sample,
};
use crate::core::basic::{Basic, Function, Head};
use crate::core::expr::{as_independent, as_numer_denom, PolynomialKind};
use crate::core::symbol::Dummy;
use crate::error::PolyResult;
use crate::functions::elementary::inverse::asin;
use crate::numbers::{denom, numer, Int, Rat};
use crate::polys::polytools::{factor_list, Poly};

type R = PolyResult<Basic>;
type OptR = PolyResult<Option<Basic>>;

/// The powers of a pole and of the variable beyond which the reduction is
/// not written.
const MAX_POWER: i64 = 8;

fn sqrt(e: impl Into<E>) -> E {
    ex(e).pow(Basic::half())
}

/// `e.is_rational_function()` in all its symbols.
fn is_rational_in_all(e: &Basic) -> bool {
    is_polynomial_in_all(e, PolynomialKind::Rational)
}

fn normal(e: E) -> R {
    normal_form(&e.get()?)
}

/// `normal_form(expand(e))`.
fn expanded(e: E) -> R {
    normal_form(&expand(&e.get()?)?)
}

fn is_oo(y: &Basic) -> bool {
    matches!(y.head(), Head::Infinity)
}

/// `sign*pi/2`.
fn right_angle(sign: i32) -> E {
    ex(i64::from(sign)) * Basic::pi() / 2
}

/// `A*x**2 + B*x + C`, positive on the piece (`_Quadratic`).
struct Quadratic {
    expression: Basic,
    a: Basic,
    b: Basic,
    c: Basic,
    at: RefCell<HashMap<Basic, Basic>>,
    slopes: RefCell<HashMap<Basic, Basic>>,
}

impl Quadratic {
    fn new(q: &Poly) -> PolyResult<Quadratic> {
        Ok(Quadratic {
            expression: q.as_expr()?,
            a: q.nth(&[2])?,
            b: q.nth(&[1])?,
            c: q.nth(&[0])?,
            at: RefCell::new(HashMap::new()),
            slopes: RefCell::new(HashMap::new()),
        })
    }

    fn at(&self, s: &Basic) -> R {
        if let Some(known) = self.at.borrow().get(s) {
            return Ok(known.clone());
        }
        let value: Basic = expanded(ex(&self.a) * ex(s).pow(2) + ex(&self.b) * s + &self.c)?;
        self.at.borrow_mut().insert(s.clone(), value.clone());
        Ok(value)
    }

    fn slope(&self, s: &Basic) -> R {
        if let Some(known) = self.slopes.borrow().get(s) {
            return Ok(known.clone());
        }
        let value: Basic = expanded(ex(2) * &self.a * s + &self.b)?;
        self.slopes.borrow_mut().insert(s.clone(), value.clone());
        Ok(value)
    }
}

/// The integral of `R1(x)/sqrt(Q)` between two points of the range, `Q > 0`
/// between them (`_Piece`).
struct Piece<'a> {
    values: RangeValues<'a>,
    q: Quadratic,
    /// The roots and the integrals of the first powers by the symbols which
    /// stand for them in the reduction, whose result is linear in each of
    /// them, each as a weight and the function it multiplies (the weights
    /// algebraic, so that the coefficients of the symbols are rational
    /// functions of the parameters).
    named: RefCell<Vec<Named>>,
    /// The roots at the ends, and the integrals of the powers by their
    /// exponents: the reductions ask for them many times.
    roots: RefCell<HashMap<Basic, Basic>>,
    powers: RefCell<HashMap<i64, Basic>>,
    over_powers: RefCell<HashMap<(Basic, i64), Basic>>,
    poles: RefCell<HashMap<Basic, Basic>>,
}

/// A symbol, and the weight and the function whose product it stands for.
struct Named {
    symbol: Basic,
    weight: Basic,
    function: Basic,
}

impl Piece<'_> {
    fn lower(&self) -> &Basic {
        self.values.lower
    }

    fn upper(&self) -> &Basic {
        self.values.upper
    }

    fn is_linear(&self) -> PolyResult<bool> {
        is_zero(&self.q.a)
    }

    fn is_unbounded(&self) -> bool {
        is_infinite(self.lower()) || is_infinite(self.upper())
    }

    fn log_abs(&self, e: E) -> R {
        self.values.log_abs(&e.get()?)
    }

    /// The symbol which stands for `e`.
    fn name(&self, e: E) -> R {
        self.weighted(&e.get()?, &Basic::one())
    }

    /// The symbol which stands for `weight*e` (`_name` with a weight).
    fn weighted(&self, e: &Basic, weight: &Basic) -> R {
        if e.is_number_node() && e.as_rational().is_some() && (*weight == Basic::one() || *e == Basic::zero()) {
            return Ok(e.clone());
        }
        let mut named = self.named.borrow_mut();
        if let Some(known) = named.iter().find(|n| n.weight == *weight && n.function == *e) {
            return Ok(known.symbol.clone());
        }
        let symbol: Basic = Dummy::new(&format!("e{}", named.len()), &[]).0;
        named.push(Named {
            symbol: symbol.clone(),
            weight: weight.clone(),
            function: e.clone(),
        });
        Ok(symbol)
    }

    /// `total` with one coefficient for each root and integral.
    fn collected(&self, total: &Basic) -> R {
        let mut rest: Basic = expand(total)?;
        let mut coefficients: Vec<(Basic, Basic)> = Vec::new();
        let named = self.named.borrow();
        for n in named.iter() {
            let coefficient: Basic = crate::core::expr::coeff(&rest, &n.symbol)?;
            let part: Basic = expand(&(ex(&coefficient) * &n.symbol).get()?)?;
            rest = (ex(&rest) - &part).get()?;
            let weighted: E = ex(normal_form(&coefficient)) * &n.weight;
            match coefficients.iter_mut().find(|(e, _)| *e == n.function) {
                Some((_, c)) => *c = (ex(&*c) + weighted).get()?,
                None => coefficients.push((n.function.clone(), (ex(0) + weighted).get()?)),
            }
        }
        rest = expand(&rest)?;
        if named.iter().any(|n| rest.has(&n.symbol)) {
            return Err(undecided());
        }
        let mut found: E = ex(0);
        for (e, coefficient) in &coefficients {
            found = found + ex(coefficient) * e;
        }
        (found + normal_form(&rest)).get()
    }

    /// `sqrt(Q(y))` at an end of the piece.
    fn root(&self, y: &Basic) -> R {
        if let Some(known) = self.roots.borrow().get(y) {
            return Ok(known.clone());
        }
        let value: Basic = self.q.at(y)?;
        let root: Basic = if is_zero(&value)? {
            Basic::zero()
        } else {
            sqrt(&value).get()?
        };
        self.roots.borrow_mut().insert(y.clone(), root.clone());
        Ok(root)
    }

    /// `sqrt(Q)/(y - s)**k`, `k >= 1`.
    fn algebraic(&self, y: &Basic, s: &Basic, k: i64) -> R {
        if is_infinite(y) {
            if k == 1 && !self.is_linear()? {
                return if is_oo(y) {
                    sqrt(&self.q.a).get()
                } else {
                    (-sqrt(&self.q.a)).get()
                };
            }
            // (a linear Q grows like the root of y)
            return Ok(Basic::zero());
        }
        let distance: Basic = (ex(y) - s).get()?;
        if is_zero(&distance)? {
            return Err(undecided());
        }
        (ex(self.name(ex(self.root(y)))) / ex(&distance).pow(k)).get()
    }

    /// The primitive of `1/((x - s)*sqrt(Q))` at `y`, `w = Q(s)` of the
    /// sign `sign`.
    fn over_distance(&self, y: &Basic, s: &Basic, w: &Basic, sign: i32) -> R {
        let slope: Basic = self.q.slope(s)?;
        let root: Basic = sqrt(if sign > 0 { ex(w) } else { -ex(w) }).get()?;
        if is_infinite(y) {
            let side: i64 = if is_oo(y) { 1 } else { -1 };
            if self.is_linear()? {
                // (Q'(s)*(x - s) over x - s, the root is of a lower order)
                if sign > 0 {
                    return (-ex(self.log_abs(ex(&slope))) / &root).get();
                }
                let turn: i64 = i64::from(self.values.sign(&slope)?);
                return (ex(turn) * Basic::pi() / (ex(2) * &root)).get();
            }
            let steep: Basic = sqrt(&self.q.a).get()?;
            if sign > 0 {
                return (-ex(self.log_abs(ex(&slope) + ex(side * 2) * &root * &steep)) / &root).get();
            }
            let tangent: Basic = (ex(side) * &slope / (ex(2) * &root * &steep)).get()?;
            return (ex(atan(&tangent)) / &root).get();
        }
        let at: Basic = self.root(y)?;
        let distance: Basic = (ex(y) - s).get()?;
        let top: Basic = expanded(ex(2) * w + ex(&slope) * &distance)?;
        if sign > 0 {
            let logarithm: E = ex(self.log_abs(ex(&top) + ex(2) * &root * &at));
            return (-(logarithm - self.log_abs(ex(&distance))) / &root).get();
        }
        if at == Basic::zero() {
            let turn: i64 = i64::from(self.values.sign(&top)?);
            return (ex(turn) * Basic::pi() / (ex(2) * &root)).get();
        }
        let tangent: Basic = (ex(&top) / (ex(2) * &root * &at)).get()?;
        (ex(atan(&tangent)) / &root).get()
    }

    /// The integral of `1/((x - s)**k*sqrt(Q))`.
    fn over_powers(&self, s: &Basic, k: i64) -> R {
        let key: (Basic, i64) = (s.clone(), k);
        if let Some(known) = self.over_powers.borrow().get(&key) {
            return Ok(known.clone());
        }
        let value: Basic = self.reduced_over_powers(s, k)?;
        self.over_powers.borrow_mut().insert(key, value.clone());
        Ok(value)
    }

    /// `weight` times the integral of `1/((x - s)*sqrt(Q))`, for `Q(s)` zero
    /// too.
    fn over_pole(&self, s: &Basic, weight: &Basic) -> R {
        let w: Basic = self.q.at(s)?;
        if is_zero(&w)? {
            return (ex(weight) * self.over_powers(s, 1)).get();
        }
        let known: Option<Basic> = self.poles.borrow().get(s).cloned();
        let value: Basic = match known {
            Some(value) => value,
            None => {
                let sign: i32 = self.values.sign(&w)?;
                let value: Basic = (ex(self.over_distance(self.upper(), s, &w, sign))
                    - self.over_distance(self.lower(), s, &w, sign))
                .get()?;
                self.poles.borrow_mut().insert(s.clone(), value.clone());
                value
            }
        };
        self.weighted(&value, weight)
    }

    fn reduced_over_powers(&self, s: &Basic, k: i64) -> R {
        if k == 0 {
            return self.powers(0);
        }
        let (w, slope) = (self.q.at(s)?, self.q.slope(s)?);
        if k > MAX_POWER {
            return Err(undecided());
        }
        let (lower, upper) = (self.lower(), self.upper());
        let between = |k: i64| -> E { -(ex(self.algebraic(upper, s, k)) - self.algebraic(lower, s, k)) };
        if is_zero(&w)? {
            // (the identity of the power k + 1, in which Q(s) is zero)
            if is_zero(&slope)? {
                return Err(undecided());
            }
            let mut total: E = between(k);
            if k > 1 {
                total = total - ex(k - 1) * &self.q.a * self.over_powers(s, k - 1);
            }
            return (total / (ex(rational(2 * k - 1, 2)) * &slope)).get();
        }
        if k == 1 {
            return self.over_pole(s, &Basic::one());
        }
        let mut total: E = between(k - 1);
        if !is_zero(&slope)? {
            total = total - ex(rational(2 * k - 3, 2)) * &slope * self.over_powers(s, k - 1);
        }
        if k > 2 && !self.is_linear()? {
            total = total - ex(k - 2) * &self.q.a * self.over_powers(s, k - 2);
        }
        (total / (ex(k - 1) * &w)).get()
    }

    /// The primitive of `1/sqrt(Q)` at `y`, for `A` not zero.
    fn primitive(&self, y: &Basic) -> R {
        let (a, slope) = (&self.q.a, self.q.slope(y)?);
        if self.values.sign(a)? > 0 {
            let argument: E = ex(2) * sqrt(a) * self.root(y) + &slope;
            return (ex(self.log_abs(argument)) / sqrt(a)).get();
        }
        let discriminant: Basic = normal(ex(&self.q.b).pow(2) - ex(4) * a * &self.q.c)?;
        if slope.preorder().iter().any(Basic::is_pow) && !is_rational_in_all(&slope) {
            // at an end with a root, whose square root of Q is rational:
            // with sin(u) = Q'(y)/sqrt(B**2 - 4*A*C) and cos(u) =
            // sqrt(-4*A*Q(y)/(B**2 - 4*A*C)), u = +-(pi/2 - asin(cos(u)))
            // (asin(sqrt(1 - x**2)) is pi/2 + asin(x) for x < 0, which is
            // integrated at once where the other took a minute)
            let square: Basic = normal(ex(-4) * a * self.q.at(y) / &discriminant)?;
            if let Some(cosine) = self.rational_root(&square)? {
                let side: i64 = -i64::from(self.values.sign(&slope)?);
                return (ex(side) * (right_angle(1) - asin(&cosine)) / sqrt(-ex(a))).get();
            }
        }
        let sine: Basic = (ex(&slope) / sqrt(&discriminant)).get()?;
        (-ex(asin(&sine)) / sqrt(-ex(a))).get()
    }

    /// The square root of `e >= 0` when it is a rational function of the
    /// parameters.
    fn rational_root(&self, e: &Basic) -> OptR {
        if e.free_symbols().is_empty() || !is_rational_in_all(e) {
            return Ok(None);
        }
        let (numerator, denominator) = as_numer_denom(e)?;
        let mut root: Basic = Basic::one();
        for (part, side) in [(numerator, 1i64), (denominator, -1)] {
            let mut symbols: Vec<Basic> = part.free_symbols().into_iter().collect();
            symbols.sort_by_key(crate::core::symbol::name_key);
            let (constant, factors) = if symbols.is_empty() {
                (part.clone(), Vec::new())
            } else {
                factor_list(&part, &symbols)?
            };
            let mut square: Basic = sqrt(&constant).get()?;
            if !square.is_number_node() || square.as_rational().is_none() {
                return Ok(None);
            }
            for (factor, k) in &factors {
                let Some(k) = k
                    .as_rational()
                    .filter(|_| k.is_integer_value())
                    .and_then(|k| i64::try_from(numer(k)).ok())
                    .filter(|k| k % 2 == 0)
                else {
                    return Ok(None);
                };
                square = (ex(&square) * ex(factor).pow(k / 2)).get()?;
            }
            root = (ex(&root) * ex(&square).pow(side)).get()?;
        }
        if self.values.sign(&root)? > 0 {
            return Ok(Some(root));
        }
        Ok(Some((-ex(&root)).get()?))
    }

    /// The integral of `x**n/sqrt(Q)` over a finite piece.
    fn powers(&self, n: i64) -> R {
        if let Some(known) = self.powers.borrow().get(&n) {
            return Ok(known.clone());
        }
        let value: Basic = self.reduced_powers(n)?;
        self.powers.borrow_mut().insert(n, value.clone());
        Ok(value)
    }

    fn reduced_powers(&self, n: i64) -> R {
        if self.is_unbounded() || n > MAX_POWER {
            return Err(undecided());
        }
        let (a, b, c) = (&self.q.a, &self.q.b, &self.q.c);
        if self.is_linear()? {
            // ((n + 1/2)*B*M(n) = x**n*sqrt(Q) - n*C*M(n - 1))
            let mut total: E = ex(self.monomial(n));
            if n > 0 {
                total = total - ex(n) * c * self.powers(n - 1);
            }
            return (total / (ex(rational(2 * n + 1, 2)) * b)).get();
        }
        if n == 0 {
            return self.name(ex(self.primitive(self.upper())) - self.primitive(self.lower()));
        }
        let mut total: E = ex(self.monomial(n - 1)) - ex(rational(2 * n - 1, 2)) * b * self.powers(n - 1);
        if n > 1 {
            total = total - ex(n - 1) * c * self.powers(n - 2);
        }
        (total / (ex(n) * a)).get()
    }

    fn monomial(&self, n: i64) -> R {
        let (lower, upper) = (self.lower(), self.upper());
        (ex(upper).pow(n) * self.name(ex(self.root(upper))) - ex(lower).pow(n) * self.name(ex(self.root(lower)))).get()
    }

    /// The integral of `(b*x + c)/Q**(k + 1/2)` for `Q` with no zero at the
    /// ends (Gradshteyn–Ryzhik 2.263).
    fn over_radicand(&self, k: i64, b: &Basic, c: &Basic) -> R {
        let (big_a, big_b, big_c) = (&self.q.a, &self.q.b, &self.q.c);
        let delta: Basic = normal(ex(4) * big_a * big_c - ex(big_b).pow(2))?;
        if is_zero(&delta)? || self.is_linear()? {
            return Err(undecided());
        }
        let (lower, upper) = (self.lower(), self.upper());
        let roots: E = ex(self.root_power(upper, k)) - self.root_power(lower, k);
        let mut total: E = -ex(b) / (ex(big_a) * (2 * k - 1)) * roots;
        let mut rest: Basic = normal(ex(c) - ex(b) * big_b / (ex(2) * big_a))?;
        for j in (1..=k).rev() {
            let values: E = ex(self.slope_over_root(upper, j)) - self.slope_over_root(lower, j);
            total = total + ex(2) * &rest * values / (ex(2 * j - 1) * &delta);
            rest = normal(ex(&rest) * 8 * big_a * (j - 1) / (ex(2 * j - 1) * &delta))?;
        }
        total.get()
    }

    /// `Q(y)**(1/2 - k)`.
    fn root_power(&self, y: &Basic, k: i64) -> R {
        if is_infinite(y) {
            return Ok(Basic::zero());
        }
        let root: Basic = self.root(y)?;
        if root == Basic::zero() {
            return Err(undecided());
        }
        (ex(self.name(ex(&root))) / ex(self.q.at(y)).pow(k)).get()
    }

    /// `Q'(y)*Q(y)**(1/2 - k)`.
    fn slope_over_root(&self, y: &Basic, k: i64) -> R {
        if is_infinite(y) {
            if k > 1 {
                return Ok(Basic::zero());
            }
            return (ex(if is_oo(y) { 2 } else { -2 }) * sqrt(&self.q.a)).get();
        }
        (ex(self.q.slope(y)) * self.root_power(y, k)).get()
    }

    /// The integral of `R1/sqrt(Q)`.
    fn integral(&self, r1: &Basic) -> R {
        let q: &Quadratic = &self.q;
        let x: &Basic = self.values.x;
        let linear: bool = self.is_linear()?;
        if !linear && is_zero(&normal(ex(&q.b).pow(2) - ex(4) * &q.a * &q.c)?)? {
            return self.over_square(r1);
        }
        let terms: Vec<(Basic, Basic, i64)> = partial_fraction_terms(r1, x)?.ok_or_else(undecided)?;
        let mut total: E = ex(0);
        for (numerator, big_d, k) in &terms {
            let k: i64 = *k;
            let p: Poly = polynomial_in(numerator, x)?.ok_or_else(undecided)?;
            if k == 0 {
                for (monomial, c) in p.terms()? {
                    total = total + ex(&c) * self.powers(i64::from(monomial[0]));
                }
                continue;
            }
            let d: Poly = polynomial_in(big_d, x)?.ok_or_else(undecided)?;
            let degree: i64 = d.degree(0)?;
            if p.degree(0)? >= degree {
                return Err(undecided());
            }
            if degree == 1 {
                let s: Basic = normal(-ex(d.nth(&[0])?) / d.nth(&[1])?)?;
                self.outside(&s)?;
                total = total + ex(numerator) / ex(d.nth(&[1])?).pow(k) * self.over_powers(&s, k);
                continue;
            }
            if degree == 2 && !linear {
                let ratio: Basic = normal(ex(d.nth(&[2])?) / &q.a)?;
                if ratio != Basic::zero() && is_zero(&expand(&(ex(big_d) - ex(&ratio) * &q.expression).get()?)?)? {
                    let value: E = ex(self.over_radicand(k, &p.nth(&[1])?, &p.nth(&[0])?));
                    total = total + value / ex(&ratio).pow(k);
                    continue;
                }
            }
            let (real, pair) = self.values.zeros(big_d)?;
            let lead: Basic = d.nth(&[2])?;
            let p_: Basic = normal(-ex(d.nth(&[1])?) / (ex(2) * &lead))?;
            let mut b: Basic = (ex(p.nth(&[1])?) / ex(&lead).pow(k)).get()?;
            let mut c: Basic = (ex(p.nth(&[0])?) / ex(&lead).pow(k)).get()?;
            if k > 1 {
                for s in &real {
                    self.outside(s)?;
                }
                let product: Basic = normal(ex(d.nth(&[0])?) / &lead)?;
                let reduced: Reduced = self.over_repeated(&p_, &product, k, &b, &c)?;
                total = total + &reduced.value;
                b = reduced.b;
                c = reduced.c;
                if is_zero(&b)? && is_zero(&c)? {
                    continue;
                }
            }
            if let Some((middle, height)) = pair {
                total = total + self.over_pair(&middle, &height, &b, &c);
                continue;
            }
            // ((B*s + C)/(+-2*h) = +-(B*p + C)/(2*h) + B/2 for s = p +- h)
            let (first, second) = (&real[0], &real[1]);
            let inverse: Basic = (ex(1) / (ex(second) - &p_)).get()?;
            let middle: Basic = normal(ex(&b) * &p_ + &c)?;
            for (s, side) in [(first, -1i64), (second, 1)] {
                self.outside(s)?;
                total = total
                    + ex(&b) / 2 * self.over_pole(s, &Basic::one())
                    + ex(side) * &middle / 2 * self.over_pole(s, &inverse);
            }
        }
        self.collected(&total.get()?)
    }

    /// The integral of `(b*x + c)/(D**k*sqrt(Q))` for `D = (x - p)**2 + m`
    /// with `product = p**2 + m` and no common zero with `Q`, as a value and
    /// the integral of `(B*x + C)/(D*sqrt(Q))`. `m` may have any sign but is
    /// not zero (`_over_repeated`).
    fn over_repeated(&self, p: &Basic, product: &Basic, k: i64, b: &Basic, c: &Basic) -> PolyResult<Reduced> {
        if k > MAX_POWER {
            return Err(undecided());
        }
        let (a, slope) = (&self.q.a, &self.q.slope(p)?);
        let m: &Basic = &normal(ex(product) - ex(p).pow(2))?;
        // Q = A*D + slope*y + w with y = x - p
        let w: &Basic = &normal(ex(self.q.at(p)) - ex(a) * m)?;
        let norm: Basic = normal(ex(w).pow(2) + ex(m) * ex(slope).pow(2))?;
        if is_zero(&norm)? || is_zero(m)? {
            return Err(undecided());
        }
        // the numerators over the powers 0, ..., k of D, as polynomials in y
        let top: usize = k as usize;
        let mut numerators: Vec<(Basic, Basic)> = vec![(Basic::zero(), Basic::zero()); top + 1];
        numerators[top] = (normal(ex(b))?, normal(ex(b) * p + c)?);
        let mut value: E = ex(0);
        for j in (2..=k).rev() {
            let at: usize = j as usize;
            let (e, f) = numerators[at].clone();
            if is_zero(&e)? && is_zero(&f)? {
                continue;
            }
            let g: &Basic = &normal((ex(&f) * w / m + ex(&e) * slope) / (ex(2 * (j - 1)) * &norm))?;
            let h: &Basic = &normal((ex(&f) * slope - ex(&e) * w) / (ex(2 * (j - 1)) * &norm))?;
            value = value + self.over_power(self.upper(), p, m, g, h, j - 1)
                - self.over_power(self.lower(), p, m, g, h, j - 1);
            let below: (Basic, Basic) = numerators[at - 1].clone();
            let first: E = ex(rational(4 * j - 7, 2)) * g * slope + ex(2 * j - 3) * h * a;
            let last: E = ex(2 * j - 3) * g * (ex(w) - ex(a) * m) + ex(rational(4 * j - 5, 2)) * h * slope;
            numerators[at - 1] = (normal(ex(&below.0) + first)?, normal(ex(&below.1) + last)?);
            if j > 2 {
                let second: Basic = numerators[at - 2].1.clone();
                numerators[at - 2].1 = normal(ex(&second) + ex(2 * (j - 2)) * g * a)?;
            }
        }
        let (b, c) = numerators[1].clone();
        let c: Basic = normal(ex(&c) - ex(&b) * p)?;
        Ok(Reduced {
            value: value.get()?,
            b,
            c,
        })
    }

    /// `(g*(x - p) + h)*sqrt(Q)/((x - p)**2 + m)**j` at `y`.
    #[allow(clippy::too_many_arguments)]
    fn over_power(&self, y: &Basic, p: &Basic, m: &Basic, g: &Basic, h: &Basic, j: i64) -> R {
        if is_infinite(y) {
            if j > 1 || self.is_linear()? {
                return Ok(Basic::zero());
            }
            let value: E = ex(g) * sqrt(&self.q.a);
            return if is_oo(y) { value.get() } else { (-value).get() };
        }
        let across: E = ex(y) - p;
        let big_d: Basic = expanded(across.clone().pow(2) + m)?;
        let line: Basic = normal(ex(g) * across + h)?;
        (ex(&line) / ex(&big_d).pow(j) * self.name(ex(self.root(y)))).get()
    }

    /// The integral of `R1/sqrt(Q)` for `Q = A*(x - r)**2`, with `sqrt(Q) =
    /// +-sqrt(A)*(x - r)` on the piece: a rational function (the bug: on the
    /// wall `a = 1` of `t*sqrt((a + t)*(t + 1))/(b + t)` the methods on the
    /// whole line took the place of this one, for seconds).
    fn over_square(&self, r1: &Basic) -> R {
        if self.is_unbounded() {
            return Err(undecided());
        }
        let x: &Basic = self.values.x;
        let r: Basic = normal(-ex(&self.q.b) / (ex(2) * &self.q.a))?;
        let g: Basic = cancel(&(ex(r1) / (ex(x) - &r)).get()?)?;
        for (factor, _) in factor_list(&as_numer_denom(&g)?.1, std::slice::from_ref(x))?.1 {
            if factor.has(x) {
                for zero in self.values.zeros(&factor)?.0 {
                    self.outside(&zero)?;
                }
            }
        }
        let primitive: Basic = rational_antiderivative(&g, x, true, self.values.sample)?.ok_or_else(undecided)?;
        let logarithms: Vec<Basic> = primitive.atoms(Some(&|node| is_fn(node, Function::Log) && node.has(x)));
        let at = |y: &Basic| -> R {
            let mut rule: Vec<(Basic, Basic)> = Vec::new();
            for node in &logarithms {
                rule.push((node.clone(), self.values.log_abs(&subs(&node.args()[0], x, y)?)?));
            }
            subs(&super::definite::xr(&primitive, &rule)?, x, y)
        };
        let (from, to) = (at(self.lower())?, at(self.upper())?);
        let side: i64 = if self.values.order(&r, self.lower())? <= 0 {
            1
        } else {
            -1
        };
        (ex(side) * (ex(&to) - &from) / sqrt(&self.q.a)).get()
    }

    /// The integral of `(b*x + c)/(((x - p)**2 + q**2)*sqrt(Q))` for `q >
    /// 0`.
    fn over_pair(&self, p: &Basic, q: &Basic, b: &Basic, c: &Basic) -> R {
        let slope: Basic = self.q.slope(p)?;
        let c: Basic = expanded(ex(b) * p + c)?;
        let square: Basic = normal(ex(q).pow(2))?;
        // Q(p + I*q) = w + I*q*slope, the square of alpha + I*beta
        let w: Basic = expanded(ex(self.q.at(p)) - ex(&self.q.a) * &square)?;
        let (r, alpha, beta): (Basic, Basic, Basic);
        if is_zero(&slope)? {
            let side: i32 = self.values.sign(&w)?;
            if side == 0 {
                return Err(undecided());
            }
            r = if side > 0 { w } else { (-ex(&w)).get()? };
            let root: Basic = sqrt(&r).get()?;
            (alpha, beta) = if side > 0 {
                (root, Basic::zero())
            } else {
                (Basic::zero(), root)
            };
        } else {
            // (the root whose real part, for w >= 0, or imaginary part is
            // positive: the other part by a division, with its sign, which
            // changes with that of the slope inside a cell)
            r = sqrt(expanded(ex(&w).pow(2) + ex(&square) * ex(&slope).pow(2))?).get()?;
            if self.values.number(&w)? >= Number::Finite(Rat::ZERO) {
                alpha = sqrt((ex(&r) + &w) / 2).get()?;
                beta = (ex(q) * &slope / (ex(2) * &alpha)).get()?;
            } else {
                beta = sqrt((ex(&r) - &w) / 2).get()?;
                alpha = (ex(q) * &slope / (ex(2) * &beta)).get()?;
            }
        }
        let (lower, upper) = (self.lower(), self.upper());
        let mut total: E = ex(0);
        let (b_zero, c_zero) = (is_zero(b)?, is_zero(&c)?);
        let (alpha_zero, beta_zero) = (is_zero(&alpha)?, is_zero(&beta)?);
        // (b*beta + c*alpha/q)/R and -(b*alpha - c*beta/q)/R
        let across: Basic = (ex(q) * &r).get()?;
        if !((b_zero || beta_zero) && (c_zero || alpha_zero)) {
            let steep: Basic = (ex(&alpha) / q).get()?;
            let angle: Basic =
                (ex(self.eta_angle(upper, p, &steep, &beta)) - self.eta_angle(lower, p, &steep, &beta)).get()?;
            total = total
                + ex(b) * self.weighted(&angle, &(ex(&beta) / &r).get()?)
                + ex(&c) * self.weighted(&angle, &(ex(&alpha) / &across).get()?);
        }
        if !((b_zero || alpha_zero) && (c_zero || beta_zero)) {
            let steep: Basic = (ex(&beta) / q).get()?;
            let modulus: Basic = (ex(self.xi_logarithm(upper, p, &square, &alpha, &steep))
                - self.xi_logarithm(lower, p, &square, &alpha, &steep))
            .get()?;
            total = total - ex(b) * self.weighted(&modulus, &(ex(&alpha) / &r).get()?)
                + ex(&c) * self.weighted(&modulus, &(ex(&beta) / &across).get()?);
        }
        total.get()
    }

    /// `atan(eta/sqrt(Q))` at `y`, `eta = slope*(x - p) - beta`.
    fn eta_angle(&self, y: &Basic, p: &Basic, slope: &Basic, beta: &Basic) -> R {
        if is_infinite(y) {
            let side: Basic = if is_oo(y) { slope.clone() } else { (-ex(slope)).get()? };
            if self.is_linear()? {
                return right_angle(self.values.sign(&side)?).get();
            }
            return atan(&(ex(&side) / sqrt(&self.q.a)).get()?);
        }
        let eta: Basic = normal(ex(slope) * (ex(y) - p) - beta)?;
        let at: Basic = self.root(y)?;
        if at == Basic::zero() {
            return right_angle(self.values.sign(&eta)?).get();
        }
        atan(&(ex(&eta) / &at).get()?)
    }

    /// `log(Abs(sqrt(Q) + xi)/sqrt(D))` at `y`, `xi = slope*(x - p) +
    /// alpha`.
    fn xi_logarithm(&self, y: &Basic, p: &Basic, square: &Basic, alpha: &Basic, slope: &Basic) -> R {
        if is_infinite(y) {
            let side: E = if is_oo(y) { ex(slope) } else { -ex(slope) };
            return self.log_abs(sqrt(&self.q.a) + side);
        }
        let across: Basic = (ex(y) - p).get()?;
        let big_d: Basic = expanded(ex(&across).pow(2) + square)?;
        let sum: E = ex(self.root(y)) + ex(slope) * &across + alpha;
        (ex(self.log_abs(sum)) - ex(self.log_abs(ex(&big_d))) / 2).get()
    }

    /// The pole is not in the closed piece, where the integral diverges (at
    /// a zero of `Q` at an end too).
    fn outside(&self, s: &Basic) -> PolyResult<()> {
        if self.values.in_range(s)? {
            return Err(undecided());
        }
        Ok(())
    }
}

/// The part of an integral over a multiple pair of poles which is found, and
/// the numerator `b*x + c` over the simple pair which is left.
struct Reduced {
    value: Basic,
    b: Basic,
    c: Basic,
}

/// The numerator of the exponent of a power with `x` whose exponent has the
/// denominator 2.
fn half_power(node: &Basic, x: &Basic) -> Option<i64> {
    if !node.is_pow() || !node.has(x) {
        return None;
    }
    let exponent: &Rat = node.args()[1].as_rational()?;
    if denom(exponent) != Int::from(2u8) {
        return None;
    }
    i64::try_from(numer(exponent)).ok()
}

/// `u**(n/2)` as `(u, n)`.
type HalfPower = (Basic, i64);

/// `f` as `(R, [(u, n), ...])` for `R*u**(n/2)*...` with odd `n` and
/// polynomials `u`, `R` a rational function; `None` for another shape
/// (`_half_powers`).
fn half_powers(f: &Basic, x: &Basic) -> PolyResult<Option<(Basic, Vec<HalfPower>)>> {
    let radical = |node: &Basic| -> bool {
        node.is_pow() && node.has(x) && node.args()[1].as_rational().is_some_and(|q| !q.is_int())
    };
    let nodes: Vec<Basic> = f.atoms(Some(&radical));
    if nodes.is_empty() || nodes.iter().any(|node| half_power(node, x).is_none()) {
        return Ok(None);
    }
    let mut found: Vec<HalfPower> = Vec::new();
    let mut rest: Basic = Basic::one();
    for factor in mul_args(f) {
        match half_power(&factor, x) {
            Some(n) => {
                let base: &Basic = &factor.args()[0];
                if polynomial_in(base, x)?.is_none() {
                    return Ok(None);
                }
                found.push((base.clone(), n));
            }
            None => rest = (ex(&rest) * &factor).get()?,
        }
    }
    if found.is_empty() || rest.preorder().iter().any(radical) || !is_rational_function(&rest, x) {
        return Ok(None);
    }
    Ok(Some((rest, found)))
}

/// `Integral(f, (x, lower, upper))`, `lower < upper`, for a rational
/// function times half-integer powers of polynomials whose product has a
/// degree of at most two in `x`, in real logarithms and inverse
/// trigonometric functions (times a power of `I` where the radicand is
/// negative); `None` for another shape, with a pair of complex poles of a
/// multiplicity over 8, or when the integral diverges. The signs on which the form
/// depends are known from the assumptions of the symbols, or read at the
/// `sample` of the parameters: the value is then that of the cell of the
/// sample (`quadratic_radical_integral`).
pub fn quadratic_radical_integral(f: &Basic, x: &Basic, lower: &Basic, upper: &Basic, sample: Sample) -> OptR {
    let Some((r, radicands)) = half_powers(f, x)? else {
        return Ok(None);
    };
    let mut product: E = ex(1);
    for (u, _) in &radicands {
        product = product * u;
    }
    let whole: Option<Poly> = polynomial_in(&expand(&product.get()?)?, x)?;
    match whole {
        Some(whole) if (1..=2).contains(&whole.degree(0)?) => {}
        _ => return Ok(None),
    }
    let (constant, rational_part) = as_independent(&r, x, false)?;
    let compute = || -> R { over_pieces(&rational_part, &radicands, x, lower, upper, sample) };
    let Some(total) = soft(compute())? else {
        return Ok(None);
    };
    let total: Basic = (ex(&constant) * &total).get()?;
    Ok(Some(total).filter(|total| !has_infinities(total)))
}

fn over_pieces(
    rational_part: &Basic,
    radicands: &[HalfPower],
    x: &Basic,
    lower: &Basic,
    upper: &Basic,
    sample: Sample,
) -> R {
    let values: RangeValues = RangeValues {
        x,
        lower,
        upper,
        sample,
    };
    let mut zeros: Vec<(Number, Basic)> = Vec::new();
    for (u, _) in radicands {
        for (factor, _) in factor_list(u, std::slice::from_ref(x))?.1 {
            if factor.has(x) {
                for zero in values.zeros(&factor)?.0 {
                    zeros.push((values.number(&zero)?, zero));
                }
            }
        }
    }
    zeros.sort_by(|a, b| a.0.cmp(&b.0));
    let mut nodes: Vec<Basic> = vec![lower.clone()];
    for (_, zero) in zeros {
        if values.order(&zero, &nodes[nodes.len() - 1])? > 0 && values.order(&zero, upper)? < 0 {
            nodes.push(zero);
        }
    }
    nodes.push(upper.clone());
    let mut total: E = ex(0);
    for piece in nodes.windows(2) {
        let middle: Basic = between(&values.number(&piece[0])?, &values.number(&piece[1])?);
        let mut r1: E = ex(rational_part);
        let mut q: E = ex(1);
        let mut phase: E = ex(1);
        for (u, n) in radicands {
            let inside: Number = values.number(&subs(u, x, &middle)?)?;
            let zero: Number = Number::Finite(Rat::ZERO);
            if inside == zero {
                return Err(undecided());
            }
            let positive: Basic = if inside > zero {
                u.clone()
            } else {
                phase = phase * ex(Basic::imaginary_unit()).pow(*n);
                (-ex(u)).get()?
            };
            // Abs(u)**(n/2) = Abs(u)**((n + 1)/2)/sqrt(Abs(u))
            r1 = r1 * ex(&positive).pow((n + 1).div_euclid(2));
            q = q * &positive;
        }
        let q: Poly = polynomial_in(&expand(&q.get()?)?, x)?.ok_or_else(undecided)?;
        let part: Piece = Piece {
            values: RangeValues {
                x,
                lower: &piece[0],
                upper: &piece[1],
                sample,
            },
            q: Quadratic::new(&q)?,
            named: RefCell::new(Vec::new()),
            roots: RefCell::new(HashMap::new()),
            powers: RefCell::new(HashMap::new()),
            over_powers: RefCell::new(HashMap::new()),
            poles: RefCell::new(HashMap::new()),
        };
        total = total + phase * part.integral(&cancel(&r1.get()?)?);
    }
    total.get()
}

/// A rational number between two numbers, infinite ones allowed
/// (`_between`).
fn between(first: &Number, second: &Number) -> Basic {
    match (first, second) {
        (Number::Finite(a), Number::Finite(b)) => {
            let mut scale: Int = Int::ONE;
            loop {
                let by: Rat = Rat::from(scale.clone());
                let low: Int = (a * &by).floor() + Int::ONE;
                let high: Int = (b * &by).ceil() - Int::ONE;
                if low <= high {
                    let middle: Int = (Rat::from(low + high) / Rat::from(Int::from(2u8))).floor();
                    return Basic::from_rational(Rat::from(middle) / Rat::from(scale));
                }
                scale *= Int::from(2u8);
            }
        }
        (Number::Finite(a), _) => Basic::integer(a.floor() + Int::from(2u8)),
        (_, Number::Finite(b)) => Basic::integer(b.ceil() - Int::from(2u8)),
        _ => int(0),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::symbol::Symbol;

    #[test]
    fn the_root_of_a_quadratic_over_a_half_line() {
        let x: Basic = Symbol::new("x", &[]).0;
        let f: Basic = (ex(1) / (ex(&x) * sqrt(ex(&x).pow(2) + 1))).get().unwrap();
        let value: Option<Basic> = quadratic_radical_integral(&f, &x, &Basic::one(), &Basic::oo(), None).unwrap();
        assert_eq!(value.unwrap().to_string(), "-log(2) + log(2 + 2*sqrt(2))");
        let divergent: Option<Basic> = quadratic_radical_integral(&f, &x, &Basic::zero(), &Basic::oo(), None).unwrap();
        assert_eq!(divergent, None);
    }
}
