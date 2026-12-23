//! Port of `sympy_extras/integrals/parameterline.py`: the line of a real
//! parameter cut where an integral changes its nature.
//!
//! `Integral(f, (x, a, b))` with one real parameter `p` in an integrand
//! built from polynomials by rational powers, logarithms and exponentials, over a range
//! with numeric ends, is one analytic function of `p` on each interval in
//! which the singularities of `f` keep their position against the range.
//! The singularities are zeros in `x` of polynomials `P(x, p)`, and their
//! position changes only at the real roots in `p` of `P(a, p)` and
//! `P(b, p)` (a zero crosses a finite end), of the discriminant of `P` in
//! `x` (two zeros meet), of the leading coefficient of `P` in `x` (a zero
//! goes to infinity) and of the resultant in `x` of two of the polynomials
//! (zeros of different factors meet). These roots are the *cuts*
//! ([`parameter_line`]): between two consecutive cuts one sample decides
//! the divergence in the whole interval. The line is the list of the
//! *cells*, the open intervals and the cuts in turn, each with rational
//! samples ([`Cell`]).
//!
//! Reference: G. E. Collins, Quantifier elimination for real closed fields
//! by cylindrical algebraic decomposition, LNCS 33 (1975): the projection
//! which keeps the roots delineable.

#![allow(clippy::mutable_key_type)]

use crate::core::basic::{Basic, Function, Head};
use crate::core::logic::{and_, or_};
use crate::core::relational as rl;
use crate::error::{PolyError, PolyResult};
use crate::integrals::expression::{ex, E};
use crate::numbers::{denom, numer, Int, Rat};
use crate::polys::polytools::{Poly, PolyOrExpr};

type R = PolyResult<Basic>;

/// The cuts beyond which the line is not built (`_MAX_CUTS`).
const MAX_CUTS: usize = 12;

/// The degree in the parameter beyond which a polynomial of cuts is not
/// solved (`_MAX_DEGREE`).
const MAX_DEGREE: i64 = 24;

fn number(q: &Rat) -> Basic {
    Basic::from_rational(q.clone())
}

fn fraction(p: i64, q: i64) -> Rat {
    crate::numbers::rat(p, q)
}

/// The errors after which the Python gives up (`BasePolynomialError`,
/// `ValueError`, `TypeError`, `NotImplementedError`): a time limit and a
/// gap of the port go on.
fn soft<T>(r: PolyResult<T>) -> PolyResult<Option<T>> {
    match r {
        Ok(v) => Ok(Some(v)),
        Err(PolyError::TimeLimit(m)) => Err(PolyError::TimeLimit(m)),
        Err(PolyError::NotImplemented(m)) if m.starts_with(crate::error::NOT_PORTED_PREFIX) => {
            Err(PolyError::NotImplemented(m))
        }
        Err(_) => Ok(None),
    }
}

/// A cell of the line of a parameter: the open interval between the cuts
/// `lower` and `upper` (`None` for an infinite side), with rational
/// `samples` inside, or the cut `point` itself (`Cell`).
#[derive(Clone, Debug, PartialEq)]
pub struct Cell {
    pub lower: Option<Basic>,
    pub upper: Option<Basic>,
    pub point: Option<Basic>,
    pub samples: Vec<Basic>,
}

impl Cell {
    /// The cell as a condition on the parameter.
    pub fn condition(&self, p: &Basic) -> R {
        if let Some(point) = &self.point {
            return rl::eq(p, point);
        }
        let mut parts: Vec<Basic> = Vec::new();
        if let Some(lower) = &self.lower {
            parts.push(rl::gt(p, lower)?);
        }
        if let Some(upper) = &self.upper {
            parts.push(rl::lt(p, upper)?);
        }
        Ok(and_(&parts))
    }

    /// A value of the parameter in the cell: the cut, or the first sample.
    pub fn value(&self) -> Basic {
        match &self.point {
            Some(point) => point.clone(),
            None => self.samples[0].clone(),
        }
    }
}

impl std::fmt::Display for Cell {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        if let Some(point) = &self.point {
            return write!(f, "Cell({})", point);
        }
        let lower: String = self.lower.as_ref().map_or_else(|| "-oo".to_string(), |l| l.to_string());
        let upper: String = self.upper.as_ref().map_or_else(|| "oo".to_string(), |u| u.to_string());
        write!(f, "Cell({}, {})", lower, upper)
    }
}

/// The cuts of the line of the `parameter` in their order, its `cells`
/// (the intervals and the cuts in turn, `2*len(cuts) + 1` of them) and the
/// `polynomials` in the variable and the parameter whose zeros are the
/// singularities of the integrand (`ParameterLine`).
#[derive(Clone, Debug)]
pub struct ParameterLine {
    pub parameter: Basic,
    pub cuts: Vec<Basic>,
    pub cells: Vec<Cell>,
    pub polynomials: Vec<Basic>,
}

/// The polynomials in `x` from which `f` is built by sums, products,
/// rational powers and logarithms: those whose zeros can be singularities
/// of `f` (the bases of the powers which are not positive integers, the
/// arguments of the logarithms) and the others; `None` when `f` is built
/// otherwise. With a list `exponents` the exponentials of polynomials
/// outside the denominators, the roots and the logarithms are taken too,
/// they have no singularity, and their arguments are added to the list.
/// With `rational_exponents` the exponentials of rational functions are
/// taken as well: their arguments go to the list and their denominators are
/// singular (the exponential has an essential singularity at their zeros)
/// (`singular_polynomials`).
pub fn singular_polynomials(
    f: &Basic,
    x: &Basic,
    exponents: Option<&mut Vec<Basic>>,
    rational_exponents: bool,
) -> PolyResult<Option<(Vec<Basic>, Vec<Basic>)>> {
    use crate::core::expr::{polynomial_like, PolynomialKind};
    struct Walk<'a> {
        x: &'a Basic,
        singular: Vec<Basic>,
        regular: Vec<Basic>,
        exponents: Option<&'a mut Vec<Basic>>,
        rational_exponents: bool,
    }
    impl Walk<'_> {
        fn of_kind(&self, e: &Basic, kind: PolynomialKind) -> bool {
            polynomial_like(e, std::slice::from_ref(self.x), kind) == Some(true)
        }

        fn walk(&mut self, e: &Basic, critical: bool) -> PolyResult<bool> {
            if !e.has(self.x) {
                return Ok(true);
            }
            if self.of_kind(e, PolynomialKind::Polynomial) {
                let target: &mut Vec<Basic> = if critical {
                    &mut self.singular
                } else {
                    &mut self.regular
                };
                if !target.contains(e) {
                    target.push(e.clone());
                }
                return Ok(true);
            }
            match e.head() {
                Head::Add | Head::Mul => {
                    for part in e.args() {
                        if !self.walk(part, critical)? {
                            return Ok(false);
                        }
                    }
                    Ok(true)
                }
                Head::Pow => {
                    let exponent: &Basic = &e.args()[1];
                    let Some(value) = exponent.as_rational().filter(|_| exponent.is_number_node()) else {
                        return Ok(false);
                    };
                    let positive_integer: bool = denom(value) == Int::ONE && numer(value) > Int::ZERO;
                    self.walk(&e.args()[0], critical || !positive_integer)
                }
                _ if e.is_function(Function::Log) => self.walk(&e.args()[0], true),
                _ if e.is_function(Function::Exp) && !critical => {
                    let argument: &Basic = &e.args()[0];
                    let polynomial: bool = self.of_kind(argument, PolynomialKind::Polynomial);
                    let rational: bool =
                        polynomial || self.rational_exponents && self.of_kind(argument, PolynomialKind::Rational);
                    if !rational || self.exponents.is_none() {
                        return Ok(false);
                    }
                    let mut pole: Option<Basic> = None;
                    if !polynomial {
                        let together: Basic = crate::polys::rationaltools::together(argument, false, true)?;
                        let denominator: Basic = crate::core::expr::as_numer_denom(&together)?.1;
                        if !self.of_kind(&denominator, PolynomialKind::Polynomial) {
                            return Ok(false);
                        }
                        pole = Some(denominator);
                    }
                    if let Some(list) = self.exponents.as_deref_mut() {
                        if !list.contains(argument) {
                            list.push(argument.clone());
                        }
                    }
                    match pole {
                        None => Ok(true),
                        Some(denominator) => self.walk(&denominator, true),
                    }
                }
                _ => Ok(false),
            }
        }
    }
    let mut found: Walk = Walk {
        x,
        singular: Vec::new(),
        regular: Vec::new(),
        exponents,
        rational_exponents,
    };
    if !found.walk(f, false)? {
        return Ok(None);
    }
    let Walk { singular, regular, .. } = found;
    let others: Vec<Basic> = regular.into_iter().filter(|u| !singular.contains(u)).collect();
    Ok(Some((singular, others)))
}

/// The irreducible polynomials in the parameters of `f = c * log(P)**k *
/// ...` on whose zero sets the logarithm of the polynomial `P` vanishes at
/// a zero of a polynomial `D` whose zeros are singularities of `f`: the
/// factors of the resultants in `x` of `P - 1` and `D`. There a pole of the
/// other factors can be removable, and the integral converge on a curve of
/// a region of the space of the parameters in which it diverges
/// (`log(t**2 + a)/(t**2 + b)` over `(0, oo)` with `b < 0` on `a = b + 1`);
/// whether it is, the callers decide at the points of the zero set. Empty
/// when `f` is of another shape (`removable_polynomials`).
pub fn removable_polynomials(f: &Basic, x: &Basic) -> PolyResult<Vec<Basic>> {
    let mut arguments: Vec<Basic> = Vec::new();
    let factors_of_f: Vec<Basic> = if f.is_mul() { f.args().to_vec() } else { vec![f.clone()] };
    for factor in &factors_of_f {
        let positive_power: bool = factor.is_pow()
            && factor.args()[1].is_number_node()
            && factor.args()[1].as_rational().is_some_and(|r| numer(r) > Int::ZERO);
        let node: &Basic = if positive_power { &factor.args()[0] } else { factor };
        if node.is_function(Function::Log) && node.has(x) {
            let argument: Basic = node.args()[0].clone();
            let polynomial: bool = crate::core::expr::polynomial_like(
                &argument,
                std::slice::from_ref(x),
                crate::core::expr::PolynomialKind::Polynomial,
            ) == Some(true);
            if polynomial && !arguments.contains(&argument) {
                arguments.push(argument);
            }
        }
    }
    let parts: Option<(Vec<Basic>, Vec<Basic>)> = if arguments.is_empty() {
        None
    } else {
        singular_polynomials(f, x, None, false)?
    };
    let Some(parts) = parts else {
        return Ok(Vec::new());
    };
    let mut others: Vec<Basic> = f
        .free_symbols()
        .into_iter()
        .filter(|s| matches!(s.head(), Head::Symbol(_)) && s != x)
        .collect();
    others.sort_by_key(|s| s.to_string());
    if others.is_empty() {
        return Ok(Vec::new());
    }
    let mut gens: Vec<Basic> = vec![x.clone()];
    gens.extend(others.iter().cloned());
    let found = soft((|| -> PolyResult<Option<Vec<Basic>>> {
        let mut found: Vec<Basic> = Vec::new();
        let mut singular: Vec<Basic> = Vec::new();
        for u in &parts.0 {
            let poly: Poly = Poly::new(u, &gens)?;
            if !rational_domain(&poly) {
                return Ok(None);
            }
            for (factor, _) in poly.factor_list()?.1 {
                let e: Basic = factor.as_expr()?;
                if e.has(x) && !singular.contains(&e) {
                    singular.push(e);
                }
            }
        }
        for argument in &arguments {
            let shifted: Poly = Poly::new(
                &crate::core::add::sub(argument, &Basic::one())?,
                std::slice::from_ref(x),
            )?;
            if shifted.degree(0)? < 1 {
                continue;
            }
            for e in &singular {
                let resultant: Basic = expression(shifted.resultant(&Poly::new(e, std::slice::from_ref(x))?)?)?;
                if resultant.free_symbols().is_empty() {
                    continue;
                }
                let poly: Poly = Poly::new(&resultant, &others)?;
                if !rational_domain(&poly) {
                    return Ok(None);
                }
                for (part, _) in poly.factor_list()?.1 {
                    let locus: Basic = part.as_expr()?;
                    if !found.contains(&locus) {
                        found.push(locus);
                    }
                }
            }
        }
        Ok(Some(found))
    })())?;
    Ok(found.flatten().unwrap_or_default())
}

/// For a rational function times half-integer powers whose radicands have a
/// product `Q` of degree one or two, and each irreducible quadratic `D` of a
/// denominator, with the zeros `p +- I*q`: polynomials in the parameters
/// `gens` with the signs of the imaginary part `Q'(p)` (over `q`) and of the
/// real part of `Q(p + I*q)`. For complex zeros the real form of the
/// integral takes the square root of this number
/// ([`crate::integrals::quadraticradicals`]), which is continued round its
/// zero, not across both of these walls at once; for real ones the second
/// polynomial is the mean of the values of `Q` at them, whose sign is theirs
/// where they have the same sign (that of their product is the sign of the
/// resultant). A pair with a first polynomial which is zero is left out: the
/// second one is the square root of the resultant of `Q` and `D`
/// (`pole_pair_polynomials`).
pub fn pole_pair_polynomials(f: &Basic, x: &Basic, gens: &[Basic]) -> PolyResult<Vec<(Basic, Basic)>> {
    let powers: Vec<Basic> = f.atoms(Some(&|node| {
        node.is_pow() && node.args()[1].as_rational().is_some() && node.has(x)
    }));
    let polynomial = |e: &Basic| -> bool {
        use crate::core::expr::{polynomial_like, PolynomialKind};
        polynomial_like(e, std::slice::from_ref(x), PolynomialKind::Polynomial) == Some(true)
    };
    let mut bases: Vec<Basic> = Vec::new();
    for node in &powers {
        let half: bool = node.args()[1].as_rational().is_some_and(|q| denom(q) == Int::from(2u8));
        if half && !bases.contains(&node.args()[0]) {
            bases.push(node.args()[0].clone());
        }
    }
    if bases.is_empty() || !bases.iter().all(polynomial) {
        return Ok(Vec::new());
    }
    let compute = || -> PolyResult<Vec<(Basic, Basic)>> {
        let mut found: Vec<(Basic, Basic)> = Vec::new();
        let mut product: Poly = Poly::new(&bases[0], std::slice::from_ref(x))?;
        for base in &bases[1..] {
            product = product.mul(&Poly::new(base, std::slice::from_ref(x))?)?;
        }
        if !(1..=2).contains(&product.degree(0)?) {
            return Ok(found);
        }
        let (a, b, c) = (product.nth(&[2])?, product.nth(&[1])?, product.nth(&[0])?);
        let mut all: Vec<Basic> = vec![x.clone()];
        all.extend(gens.iter().cloned());
        for node in &powers {
            let base: &Basic = &node.args()[0];
            let below: bool = node.args()[1]
                .as_rational()
                .is_some_and(|q| q.is_int() && *q < Rat::ZERO);
            if !below || !polynomial(base) {
                continue;
            }
            let whole: Poly = Poly::new(base, &all)?;
            if !rational_domain(&whole) {
                // (a coefficient outside the rational numbers: CoercionFailed)
                return Ok(Vec::new());
            }
            for (factor, _) in whole.factor_list()?.1 {
                let d: Poly = Poly::new(&factor.as_expr()?, std::slice::from_ref(x))?;
                if d.degree(0)? != 2 {
                    continue;
                }
                let (d2, d1, d0) = (d.nth(&[2])?, d.nth(&[1])?, d.nth(&[0])?);
                let expand = crate::core::function::expand_default;
                let imaginary: Basic = expand(&(ex(&b) * &d2 - ex(&a) * &d1).get()?)?;
                let real: E =
                    ex(&a) * ex(&d1).pow(2) - ex(&b) * &d1 * &d2 + ex(2) * &c * ex(&d2).pow(2) - ex(2) * &a * &d0 * &d2;
                let pair: (Basic, Basic) = (imaginary, expand(&real.get()?)?);
                if pair.0 != Basic::zero() && !found.contains(&pair) {
                    found.push(pair);
                }
            }
        }
        Ok(found)
    };
    Ok(soft(compute())?.unwrap_or_default())
}

/// Whether the polynomial has rational coefficients (`domain='QQ'`).
fn rational_domain(poly: &Poly) -> bool {
    poly.domain.params.is_empty() && !poly.domain.fraction
}

/// `e` as a polynomial in `p` with rational coefficients, when it is one
/// and not zero (`_univariate`).
fn univariate(e: &Basic, p: &Basic) -> PolyResult<Option<Poly>> {
    if e.free_symbols().iter().any(|s| s != p) {
        return Ok(None);
    }
    let Some(poly) = soft(Poly::new(e, std::slice::from_ref(p)))? else {
        return Ok(None);
    };
    if !rational_domain(&poly) || poly.is_zero() {
        return Ok(None);
    }
    Ok(Some(poly))
}

/// The irreducible factors of `u` over the rationals, as polynomials in `x`
/// and `p`; `None` when `u` is not such a polynomial (`_factors`).
fn factors(u: &Basic, x: &Basic, p: &Basic) -> PolyResult<Option<Vec<Basic>>> {
    if u.free_symbols().iter().any(|s| s != x && s != p) {
        return Ok(None);
    }
    let Some(poly) = soft(Poly::new(u, &[x.clone(), p.clone()]))? else {
        return Ok(None);
    };
    if !rational_domain(&poly) {
        return Ok(None);
    }
    let Some((_, found)) = soft(poly.factor_list())? else {
        return Ok(None);
    };
    let mut out: Vec<Basic> = Vec::new();
    for (factor, _) in found {
        out.push(factor.as_expr()?);
    }
    Ok(Some(out))
}

/// A discriminant or a resultant, which the typed polynomials give as a
/// polynomial in the other generators or as an expression (`_expression`).
fn expression(value: PolyOrExpr) -> R {
    match value {
        PolyOrExpr::Poly(p) => p.as_expr(),
        PolyOrExpr::Expr(e) => Ok(e),
    }
}

fn infinite(e: &Basic) -> bool {
    matches!(e.head(), Head::Infinity | Head::NegativeInfinity)
}

/// The expressions in `p` whose real roots are the cuts, and the
/// irreducible polynomials in `x` and `p` whose zeros can be singularities
/// of `f`; `None` when `f` is not built from polynomials with rational
/// coefficients (`_cut_polynomials`).
fn cut_polynomials(
    f: &Basic,
    x: &Basic,
    a: &Basic,
    b: &Basic,
    p: &Basic,
) -> PolyResult<Option<(Vec<Basic>, Vec<Basic>)>> {
    let mut exponents: Vec<Basic> = Vec::new();
    let Some((singular, regular)) = singular_polynomials(f, x, Some(&mut exponents), true)? else {
        return Ok(None);
    };
    let unbounded: bool = infinite(a) || infinite(b);
    let mut critical: Vec<Basic> = Vec::new();
    let mut others: Vec<Basic> = Vec::new();
    for (group, critical_group) in [(&singular, true), (&regular, false)] {
        for u in group {
            let Some(found) = factors(u, x, p)? else {
                return Ok(None);
            };
            let target: &mut Vec<Basic> = if critical_group { &mut critical } else { &mut others };
            for factor in found {
                if !target.contains(&factor) {
                    target.push(factor);
                }
            }
        }
    }
    let others: Vec<Basic> = others.into_iter().filter(|f| !critical.contains(f)).collect();
    let mut cuts: Vec<Basic> = Vec::new();
    for exponent in &exponents {
        // where the leading coefficient of the exponent changes its sign an exponential decays on one side and
        // grows on the other, and on a finite range an error function is a real one on one side and an imaginary
        // one on the other
        // (an exponential of a rational function N/D: at a pole of the exponent its principal part changes its
        // sign where N vanishes there too, at the zeros of the resultant of N and D, and at an infinite end where
        // the leading coefficient of N/D does, when the exponent is unbounded there; the bug: exp(a/t) over (0,
        // 1) came back unevaluated for every real a, the line being refused)
        let of_exponent = || -> PolyResult<Vec<Basic>> {
            let gens: &[Basic] = std::slice::from_ref(x);
            if crate::core::expr::polynomial_like(exponent, gens, crate::core::expr::PolynomialKind::Polynomial)
                == Some(true)
            {
                return Ok(vec![Poly::new(exponent, gens)?.LC()?]);
            }
            let together: Basic = crate::polys::rationaltools::together(exponent, false, true)?;
            let (top, bottom) = crate::core::expr::as_numer_denom(&together)?;
            let (above, below): (Poly, Poly) = (Poly::new(&top, gens)?, Poly::new(&bottom, gens)?);
            let mut found: Vec<Basic> = vec![expression(above.resultant(&below)?)?];
            if unbounded && above.degree(0)? > below.degree(0)? {
                found.push(above.LC()?);
                found.push(below.LC()?);
            }
            Ok(found)
        };
        let Some(found) = soft(of_exponent())? else {
            return Ok(None);
        };
        cuts.extend(found);
    }
    // (the zero of the imaginary part of the radicand at a complex pole: a
    // point of its own, the real form of a neighbouring interval holds at it
    // on one side of the zero of the real part only)
    for (imaginary, _) in pole_pair_polynomials(f, x, std::slice::from_ref(p))? {
        cuts.push(imaginary);
    }
    let mut in_x: Vec<(Basic, Poly)> = Vec::new();
    for e in critical.iter().chain(others.iter()) {
        let is_critical: bool = critical.contains(e);
        if !e.has(x) {
            // a factor in the parameter alone: the polynomial vanishes identically at its roots (singular
            // ones only: a numerator which vanishes changes nothing)
            if is_critical {
                cuts.push(e.clone());
            }
            continue;
        }
        let Some(poly) = soft(Poly::new(e, std::slice::from_ref(x)))? else {
            return Ok(None);
        };
        in_x.push((e.clone(), poly.clone()));
        if !e.has(p) {
            continue;
        }
        if is_critical {
            for end in [a, b] {
                if !infinite(end) {
                    cuts.push(crate::core::subs::subs(e, x, end)?);
                }
            }
            if poly.degree(0)? >= 2 {
                cuts.push(expression(poly.discriminant()?)?);
            }
        }
        if is_critical || unbounded {
            cuts.push(poly.LC()?);
        }
    }
    for (i, (first_expr, first)) in in_x.iter().enumerate() {
        for (second_expr, second) in &in_x[i + 1..] {
            if first_expr.has(p) || second_expr.has(p) {
                cuts.push(expression(first.resultant(second)?)?);
            }
        }
    }
    let singular_factors: Vec<Basic> = critical.into_iter().filter(|e| e.has(x)).collect();
    Ok(Some((cuts, singular_factors)))
}

fn is_rational_number(e: &Basic) -> bool {
    e.is_number_node() && e.as_rational().is_some()
}

/// Whether an end of the range is `exp(q)` for a rational `q` which is not
/// 0, a transcendental number (Lindemann), so that a polynomial in the
/// parameter with such coefficients has no rational factor which its form
/// does not show (`exponential_end`).
pub fn exponential_end(end: &Basic) -> bool {
    match end.head() {
        Head::Exp1 => true,
        Head::Function(Function::Exp) => is_rational_number(&end.args()[0]),
        _ => false,
    }
}

/// The real roots in `p` of a polynomial of degree one or two whose
/// coefficients are rational functions of an exponential of a number;
/// `None` for another one (`_roots_at_exponential_end`).
fn roots_at_exponential_end(e: &Basic, p: &Basic) -> PolyResult<Option<Vec<Basic>>> {
    use crate::core::expr::{as_independent, polynomial_like, PolynomialKind};
    if e.free_symbols().iter().any(|s| s != p)
        || polynomial_like(e, std::slice::from_ref(p), PolynomialKind::Polynomial) != Some(true)
    {
        return Ok(None);
    }
    let cancel = |e: E| -> R { crate::polys::polytools::cancel(&e.get()?, &[]) };
    let square_of_p: Basic = ex(p).pow(2).get()?;
    let mut coefficients: [Basic; 3] = [Basic::zero(), Basic::zero(), Basic::zero()];
    let expanded: Basic = crate::core::function::expand_default(e)?;
    let terms: Vec<Basic> = if expanded.is_add() {
        expanded.args().to_vec()
    } else {
        vec![expanded]
    };
    for term in &terms {
        let (c, power) = as_independent(term, p, false)?;
        let n: usize = if power == Basic::one() {
            0
        } else if power == *p {
            1
        } else if power == square_of_p {
            2
        } else {
            return Ok(None);
        };
        coefficients[n] = (ex(&coefficients[n]) + &c).get()?;
    }
    let [c0, c1, c2] = &coefficients;
    let zero: Basic = Basic::zero();
    if *c2 == zero {
        return Ok(if *c1 == zero {
            None
        } else {
            Some(vec![cancel(-ex(c0) / c1)?])
        });
    }
    let middle: Basic = cancel(-ex(c1) / (ex(2) * c2))?;
    let square: Basic = cancel((ex(c1).pow(2) - ex(4) * c0 * c2) / (ex(4) * ex(c2).pow(2)))?;
    let tiny: Rat = Rat::ONE / Rat::from(Int::from(10u8).pow(20));
    let Some(number) = float_of(&square).filter(|n| *n >= tiny || *n <= -tiny.clone()) else {
        return Ok(None);
    };
    if number < Rat::ZERO {
        return Ok(Some(Vec::new()));
    }
    let root: Basic = ex(&square).pow(Basic::half()).get()?;
    Ok(Some(vec![(ex(&middle) - &root).get()?, (ex(&middle) + &root).get()?]))
}

/// The differences of the sides of the relations on `p` among the
/// statements (the assumptions), whose roots bound the regions where they
/// hold; `None` when a statement on `p` is not a polynomial relation
/// (`_statement_polynomials`).
fn statement_polynomials(statements: &[Basic], p: &Basic) -> PolyResult<Option<Vec<Basic>>> {
    let mut found: Vec<Basic> = Vec::new();
    for statement in statements {
        if !statement.has(p) {
            continue;
        }
        let mut relations: std::collections::HashMap<Basic, Basic> = std::collections::HashMap::new();
        for atom in statement.preorder() {
            if !matches!(atom.head(), Head::Relational(_)) {
                continue;
            }
            relations.insert(atom.clone(), crate::core::logic::true_());
            if !atom.has(p) {
                continue;
            }
            let difference: Basic = crate::core::add::sub(&atom.args()[0], &atom.args()[1])?;
            if univariate(&difference, p)?.is_none() {
                return Ok(None);
            }
            if !found.contains(&difference) {
                found.push(difference);
            }
        }
        // (an element(p, S) and the like: not a region of this line)
        if statement.xreplace(&relations).has(p) {
            return Ok(None);
        }
    }
    Ok(Some(found))
}

/// The value of a real number rounded down to 30 decimals, at 40 digits
/// (`_float`); `None` when it has no value or is not real.
fn float_of(e: &Basic) -> Option<Rat> {
    let prec: usize = crate::numeric::dps_to_prec(40);
    let value = crate::core::evalf::numeric_value(e, prec)?;
    let (re, im) = crate::core::evalf::parts(&value);
    let scale: Rat = Rat::from(Int::from(10u8).pow(30));
    let imaginary: Rat = crate::assumptions::ivarith::real_to_rat(&im);
    let size: Rat = if imaginary < Rat::ZERO { -imaginary } else { imaginary };
    if size * &scale > Rat::ONE {
        return None;
    }
    let scaled: Rat = crate::assumptions::ivarith::real_to_rat(&re) * &scale;
    let floor: Int = floor_of(&scaled);
    Some(Rat::from(floor) / scale)
}

fn floor_of(q: &Rat) -> Int {
    let (n, d) = (numer(q), Int::from(denom(q)));
    let quotient: Int = &n / &d;
    if &quotient * &d > n {
        quotient - Int::ONE
    } else {
        quotient
    }
}

/// The fraction of the smallest denominator in `[low, high]`
/// (`_simplest_between`).
fn simplest_between(low: &Rat, high: &Rat) -> Rat {
    let mut d: i64 = 1;
    loop {
        let scaled: Rat = low * Rat::from(d);
        let ceiling: Int = -floor_of(&(-scaled));
        let candidate: Rat = Rat::from(ceiling) / Rat::from(d);
        if &candidate <= high {
            return candidate;
        }
        d += 1;
    }
}

/// Five rational samples of the open interval, simple ones: three well
/// inside it, and one towards each of its ends (`_samples`).
fn samples(lower: Option<&Rat>, upper: Option<&Rat>) -> Vec<Basic> {
    match (lower, upper) {
        (None, None) => vec![
            number(&fraction(1, 2)),
            Basic::int(-3),
            Basic::int(7),
            number(&fraction(-1, 8)),
            Basic::int(-101),
        ],
        (None, Some(upper)) => half_line(&-upper.clone()).iter().map(|s| number(&-s.clone())).collect(),
        (Some(lower), None) => half_line(lower).iter().map(number).collect(),
        (Some(lower), Some(upper)) => {
            let width: Rat = upper - lower;
            let mut found: Vec<Basic> = Vec::new();
            for k in [8i64, 4, 12, 1, 15] {
                let centre: Rat = lower + &width * Rat::from(k) / Rat::from(16);
                let margin: Rat = &width / Rat::from(40);
                let sample: Basic = number(&simplest_between(&(&centre - &margin), &(&centre + &margin)));
                if !found.contains(&sample) {
                    found.push(sample);
                }
            }
            found
        }
    }
}

/// The samples of the half-line above `lower` (`_half_line`).
fn half_line(lower: &Rat) -> Vec<Rat> {
    let bottom: Int = floor_of(lower);
    let at = |k: i64| -> Rat { Rat::from(&bottom + Int::from(k)) };
    if *lower == Rat::from(bottom.clone()) {
        let two: Int = Int::from(2);
        let eight: Int = Int::from(8);
        let near: Rat = Rat::from(&two * &bottom + Int::from(3)) / Rat::from(2);
        let close: Rat = Rat::from(&eight * &bottom + Int::ONE) / Rat::from(8);
        return vec![at(2), near, at(11), close, at(101)];
    }
    let near: Rat = simplest_between(&(lower + fraction(1, 4)), &(lower + Rat::ONE));
    let close: Rat = simplest_between(&(lower + fraction(1, 16)), &(lower + fraction(1, 8)));
    vec![near, at(3), at(11), close, at(101)]
}

/// The line of the real parameter `p` of `Integral(f, (x, a, b))` cut where
/// a singularity of `f` enters or leaves the range `(a, b)` (rational
/// numbers, exponentials of them or infinities), where two of them meet or one goes to infinity, and at the
/// bounds of the polynomial `statements` on `p`; `None` when `f` is not
/// built from polynomials in `x` and `p` with rational coefficients by
/// rational powers and logarithms, when a statement on `p` is not
/// polynomial, or when there are more cuts than a case analysis can use
/// (`parameter_line`).
pub fn parameter_line(
    f: &Basic,
    x: &Basic,
    a: &Basic,
    b: &Basic,
    p: &Basic,
    statements: &[Basic],
) -> PolyResult<Option<ParameterLine>> {
    if !a.free_symbols().is_empty()
        || !b.free_symbols().is_empty()
        || !f.has(p)
        || f.free_symbols().iter().any(|s| s != x && s != p)
    {
        return Ok(None);
    }
    for end in [a, b] {
        if !infinite(end) && !is_rational_number(end) && !exponential_end(end) {
            return Ok(None);
        }
    }
    let found = cut_polynomials(f, x, a, b, p)?;
    let bounds = statement_polynomials(statements, p)?;
    let (Some((cut_expressions, polynomials)), Some(bounds)) = (found, bounds) else {
        return Ok(None);
    };
    let mut product: Option<Poly> = None;
    let mut at_exponentials: Vec<Basic> = Vec::new();
    for e in cut_expressions.iter().chain(bounds.iter()) {
        if !e.has(p) {
            continue;
        }
        let Some(poly) = univariate(e, p)? else {
            let exponential = |n: &Basic| matches!(n.head(), Head::Exp1 | Head::Function(Function::Exp));
            if !e.preorder().iter().any(exponential) {
                return Ok(None);
            }
            let Some(special) = roots_at_exponential_end(e, p)? else {
                return Ok(None);
            };
            for root in special {
                if !at_exponentials.contains(&root) {
                    at_exponentials.push(root);
                }
            }
            continue;
        };
        product = Some(match product {
            None => poly,
            Some(q) => q.mul(&poly)?,
        });
    }
    let mut cuts: Vec<Basic> = Vec::new();
    if let Some(product) = product {
        if product.degree(0)? > MAX_DEGREE {
            return Ok(None);
        }
        let expr: Basic = product.as_expr()?;
        let Some(roots) = soft(crate::polys::complexrootof::real_roots(&expr, Some(p), true))? else {
            return Ok(None);
        };
        for root in roots {
            if !cuts.contains(&root) {
                cuts.push(root);
            }
        }
    }
    if !at_exponentials.is_empty() {
        let mut placed: Vec<(Rat, Basic)> = Vec::new();
        for c in cuts.into_iter().chain(at_exponentials) {
            let exact: Option<Rat> = c.as_rational().filter(|_| c.is_number_node()).cloned();
            let Some(value) = exact.or_else(|| float_of(&c)) else {
                return Ok(None);
            };
            placed.push((value, c));
        }
        placed.sort_by(|first, second| first.0.cmp(&second.0));
        cuts = placed.into_iter().map(|(_, c)| c).collect();
    }
    if cuts.len() > MAX_CUTS {
        return Ok(None);
    }
    let mut numbers: Vec<Rat> = Vec::new();
    let tolerance: Rat = fraction(1, 1_000_000_000);
    for c in &cuts {
        let value: Option<Rat> = if c.is_number_node() {
            c.as_rational().cloned()
        } else {
            None
        };
        let Some(value) = value.or_else(|| float_of(c)) else {
            return Ok(None);
        };
        if let Some(last) = numbers.last() {
            if &value - last < tolerance {
                return Ok(None);
            }
        }
        numbers.push(value);
    }
    let mut cells: Vec<Cell> = Vec::new();
    for i in 0..=cuts.len() {
        let lower: Option<Basic> = if i > 0 { Some(cuts[i - 1].clone()) } else { None };
        let upper: Option<Basic> = cuts.get(i).cloned();
        let low_number: Option<&Rat> = if i > 0 { numbers.get(i - 1) } else { None };
        let high_number: Option<&Rat> = numbers.get(i);
        cells.push(Cell {
            lower,
            upper: upper.clone(),
            point: None,
            samples: samples(low_number, high_number),
        });
        if let Some(upper) = upper {
            cells.push(Cell {
                lower: None,
                upper: None,
                point: Some(upper),
                samples: Vec::new(),
            });
        }
    }
    Ok(Some(ParameterLine {
        parameter: p.clone(),
        cuts,
        cells,
        polynomials,
    }))
}

/// The union of the cells of the line with the indices `chosen` as a
/// condition on the parameter (written on the symbol `parameter` when it
/// is given), the neighbouring cells joined: an interval with its ends when
/// they are chosen, the whole line `true` (`merged_condition`).
pub fn merged_condition(line: &ParameterLine, chosen: &[usize], parameter: Option<&Basic>) -> R {
    let p: &Basic = parameter.unwrap_or(&line.parameter);
    let mut indices: Vec<usize> = chosen.to_vec();
    indices.sort_unstable();
    indices.dedup();
    let mut runs: Vec<(usize, usize)> = Vec::new();
    for i in indices {
        match runs.last_mut() {
            Some(last) if last.1 + 1 == i => last.1 = i,
            _ => runs.push((i, i)),
        }
    }
    let mut parts: Vec<Basic> = Vec::new();
    for (first, last) in runs {
        if first == last && line.cells[first].point.is_some() {
            parts.push(line.cells[first].condition(p)?);
            continue;
        }
        let mut bounds: Vec<Basic> = Vec::new();
        let (start, end) = (&line.cells[first], &line.cells[last]);
        if let Some(point) = &start.point {
            bounds.push(rl::ge(p, point)?);
        } else if let Some(lower) = &start.lower {
            bounds.push(rl::gt(p, lower)?);
        }
        if let Some(point) = &end.point {
            bounds.push(rl::le(p, point)?);
        } else if let Some(upper) = &end.upper {
            bounds.push(rl::lt(p, upper)?);
        }
        parts.push(and_(&bounds));
    }
    if parts.is_empty() {
        return Ok(crate::core::logic::boolean(false));
    }
    Ok(or_(&parts))
}
