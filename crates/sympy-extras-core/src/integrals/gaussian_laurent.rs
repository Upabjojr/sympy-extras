//! Port of `sympy_extras/integrals/gaussian_laurent.py`: integrals of
//! `P(x)*exp(a*x**2 + b/x**2)` by the error function.
//!
//! For an even Laurent polynomial `P` (only even powers of `x`, negative
//! ones allowed) and nonzero `a`, `b`, the integral of `P(x)*exp(E)`, `E =
//! a*x**2 + b/x**2`, is elementary in `exp(E)` and two error functions. With
//! `alpha**2 = -a` and `beta**2 = -b` (any square roots),
//!
//! `Integral(exp(E), x) = sqrt(pi)/(4*alpha)*(A + B)`,
//! `Integral(exp(E)/x**2, x) = -sqrt(pi)/(4*beta)*(A - B)`,
//! `A = exp(2*alpha*beta)*erf(alpha*x + beta/x)`,
//! `B = exp(-2*alpha*beta)*erf(alpha*x - beta/x)`,
//!
//! (E. W. Ng, M. Geller, *A table of integrals of the error functions*, 1969;
//! I. S. Gradshteyn, I. M. Ryzhik, *Table of Integrals, Series, and Products*,
//! 3.325, in indefinite form; the second follows by `x = 1/u`). Changing the
//! sign of `alpha` or `beta` changes the sign of `B` or of `A` together with
//! the factor in front, so the forms hold for either root. The other even
//! powers follow from the integration by parts
//!
//! `x**(n + 1)*exp(E) = (n + 1)*I_n + 2*a*I_(n + 2) - 2*b*I_(n - 2)`,
//!
//! upwards from `I_0, I_(-2)` for `n = 0, 2, 4, ...` and downwards for `n =
//! -2, -4, ...`. (The odd powers lead to `Integral(exp(a*t + b/t), t)`, which
//! is not elementary in the error functions: they are refused.)
//!
//! The generic antiderivative divides by `alpha` and `beta`: a coefficient
//! `a` or `b` not known to be nonzero gets the case of its value `0`
//! (`docs/conventions.md`, "Isolated values of the parameters").
//!
//! The definite integrals are the antiderivative at the ends of a range which
//! does not contain `0` (where it is continuous: `erf` is entire), with the
//! limits at `0` (`b < 0`: the error functions tend to `1` and `-1`) and at
//! infinity (`a < 0`: both tend to `1`) when they are ends, the parts on
//! either side of `0` folded by the evenness of the integrand.

use std::collections::BTreeMap;

use crate::core::assumptions::Predicate;
use crate::core::basic::{Basic, Function};
use crate::core::expr::{factors_of, is, is_expr, terms_of};
use crate::core::logic::{and_, true_};
use crate::error::{PolyError, PolyResult};
use crate::integrals::conditions::ConditionalValue;
use crate::integrals::expression::{ex, E};

type R = PolyResult<Basic>;

fn zero() -> Basic {
    Basic::zero()
}
fn one() -> Basic {
    Basic::one()
}
fn exp(e: E) -> E {
    e.get()
        .and_then(|a| crate::functions::elementary::exponential::exp(&a))
        .into()
}
fn sqrt(e: E) -> E {
    e.pow(Basic::half())
}
fn expand_mul(e: &Basic) -> R {
    crate::core::function::expand_mul(e, true)
}
fn ask(query: &Basic, assumptions: &[Basic]) -> PolyResult<Option<bool>> {
    crate::assumptions::ask::ask(query, assumptions, None)
}

/// `f = constant * Sum(coefficients[n] * x**n) * exp(a*x**2 + b/x**2)`, `n`
/// even (`_Integrand`).
struct Integrand {
    constant: Basic,
    coefficients: BTreeMap<i64, Basic>,
    a: Basic,
    b: Basic,
}

/// `e` as `c*x**n` with `c` free of `x` and `n` an integer (`_power_of`).
fn power_of(e: &Basic, x: &Basic) -> PolyResult<Option<(Basic, i64)>> {
    let (coefficient, rest) = crate::core::expr::as_independent(e, x, e.is_add())?;
    if rest == one() {
        return Ok(Some((coefficient, 0)));
    }
    if rest == *x {
        return Ok(Some((coefficient, 1)));
    }
    if rest.is_pow() && rest.args()[0] == *x && rest.args()[1].is_integer_value() {
        // (an exponent beyond 64 bits: its reduction would never end)
        let n: Option<i64> = rest.args()[1]
            .as_rational()
            .and_then(|r| i64::try_from(&crate::numbers::numer(r)).ok());
        return Ok(n.map(|n| (coefficient, n)));
    }
    Ok(None)
}

/// The form of [`Integrand`], `None` for another integrand or for `a` and `b`
/// both zero (a Laurent polynomial) (`_integrand`).
fn integrand(f: &Basic, x: &Basic) -> PolyResult<Option<Integrand>> {
    let mut constant: E = ex(one());
    let mut rest: E = ex(one());
    let mut exponent: E = ex(zero());
    for g in factors_of(f) {
        if !g.has(x) {
            constant = constant * g;
        } else if g.is_function(Function::Exp) {
            exponent = exponent + &g.args()[0];
        } else {
            rest = rest * g;
        }
    }
    let mut a: E = ex(zero());
    let mut b: E = ex(zero());
    for t in terms_of(&crate::core::function::expand_default(&exponent.get()?)?) {
        let Some((c, n)) = power_of(&t, x)? else {
            return Ok(None);
        };
        match n {
            2 => a = a + c,
            -2 => b = b + c,
            0 => constant = constant * exp(ex(c)),
            _ => return Ok(None),
        }
    }
    let (a, b): (Basic, Basic) = (a.get()?, b.get()?);
    if a == zero() && b == zero() {
        return Ok(None);
    }
    let mut coefficients: BTreeMap<i64, Basic> = BTreeMap::new();
    for t in terms_of(&expand_mul(&rest.get()?)?) {
        let Some((c, n)) = power_of(&t, x)?.filter(|(_, n)| n % 2 == 0) else {
            return Ok(None);
        };
        let before: Basic = coefficients.get(&n).cloned().unwrap_or_else(zero);
        coefficients.insert(n, (ex(before) + c).get()?);
    }
    Ok(Some(Integrand {
        constant: constant.get()?,
        coefficients,
        a,
        b,
    }))
}

/// `(R, w_1, ..., w_k)`: the antiderivative `R*exp(E) + sum(w_i*erf_i)` for
/// the error functions `erf_i` of the case ([`Antiderivative`]) (`_Vector`).
type Vector = Vec<Basic>;

/// `sum(c*v for c, v in terms)` (`_combination`).
fn combination(terms: Vec<(E, Vector)>) -> PolyResult<Vector> {
    let mut found: Vec<E> = vec![ex(zero()); terms.first().map_or(0, |t| t.1.len())];
    for (c, v) in terms {
        found = found
            .into_iter()
            .zip(&v)
            .map(|(total, value)| total + c.clone() * value)
            .collect();
    }
    found.into_iter().map(E::get).collect()
}

/// The antiderivatives `I_n` of `x**n*exp(E)` for even `n`, `E = a*x**2 +
/// b/x**2`, as vectors ([`Vector`]), from those of `known` by the integration
/// by parts of the module documentation,
///
/// `x**(m + 1)*exp(E) = (m + 1)*I_m + 2*a*I_(m + 2) - 2*b*I_(m - 2)`,
///
/// solved for `I_(m + 2)` (`a != 0`) or `I_m` (`a = 0`) upwards, and for
/// `I_(m - 2)` (`b != 0`) or `I_m` (`b = 0`) downwards (`m + 1` is odd, never
/// zero) (`_Reduction`).
struct Reduction {
    x: Basic,
    a: Basic,
    b: Basic,
    known: BTreeMap<i64, Vector>,
    size: usize,
}

impl Reduction {
    /// `x**(m + 1)*exp(E)` (`_power`).
    fn power(&self, m: i64) -> PolyResult<Vector> {
        let mut found: Vector = vec![zero(); self.size];
        found[0] = ex(&self.x).pow(m + 1).get()?;
        Ok(found)
    }

    /// (a term multiplied by a zero `a` or `b` may not be known: zero)
    /// (`_known`).
    fn at(&self, m: i64) -> Vector {
        self.known.get(&m).cloned().unwrap_or_else(|| vec![zero(); self.size])
    }

    /// `I_n` (`parts`).
    fn parts(&mut self, n: i64) -> PolyResult<Vector> {
        let (a, b): (Basic, Basic) = (self.a.clone(), self.b.clone());
        let mut top: i64 = self.known.keys().next_back().copied().unwrap_or(0);
        while top < n {
            let m: i64 = top;
            let found: Vector = if a != zero() {
                combination(vec![
                    (ex(1) / (ex(2) * &a), self.power(m)?),
                    (ex(-(m + 1)) / (ex(2) * &a), self.at(m)),
                    (ex(&b) / &a, self.at(m - 2)),
                ])?
            } else {
                combination(vec![
                    (ex(1) / (m + 3), self.power(m + 2)?),
                    (ex(2) * &b / (m + 3), self.at(m)),
                ])?
            };
            self.known.insert(m + 2, found);
            top = m + 2;
        }
        let mut bottom: i64 = self.known.keys().next().copied().unwrap_or(0);
        while bottom > n {
            let m: i64 = bottom;
            let found: Vector = if b != zero() {
                combination(vec![
                    (ex(m + 1) / (ex(2) * &b), self.at(m)),
                    (ex(&a) / &b, self.at(m + 2)),
                    (ex(-1) / (ex(2) * &b), self.power(m)?),
                ])?
            } else {
                combination(vec![
                    (ex(1) / (m - 1), self.power(m - 2)?),
                    (ex(-2) * &a / (m - 1), self.at(m)),
                ])?
            };
            self.known.insert(m - 2, found);
            bottom = m - 2;
        }
        Ok(self.at(n))
    }
}

/// A term `coefficient*erf(p*x + q/x)` of an antiderivative, with the signs of
/// `p` and `q` for its limits: `erf` tends to `sign(q)` at `0+` and to
/// `sign(p)` at infinity (`p`, `q` are `0` or the roots `alpha`, `+-beta`,
/// positive where the limits are taken) (`_ErrorFunction`).
struct ErrorFunction {
    coefficient: Basic,
    argument: Basic,
    at_zero: i64,
    at_infinity: i64,
}

/// The antiderivative `F = R*exp(E) + sum(w_i*erf_i)` of an integrand of
/// [`Integrand`] (the constant included) at the values `a`, `b` of its
/// coefficients (`0` in the cases of the isolated values):
///
/// - `a != 0`, `b != 0`: `erf(alpha*x + beta/x)` and `erf(alpha*x - beta/x)`
///   (the module documentation);
/// - `a = 0`: `erf(beta/x)`, from `Integral(exp(b/x**2)/x**2, x) =
///   -sqrt(pi)/(2*beta)*erf(beta/x)`;
/// - `b = 0`: `erf(alpha*x)`, from `Integral(exp(a*x**2), x) =
///   sqrt(pi)/(2*alpha)*erf(alpha*x)`;
/// - `a = b = 0`: `R` alone, `Integral(x**n, x) = x**(n + 1)/(n + 1)`
///
/// (`_Antiderivative`).
struct Antiderivative {
    x: Basic,
    exponential: Basic,
    rational: Basic,
    functions: Vec<ErrorFunction>,
}

impl Antiderivative {
    fn new(form: &Integrand, x: &Basic, a: &Basic, b: &Basic) -> PolyResult<Antiderivative> {
        let root: E = sqrt(ex(Basic::pi()));
        let (alpha, beta): (E, E) = (sqrt(-ex(a)), sqrt(-ex(b)));
        let mut base: BTreeMap<i64, Vector> = BTreeMap::new();
        // (the factor, the argument, the signs at 0+ and at infinity)
        let mut shapes: Vec<(E, E, i64, i64)> = Vec::new();
        match (*a != zero(), *b != zero()) {
            (true, true) => {
                let first: Basic = (root.clone() / (ex(4) * alpha.clone())).get()?;
                base.insert(0, vec![zero(), first.clone(), first]);
                base.insert(
                    -2,
                    vec![
                        zero(),
                        (-root.clone() / (ex(4) * beta.clone())).get()?,
                        (root / (ex(4) * beta.clone())).get()?,
                    ],
                );
                shapes.push((
                    exp(ex(2) * alpha.clone() * beta.clone()),
                    alpha.clone() * x + beta.clone() / x,
                    1,
                    1,
                ));
                shapes.push((exp(ex(-2) * alpha.clone() * beta.clone()), alpha * x - beta / x, -1, 1));
            }
            (false, true) => {
                base.insert(-2, vec![zero(), (-root / (ex(2) * beta.clone())).get()?]);
                shapes.push((ex(one()), beta / x, 1, 0));
            }
            (true, false) => {
                base.insert(0, vec![zero(), (root / (ex(2) * alpha.clone())).get()?]);
                shapes.push((ex(one()), alpha * x, 0, 1));
            }
            (false, false) => {
                base.insert(0, vec![x.clone()]);
            }
        }
        let size: usize = shapes.len() + 1;
        let mut reduction = Reduction {
            x: x.clone(),
            a: a.clone(),
            b: b.clone(),
            known: base,
            size,
        };
        let mut total: Vector = vec![zero(); size];
        for (n, c) in &form.coefficients {
            total = combination(vec![(ex(one()), total), (ex(c), reduction.parts(*n)?)])?;
        }
        let mut functions: Vec<ErrorFunction> = Vec::new();
        for (w, (factor, argument, at_zero, at_infinity)) in total[1..].iter().zip(shapes) {
            functions.push(ErrorFunction {
                coefficient: (ex(&form.constant) * w * factor).get()?,
                argument: argument.get()?,
                at_zero,
                at_infinity,
            });
        }
        Ok(Antiderivative {
            x: x.clone(),
            exponential: exp(ex(a) * ex(x).pow(2) + ex(b) / ex(x).pow(2)).get()?,
            rational: (ex(&form.constant) * &total[0]).get()?,
            functions,
        })
    }

    fn expression(&self) -> R {
        let mut found: E = ex(expand_mul(&self.rational)?) * &self.exponential;
        for g in &self.functions {
            found = found + ex(&g.coefficient) * crate::functions::special::error_functions::erf(&g.argument)?;
        }
        found.get()
    }

    fn at(&self, point: &Basic) -> R {
        let e: Basic = crate::core::subs::subs(&self.expression()?, &self.x, point)?;
        if !is_expr(&e) {
            return Err(PolyError::Type(format!("{} is not an expression", e)));
        }
        Ok(e)
    }

    /// The limit at `0+` for `b < 0` (`beta > 0`): each `erf` tends to the
    /// sign of the coefficient of `1/x` of its argument, `exp(E)` faster than
    /// any power to `0` (`at_zero`).
    fn at_zero(&self) -> R {
        let start: E = ex(zero());
        self.functions
            .iter()
            .fold(start, |total, g| total + ex(g.at_zero) * &g.coefficient)
            .get()
    }

    /// The limit at infinity for `a < 0` (`alpha > 0`): each `erf` tends to
    /// the sign of the coefficient of `x` of its argument, `exp(E)` faster
    /// than any power to `0` (`at_infinity`).
    fn at_infinity(&self) -> R {
        let start: E = ex(zero());
        self.functions
            .iter()
            .fold(start, |total, g| total + ex(g.at_infinity) * &g.coefficient)
            .get()
    }
}

/// The cases `(condition, a, b)` of the antiderivatives, in the order of a
/// `Piecewise`: the isolated values `a = 0` and `b = 0` of coefficients not
/// known to be nonzero first (where the generic form divides by `alpha` or
/// `beta`), the generic values last (condition `True`) (`_cases`).
fn cases(form: &Integrand, assumptions: &[Basic]) -> PolyResult<Vec<(Basic, Basic, Basic)>> {
    // (the condition of the value, the value)
    let values = |c: &Basic| -> PolyResult<Vec<(Basic, Basic)>> {
        if *c == zero() {
            return Ok(vec![(true_(), zero())]);
        }
        if ask(&crate::core::relational::ne(c, &zero())?, assumptions)? == Some(true) {
            return Ok(vec![(true_(), c.clone())]);
        }
        Ok(vec![
            (crate::core::relational::eq(c, &zero())?, zero()),
            (true_(), c.clone()),
        ])
    };
    // (in this order: both zero, a = 0, b = 0, generic; a and b both zero,
    // the Laurent polynomial alone, only as a case)
    let mut found: Vec<(Basic, Basic, Basic)> = Vec::new();
    for (condition_a, a) in values(&form.a)? {
        for (condition_b, b) in values(&form.b)? {
            found.push((and_(&[condition_a.clone(), condition_b]), a.clone(), b));
        }
    }
    Ok(found)
}

fn piecewise(mut branches: Vec<(Basic, Basic)>) -> R {
    if branches.len() == 1 {
        return Ok(branches.swap_remove(0).0);
    }
    if let Some(last) = branches.last_mut() {
        last.1 = true_();
    }
    crate::functions::elementary::piecewise::piecewise(&branches)
}

/// An antiderivative of `f = C*P(x)*exp(a*x**2 + b/x**2 + c)`, `P` a Laurent
/// polynomial with even powers of `x` only and `a`, `b` not both zero, in
/// `exp` and error functions; `None` for any other integrand. See the module
/// documentation.
///
/// A coefficient `a` or `b` not known to be nonzero gets the case of its value
/// `0`, where the generic antiderivative divides by zero
/// (`docs/conventions.md`, "Isolated values of the parameters"): the integrand
/// `x**2*exp(a*x**2 - 1/x**2)` has the case `Eq(a, 0)`, whose antiderivative
/// is in `erf(1/x)` (`gaussian_laurent_antiderivative`).
pub fn gaussian_laurent_antiderivative(f: &Basic, x: &Basic, assumptions: &[Basic]) -> PolyResult<Option<Basic>> {
    let Some(form) = integrand(f, x)?.filter(|form| !form.coefficients.is_empty()) else {
        return Ok(None);
    };
    let mut branches: Vec<(Basic, Basic)> = Vec::new();
    for (condition, a, b) in cases(&form, assumptions)? {
        branches.push((Antiderivative::new(&form, x, &a, &b)?.expression()?, condition));
    }
    Ok(Some(piecewise(branches)?))
}

/// `1` for `e > 0`, `-1` for `e < 0`, `0` for `e = 0`, `None` when the
/// assumptions do not settle it or `e` is not real (infinities included)
/// (`_sign`).
fn sign(e: &Basic, assumptions: &[Basic]) -> PolyResult<Option<i64>> {
    if *e == zero() {
        return Ok(Some(0));
    }
    if is(e, Predicate::extended_real) == Some(false) {
        return Ok(None);
    }
    let decided = || -> PolyResult<Option<i64>> {
        if *e == Basic::oo() || ask(&crate::core::relational::gt(e, &zero())?, assumptions)? == Some(true) {
            return Ok(Some(1));
        }
        if *e == Basic::negative_oo() || ask(&crate::core::relational::lt(e, &zero())?, assumptions)? == Some(true) {
            return Ok(Some(-1));
        }
        Ok(None)
    };
    match decided() {
        Err(error) if crate::error::is_non_real_comparison(&error) => Ok(None),
        found => found,
    }
}

/// `Integral(f, (x, a, b))` for the integrands of
/// [`gaussian_laurent_antiderivative`], by the antiderivative at the ends of a
/// range not containing `0`, with the limits at `0` (for a coefficient of
/// `1/x**2` known to be negative, where the integral converges there) and at
/// infinity (for a coefficient of `x**2` known to be negative); the parts on
/// either side of `0` are folded by the evenness of the integrand. `None` for
/// another integrand, an end whose sign the assumptions do not settle, a range
/// reaching `0` or infinity where those coefficients are not known to be
/// negative, or `a >= b`. A coefficient not known to be nonzero gets the case
/// of its value `0` (as in [`gaussian_laurent_antiderivative`])
/// (`gaussian_laurent_integral`).
pub fn gaussian_laurent_integral(
    f: &Basic,
    x: &Basic,
    a: &Basic,
    b: &Basic,
    assumptions: &[Basic],
) -> PolyResult<Option<ConditionalValue>> {
    let Some(form) = integrand(f, x)?.filter(|form| !form.coefficients.is_empty()) else {
        return Ok(None);
    };
    let (Some(lower), Some(upper)) = (sign(a, assumptions)?, sign(b, assumptions)?) else {
        return Ok(None);
    };
    if ask(&crate::core::relational::lt(a, b)?, assumptions)? != Some(true) {
        return Ok(None);
    }
    if upper <= 0 {
        // the integrand is even: the mirrored range
        return gaussian_laurent_integral(f, x, &(-ex(b)).get()?, &(-ex(a)).get()?, assumptions);
    }
    if lower <= 0 && sign(&form.b, assumptions)? != Some(-1) {
        // (the integral diverges at 0 unless b < 0; an end at 0 known only then)
        return Ok(None);
    }
    let (from_infinity, to_infinity): (bool, bool) = (*a == Basic::negative_oo(), *b == Basic::oo());
    if (from_infinity || to_infinity) && sign(&form.a, assumptions)? != Some(-1) {
        return Ok(None);
    }
    let mut branches: Vec<(Basic, Basic)> = Vec::new();
    for (condition, a_value, b_value) in cases(&form, assumptions)? {
        let antiderivative = Antiderivative::new(&form, x, &a_value, &b_value)?;
        let top: Basic = if to_infinity {
            antiderivative.at_infinity()?
        } else {
            antiderivative.at(b)?
        };
        let value: E = if lower > 0 {
            ex(top) - antiderivative.at(a)?
        } else if lower == 0 {
            ex(top) - antiderivative.at_zero()?
        } else {
            // (a, 0) is (0, -a) by evenness
            let left: Basic = if from_infinity {
                antiderivative.at_infinity()?
            } else {
                antiderivative.at(&(-ex(a)).get()?)?
            };
            ex(left) + top - ex(2) * antiderivative.at_zero()?
        };
        branches.push((value.get()?, condition));
    }
    Ok(Some(ConditionalValue::new(piecewise(branches)?, true_())))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_integral_of_gradshteyn_and_ryzhik() {
        let x: Basic = crate::core::symbol::Symbol::new("x", &[]).0;
        let square: E = ex(&x).pow(2);
        let f: Basic = exp(-square.clone() - ex(1) / square.clone()).get().unwrap();
        let value = gaussian_laurent_integral(&f, &x, &zero(), &Basic::oo(), &[]).unwrap();
        assert_eq!(value.unwrap().value.to_string(), "sqrt(pi)*exp(-2)/2");
        // odd powers lead to Integral(exp(a*t + b/t), t): not erf
        let odd: Basic = (ex(&x) * &f).get().unwrap();
        assert!(gaussian_laurent_antiderivative(&odd, &x, &[]).unwrap().is_none());
    }
}
