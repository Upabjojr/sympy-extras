//! Port of `sympy_extras/series/sequenceclasses.py`: the classes of the index
//! of a sequence on which an oscillating term has a simple form, and the
//! oscillations whose values are dense, for
//! [`limit_seq`](crate::series::limitseq::limit_seq).
//!
//! A sequence is a function sampled at the integers: the limit of the
//! function of a real variable, when it is a bound (`AccumBounds`), says
//! nothing of the terms. `sin(pi*sqrt(n**2 + 1))` tends to 0,
//! `n*sin(2*pi*E*n!)` to `2*pi`, `frac(n/2)` takes the values 0 and 1/2 only;
//! the functions oscillate between -1 and 1, `-oo` and `oo`, 0 and 1.
//!
//! [`class_forms`] finds the nodes which take a simple form on every class of
//! `n` modulo a period `T`, so that the limit of each class is that of a
//! sequence without the oscillation:
//!
//! * a trigonometric function of `p(n) + r(n)`, `p` a polynomial whose
//!   coefficients of the positive powers are rational multiples of `pi` and
//!   `r(n)/n` tending to 0: on `n = T*N + j` the argument is `p(j) + r(n)`
//!   modulo the period of the function (the linear part of `r` is found as the
//!   limit of `r(n)/n`: `pi*sqrt(n**2 + 1)` is `pi*n + pi*(sqrt(n**2 + 1) -
//!   n)`);
//! * `floor`, `ceiling` and `frac` of a polynomial with rational coefficients
//!   plus a real number `c`: on a class `floor(p(n) + c) = p(n) - p(j) +
//!   floor(p(j) + c)`;
//! * `(-1)**p(n)` with a polynomial of rational coefficients `p` (other than
//!   `m*n + c` with integers, which are split into the even and the odd
//!   terms): `p(n) - p(j)` is even on a class;
//! * the Bernoulli, Euler and Genocchi numbers of an odd multiple of `n`: on
//!   each class of `n` modulo 2 their index has one parity (the numbers of an
//!   odd index above 1 are 0);
//! * a trigonometric function of `pi*c*m! + r(n)`, `m = a*n + b`, `c` a
//!   rational combination of `E`, `exp(-1)`, `sinh(1)`, `cosh(1)`, `sin(1)`,
//!   `cos(1)` (`E*m!` is the integer `sum(m!/k!, k = 0..m)` plus `1/(m + 1) +
//!   1/((m + 1)*(m + 2)) + ...`): with `c = sum(q_k/k!)/D`, `q` an integer
//!   sequence of period `P` (1 for `E`, 2 for `exp(-1)`, ...), `c*m! = (N_m +
//!   t_m)/D` where `N_m = sum(q_k*m!/k!, k = 0..m)` is an integer whose
//!   residue modulo `2*D` depends on the class of `n` modulo `lcm(2*D, P)`
//!   (the terms with `m - k >= 2*D` are multiples of `(2*D)!`), and `t_m =
//!   sum(q_(m + i)*m!/(m + i)!, i >= 1)` is written to the order `K` with an
//!   error `delta/(m + 1)**(K + 1)`, `|delta| <= 2*max|q|`: the limit of a
//!   class must not depend on `delta` (a symbol), else it is not found.
//!
//! [`dense_oscillations`] decides whether the bounds of the limit of a
//! function are the bounds of the sequence: every trigonometric function
//! (`floor`, `ceiling`, `frac`) of an argument which tends to infinity must
//! take values dense in its range over the integers. That holds for an
//! argument `p(n) + r(n)` with a coefficient of a positive power of `p` which
//! is no rational multiple of the period (Weyl's equidistribution theorem
//! \[Weyl\]; a symbol is taken as a generic, irrational number, and so is a
//! number whose rationality is not known, as `E/pi`) and `r` tending to a
//! finite limit, and for an argument which tends to infinity with differences
//! tending to 0 (`sqrt(n)`, `log(n)`: every value is passed within a step
//! which tends to 0). Other arguments (`2**n`, `n!`, `n*log(n)`) are not
//! decided.
//!
//! References:
//!
//! - \[Weyl\] H. Weyl, Über die Gleichverteilung von Zahlen mod. Eins, Math.
//!   Ann. 77 (1916), 313-352.
//! - \[Kuipers\] L. Kuipers, H. Niederreiter, Uniform Distribution of
//!   Sequences, Wiley, 1974, chapter 1 (theorems 2.5 and 3.2).

#![allow(clippy::mutable_key_type)]

use std::collections::{BTreeMap, HashSet};

use crate::core::assumptions::Predicate;
use crate::core::basic::{Basic, Function, Head};
use crate::core::expr::is;
use crate::error::{PolyError, PolyResult};
use crate::numbers::{denom, gcd, int, lcm, mod_floor, numer, Int, Rat};

type R = PolyResult<Basic>;
type OptR = PolyResult<Option<Basic>>;

fn add(args: &[Basic]) -> R {
    crate::core::add::add(args)
}
fn mul(args: &[Basic]) -> R {
    crate::core::mul::mul(args)
}
fn sub(a: &Basic, b: &Basic) -> R {
    crate::core::add::sub(a, b)
}
fn div(a: &Basic, b: &Basic) -> R {
    crate::core::mul::div(a, b)
}
fn pow(a: &Basic, b: &Basic) -> R {
    crate::core::power::pow(a, b)
}
fn subs(e: &Basic, old: &Basic, new: &Basic) -> R {
    crate::core::subs::subs(e, old, new)
}
fn expand(e: &Basic) -> R {
    crate::core::function::expand_method(e)
}
fn diff(e: &Basic, n: &Basic) -> R {
    crate::core::function::derivative(e, n)
}

/// The limit of the function `e` of a real `n` at `oo`; `None` when it is not
/// found or is a bound (`_limit_at_infinity`).
fn limit_at_infinity(e: &Basic, n: &Basic) -> OptR {
    let found: Basic = match crate::core::limits::limit(e, n, &Basic::oo(), "+") {
        Ok(found) => found,
        Err(PolyError::Pole(_) | PolyError::Value(_) | PolyError::Type(_)) => return Ok(None),
        Err(PolyError::NotImplemented(m)) if !m.starts_with(crate::error::NOT_PORTED_PREFIX) => return Ok(None),
        Err(err) => return Err(err),
    };
    let unusable: bool = found
        .preorder()
        .iter()
        .any(|p| matches!(p.head(), Head::Limit | Head::AccumBounds));
    Ok(if unusable { None } else { Some(found) })
}

fn finite_number(e: &Option<Basic>) -> bool {
    e.as_ref()
        .is_some_and(|e| crate::core::assumptions::is_number(e) && is(e, Predicate::finite) == Some(true))
}

/// The value of an `Integer`.
fn integer_of(e: &Basic) -> Option<Int> {
    e.as_rational().filter(|r| r.is_int()).map(numer)
}

/// An argument as `coefficients` of the powers of `n` (`n**0` included) plus
/// `rest`, the terms which are no such monomials (`_Polynomial`).
struct Polynomial {
    coefficients: BTreeMap<Int, Basic>,
    rest: Basic,
}

/// `_polynomial_part`.
fn polynomial_part(a: &Basic, n: &Basic) -> PolyResult<Polynomial> {
    let mut terms: BTreeMap<Int, Vec<Basic>> = BTreeMap::new();
    let mut rest: Vec<Basic> = Vec::new();
    for term in crate::core::expr::terms_of(&expand(a)?) {
        let (coefficient, monomial) = crate::core::expr::as_independent(&term, n, false)?;
        let degree: Option<Int> = if monomial == Basic::one() {
            Some(Int::ZERO)
        } else if monomial == *n {
            Some(Int::ONE)
        } else if monomial.is_pow() && monomial.args()[0] == *n {
            integer_of(&monomial.args()[1]).filter(|p| *p > Int::ZERO)
        } else {
            None
        };
        match degree {
            None => rest.push(term),
            Some(degree) => terms.entry(degree).or_default().push(coefficient),
        }
    }
    let mut coefficients: BTreeMap<Int, Basic> = BTreeMap::new();
    for (degree, found) in terms {
        coefficients.insert(degree, add(&found)?);
    }
    Ok(Polynomial {
        coefficients,
        rest: add(&rest)?,
    })
}

/// An argument `a(n)` as `periodic + remainder`: `periodic` the polynomial
/// `sum(c_d*n**d, d >= 1)`, `remainder` the rest, which is `o(n)` when it is
/// not a polynomial (the constant term and the terms of lower growth);
/// `ratios` the `c_d/unit` (`None` for those which are no rational number)
/// (`_Split`).
struct Split {
    periodic: Basic,
    remainder: Basic,
    ratios: Vec<Option<Rat>>,
}

impl Split {
    /// Whether there are ratios and all of them are rational numbers.
    fn is_periodic(&self) -> bool {
        !self.ratios.is_empty() && self.ratios.iter().all(|ratio| ratio.is_some())
    }
}

/// [`Split`] of `a`; `None` when the terms which are no monomials grow faster
/// than `n` or their growth is not found (`_split`).
fn split_argument(a: &Basic, unit: &Basic, n: &Basic) -> PolyResult<Option<Split>> {
    let Polynomial {
        mut coefficients,
        mut rest,
    } = polynomial_part(a, n)?;
    let constant = |coefficients: &BTreeMap<Int, Basic>, degree: &Int| -> Basic {
        coefficients.get(degree).cloned().unwrap_or_else(Basic::zero)
    };
    if rest.has(n) {
        let found: Option<Basic> = limit_at_infinity(&div(&rest, n)?, n)?;
        if !finite_number(&found) {
            return Ok(None);
        }
        let Some(slope) = found else {
            return Ok(None);
        };
        if slope != Basic::zero() {
            let linear: Basic = add(&[constant(&coefficients, &Int::ONE), slope.clone()])?;
            coefficients.insert(Int::ONE, linear);
            rest = sub(&rest, &mul(&[slope, n.clone()])?)?;
        }
    }
    let mut periodic: Vec<Basic> = Vec::new();
    let mut ratios: Vec<Option<Rat>> = Vec::new();
    for (degree, coefficient) in &coefficients {
        if *degree == Int::ZERO || *coefficient == Basic::zero() {
            continue;
        }
        periodic.push(mul(&[coefficient.clone(), pow(n, &Basic::integer(degree.clone()))?])?);
        ratios.push(div(coefficient, unit)?.as_rational().cloned());
    }
    Ok(Some(Split {
        periodic: add(&periodic)?,
        remainder: add(&[constant(&coefficients, &Int::ZERO), rest])?,
        ratios,
    }))
}

/// `_common_denominator`.
fn common_denominator(ratios: &[Option<Rat>]) -> Int {
    let mut q: Int = Int::ONE;
    for ratio in ratios.iter().flatten() {
        q = lcm(&q, &denom(ratio));
    }
    q
}

/// `_trigonometric_classes`.
fn is_trigonometric(e: &Basic) -> bool {
    use Function as F;
    matches!(
        e.head(),
        Head::Function(F::Sin | F::Cos | F::Tan | F::Cot | F::Sec | F::Csc)
    )
}

/// `_integer_part_classes`.
fn is_integer_part(e: &Basic) -> bool {
    matches!(
        e.head(),
        Head::Function(Function::Floor | Function::Ceiling | Function::Frac)
    )
}

/// The function of `node` (a trigonometric function, `floor`, `ceiling` or
/// `frac`, or the power of -1) applied to `argument`, evaluated (`_applied`).
fn applied(node: &Basic, argument: &Basic) -> R {
    match node.head() {
        Head::Function(f) => crate::functions::apply_function(*f, std::slice::from_ref(argument)),
        _ => pow(&Basic::negative_one(), argument),
    }
}

/// The nodes of a kind inside the sums and products of `e`.
fn inside_sums(e: &Basic, kind: &dyn Fn(&Basic) -> bool) -> HashSet<Basic> {
    let mut inside: HashSet<Basic> = HashSet::new();
    for node in e.atoms(Some(&|p: &Basic| matches!(p.head(), Head::Sum | Head::Product))) {
        inside.extend(node.atoms(Some(kind)));
    }
    inside
}

/// The nodes of the kinds with `n` and one argument, outside the sums and
/// products (their summands are no sequences of `n` alone), sorted
/// (`_outside_sums`).
fn outside_sums(e: &Basic, kind: &dyn Fn(&Basic) -> bool, n: &Basic) -> Vec<Basic> {
    let inside: HashSet<Basic> = inside_sums(e, kind);
    let mut found: Vec<Basic> = e.atoms(Some(kind));
    found.retain(|node| !inside.contains(node) && node.args().len() == 1 && node.has(n));
    found.sort_by_cached_key(|node| node.to_string());
    found
}

/// A node of a sequence which has the form [`ClassForm::at`] on every class
/// of `n` modulo a multiple of its period (`ClassForm` and its subclasses).
pub enum ClassForm {
    /// `f(p(n) + r(n))`: `p(n) - p(j)` is a multiple of the period of `f`
    /// (`unit` times 2, or 1 for `tan` and `cot`, `floor`, `ceiling`, `frac`)
    /// on the class `j`. For `floor` and `ceiling` the multiple comes out of
    /// the function (`_PolynomialWave`).
    PolynomialWave {
        node: Basic,
        periodic: Basic,
        remainder: Basic,
        period: Int,
        n: Basic,
    },
    /// A Bernoulli, Euler or Genocchi number of an odd multiple of `n`: its
    /// index has one parity on each class modulo 2 (`_Parity`).
    Parity { node: Basic },
    /// A trigonometric function of `sum(pi*c_i*m_i!) + r(n)`
    /// ([`FactorialTerm`]) (`_FactorialWave`).
    FactorialWave {
        node: Basic,
        terms: Vec<FactorialTerm>,
        errors: Vec<Basic>,
        remainder: Basic,
        period: Int,
        n: Basic,
    },
}

impl ClassForm {
    /// The node of the sequence.
    pub fn node(&self) -> &Basic {
        match self {
            ClassForm::PolynomialWave { node, .. }
            | ClassForm::Parity { node }
            | ClassForm::FactorialWave { node, .. } => node,
        }
    }

    /// The period of the classes.
    pub fn period(&self) -> Int {
        match self {
            ClassForm::PolynomialWave { period, .. } | ClassForm::FactorialWave { period, .. } => period.clone(),
            ClassForm::Parity { .. } => int(2),
        }
    }

    /// The symbols of the error terms in the forms (a limit must not depend
    /// on them).
    pub fn errors(&self) -> &[Basic] {
        match self {
            ClassForm::FactorialWave { errors, .. } => errors,
            _ => &[],
        }
    }

    /// The node on the class `n = residue` modulo the period.
    pub fn at(&self, residue: i64) -> R {
        match self {
            ClassForm::PolynomialWave {
                node,
                periodic,
                remainder,
                period,
                n,
            } => {
                let at_residue: Basic = subs(periodic, n, &Basic::integer(mod_floor(&int(residue), period)))?;
                let value: Basic = applied(node, &add(&[at_residue.clone(), remainder.clone()])?)?;
                if matches!(node.head(), Head::Function(Function::Floor | Function::Ceiling)) {
                    return sub(&add(&[value, periodic.clone()])?, &at_residue);
                }
                Ok(value)
            }
            ClassForm::Parity { node } => Ok(node.clone()),
            ClassForm::FactorialWave {
                node,
                terms,
                errors,
                remainder,
                period,
                n,
            } => {
                let pi: Basic = Basic::pi();
                let mut angle: Basic = Basic::zero();
                let mut tails: Vec<Basic> = Vec::new();
                for (term, error) in terms.iter().zip(errors) {
                    angle = add(&[angle, Basic::from_rational(term.angle(residue, period))])?;
                    let tail: Basic = term.tail(residue, period, n, error)?;
                    tails.push(div(
                        &mul(&[pi.clone(), tail])?,
                        &Basic::integer(term.denominator.clone()),
                    )?);
                }
                applied(node, &add(&[mul(&[pi, angle])?, add(&tails)?, remainder.clone()])?)
            }
        }
    }
}

/// The order of the expansion of the tail `t_m` in
/// [`ClassForm::FactorialWave`] (`_TAIL_ORDER`).
const TAIL_ORDER: i64 = 4;

/// A term `pi*c*m!` of an argument: `c = sum(q_k/k!)/denominator` with the
/// integers `q_k = sequence[k % len(sequence)]`, `m = slope*n + shift`
/// (`_FactorialTerm`).
pub struct FactorialTerm {
    sequence: Vec<Int>,
    denominator: Int,
    slope: Int,
    shift: Int,
}

impl FactorialTerm {
    /// `period`.
    fn period(&self) -> Int {
        lcm(&(int(2) * &self.denominator), &self.size())
    }

    fn size(&self) -> Int {
        Int::from(self.sequence.len())
    }

    /// `sequence[k % len(sequence)]`.
    fn entry(&self, k: &Int) -> Int {
        let position: usize = usize::try_from(&mod_floor(k, &self.size())).unwrap_or(0);
        self.sequence[position].clone()
    }

    /// `N_m/denominator` modulo 2 on the class `residue` of `n` modulo
    /// `period` (a multiple of [`Self::period`]): `N_m` modulo
    /// `2*denominator` at an index of the class which is large enough
    /// (`angle`).
    fn angle(&self, residue: i64, period: &Int) -> Rat {
        let modulus: Int = int(2) * &self.denominator;
        let mut index: Int = mod_floor(&int(residue), period);
        let least: Int = &modulus + self.size();
        while &self.slope * &index + &self.shift < least {
            crate::timeout::check_infallible();
            index += period;
        }
        let m: Int = &self.slope * &index + &self.shift;
        let mut total: Int = Int::ZERO;
        let mut falling: Int = Int::ONE;
        let mut i: Int = Int::ZERO;
        while i < modulus {
            crate::timeout::check_infallible();
            let k: Int = &m - &i;
            // (the products modulo 2*denominator: only the residue of the sum is read)
            total = mod_floor(&(&total + self.entry(&k) * &falling), &modulus);
            falling = mod_floor(&(&falling * &k), &modulus);
            i += Int::ONE;
        }
        crate::numbers::rat_from_parts(total, self.denominator.clone())
    }

    /// `t_m` to the order [`TAIL_ORDER`] with the error term `error/(m +
    /// 1)**(order + 1)` on the class `residue` (`tail`).
    fn tail(&self, residue: i64, period: &Int, n: &Basic, error: &Basic) -> R {
        let m: Basic = add(&[
            mul(&[Basic::integer(self.slope.clone()), n.clone()])?,
            Basic::integer(self.shift.clone()),
        ])?;
        let index: Int = &self.slope * mod_floor(&int(residue), period) + &self.shift;
        let mut terms: Vec<Basic> = Vec::new();
        let mut rising: Basic = Basic::one();
        for i in 1..=TAIL_ORDER {
            rising = mul(&[rising, add(&[m.clone(), Basic::int(i)])?])?;
            terms.push(div(&Basic::integer(self.entry(&(&index + int(i)))), &rising)?);
        }
        let next: Basic = add(&[m, Basic::one()])?;
        terms.push(div(error, &pow(&next, &Basic::int(TAIL_ORDER + 1))?)?);
        add(&terms)
    }
}

/// The constants `sum(q_k/k!)` with a periodic integer sequence `q` which are
/// recognised, with one period of `q` (`_series_constants`).
fn series_constants() -> PolyResult<Vec<(Basic, Vec<i64>)>> {
    use crate::functions::elementary::exponential::exp;
    use crate::functions::elementary::hyperbolic::{cosh, sinh};
    use crate::functions::elementary::trigonometric::{cos, sin};
    let one: Basic = Basic::one();
    Ok(vec![
        (Basic::e(), vec![1]),
        (exp(&Basic::negative_one())?, vec![1, -1]),
        (sinh(&one)?, vec![0, 1]),
        (cosh(&one)?, vec![1, 0]),
        (sin(&one)?, vec![0, 1, 0, -1]),
        (cos(&one)?, vec![1, 0, -1, 0]),
    ])
}

/// `term` as `pi*c*gamma(m + 1)` ([`FactorialTerm`]), `None` when it is not
/// one (`_factorial_term`).
fn factorial_term(term: &Basic, n: &Basic) -> PolyResult<Option<FactorialTerm>> {
    let gammas: Vec<Basic> = crate::core::expr::factors_of(term)
        .into_iter()
        .filter(|factor| factor.is_function(Function::Gamma) && factor.has(n))
        .collect();
    if gammas.len() != 1 {
        return Ok(None);
    }
    let argument: &Basic = &gammas[0].args()[0];
    let coefficient: Basic = div(term, &gammas[0])?;
    if coefficient.has(n) {
        return Ok(None);
    }
    let Some((slope, shift)) = integer_linear(argument, n)? else {
        return Ok(None);
    };
    if slope < Int::ONE {
        return Ok(None);
    }
    let constants: Vec<(Basic, Vec<i64>)> = series_constants()?;
    let mut combination: BTreeMap<usize, Rat> = BTreeMap::new();
    for part in crate::core::expr::terms_of(&expand(&div(&coefficient, &Basic::pi())?)?) {
        let (rational, constant) = crate::core::expr::as_coeff_mul(&part);
        let Some(rational) = rational.as_rational() else {
            return Ok(None);
        };
        if constant == Basic::one() {
            // (a rational multiple of pi*m! is a multiple of 2*pi once m is large)
            continue;
        }
        let Some(position) = constants.iter().position(|(basis, _)| constant == *basis) else {
            return Ok(None);
        };
        let weight: &mut Rat = combination.entry(position).or_insert(Rat::ZERO);
        *weight = &*weight + rational;
    }
    combination.retain(|_, weight| *weight != Rat::ZERO);
    if combination.is_empty() {
        return Ok(None);
    }
    let mut denominator: Int = Int::ONE;
    let mut size: usize = 1;
    for (position, weight) in &combination {
        denominator = lcm(&denominator, &denom(weight));
        // (the periods are 1, 2 and 4: the longest is the common one)
        size = size.max(constants[*position].1.len());
    }
    let mut sequence: Vec<Int> = vec![Int::ZERO; size];
    for (position, weight) in &combination {
        let weights: &[i64] = &constants[*position].1;
        let multiple: Int = numer(weight) * (&denominator / denom(weight));
        for (i, entry) in sequence.iter_mut().enumerate() {
            *entry += &multiple * int(weights[i % weights.len()]);
        }
    }
    if sequence.iter().all(|entry| *entry == Int::ZERO) {
        return Ok(None);
    }
    let mut common: Int = denominator.clone();
    for entry in &sequence {
        common = gcd(&common, entry);
    }
    Ok(Some(FactorialTerm {
        sequence: sequence.iter().map(|entry| entry / &common).collect(),
        denominator: &denominator / &common,
        slope,
        shift: shift - Int::ONE,
    }))
}

/// `argument` as `slope*n + shift` with integers, `None` when it is not.
fn integer_linear(argument: &Basic, n: &Basic) -> PolyResult<Option<(Int, Int)>> {
    let slope: Basic = diff(argument, n)?;
    let shift: Basic = subs(argument, n, &Basic::zero())?;
    let (Some(a), Some(b)) = (integer_of(&slope), integer_of(&shift)) else {
        return Ok(None);
    };
    let left: Basic = sub(&sub(argument, &mul(&[slope, n.clone()])?)?, &shift)?;
    Ok(if expand(&left)? == Basic::zero() {
        Some((a, b))
    } else {
        None
    })
}

/// `_factorial_wave`.
fn factorial_wave(node: &Basic, n: &Basic) -> PolyResult<Option<ClassForm>> {
    let has_gamma = |e: &Basic| e.preorder().iter().any(|p| p.is_function(Function::Gamma));
    let argument: &Basic = &node.args()[0];
    if !has_gamma(argument) {
        return Ok(None);
    }
    let mut terms: Vec<FactorialTerm> = Vec::new();
    let mut rest: Vec<Basic> = Vec::new();
    for part in crate::core::expr::terms_of(&expand(argument)?) {
        let of_gamma: bool = has_gamma(&part);
        match if of_gamma { factorial_term(&part, n)? } else { None } {
            Some(found) => terms.push(found),
            None => {
                if of_gamma && part.has(n) {
                    return Ok(None);
                }
                rest.push(part);
            }
        }
    }
    let remainder: Basic = add(&rest)?;
    if terms.is_empty() || (remainder.has(n) && !finite_number(&limit_at_infinity(&remainder, n)?)) {
        return Ok(None);
    }
    let mut period: Int = Int::ONE;
    for term in &terms {
        period = lcm(&period, &term.period());
    }
    let errors: Vec<Basic> = terms
        .iter()
        .map(|_| crate::core::symbol::Dummy::new("delta", &[(Predicate::real, true)]).0)
        .collect();
    Ok(Some(ClassForm::FactorialWave {
        node: node.clone(),
        terms,
        errors,
        remainder,
        period,
        n: n.clone(),
    }))
}

/// `_polynomial_wave`.
fn polynomial_wave(node: &Basic, n: &Basic) -> PolyResult<Option<ClassForm>> {
    let trigonometric: bool = is_trigonometric(node);
    let argument: &Basic = &node.args()[0];
    let split: Option<Split> = if trigonometric {
        split_argument(argument, &Basic::pi(), n)?
    } else {
        // floor, ceiling, frac: a polynomial plus a real number
        if polynomial_part(argument, n)?.rest.has(n) {
            return Ok(None);
        }
        split_argument(argument, &Basic::one(), n)?.filter(|split| {
            is(&split.remainder, Predicate::extended_real) == Some(true)
                && crate::core::assumptions::is_number(&split.remainder)
        })
    };
    let Some(split) = split.filter(Split::is_periodic) else {
        return Ok(None);
    };
    let q: Int = common_denominator(&split.ratios);
    let whole: bool = trigonometric && !matches!(node.head(), Head::Function(Function::Tan | Function::Cot));
    Ok(Some(ClassForm::PolynomialWave {
        node: node.clone(),
        periodic: split.periodic,
        remainder: split.remainder,
        period: if whole { q * int(2) } else { q },
        n: n.clone(),
    }))
}

/// The powers `(-1)**p(n)` of `e` outside the sums whose exponent is not `m*n
/// + c` with integers `m`, `c` (those are split into the even and the odd
/// terms) (`_signs`).
fn signs(e: &Basic, n: &Basic) -> PolyResult<Vec<Basic>> {
    let inside: HashSet<Basic> = inside_sums(e, &Basic::is_pow);
    let mut nodes: Vec<Basic> = e.atoms(Some(&Basic::is_pow));
    nodes.retain(|node| !inside.contains(node));
    nodes.sort_by_cached_key(|node| node.to_string());
    let mut found: Vec<Basic> = Vec::new();
    for node in nodes {
        if node.args()[0] == Basic::negative_one()
            && node.args()[1].has(n)
            && crate::concrete::fouriersums::alternating_sign(&node, n)?.is_none()
        {
            found.push(node);
        }
    }
    Ok(found)
}

/// The nodes of `e` (outside sums, not in `handled`) which have a form on
/// every class of `n` modulo their period (see the module) (`class_forms`):
/// `frac(n/2)` takes the values 0 and 1/2, `sin(pi*sqrt(n**2 + 1))` is
/// `sin(pi*n - pi*sqrt(n**2 + 1))` at the odd `n`.
pub fn class_forms(e: &Basic, n: &Basic, handled: &HashSet<Basic>) -> PolyResult<Vec<ClassForm>> {
    let mut found: Vec<ClassForm> = Vec::new();
    for node in outside_sums(e, &|p| is_trigonometric(p) || is_integer_part(p), n) {
        if handled.contains(&node) {
            continue;
        }
        let mut form: Option<ClassForm> = None;
        if is_trigonometric(&node) {
            form = factorial_wave(&node, n)?;
        }
        if form.is_none() {
            form = polynomial_wave(&node, n)?;
        }
        found.extend(form);
    }
    for node in signs(e, n)? {
        if handled.contains(&node) {
            continue;
        }
        let split: Option<Split> = split_argument(&node.args()[1], &Basic::one(), n)?
            .filter(|split| split.is_periodic() && !split.remainder.has(n));
        let Some(split) = split else {
            continue;
        };
        found.push(ClassForm::PolynomialWave {
            period: int(2) * common_denominator(&split.ratios),
            node,
            periodic: split.periodic,
            remainder: split.remainder,
            n: n.clone(),
        });
    }
    let is_number_of_a_parity = |p: &Basic| {
        matches!(
            p.head(),
            Head::Function(Function::Bernoulli | Function::Euler | Function::Genocchi)
        )
    };
    for node in outside_sums(e, &is_number_of_a_parity, n) {
        if let Some((slope, _)) = integer_linear(&node.args()[0], n)? {
            if mod_floor(&slope, &int(2)) == Int::ONE {
                found.push(ClassForm::Parity { node });
            }
        }
    }
    Ok(found)
}

/// Whether the remainder tends to an infinity with differences tending to 0.
fn varies_slowly(remainder: &Basic, limit: &Option<Basic>, n: &Basic) -> PolyResult<bool> {
    let infinite: bool = limit
        .as_ref()
        .is_some_and(|l| matches!(l.head(), Head::Infinity | Head::NegativeInfinity));
    if !infinite {
        return Ok(false);
    }
    let next: Basic = subs(remainder, n, &add(&[n.clone(), Basic::one()])?)?;
    let step: Option<Basic> = limit_at_infinity(&sub(&next, remainder)?, n)?;
    Ok(step.is_some_and(|step| is(&step, Predicate::zero) == Some(true)))
}

/// Whether `a(n)` modulo `unit` is dense over the integers, or tends to a
/// finite limit (no oscillation); `false` when it is periodic or not decided
/// (`_dense_argument`).
fn dense_argument(a: &Basic, unit: &Basic, n: &Basic) -> PolyResult<bool> {
    let Some(split) = split_argument(a, unit, n)? else {
        return Ok(false);
    };
    if split.ratios.is_empty() {
        // o(n): a finite limit, or infinite with differences tending to 0
        if !split.remainder.has(n) {
            return Ok(true);
        }
        let limit: Option<Basic> = limit_at_infinity(&split.remainder, n)?;
        return Ok(finite_number(&limit) || varies_slowly(&split.remainder, &limit, n)?);
    }
    if split.is_periodic() {
        // periodic: dense only with a slowly varying remainder
        if !split.remainder.has(n) {
            return Ok(false);
        }
        let limit: Option<Basic> = limit_at_infinity(&split.remainder, n)?;
        return varies_slowly(&split.remainder, &limit, n);
    }
    // Weyl: equidistributed, and so with a remainder which converges
    Ok(!split.remainder.has(n) || finite_number(&limit_at_infinity(&split.remainder, n)?))
}

/// Whether every trigonometric function, `floor`, `ceiling` and `frac` of `n`
/// in `e` (outside sums) has an argument whose values are dense modulo the
/// period over the integers, or which converges (see the module): then the
/// bounds of the limit of the function are those of the sequence
/// (`dense_oscillations`). `sin(n**2)` and `sin(sqrt(n))` have,
/// `sin(pi*n/2)` and `sin(2**n)` have not.
pub fn dense_oscillations(e: &Basic, n: &Basic) -> PolyResult<bool> {
    for node in outside_sums(e, &|p| is_trigonometric(p) || is_integer_part(p), n) {
        let unit: Basic = if is_trigonometric(&node) {
            Basic::pi()
        } else {
            Basic::one()
        };
        if !dense_argument(&node.args()[0], &unit, n)? {
            return Ok(false);
        }
    }
    Ok(true)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `N_m = sum(m!/k!, k = 0..m)` for `E`: 1, 2, 5, 16, 65, 326, of the
    /// parity of `m + 1`.
    #[test]
    fn angle_of_a_factorial() {
        let term = FactorialTerm {
            sequence: vec![Int::ONE],
            denominator: Int::ONE,
            slope: Int::ONE,
            shift: Int::ZERO,
        };
        assert_eq!(term.period(), int(2));
        assert_eq!(term.angle(0, &int(2)), Rat::ONE);
        assert_eq!(term.angle(1, &int(2)), Rat::ZERO);
    }

    #[test]
    fn values_of_a_fractional_part() {
        let n: Basic = crate::core::symbol::Symbol::new("n", &[(Predicate::integer, true)]).0;
        let half: Basic = mul(&[Basic::half(), n.clone()]).unwrap();
        let e: Basic = crate::functions::elementary::integers::frac(&half).unwrap();
        let forms: Vec<ClassForm> = class_forms(&e, &n, &HashSet::new()).unwrap();
        assert_eq!(forms.len(), 1);
        assert_eq!(forms[0].period(), int(2));
        assert_eq!(forms[0].at(0).unwrap(), Basic::zero());
        assert_eq!(forms[0].at(1).unwrap(), Basic::half());
    }

    #[test]
    fn density_of_the_values() {
        use crate::functions::elementary::trigonometric::sin;
        let n: Basic =
            crate::core::symbol::Symbol::new("n", &[(Predicate::integer, true), (Predicate::positive, true)]).0;
        let dense = |argument: Basic| dense_oscillations(&sin(&argument).unwrap(), &n).unwrap();
        assert!(dense(pow(&n, &Basic::int(2)).unwrap()));
        assert!(dense(pow(&n, &Basic::half()).unwrap()));
        assert!(!dense(mul(&[Basic::pi(), n.clone(), Basic::half()]).unwrap()));
        assert!(!dense(pow(&Basic::int(2), &n).unwrap()));
    }
}
