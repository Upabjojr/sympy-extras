//! Fourier series, ported from `sympy_extras.series.fourier` (SymPy's
//! `sympy.series.fourier`): [`fourier_series`] computes the trigonometric
//! series of a function on an interval `(a, b)` as a [`FourierSeries`]
//! (the coefficients as formulas in a positive integer index) or, for a
//! trigonometric polynomial of the period, as a [`FiniteFourierSeries`]
//! (its coefficients read off, [`finite_check`] and
//! [`finite_fourier_series`]). The sum of a series and an expression which
//! is not a series of the same interval stays an `Add`, with the series as
//! a node ([`super::nodes`]).

// PORTED FROM SYMPY: sympy/series/fourier.py (SymPy 1.14)
// Copyright (c) 2006-2023 SymPy Development Team. BSD 3-clause license,
// see sympy_extras/LICENSE-SymPy.
// Changes: strict typing; the coefficients integrated for a positive
// integer index; FiniteFourierSeries split from FourierSeries and from its
// conversion (finite_fourier_series).

use std::collections::BTreeSet;
use std::sync::Arc;

use crate::core::assumptions::Predicate;
use crate::core::basic::{Basic, Head};
use crate::core::expr::is;
use crate::error::{value_error, PolyError, PolyResult};
use crate::series::sequences::{Seq, SeqFormula, SeqLimits};
use crate::series::series_class::SeriesBase;

type R = PolyResult<Basic>;

fn add(v: &[Basic]) -> R {
    crate::core::add::add(v)
}
fn sub(a: &Basic, b: &Basic) -> R {
    crate::core::add::sub(a, b)
}
fn mul(v: &[Basic]) -> R {
    crate::core::mul::mul(v)
}
fn div(a: &Basic, b: &Basic) -> R {
    crate::core::mul::div(a, b)
}
fn int(n: i64) -> Basic {
    Basic::int(n)
}
fn subs(e: &Basic, old: &Basic, new: &Basic) -> R {
    crate::core::subs::subs(e, old, new)
}
fn sin(e: &Basic) -> R {
    crate::functions::elementary::trigonometric::sin(e)
}
fn cos(e: &Basic) -> R {
    crate::functions::elementary::trigonometric::cos(e)
}
fn abs_(e: &Basic) -> R {
    crate::functions::elementary::complexes::abs_(e)
}

/// `isinstance(e, Number) and e == 0` (`_is_zero`).
fn is_zero(e: &Basic) -> bool {
    e.is_number_class() && *e == Basic::zero()
}

/// The terms of a sum after its number (`as_coeff_add()`).
fn coeff_add(e: &Basic) -> (Basic, Vec<Basic>) {
    let (number, rest) = crate::core::expr::as_coeff_add(e);
    let terms: Vec<Basic> = if rest == Basic::zero() {
        Vec::new()
    } else if rest.is_add() {
        rest.args().to_vec()
    } else {
        vec![rest]
    };
    (number, terms)
}

/// `Integral(f, (x, a, b))`, with the index `n` a positive integer when
/// given (`_integral`).
fn integral(f: &Basic, x: &Basic, a: &Basic, b: &Basic, n: Option<&Basic>) -> R {
    let options = crate::integrals::definite::Options::default();
    let facts: Vec<Basic> = match n {
        None => Vec::new(),
        Some(n) => vec![crate::assumptions::facts::element(n, &Basic::atom(Head::Naturals))?],
    };
    crate::integrals::definite::definite_integral(f, x, a, b, &facts, &options)
}

fn index() -> Basic {
    crate::core::symbol::Dummy::new("n", &[(Predicate::integer, true), (Predicate::positive, true)]).0
}

/// The limits `(x, start, stop)` of a Fourier series.
#[derive(Clone, Debug, PartialEq)]
pub struct FourierLimits {
    pub x: Basic,
    pub start: Basic,
    pub stop: Basic,
}

/// The limits as given to [`fourier_series`].
pub enum GivenLimits {
    Default,
    Range(Basic, Basic),
    Variable(Basic, Basic, Basic),
}

fn formula_seq(formula: &Basic, variable: &Basic) -> PolyResult<SeqFormula> {
    SeqFormula::new(
        formula,
        Some(&SeqLimits::Variable(variable.clone(), Basic::one(), Basic::oo())),
    )
}

fn zero_seq() -> PolyResult<SeqFormula> {
    SeqFormula::new(&Basic::zero(), Some(&SeqLimits::Range(Basic::one(), Basic::oo())))
}

/// The constant term and the sequence of the cosine terms of the Fourier
/// series of `func`, the index `n` a positive integer (`fourier_cos_seq`).
pub fn fourier_cos_seq(func: &Basic, limits: &FourierLimits, n: &Basic) -> PolyResult<(Basic, SeqFormula)> {
    let FourierLimits { x, start: a, stop: b } = limits;
    let l: Basic = sub(b, a)?;
    let cos_term: Basic = cos(&div(&mul(&[int(2), n.clone(), Basic::pi(), x.clone()])?, &l)?)?;
    let a0: Basic = div(&integral(func, x, a, b, None)?, &l)?;
    let coefficient: Basic = integral(&mul(&[func.clone(), cos_term.clone()])?, x, a, b, Some(n))?;
    let formula: Basic = div(&mul(&[int(2), cos_term, coefficient])?, &l)?;
    Ok((a0, formula_seq(&formula, n)?))
}

/// The sequence of the sine terms of the Fourier series of `func`
/// (`fourier_sin_seq`).
pub fn fourier_sin_seq(func: &Basic, limits: &FourierLimits, n: &Basic) -> PolyResult<SeqFormula> {
    let FourierLimits { x, start: a, stop: b } = limits;
    let l: Basic = sub(b, a)?;
    let sin_term: Basic = sin(&div(&mul(&[int(2), n.clone(), Basic::pi(), x.clone()])?, &l)?)?;
    let coefficient: Basic = integral(&mul(&[func.clone(), sin_term.clone()])?, x, a, b, Some(n))?;
    formula_seq(&div(&mul(&[int(2), sin_term, coefficient])?, &l)?, n)
}

/// The limits `(x, start, stop)`: `x` from `func` when not given, `(-pi,
/// pi)` by default; both ends bounded (`_process_limits`).
pub fn process_limits(func: &Basic, limits: &GivenLimits) -> PolyResult<FourierLimits> {
    let find_x = || -> R {
        let free: Vec<Basic> = func.free_symbols().into_iter().collect();
        if free.len() == 1 {
            return Ok(free[0].clone());
        }
        if free.is_empty() {
            return Ok(crate::core::symbol::Dummy::new("k", &[]).0);
        }
        Err(value_error(format!(
            " specify dummy variables for {}. If the function contains more than one free symbol, a dummy variable \
             should be supplied explicitly e.g. FourierSeries(m*n**2, (n, -pi, pi))",
            func
        )))
    };
    let (x, start, stop) = match limits {
        GivenLimits::Default => (find_x()?, crate::core::mul::neg(&Basic::pi())?, Basic::pi()),
        GivenLimits::Range(a, b) => (find_x()?, a.clone(), b.clone()),
        GivenLimits::Variable(x, a, b) => (x.clone(), a.clone(), b.clone()),
    };
    if !x.is_symbol() {
        return Err(value_error(format!(
            "Invalid limits given: ({}, {}, {})",
            x, start, stop
        )));
    }
    let unbounded = |e: &Basic| matches!(e.head(), Head::Infinity | Head::NegativeInfinity);
    if unbounded(&start) || unbounded(&stop) {
        return Err(value_error(
            "Both the start and end value should be bounded".to_string(),
        ));
    }
    Ok(FourierLimits { x, start, stop })
}

/// The wilds `a` (a nonzero integer) and `b` (free of `x`) of the
/// harmonics (`_harmonic_wilds`).
fn harmonic_wilds(x: &Basic) -> (Basic, Basic) {
    use crate::core::symbol::{Wild, WildProperty};
    let integer: WildProperty = Arc::new(|k: &Basic| is_integer_class(k));
    let nonzero: WildProperty = Arc::new(|k: &Basic| *k != Basic::zero());
    let xc: Basic = x.clone();
    let free: WildProperty = Arc::new(move |k: &Basic| !k.free_symbols().contains(&xc));
    let a: Basic = Wild::new("a", Vec::new(), vec![integer, nonzero], &[]).0;
    let b: Basic = Wild::new("b", Vec::new(), vec![free], &[]).0;
    (a, b)
}

fn bound(bindings: &[(Basic, Basic)], wild: &Basic) -> Option<Basic> {
    bindings.iter().find(|(w, _)| w == wild).map(|(_, v)| v.clone())
}

/// Whether `f` is a trigonometric polynomial of the period `2 L`, with its
/// form as a sum of sines and cosines of multiples of `pi x/L` (`f` itself
/// when it is not) (`finite_check`).
pub fn finite_check(f: &Basic, x: &Basic, l: &Basic) -> PolyResult<(bool, Basic)> {
    use crate::core::basic::Function;
    let (a, b) = harmonic_wilds(x);
    let pattern: Basic = add(&[mul(&[a, div(&Basic::pi(), l)?, x.clone()])?, b])?;
    let expr: Basic = crate::simplify::fu::sincos_to_sum(&crate::simplify::fu::tr2(&crate::simplify::fu::tr1(f)?)?)?;
    for s in coeff_add(&expr).1 {
        for t in crate::core::expr::as_coeff_mul_tuple(&s).1 {
            if !t.free_symbols().contains(x) {
                continue;
            }
            let harmonic: bool = matches!(t.head(), Head::Function(Function::Sin | Function::Cos))
                && crate::core::matching::match_pattern(&t.args()[0], &pattern, &[], false)?.is_some();
            if !harmonic {
                return Ok((false, f.clone()));
            }
        }
    }
    Ok((true, expr))
}

/// The substitution `old -> new` in a formula sequence; the bound variable
/// stays (`SeqFormula._subs`).
fn seq_subs(s: &SeqFormula, old: &Basic, new: &Basic) -> PolyResult<SeqFormula> {
    as_formula(Seq::Formula(s.clone()).subs(old, new)?)
}

fn as_formula(s: Seq) -> PolyResult<SeqFormula> {
    match s {
        Seq::Formula(f) => Ok(f),
        other => Err(PolyError::Type(format!(
            "a sequence of a formula is expected, got {}",
            other
        ))),
    }
}

/// The Fourier sine and cosine series of a function: `a0` and the
/// sequences `an`, `bn` of the cosine and sine terms (`FourierSeries`).
#[derive(Clone, Debug)]
pub struct FourierSeries {
    pub function: Basic,
    pub limits: FourierLimits,
    pub a0: Basic,
    pub an: SeqFormula,
    pub bn: SeqFormula,
}

/// A trigonometric polynomial as a Fourier series: the coefficients of
/// `cos(k pi x/L)` and `sin(k pi x/L)` by `k`, in the order found
/// (`FiniteFourierSeries`).
#[derive(Clone, Debug)]
pub struct FiniteFourierSeries {
    pub function: Basic,
    pub limits: FourierLimits,
    pub a0: Basic,
    pub an: Vec<(Basic, Basic)>,
    pub bn: Vec<(Basic, Basic)>,
}

/// What [`fourier_series`] and the operations on the series give.
#[derive(Clone, Debug)]
pub enum Fourier {
    /// The function itself (it does not depend on `x`).
    Expr(Basic),
    Series(FourierSeries),
    Finite(FiniteFourierSeries),
}

/// What the infinite and the finite Fourier series share (`_FourierBase`).
pub trait FourierBase: SeriesBase {
    fn limits(&self) -> &FourierLimits;
    fn function(&self) -> &Basic;
    fn a0(&self) -> &Basic;

    fn x(&self) -> &Basic {
        &self.limits().x
    }

    /// `(start, stop)` of the interval.
    fn period(&self) -> (Basic, Basic) {
        (self.limits().start.clone(), self.limits().stop.clone())
    }

    /// Half the period.
    fn half_period(&self) -> R {
        let (a, b) = self.period();
        div(&abs_(&sub(&b, &a)?)?, &int(2))
    }

    /// `s` checked free of `x` (`_check_free`).
    fn check_free(&self, s: &Basic) -> R {
        if s.free_symbols().contains(self.x()) {
            return Err(value_error(format!("'{}' should be independent of {}", s, self.x())));
        }
        Ok(s.clone())
    }

    /// The free symbols of the function and of the interval
    /// (`free_symbols`; those of the terms are among them).
    #[allow(clippy::mutable_key_type)]
    fn free_symbols(&self) -> BTreeSet<Basic> {
        let mut free: BTreeSet<Basic> = self.function().free_symbols();
        free.extend(self.limits().start.free_symbols());
        free.extend(self.limits().stop.free_symbols());
        free.insert(self.limits().x.clone());
        free.extend(self.a0().free_symbols());
        free
    }

    /// The interval of `f(s x)` (`_scaled_limits`).
    fn scaled_limits(&self, s: &Basic) -> PolyResult<FourierLimits> {
        let FourierLimits { x, start: a, stop: b } = self.limits();
        if is(s, Predicate::zero) == Some(true) {
            return Err(value_error(format!("the factor of {} is 0", x)));
        }
        let (a, b) = if is(s, Predicate::negative) == Some(true) {
            (b, a)
        } else {
            (a, b)
        };
        Ok(FourierLimits {
            x: x.clone(),
            start: div(a, s)?,
            stop: div(b, s)?,
        })
    }

    /// The series in the variable `x` (`_renamed`).
    fn renamed(&self, x: &Basic) -> PolyResult<Self>
    where
        Self: Sized;

    /// `other` in the variable of this series, when both have the same
    /// interval; `None` when they have the same period on other intervals,
    /// or `other` has the variable as a parameter (`_addend`).
    fn addend<S: FourierBase + Clone>(&self, other: &S) -> PolyResult<Option<S>>
    where
        Self: Sized,
    {
        if self.period() != other.period() {
            let difference: Basic = sub(&self.half_period()?, &other.half_period()?)?;
            if crate::core::function::expand_method(&difference)? == Basic::zero() {
                return Ok(None);
            }
            return Err(value_error("Both the series should have same periods".to_string()));
        }
        let x: &Basic = self.x();
        if x == other.x() {
            return Ok(Some(other.clone()));
        }
        if other.free_symbols().contains(x) {
            return Ok(None);
        }
        other.renamed(x).map(Some)
    }

    /// The sum of the first `n` nonzero terms; all the terms of a finite
    /// series for `n` `None` (`truncate(oo)`).
    fn truncate(&self, n: Option<usize>) -> R {
        let bound: Option<i64> = self.length_bound()?;
        let mut terms: Vec<Basic> = Vec::new();
        let mut i: i64 = 0;
        while bound.map_or(true, |b| i < b) {
            if n.is_some_and(|limit| terms.len() == limit) {
                break;
            }
            let t: Basic = self.item(i)?;
            if !is_zero(&t) {
                terms.push(t);
            }
            i += 1;
        }
        add(&terms)
    }

    /// The sigma-approximation of order `n` (`sigma_approximation`): the
    /// terms of degree below `n` multiplied by Lanczos' factors `sinc(pi*k/n)`.
    fn sigma_approximation(&self, n: usize) -> R {
        let bound: Option<i64> = self.length_bound()?;
        let count: i64 = match bound {
            Some(b) => b.min(n as i64),
            None => n as i64,
        };
        let mut terms: Vec<Basic> = Vec::new();
        for i in 0..count {
            let t: Basic = self.item(i)?;
            if is_zero(&t) {
                continue;
            }
            let factor: Basic = crate::functions::elementary::trigonometric::sinc(&crate::core::mul::mul(&[
                Basic::pi(),
                Basic::from_rational(crate::numbers::rat(i, n as i64)),
            ])?)?;
            terms.push(crate::core::mul::mul(&[factor, t])?);
        }
        add(&terms)
    }

    /// The sum of the series at `point`: the mean of the one-sided limits of
    /// the periodic extension of the function there (Dirichlet's theorem;
    /// the mean of its values at the two ends of the interval at an end),
    /// [`crate::series::fouriercoefficients::fourier_sum_at`] (`sum_at`).
    fn sum_at(&self, point: &Basic) -> R {
        let FourierLimits { x, start, stop } = self.limits();
        crate::series::fouriercoefficients::fourier_sum_at(self.function(), x, (start, stop), point, &[])
    }

    /// The first nonzero term (`_eval_as_leading_term`).
    fn leading_term(&self) -> R {
        let bound: Option<i64> = self.length_bound()?;
        let mut i: i64 = 0;
        while bound.map_or(true, |b| i < b) {
            let t: Basic = self.item(i)?;
            if !is_zero(&t) {
                return Ok(t);
            }
            i += 1;
        }
        Ok(Basic::zero())
    }
}

impl SeriesBase for FourierSeries {
    fn start(&self) -> R {
        Ok(Basic::zero())
    }
    fn stop(&self) -> R {
        Ok(Basic::oo())
    }
    fn length(&self) -> R {
        Ok(Basic::oo())
    }
    fn eval_term(&self, pt: &Basic) -> R {
        if *pt == Basic::zero() {
            return Ok(self.a0.clone());
        }
        add(&[
            Seq::Formula(self.an.clone()).coeff(pt)?,
            Seq::Formula(self.bn.clone()).coeff(pt)?,
        ])
    }
}

impl FourierBase for FourierSeries {
    fn renamed(&self, x: &Basic) -> PolyResult<FourierSeries> {
        // (the terms too: SymPy renames the variable in the function only)
        self.on(
            x,
            FourierLimits {
                x: x.clone(),
                start: self.limits.start.clone(),
                stop: self.limits.stop.clone(),
            },
        )
    }
    fn limits(&self) -> &FourierLimits {
        &self.limits
    }
    fn function(&self) -> &Basic {
        &self.function
    }
    fn a0(&self) -> &Basic {
        &self.a0
    }
}

impl FourierSeries {
    fn make(&self, function: Basic, a0: Basic, an: SeqFormula, bn: SeqFormula) -> FourierSeries {
        FourierSeries {
            function,
            limits: self.limits.clone(),
            a0,
            an,
            bn,
        }
    }

    /// The series of `f(x) + s`, `s` free of `x` (`shift`).
    pub fn shift(&self, s: &Basic) -> PolyResult<FourierSeries> {
        let e: Basic = self.check_free(s)?;
        Ok(self.make(
            add(&[self.function.clone(), e.clone()])?,
            add(&[self.a0.clone(), e])?,
            self.an.clone(),
            self.bn.clone(),
        ))
    }

    /// The series with `new` for its variable, on the interval `limits`.
    fn on(&self, new: &Basic, limits: FourierLimits) -> PolyResult<FourierSeries> {
        let x: &Basic = &self.limits.x;
        Ok(FourierSeries {
            function: subs(&self.function, x, new)?,
            limits,
            a0: self.a0.clone(),
            an: seq_subs(&self.an, x, new)?,
            bn: seq_subs(&self.bn, x, new)?,
        })
    }

    /// The series of `f(x + s)`, `s` free of `x` (`shiftx`).
    pub fn shiftx(&self, s: &Basic) -> PolyResult<FourierSeries> {
        let e: Basic = self.check_free(s)?;
        // (on the interval moved with the function: SymPy keeps the interval, for which the series of f(x + s) is
        // another, and s.shiftx(1) - s.shift(1) was 0 for the series of x)
        let FourierLimits { x, start: a, stop: b } = &self.limits;
        let moved: FourierLimits = FourierLimits {
            x: x.clone(),
            start: sub(a, &e)?,
            stop: sub(b, &e)?,
        };
        self.on(&add(&[x.clone(), e])?, moved)
    }

    /// The series of `s f(x)`, `s` free of `x` (`scale`).
    pub fn scale(&self, s: &Basic) -> PolyResult<FourierSeries> {
        let e: Basic = self.check_free(s)?;
        let an: SeqFormula = as_formula(Seq::Formula(self.an.clone()).coeff_mul(&e)?)?;
        let bn: SeqFormula = as_formula(Seq::Formula(self.bn.clone()).coeff_mul(&e)?)?;
        Ok(self.make(
            mul(&[self.function.clone(), e.clone()])?,
            mul(&[self.a0.clone(), e])?,
            an,
            bn,
        ))
    }

    /// The series of `f(s x)`, `s` free of `x` (`scalex`).
    pub fn scalex(&self, s: &Basic) -> PolyResult<FourierSeries> {
        let e: Basic = self.check_free(s)?;
        self.on(&mul(&[self.limits.x.clone(), e.clone()])?, self.scaled_limits(&e)?)
    }

    /// `-self`.
    pub fn neg(&self) -> PolyResult<FourierSeries> {
        self.scale(&int(-1))
    }

    /// The sum with a series on the same interval, a finite one as an
    /// infinite one, the unevaluated sum with any other expression
    /// (`__add__`).
    pub fn plus(&self, other: &Fourier) -> PolyResult<Fourier> {
        let added: Option<FourierSeries> = match other {
            Fourier::Series(o) => self.addend(o)?,
            Fourier::Finite(o) => match self.addend(o)? {
                Some(o) => Some(o.as_infinite()?),
                None => None,
            },
            Fourier::Expr(_) => None,
        };
        let Some(added) = added else {
            return add(&[self.as_basic(), other.as_basic()]).map(Fourier::Expr);
        };
        let function: Basic = add(&[self.function.clone(), added.function.clone()])?;
        if !function.free_symbols().contains(&self.limits.x) {
            return Ok(Fourier::Expr(function));
        }
        let an: SeqFormula = as_formula(Seq::Formula(self.an.clone()).plus(&Seq::Formula(added.an))?)?;
        let bn: SeqFormula = as_formula(Seq::Formula(self.bn.clone()).plus(&Seq::Formula(added.bn))?)?;
        Ok(Fourier::Series(self.make(
            function,
            add(&[self.a0.clone(), added.a0])?,
            an,
            bn,
        )))
    }

    /// `self - other`.
    pub fn minus(&self, other: &Fourier) -> PolyResult<Fourier> {
        self.plus(&other.neg()?)
    }
}

impl Fourier {
    /// `-self`.
    pub fn neg(&self) -> PolyResult<Fourier> {
        Ok(match self {
            Fourier::Expr(e) => Fourier::Expr(crate::core::mul::neg(e)?),
            Fourier::Series(s) => Fourier::Series(s.neg()?),
            Fourier::Finite(s) => Fourier::Finite(s.neg()?),
        })
    }
}

/// `isinstance(e, Integer)`.
fn is_integer_class(e: &Basic) -> bool {
    matches!(
        e.head(),
        Head::Rational {
            integer_class: true,
            ..
        }
    )
}

fn get(pairs: &[(Basic, Basic)], k: &Basic) -> Basic {
    pairs
        .iter()
        .find(|(key, _)| key == k)
        .map_or_else(Basic::zero, |(_, v)| v.clone())
}

fn as_small_integer(e: &Basic) -> Option<i64> {
    if !is_integer_class(e) {
        return None;
    }
    e.to_string().parse::<i64>().ok()
}

impl SeriesBase for FiniteFourierSeries {
    fn start(&self) -> R {
        Ok(Basic::zero())
    }
    fn stop(&self) -> R {
        let keys: Vec<i64> = self
            .an
            .iter()
            .chain(&self.bn)
            .filter_map(|(k, _)| as_small_integer(k))
            .collect();
        let length: i64 = i64::from(!is_zero(&self.a0)) + keys.iter().copied().max().unwrap_or(0) + 1;
        Ok(int(length))
    }
    fn length(&self) -> R {
        sub(&SeriesBase::stop(self)?, &SeriesBase::start(self)?)
    }
    fn eval_term(&self, pt: &Basic) -> R {
        if *pt == Basic::zero() {
            return Ok(self.a0.clone());
        }
        add(&[self.eval_part(pt, &self.an, &cos)?, self.eval_part(pt, &self.bn, &sin)?])
    }
}

impl FourierBase for FiniteFourierSeries {
    fn renamed(&self, x: &Basic) -> PolyResult<FiniteFourierSeries> {
        Ok(FiniteFourierSeries {
            function: subs(&self.function, &self.limits.x, x)?,
            limits: FourierLimits {
                x: x.clone(),
                start: self.limits.start.clone(),
                stop: self.limits.stop.clone(),
            },
            a0: self.a0.clone(),
            an: self.an.clone(),
            bn: self.bn.clone(),
        })
    }
    fn limits(&self) -> &FourierLimits {
        &self.limits
    }
    fn function(&self) -> &Basic {
        &self.function
    }
    fn a0(&self) -> &Basic {
        &self.a0
    }
}

impl FiniteFourierSeries {
    /// The term of index `k` of the cosines (`keys` the coefficients `an`,
    /// `wave` the cosine) or of the sines (`_eval_part`).
    fn eval_part(&self, k: &Basic, keys: &[(Basic, Basic)], wave: &dyn Fn(&Basic) -> R) -> R {
        let angle: Basic = mul(&[
            k.clone(),
            div(&Basic::pi(), &self.half_period()?)?,
            self.limits.x.clone(),
        ])?;
        mul(&[get(keys, k), wave(&angle)?])
    }

    /// The same series with sequences of terms, `0` past the last
    /// (`as_infinite`).
    pub fn as_infinite(&self) -> PolyResult<FourierSeries> {
        let n: Basic = index();
        let terms = |keys: &[(Basic, Basic)], wave: &dyn Fn(&Basic) -> R| -> PolyResult<SeqFormula> {
            if keys.is_empty() {
                return formula_seq(&Basic::zero(), &n);
            }
            let mut pairs: Vec<(Basic, Basic)> = Vec::new();
            for (k, _) in keys {
                pairs.push((self.eval_part(k, keys, wave)?, crate::core::relational::eq(&n, k)?));
            }
            pairs.push((Basic::zero(), crate::core::logic::true_()));
            formula_seq(&crate::functions::elementary::piecewise::piecewise(&pairs)?, &n)
        };
        Ok(FourierSeries {
            function: self.function.clone(),
            limits: self.limits.clone(),
            a0: self.a0.clone(),
            an: terms(&self.an, &cos)?,
            bn: terms(&self.bn, &sin)?,
        })
    }

    /// The series of `f(x) + s`, `s` free of `x` (`shift`).
    pub fn shift(&self, s: &Basic) -> PolyResult<FiniteFourierSeries> {
        let e: Basic = self.check_free(s)?;
        Ok(FiniteFourierSeries {
            function: add(&[self.function.clone(), e.clone()])?,
            limits: self.limits.clone(),
            a0: add(&[self.a0.clone(), e])?,
            an: self.an.clone(),
            bn: self.bn.clone(),
        })
    }

    /// The series of `f(x + s)`, `s` free of `x` (`shiftx`).
    pub fn shiftx(&self, s: &Basic) -> PolyResult<FiniteFourierSeries> {
        let e: Basic = self.check_free(s)?;
        let x: &Basic = &self.limits.x;
        let new: Basic = add(&[x.clone(), e])?;
        finite_fourier_series(
            &subs(&self.function, x, &new)?,
            &self.limits,
            &subs(&self.truncate(None)?, x, &new)?,
        )
    }

    /// The series of `s f(x)`, `s` free of `x` (`scale`).
    pub fn scale(&self, s: &Basic) -> PolyResult<FiniteFourierSeries> {
        let e: Basic = self.check_free(s)?;
        finite_fourier_series(
            &mul(&[self.function.clone(), e.clone()])?,
            &self.limits,
            &mul(&[self.truncate(None)?, e])?,
        )
    }

    /// The series of `f(s x)`, `s` free of `x` (`scalex`).
    pub fn scalex(&self, s: &Basic) -> PolyResult<FiniteFourierSeries> {
        let e: Basic = self.check_free(s)?;
        let x: &Basic = &self.limits.x;
        let limits: FourierLimits = if is_integer_class(&e) && !is_zero(&e) {
            self.limits.clone()
        } else {
            self.scaled_limits(&e)?
        };
        let new: Basic = mul(&[x.clone(), e])?;
        finite_fourier_series(
            &subs(&self.function, x, &new)?,
            &limits,
            &subs(&self.truncate(None)?, x, &new)?,
        )
    }

    /// `-self`.
    pub fn neg(&self) -> PolyResult<FiniteFourierSeries> {
        self.scale(&int(-1))
    }

    /// The sum with a series on the same interval (`__add__`): with an
    /// infinite one the infinite series of the sum, with a finite one the
    /// series of the sum, the unevaluated sum with any other expression.
    pub fn plus(&self, other: &Fourier) -> PolyResult<Fourier> {
        match other {
            Fourier::Series(_) => self.as_infinite()?.plus(other),
            Fourier::Finite(o) => {
                let Some(added) = self.addend(o)? else {
                    return add(&[self.as_basic(), other.as_basic()]).map(Fourier::Expr);
                };
                let function: Basic = add(&[self.function.clone(), added.function])?;
                if !function.free_symbols().contains(&self.limits.x) {
                    return Ok(Fourier::Expr(function));
                }
                fourier_series(&function, &limits_given(&self.limits), true)
            }
            Fourier::Expr(o) => add(&[self.as_basic(), o.clone()]).map(Fourier::Expr),
        }
    }
}

fn limits_given(l: &FourierLimits) -> GivenLimits {
    GivenLimits::Variable(l.x.clone(), l.start.clone(), l.stop.clone())
}

/// The finite Fourier series of `f` whose trigonometric polynomial (in
/// sines and cosines of multiples of `pi x/L`) is `expr`: the coefficients
/// read off after the angles are expanded (`TR10`)
/// (`FiniteFourierSeries.__new__`).
pub fn finite_fourier_series(f: &Basic, limits: &FourierLimits, expr: &Basic) -> PolyResult<FiniteFourierSeries> {
    let x: &Basic = &limits.x;
    let (c, rest) = coeff_add(expr);
    let mut parts: Vec<Basic> = vec![c];
    for t in &rest {
        parts.push(crate::simplify::fu::tr10(t, true)?);
    }
    let rexpr: Basic = add(&parts)?;
    let hints = crate::core::function::Hints {
        trig: false,
        power_base: false,
        power_exp: false,
        log: false,
        ..crate::core::function::Hints::DEFAULT
    };
    let expanded: Basic = crate::core::function::expand_with(&rexpr, true, hints)?;
    let (number, terms) = coeff_add(&expanded);
    let mut a0: Basic = number;
    let l: Basic = div(&abs_(&sub(&limits.stop, &limits.start)?)?, &int(2))?;
    let (a, b) = harmonic_wilds(x);
    let angle: Basic = mul(&[a.clone(), div(&Basic::pi(), &l)?, x.clone()])?;
    let cos_pattern: Basic = mul(&[b.clone(), cos(&angle)?])?;
    let sin_pattern: Basic = mul(&[b.clone(), sin(&angle)?])?;
    let mut an: Vec<(Basic, Basic)> = Vec::new();
    let mut bn: Vec<(Basic, Basic)> = Vec::new();
    let accumulate = |pairs: &mut Vec<(Basic, Basic)>, k: Basic, v: Basic| -> PolyResult<()> {
        match pairs.iter_mut().find(|(key, _)| *key == k) {
            Some(entry) => entry.1 = add(&[v, entry.1.clone()])?,
            None => pairs.push((k, v)),
        }
        Ok(())
    };
    for p in &terms {
        let t = crate::core::matching::match_pattern(p, &cos_pattern, &[], false)?;
        let q = crate::core::matching::match_pattern(p, &sin_pattern, &[], false)?;
        if let Some(t) = t.filter(|t| !t.is_empty()) {
            let (Some(k), Some(v)) = (bound(&t, &a), bound(&t, &b)) else {
                return Err(value_error("a harmonic without its multiple".to_string()));
            };
            accumulate(&mut an, k, v)?;
        } else if let Some(q) = q.filter(|q| !q.is_empty()) {
            let (Some(k), Some(v)) = (bound(&q, &a), bound(&q, &b)) else {
                return Err(value_error("a harmonic without its multiple".to_string()));
            };
            accumulate(&mut bn, k, v)?;
        } else {
            a0 = add(&[a0, p.clone()])?;
        }
    }
    Ok(FiniteFourierSeries {
        function: f.clone(),
        limits: limits.clone(),
        a0,
        an,
        bn,
    })
}

/// `coefficient*wave`, distributed over the branches of a `Piecewise`
/// coefficient (the cases of the isolated values of the index)
/// (`_times_wave`).
fn times_wave(coefficient: &Basic, wave: &Basic) -> R {
    if !matches!(coefficient.head(), Head::Piecewise) {
        return mul(&[coefficient.clone(), wave.clone()]);
    }
    crate::series::fouriercoefficients::map_branches(coefficient, &|value| mul(&[value.clone(), wave.clone()]))
}

/// `e` with the common factors of its numerator taken out, branch by branch
/// in a `Piecewise` (the forms of the definite integrals: `2*(-1)**n*(6 -
/// pi**2*n**2)/(pi**3*n**3)`) (`_factored`).
fn factored(e: &Basic) -> R {
    if matches!(e.head(), Head::Piecewise) {
        return crate::series::fouriercoefficients::map_branches(e, &factored);
    }
    let (numerator, denominator) = crate::core::expr::as_numer_denom(e)?;
    div(
        &crate::core::exprtools::factor_terms(&numerator, false, false, false, true)?,
        &denominator,
    )
}

/// The series from the coefficients of
/// [`crate::series::fouriercoefficients::fourier_coefficients`] (piecewise
/// exponential-trigonometric polynomials: closed forms with the cases of the
/// isolated values of the index), `None` for another function
/// (`_closed_form`).
fn closed_form(f: &Basic, lims: &FourierLimits, n: &Basic) -> PolyResult<Option<FourierSeries>> {
    let FourierLimits { x, start, stop } = lims;
    let found = match crate::series::fouriercoefficients::fourier_coefficients(f, x, (start, stop), Some(n), &[]) {
        Ok(found) => found,
        Err(PolyError::NotImplemented(m)) if !m.starts_with(crate::error::NOT_PORTED_PREFIX) => return Ok(None),
        Err(e) => return Err(e),
    };
    let angle: Basic = mul(&[mul(&[n.clone(), found.omega.clone()])?, x.clone()])?;
    // an odd or even function on a symmetric interval gets the same zero sequences (without an index) as from
    // the integrals below
    let symmetric: bool = is(&add(&[start.clone(), stop.clone()])?, Predicate::zero) == Some(true);
    let (mut odd, mut even): (bool, bool) = (false, false);
    if symmetric {
        let reflected: Basic = subs(f, x, &crate::core::mul::neg(x)?)?;
        odd = *f == crate::core::mul::neg(&reflected)?;
        even = *f == reflected && !odd;
    }
    let an: SeqFormula = if odd {
        zero_seq()?
    } else {
        formula_seq(&times_wave(&factored(&found.an)?, &cos(&angle)?)?, n)?
    };
    let bn: SeqFormula = if even {
        zero_seq()?
    } else {
        formula_seq(&times_wave(&factored(&found.bn)?, &sin(&angle)?)?, n)?
    };
    Ok(Some(FourierSeries {
        function: f.clone(),
        limits: lims.clone(),
        a0: div(&factored(&found.a0)?, &int(2))?,
        an,
        bn,
    }))
}

/// The Fourier trigonometric series of `f` on `(start, stop)` (`(-pi,
/// pi)` by default): a finite series for a trigonometric polynomial of the
/// period (with `finite`), an infinite one otherwise; `f` itself when it
/// does not depend on `x`. The coefficients of a piecewise
/// exponential-trigonometric polynomial are the closed forms of
/// [`crate::series::fouriercoefficients::fourier_coefficients`], with a
/// `Piecewise` case for each isolated value of the index where the general
/// formula fails (`x*sin(x)` at `n = 1`); those of another function are
/// definite integrals with the index a positive integer
/// (`fourier_series`).
pub fn fourier_series(f: &Basic, limits: &GivenLimits, finite: bool) -> PolyResult<Fourier> {
    let lims: FourierLimits = process_limits(f, limits)?;
    let FourierLimits { x, start, stop } = &lims;
    if !f.free_symbols().contains(x) {
        return Ok(Fourier::Expr(f.clone()));
    }
    if finite {
        let l: Basic = div(&abs_(&sub(stop, start)?)?, &int(2))?;
        let (is_finite, res_f) = finite_check(f, x, &l)?;
        if is_finite {
            return Ok(Fourier::Finite(finite_fourier_series(f, &lims, &res_f)?));
        }
    }
    let n: Basic = index();
    if let Some(closed) = closed_form(f, &lims, &n)? {
        return Ok(Fourier::Series(closed));
    }
    let center: Basic = div(&add(&[start.clone(), stop.clone()])?, &int(2))?;
    if is(&center, Predicate::zero) == Some(true) {
        let neg_f: Basic = subs(f, x, &crate::core::mul::neg(x)?)?;
        if *f == neg_f {
            let (a0, an) = fourier_cos_seq(f, &lims, &n)?;
            return Ok(Fourier::Series(FourierSeries {
                function: f.clone(),
                limits: lims,
                a0,
                an,
                bn: zero_seq()?,
            }));
        }
        if *f == crate::core::mul::neg(&neg_f)? {
            let bn: SeqFormula = fourier_sin_seq(f, &lims, &n)?;
            return Ok(Fourier::Series(FourierSeries {
                function: f.clone(),
                limits: lims,
                a0: Basic::zero(),
                an: zero_seq()?,
                bn,
            }));
        }
    }
    let (a0, an) = fourier_cos_seq(f, &lims, &n)?;
    let bn: SeqFormula = fourier_sin_seq(f, &lims, &n)?;
    Ok(Fourier::Series(FourierSeries {
        function: f.clone(),
        limits: lims,
        a0,
        an,
        bn,
    }))
}

/// `_half_range`.
fn half_range(f: &Basic, limits: &GivenLimits, kind: &str) -> PolyResult<FourierSeries> {
    use crate::series::fouriercoefficients::half_range_coefficients;
    let FourierLimits { x, start, stop } = process_limits(f, limits)?;
    if start != Basic::zero() {
        return Err(value_error("a half-range series is on an interval (0, L)".to_string()));
    }
    let n: Basic = index();
    let found = half_range_coefficients(f, &x, (&start, &stop), kind, Some(&n), &[])?;
    let reflected: Basic = subs(f, &x, &crate::core::mul::neg(&x)?)?;
    let angle: Basic = mul(&[mul(&[n.clone(), found.omega.clone()])?, x.clone()])?;
    let sine: bool = kind == "sine";
    let below: Basic = if sine {
        crate::core::mul::neg(&reflected)?
    } else {
        reflected
    };
    let extension: Basic = crate::functions::elementary::piecewise::piecewise(&[
        (below, crate::core::relational::lt(&x, &Basic::zero())?),
        (f.clone(), crate::core::logic::true_()),
    ])?;
    let none: SeqFormula = formula_seq(&Basic::zero(), &n)?;
    let (a0, an, bn): (Basic, SeqFormula, SeqFormula) = if sine {
        (
            Basic::zero(),
            none,
            formula_seq(&times_wave(&found.bn, &sin(&angle)?)?, &n)?,
        )
    } else {
        (
            div(&found.a0, &int(2))?,
            formula_seq(&times_wave(&found.an, &cos(&angle)?)?, &n)?,
            none,
        )
    };
    Ok(FourierSeries {
        function: extension,
        limits: FourierLimits {
            x,
            start: crate::core::mul::neg(&stop)?,
            stop,
        },
        a0,
        an,
        bn,
    })
}

/// The half-range sine series of `f` on `(0, L)`: the Fourier series on `(-L,
/// L)` of the odd extension of `f` (its function), `sum(b_n sin(n pi x/L))`
/// with `b_n = 2/L int_0^L f(x) sin(n pi x/L) dx`
/// ([`crate::series::fouriercoefficients::half_range_coefficients`])
/// (`fourier_sine_series`).
pub fn fourier_sine_series(f: &Basic, limits: &GivenLimits) -> PolyResult<FourierSeries> {
    half_range(f, limits, "sine")
}

/// The half-range cosine series of `f` on `(0, L)`: the Fourier series on
/// `(-L, L)` of the even extension of `f`, `a_0/2 + sum(a_n cos(n pi x/L))`
/// with `a_n = 2/L int_0^L f(x) cos(n pi x/L) dx` (`fourier_cosine_series`).
pub fn fourier_cosine_series(f: &Basic, limits: &GivenLimits) -> PolyResult<FourierSeries> {
    half_range(f, limits, "cosine")
}
