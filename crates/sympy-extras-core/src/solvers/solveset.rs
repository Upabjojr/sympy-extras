//! Port of `sympy_extras/solvers/solveset.py`: SymPy's `solveset` of one
//! relation in one unknown over the real or the complex numbers (the
//! cases the callers of the package meet): rational relations with
//! numbers as coefficients by all the roots of the numerator, the real
//! ones told apart exactly or by reliable values and the signs between
//! them; with parameters, the roots of an equation, linear inequalities
//! and even binomials; transcendental relations by
//! [`super::transcendental`]; the inverse images of the periodic functions
//! over the complex numbers; an equation rational in trigonometric and
//! hyperbolic functions of linear arguments written with exponentials
//! (SymPy's `_solve_trig1`), a sum of logarithms of rational functions (the
//! roots of their product at which the principal logarithms add up to the
//! right side). A root which `solve_equation` gives under a condition on the
//! parameters is the `ConditionSet` of that root under its condition. A
//! `ConditionSet` of the relation when it is not solved.

use crate::core::assumptions::Predicate;
use crate::core::basic::{Basic, Function, Head, RelOp};
use crate::core::expr::is;
use crate::error::{PolyError, PolyResult, NOT_PORTED_PREFIX};
use crate::sets::conditionset::condition_set;
use crate::sets::sets::{complement, empty_set, finite_set, intersection, interval, reals, union};
use crate::solvers::transcendental::{complex_argument, solve_complex_exponential};

type R = PolyResult<Basic>;

fn sub(a: &Basic, b: &Basic) -> R {
    crate::core::add::sub(a, b)
}
fn add2(a: &Basic, b: &Basic) -> R {
    crate::core::add::add(&[a.clone(), b.clone()])
}
fn mul2(a: &Basic, b: &Basic) -> R {
    crate::core::mul::mul(&[a.clone(), b.clone()])
}
fn div(a: &Basic, b: &Basic) -> R {
    crate::core::mul::div(a, b)
}
fn neg(a: &Basic) -> R {
    crate::core::mul::neg(a)
}
fn yes(e: &Basic, p: Predicate) -> bool {
    is(e, p) == Some(true)
}
fn hints() -> crate::core::function::Hints {
    crate::core::function::Hints {
        mul: false,
        multinomial: false,
        power_base: false,
        power_exp: false,
        log: false,
        force: false,
        complex: false,
        trig: false,
        func: false,
    }
}

fn fraction(f: &Basic) -> PolyResult<(Basic, Basic)> {
    crate::simplify::radsimp::fraction(&crate::polys::rationaltools::together(f, false, true)?)
}

fn int(n: i64) -> Basic {
    Basic::int(n)
}
fn complexes() -> Basic {
    Basic::atom(Head::Complexes)
}
fn integers() -> Basic {
    Basic::atom(Head::Integers)
}
fn tuple(items: Vec<Basic>) -> Basic {
    Basic::new(Head::Tuple, items)
}
/// The unevaluated `Ne(e, value)`.
fn ne_node(e: &Basic, value: &Basic) -> Basic {
    crate::core::relational::rel(RelOp::Ne, e, value)
}
/// `Eq(e, 0)`, evaluated.
fn is_zero_relation(e: &Basic) -> R {
    crate::core::relational::eq(e, &Basic::zero())
}
fn is_zero_node(e: &Basic) -> Basic {
    crate::core::relational::rel(RelOp::Eq, e, &Basic::zero())
}
fn is_false(e: &Basic) -> bool {
    matches!(e.head(), Head::BooleanFalse)
}
fn is_true(e: &Basic) -> bool {
    matches!(e.head(), Head::BooleanTrue)
}
/// `e` with one node replaced, evaluated (`_xreplace_evaluated`).
#[allow(clippy::mutable_key_type)]
fn put(e: &Basic, old: &Basic, new: &Basic) -> R {
    let rule: std::collections::HashMap<Basic, Basic> = std::collections::HashMap::from([(old.clone(), new.clone())]);
    crate::core::function::xreplace_evaluated(e, &rule)
}
fn cancel(e: &Basic) -> R {
    crate::polys::polytools::cancel(e, &[])
}
fn finite_or_empty(elements: &[Basic]) -> Basic {
    if elements.is_empty() {
        empty_set()
    } else {
        finite_set(elements)
    }
}
fn sorted_symbols(e: &Basic) -> Vec<Basic> {
    let mut found: Vec<Basic> = e.free_symbols().into_iter().collect();
    found.sort_by_cached_key(crate::core::symbol::name_key);
    found
}
fn coefficient(cs: &[(i64, Basic)], k: i64) -> Basic {
    cs.iter()
        .find(|(d, _)| *d == k)
        .map(|(_, c)| c.clone())
        .unwrap_or_else(Basic::zero)
}

/// The parts of the bases of the negative powers of `f` with `x` in them
/// which are not factors of `denominator` (the denominator of `f` brought
/// together, where `x**2/x` became `x`), and the arguments of its logarithms
/// with `x` in them, which expanding may have cancelled (`log(x) - log(2*x) +
/// log(2)` is 0, but not at `x = 0`, sympy/sympy#31254): `f` is not defined
/// where they vanish either (`_cancelled_denominators`).
fn cancelled_denominators(f: &Basic, x: &Basic, denominator: &Basic) -> PolyResult<Vec<Basic>> {
    let mut found: Vec<Basic> = Vec::new();
    for lg in f.atoms(Some(&|e: &Basic| e.is_function(Function::Log) && e.has(x))) {
        let argument: &Basic = &lg.args()[0];
        if !found.contains(argument) {
            found.push(argument.clone());
        }
    }
    for p in f.atoms(Some(&|e: &Basic| e.is_pow())) {
        if !p.args()[0].has(x) || p.args()[1].has(x) || !yes(&p.args()[1], Predicate::negative) {
            continue;
        }
        let mut base: Basic = p.args()[0].clone();
        if denominator.has(x) {
            // (the part of the base which is not a factor of the denominator)
            let quotient: Option<Basic> = crate::timeout::attempt_within(crate::settings::settings().timeout, || {
                cancel(&div(&base, denominator)?)
            })?;
            if let Some(quotient) = quotient {
                base = fraction(&quotient)?.0;
            }
        }
        if base.has(x) && !found.contains(&base) {
            found.push(base);
        }
    }
    Ok(found)
}

/// The polynomial `e` in `x` written from `cs`, its coefficients
/// ([`super::solvers::coefficients`]), when a term of its expansion has a
/// coefficient which they dropped, zero without being written 0
/// ([`crate::numeric::vanishes`]), or when `e` has `x` and they have no power
/// of it; `e` itself otherwise. The roots were those of `e` with the term, or
/// the zero test that of `e`: `((1 + I)**2 - 2*I)*x - 1 = 0`, with no solution,
/// and `(sin(a)**2 + cos(a)**2 - 1)*x**2 + x - 1 = 0` over the reals, with the
/// solution 1, were left unsolved (`ConditionSet`; known bugs, batch 39)
/// (`_without_hidden_zeros`).
fn without_hidden_zeros(e: &Basic, x: &Basic, cs: &[(i64, Basic)]) -> R {
    let expanded: Basic = crate::core::function::expand_default(e)?;
    let mut written: bool = true;
    for t in crate::core::expr::terms_of(&expanded) {
        let k: Basic = super::solvers::as_coeff_exponent(&t, x)?.1;
        if crate::core::expr::is_integer_class(&k) {
            written = written && cs.iter().any(|(d, _)| Basic::int(*d) == k);
        }
    }
    if written && (max_degree(cs) > 0 || !e.has(x)) {
        return Ok(e.clone());
    }
    let mut sorted: Vec<&(i64, Basic)> = cs.iter().collect();
    sorted.sort_by_key(|(k, _)| *k);
    let terms: Vec<Basic> = sorted
        .into_iter()
        .map(|(k, c)| mul2(c, &crate::core::power::pow(x, &int(*k))?))
        .collect::<PolyResult<_>>()?;
    crate::core::add::add(&terms)
}

/// [`without_hidden_zeros`] of `e` when it is a polynomial in `x`, `e`
/// otherwise (`_polynomial_without_hidden_zeros`).
fn polynomial_without_hidden_zeros(e: &Basic, x: &Basic) -> R {
    match super::solvers::coefficients(e, x)?.filter(|cs| !cs.iter().any(|(_, c)| c.has(x))) {
        Some(cs) => without_hidden_zeros(e, x, &cs),
        None => Ok(e.clone()),
    }
}

fn flipped(op: RelOp) -> RelOp {
    match op {
        RelOp::Lt => RelOp::Gt,
        RelOp::Le => RelOp::Ge,
        RelOp::Gt => RelOp::Lt,
        RelOp::Ge => RelOp::Le,
        other => other,
    }
}

fn distributed(r: &Basic) -> R {
    let candidate: Basic = crate::core::function::expand_mul(r, true)?;
    if crate::core::function::count_ops(&candidate)? < crate::core::function::count_ops(r)? {
        return Ok(candidate);
    }
    Ok(r.clone())
}

/// The roots which are numbers written `a + b*I` (`_expanded_numbers`).
fn expanded_numbers(found: &[Basic]) -> PolyResult<Vec<Basic>> {
    if found.iter().any(|r| !r.free_symbols().is_empty()) {
        return found
            .iter()
            .map(|r| {
                let (_, d) = crate::core::expr::as_numer_denom(r)?;
                if d != Basic::one() {
                    distributed(r)
                } else {
                    Ok(r.clone())
                }
            })
            .collect();
    }
    found
        .iter()
        .map(|r| {
            crate::core::function::expand_with(
                r,
                true,
                crate::core::function::Hints {
                    complex: true,
                    ..hints()
                },
            )
        })
        .collect()
}

fn numeric(e: &Basic) -> PolyResult<Option<(f64, f64)>> {
    let settings = crate::settings::settings();
    if !settings.numerical_checks {
        return Ok(None);
    }
    Ok(crate::timeout::attempt_within(crate::settings::settings().timeout, || {
        Ok(crate::numeric::reliable_complex(e, settings.precision, &[]))
    })?
    .flatten())
}

fn modulus(z: (f64, f64)) -> f64 {
    (z.0 * z.0 + z.1 * z.1).sqrt()
}

/// The real roots among the distinct roots of a polynomial, and those
/// undecided (`_real_roots`).
fn real_roots(found: &[Basic], real_coefficients: bool) -> PolyResult<(Vec<Basic>, Vec<Basic>)> {
    let mut real: Vec<Basic> = Vec::new();
    let mut undecided: Vec<Basic> = Vec::new();
    let mut values: Vec<Option<(f64, f64)>> = Vec::new();
    for r in found {
        values.push(if is(r, Predicate::real).is_some() {
            None
        } else {
            numeric(r)?
        });
    }
    let tolerance: f64 = 10f64.powi(-((crate::settings::settings().precision / 2) as i32));
    for (i, (r, value)) in found.iter().zip(&values).enumerate() {
        match is(r, Predicate::real) {
            Some(true) => {
                real.push(r.clone());
                continue;
            }
            Some(false) => continue,
            None => {}
        }
        let Some(v) = value else {
            undecided.push(r.clone());
            continue;
        };
        if v.1.abs() > tolerance * modulus(*v).max(1.0) {
            continue;
        }
        let isolated: bool = values.iter().enumerate().all(|(j, other)| match other {
            None => true,
            Some(o) => j == i || modulus((o.0 - v.0, o.1 - v.1)) > 4.0 * tolerance * modulus(*v).max(1.0),
        });
        if real_coefficients && isolated {
            real.push(r.clone());
        } else {
            undecided.push(r.clone());
        }
    }
    Ok((real, undecided))
}

fn sorted_real(points: &[Basic]) -> PolyResult<Option<Vec<Basic>>> {
    let mut result: Vec<Basic> = Vec::new();
    for p in points {
        let mut position: usize = 0;
        while position < result.len() {
            let Some(s) = super::isolation::compare_points(p, &result[position])? else {
                return Ok(None);
            };
            if s < 0 {
                break;
            }
            position += 1;
        }
        result.insert(position, p.clone());
    }
    Ok(Some(result))
}

fn sign_at(f: &Basic, x: &Basic, point: &Basic) -> PolyResult<Option<i32>> {
    let value: Basic = crate::core::subs::subs(f, x, point)?;
    crate::assumptions::analysis::certified_sign(&value)
}

fn max_degree(cs: &[(i64, Basic)]) -> i64 {
    cs.iter().map(|(d, _)| *d).max().unwrap_or(0)
}

/// The real solutions of `f op 0` for `f` rational in `x` with numbers as
/// coefficients (`real_polynomial_solutions`).
pub fn real_polynomial_solutions(f: &Basic, x: &Basic, op: RelOp) -> PolyResult<Option<Basic>> {
    use super::solvers::{coefficients, polynomial_roots, zero_truth};
    let (numerator, denominator) = fraction(f)?;
    let other = |e: &Basic| e.free_symbols().iter().any(|s| s != x);
    if other(&numerator) || other(&denominator) {
        return Ok(None);
    }
    let (Some(cs), Some(dcs)) = (coefficients(&numerator, x)?, coefficients(&denominator, x)?) else {
        return Ok(None);
    };
    if cs.is_empty() {
        return Ok(Some(if matches!(op, RelOp::Eq | RelOp::Le | RelOp::Ge) {
            reals()
        } else {
            empty_set()
        }));
    }
    let numerator: Basic = without_hidden_zeros(&numerator, x, &cs)?;
    let degree: i64 = max_degree(&cs);
    let real_coefficients: bool = cs.iter().chain(&dcs).all(|(_, c)| yes(c, Predicate::real));
    let mut roots: Vec<Basic> = Vec::new();
    if degree > 0 {
        let Some(found) = polynomial_roots(&numerator, x, degree as usize)? else {
            return Ok(None);
        };
        let (r, undecided) = real_roots(&expanded_numbers(&found)?, real_coefficients)?;
        if !undecided.is_empty() {
            return Ok(None);
        }
        roots = r;
    }
    let mut poles: Vec<Basic> = Vec::new();
    // (with the zeros of the denominators which together cancelled:
    // 1 + (x**2 - x)/x = 0 had the solution 0, where (x**2 - x)/x is not
    // defined)
    let mut denominators: Vec<Basic> = vec![denominator.clone()];
    denominators.extend(cancelled_denominators(f, x, &denominator)?);
    for d in &denominators {
        let Some(d_cs) = coefficients(d, x)?.filter(|cs| cs.iter().all(|(_, c)| c.free_symbols().is_empty())) else {
            return Ok(None);
        };
        if max_degree(&d_cs) == 0 {
            continue;
        }
        let without: Basic = without_hidden_zeros(d, x, &d_cs)?;
        let Some(found) = polynomial_roots(&without, x, max_degree(&d_cs) as usize)? else {
            return Ok(None);
        };
        let (decided, undecided) = real_roots(&expanded_numbers(&found)?, real_coefficients)?;
        if !undecided.is_empty() {
            return Ok(None);
        }
        for q in decided {
            if !poles.contains(&q) {
                poles.push(q);
            }
        }
    }
    let mut kept: Vec<Basic> = Vec::new();
    for r in roots {
        let mut is_pole: bool = false;
        for p in &poles {
            if zero_truth(&sub(&r, p)?)? == Some(true) {
                is_pole = true;
                break;
            }
        }
        if !is_pole {
            kept.push(r);
        }
    }
    let roots: Vec<Basic> = kept;
    if op == RelOp::Eq {
        return Ok(Some(if roots.is_empty() {
            empty_set()
        } else {
            finite_set(&roots)
        }));
    }
    if !real_coefficients {
        return Ok(None);
    }
    let mut all: Vec<Basic> = roots.clone();
    all.extend(poles.iter().cloned());
    let Some(ordered) = sorted_real(&all)? else {
        return Ok(None);
    };
    let mut bounds: Vec<Basic> = vec![Basic::negative_oo()];
    bounds.extend(ordered);
    bounds.push(Basic::oo());
    if op == RelOp::Ne {
        let parts: Vec<Basic> = bounds
            .windows(2)
            .map(|w| interval(&w[0], &w[1], true, true))
            .collect::<PolyResult<_>>()?;
        return Ok(Some(union(&parts)?));
    }
    let wanted: i32 = if matches!(op, RelOp::Gt | RelOp::Ge) { 1 } else { -1 };
    let strict: bool = matches!(op, RelOp::Gt | RelOp::Lt);
    let mut parts: Vec<Basic> = Vec::new();
    for w in bounds.windows(2) {
        let Some(point) = super::isolation::point_between(&w[0], &w[1])? else {
            return Ok(None);
        };
        let Some(s) = sign_at(f, x, &point)? else {
            return Ok(None);
        };
        if s == wanted {
            parts.push(interval(&w[0], &w[1], true, true)?);
        }
    }
    if !strict {
        for r in &roots {
            parts.push(finite_set(std::slice::from_ref(r)));
        }
    }
    Ok(Some(if parts.is_empty() { empty_set() } else { union(&parts)? }))
}

/// The solutions of the polynomial, with a parameter `p = v` substituted
/// (`(p, v)`) or not, `None` when it is not solved.
type LowerSolutions<'a> = &'a dyn Fn(&Basic, Option<(&Basic, &Basic)>) -> PolyResult<Option<Basic>>;

/// The value of the one parameter of `e`, linear in it with numbers as
/// coefficients, at which `e` vanishes: `(p, v)`.
fn linear_zero(e: &Basic) -> PolyResult<Option<(Basic, Basic)>> {
    let parameters: Vec<Basic> = sorted_symbols(e);
    let [p] = parameters.as_slice() else {
        return Ok(None);
    };
    let Some(linear) = super::solvers::coefficients(e, p)? else {
        return Ok(None);
    };
    if max_degree(&linear) != 1 || linear.iter().any(|(_, c)| !c.free_symbols().is_empty()) {
        return Ok(None);
    }
    let value: Basic = neg(&div(&coefficient(&linear, 0), &coefficient(&linear, 1))?)?;
    Ok(Some((p.clone(), value)))
}

/// The solutions `generic` of a polynomial equation whose roots were found
/// for its degree, under the condition that its leading coefficient is not
/// zero, and those of the equation of lower degree where it is: a
/// coefficient linear in one parameter `p` gives the case `Eq(p, v)`, solved
/// with `p = v` substituted (`lower_solutions` with the polynomial of lower
/// degree and the substitution); another the case `Eq(lead, 0)` with the
/// roots of the polynomial of lower degree (the bug: the roots of
/// `a*x**2 + x - 1` are `(-1 +- sqrt(4*a + 1))/(2*a)`, `nan` at `a = 0`,
/// where the equation is `x - 1 = 0`). A case which is not solved is a
/// `ConditionSet` of the equation under its condition
/// (`_with_vanishing_lead`).
fn with_vanishing_lead(
    numerator: &Basic,
    x: &Basic,
    cs: &[(i64, Basic)],
    generic: Basic,
    lower_solutions: LowerSolutions,
    domain: &Basic,
    denominator: &Basic,
) -> R {
    let degree: i64 = max_degree(cs);
    let lead: Basic = coefficient(cs, degree);
    let generic: Basic = with_degenerate_formulas(numerator, x, cs, generic, domain, denominator)?;
    if lead.free_symbols().is_empty() || is(&lead, Predicate::zero) == Some(false) {
        return Ok(generic);
    }
    let mut lower: Basic = crate::core::function::expand_default(&sub(
        numerator,
        &mul2(&lead, &crate::core::power::pow(x, &int(degree))?)?,
    )?)?;
    let substitution: Option<(Basic, Basic)> = linear_zero(&lead)?;
    // (the condition on the leading coefficient without its numerical
    // factor: Ne(b, 0), not Ne(-b, 0))
    let vanishing: Basic = crate::core::expr::as_coeff_mul(&crate::core::expr::primitive(&lead)?.1).1;
    let case: Basic = if let Some((p, value)) = &substitution {
        lower = put(&lower, p, value)?;
        crate::core::relational::eq(p, value)?
    } else {
        // (zero in the polynomial of lower degree as well: cos(pi*k/2) in the
        // lower coefficients of 2*k**2 - 2*cos(pi*k/2)*(k + m)**2, which at a
        // numerator free of m no longer says that it is 2*k**2)
        if !vanishing.is_symbol() {
            lower = put(&lower, &vanishing, &Basic::zero())?;
        }
        is_zero_relation(&vanishing)?
    };
    if is_false(&case) {
        return Ok(generic);
    }
    let found: Basic = match lower_solutions(&lower, substitution.as_ref().map(|(p, v)| (p, v)))? {
        Some(found) => found,
        None => condition_set(x, &is_zero_relation(&lower)?, domain)?,
    };
    let nonzero: Basic = crate::core::relational::ne(&vanishing, &Basic::zero())?;
    union(&[condition_set(x, &nonzero, &generic)?, condition_set(x, &case, &found)?])
}

/// The roots of a cubic or a quartic factor with parameters by the formulas
/// of Cardano and Ferrari, with a case of its own for each set of values of
/// the parameters on which the formula may be `0/0`
/// ([`crate::polys::polyroots::roots_cases`]): the zeros of the coefficient of
/// degree one of the depressed cubic, where Cardano's cube root vanishes for
/// one branch of its square root, and of the depressed quartic, where
/// Ferrari's square root does (the bugs: the roots of
/// `(1 - a)*x**3 + 3*x**2 + 3*x - a - 1` were `nan` at `a = 0`, where the real
/// root is `2**(1/3) - 1`, those of `x**3 + (2 - a - b)*x + 5 - 3*a + 2*b` at
/// `a = 4, b = -2`, those of `x**4 + 2*a*x - 3` at `a = 0`). The solutions of
/// a case are the roots of the formula on its zeros (with the values of a
/// case `p = v` substituted), the real ones over the reals, under the
/// condition that they are no pole of `denominator`
/// (`_with_degenerate_formulas`).
fn with_degenerate_formulas(
    numerator: &Basic,
    x: &Basic,
    cs: &[(i64, Basic)],
    generic: Basic,
    domain: &Basic,
    denominator: &Basic,
) -> R {
    use crate::polys::polyroots::{roots_cases, RootsCase};
    if max_degree(cs) < 3 || !numerator.free_symbols().iter().any(|s| s != x) {
        return Ok(generic);
    }
    let found = crate::timeout::attempt_within(crate::settings::settings().timeout, || {
        roots_cases(numerator, std::slice::from_ref(x), true, true)
    });
    let cases: Vec<RootsCase> = match found {
        Ok(Some(cases)) => cases,
        Ok(None) | Err(PolyError::Polys(..) | PolyError::Value(_) | PolyError::Type(_)) => return Ok(generic),
        Err(PolyError::NotImplemented(m)) if !m.starts_with(NOT_PORTED_PREFIX) => return Ok(generic),
        Err(e) => return Err(e),
    };
    let Some((last, special)) = cases.split_last().filter(|(_, special)| !special.is_empty()) else {
        return Ok(generic);
    };
    let mut sets: Vec<Basic> = Vec::new();
    for case in special {
        // (the roots of the formulas on the zeros, the point substituted: the equation solved again at a
        // point which leaves parameters was nan again, the coefficient of its depressed cubic zero but not
        // written 0, (-3*a - 1)**2 - 9*a**2 - 6*a - 1 for x**3 - (3*a + 1)*x**2 - (3*b + 3)*x - 1 at
        // b = -a**2 - 2*a/3 - 10/9)
        let values: Vec<Basic> = case.roots.keys().cloned().collect();
        let mut solved: Basic = if matches!(domain.head(), Head::Reals) {
            let kept: Vec<Basic> = values.iter().filter(|r| yes(r, Predicate::real)).cloned().collect();
            let undecided: Vec<Basic> = values
                .iter()
                .filter(|r| is(r, Predicate::real).is_none())
                .cloned()
                .collect();
            let real: Basic = finite_or_empty(&kept);
            if undecided.is_empty() {
                real
            } else {
                union(&[real, intersection(&[finite_set(&undecided), reals()])?])?
            }
        } else {
            finite_or_empty(&values)
        };
        if denominator.has(x) {
            let at: Basic = match &case.point {
                None => denominator.clone(),
                Some((p, v)) => put(denominator, p, v)?,
            };
            solved = condition_set(x, &ne_node(&at, &Basic::zero()), &solved)?;
        }
        sets.push(condition_set(x, &case.condition, &solved)?);
    }
    sets.push(condition_set(x, &last.condition, &generic)?);
    union(&sets)
}

fn parametric_real(f: &Basic, x: &Basic, op: RelOp, generic: bool) -> PolyResult<Option<Basic>> {
    use super::solvers::{coefficients, polynomial_roots};
    let (numerator, denominator) = fraction(f)?;
    let Some(cs) = coefficients(&numerator, x)? else {
        return Ok(None);
    };
    if cs.iter().any(|(_, c)| c.has(x)) || denominator.has(x) || !cancelled_denominators(f, x, &denominator)?.is_empty()
    {
        return Ok(None);
    }
    if cs.is_empty() {
        return Ok(Some(if matches!(op, RelOp::Eq | RelOp::Le | RelOp::Ge) {
            reals()
        } else {
            empty_set()
        }));
    }
    let numerator: Basic = without_hidden_zeros(&numerator, x, &cs)?;
    let degree: i64 = max_degree(&cs);
    let at = |k: i64| {
        cs.iter()
            .find(|(d, _)| *d == k)
            .map(|(_, c)| c.clone())
            .unwrap_or_else(Basic::zero)
    };
    if op == RelOp::Eq {
        if degree == 0 {
            return Ok(Some(empty_set()));
        }
        let Some(found) = polynomial_roots(&numerator, x, degree as usize)? else {
            return Ok(None);
        };
        let kept: Vec<Basic> = found.iter().filter(|r| yes(r, Predicate::real)).cloned().collect();
        let undecided: Vec<Basic> = found
            .iter()
            .filter(|r| is(r, Predicate::real).is_none())
            .cloned()
            .collect();
        let mut result: Basic = if kept.is_empty() {
            empty_set()
        } else {
            finite_set(&kept)
        };
        if !undecided.is_empty() {
            result = union(&[result, intersection(&[finite_set(&undecided), reals()])?])?;
        }
        if generic {
            // (the generic solutions keep the cases of the formulas, which fail where the equation is of the
            // same degree, not those of a vanishing leading coefficient)
            return Ok(Some(with_degenerate_formulas(
                &numerator,
                x,
                &cs,
                result,
                &reals(),
                &denominator,
            )?));
        }
        let lower_solutions = |g: &Basic, _: Option<(&Basic, &Basic)>| -> PolyResult<Option<Basic>> {
            if *g == Basic::zero() {
                return Ok(Some(reals()));
            }
            let relation: Basic = is_zero_relation(g)?;
            match relation.head() {
                Head::BooleanFalse => Ok(Some(empty_set())),
                Head::Relational(_) => solve_real(&relation, x, false),
                _ => Ok(None),
            }
        };
        return Ok(Some(with_vanishing_lead(
            &numerator,
            x,
            &cs,
            result,
            &lower_solutions,
            &reals(),
            &Basic::one(),
        )?));
    }
    if cs.iter().any(|(_, c)| !yes(c, Predicate::real)) {
        return Ok(None);
    }
    let lead: Basic = at(degree);
    if !yes(&lead, Predicate::positive) && !yes(&lead, Predicate::negative) {
        return Ok(None);
    }
    let op: RelOp = if yes(&lead, Predicate::negative) {
        flipped(op)
    } else {
        op
    };
    let (oo, moo) = (Basic::oo(), Basic::negative_oo());
    if degree == 1 {
        let root: Basic = div(&neg(&at(0))?, &lead)?;
        return Ok(match op {
            RelOp::Gt | RelOp::Ge => Some(interval(&root, &oo, op == RelOp::Gt, true)?),
            RelOp::Lt | RelOp::Le => Some(interval(&moo, &root, true, op == RelOp::Lt)?),
            _ => None,
        });
    }
    if cs.iter().all(|(d, _)| *d == 0 || *d == degree) && degree % 2 == 0 {
        let c: Basic = div(&neg(&at(0))?, &lead)?;
        if !yes(&c, Predicate::positive) {
            return Ok(None);
        }
        let r: Basic = crate::core::power::pow(
            &c,
            &Basic::rational(crate::numbers::Int::ONE, crate::numbers::Int::from(degree))?,
        )?;
        let nr: Basic = neg(&r)?;
        return Ok(match op {
            RelOp::Lt | RelOp::Le => Some(interval(&nr, &r, op == RelOp::Lt, op == RelOp::Lt)?),
            RelOp::Gt | RelOp::Ge => Some(union(&[
                interval(&moo, &nr, true, op == RelOp::Gt)?,
                interval(&r, &oo, op == RelOp::Gt, true)?,
            ])?),
            _ => None,
        });
    }
    Ok(None)
}

fn applications(f: &Basic) -> Vec<Basic> {
    f.atoms(Some(&|n: &Basic| {
        matches!(n.head(), Head::Function(_) | Head::Undefined(_))
    }))
}

/// Whether `x` occurs in `f` only in sums, products and powers with
/// exponents free of `x` (`_algebraic`).
fn algebraic(f: &Basic, x: &Basic) -> bool {
    if applications(f).iter().any(|a| a.has(x)) {
        return false;
    }
    !f.atoms(Some(&|n: &Basic| n.is_pow()))
        .iter()
        .any(|p| p.args()[1].has(x))
}

fn without_periodic(f: &Basic, x: &Basic) -> bool {
    applications(f).iter().all(|a| {
        !a.has(x)
            || matches!(
                a.head(),
                Head::Function(Function::Exp | Function::Log | Function::LambertW)
            )
    })
}

/// Whether `f` has a power `b**u(x)` of a base free of `x` which is not
/// known to be positive: `b**u = exp(u*log(b))` is periodic in a direction
/// which is not the imaginary one, and real solutions may lie on any of its
/// branches (`_has_periodic_power`).
fn has_periodic_power(f: &Basic, x: &Basic) -> bool {
    f.atoms(Some(&|n: &Basic| n.is_pow()))
        .iter()
        .any(|p| p.args()[1].has(x) && !p.args()[0].has(x) && !yes(&p.args()[0], Predicate::positive))
}

/// The real members of a set of complex solutions of `f = 0`: numbers and
/// images `a + b*n` of the integers; `None` when they are not told apart.
/// (The bug: the principal value `log(4)/(log(2) + I*pi)` alone was tried for
/// `(-2)**x = 4`, so that the real solution `2`, of the branch `n = 1`, was
/// lost.) (`_real_members`)
fn real_members(solutions: &Basic, f: &Basic, x: &Basic) -> PolyResult<Option<Basic>> {
    match solutions.head() {
        Head::EmptySet => return Ok(Some(empty_set())),
        Head::Union => {
            let mut parts: Vec<Basic> = Vec::new();
            let mut undecided: bool = false;
            for piece in solutions.args() {
                match real_members(piece, f, x)? {
                    Some(part) => parts.push(part),
                    None => undecided = true,
                }
            }
            return if undecided { Ok(None) } else { Ok(Some(union(&parts)?)) };
        }
        Head::FiniteSet => {
            let tolerance: f64 = 10f64.powi(-((crate::settings::settings().precision / 2) as i32));
            let mut members: Vec<Basic> = Vec::new();
            for v in solutions.args() {
                let Some(value) = numeric(v)? else { return Ok(None) };
                if value.1.abs() > tolerance * modulus(value).max(1.0) {
                    continue;
                }
                if !yes(v, Predicate::real) {
                    return Ok(None);
                }
                members.push(v.clone());
            }
            return Ok(Some(finite_or_empty(&members)));
        }
        Head::ImageSet => {}
        _ => return Ok(None),
    }
    let args: &[Basic] = solutions.args();
    if args.len() != 3 || args[2] != integers() || args[0].args().len() != 1 || matches!(args[1].head(), Head::Tuple) {
        return Ok(None);
    }
    let (n, image): (&Basic, &Basic) = (&args[0].args()[0], &args[1]);
    if yes(image, Predicate::real) {
        return Ok(Some(solutions.clone()));
    }
    let step: Basic = crate::core::function::derivative(image, n)?;
    let start: Basic = crate::core::subs::subs(image, n, &Basic::zero())?;
    if step.has(n) || image.free_symbols().iter().any(|s| s != n) {
        return Ok(None);
    }
    let (Some(a), Some(b)) = (numeric(&start)?, numeric(&step)?) else {
        return Ok(None);
    };
    if modulus(b) < 1e-9 {
        return Ok(None);
    }
    if b.1.abs() <= 1e-12 * modulus(b) {
        // a step which is real, or too close to it to tell
        if a.1.abs() > 1e-9 * modulus(a).max(1.0) && yes(&step, Predicate::real) {
            return Ok(Some(empty_set()));
        }
        return Ok(None);
    }
    let index: f64 = -a.1 / b.1;
    if index.abs() > 1e9 {
        return Ok(None);
    }
    let nearest: f64 = index.round();
    if (index - nearest).abs() > 1e-9 * index.abs().max(1.0) {
        return Ok(Some(empty_set()));
    }
    let member: Basic = crate::core::subs::subs(image, n, &int(nearest as i64))?;
    // an integer value is recognised and checked exactly
    let Some(value) = numeric(&member)? else {
        return Ok(None);
    };
    let rounded: f64 = value.0.round();
    if modulus((value.0 - rounded, value.1)) < 1e-9 {
        let exact: Basic = int(rounded as i64);
        if crate::core::function::expand_method(&crate::core::subs::subs(f, x, &exact)?)? == Basic::zero() {
            return Ok(Some(finite_set(&[exact])));
        }
    }
    if yes(&member, Predicate::real) {
        return Ok(Some(finite_set(&[member])));
    }
    Ok(None)
}

fn is_case(v: &Basic) -> bool {
    matches!(v.head(), Head::Piecewise)
}

fn candidates_real(f: &Basic, x: &Basic) -> PolyResult<Option<Basic>> {
    let found: Option<Vec<Basic>> = crate::timeout::attempt_within(crate::settings::settings().timeout, || {
        super::solvers::solve_equation_with(f, x, true, false)
    })?
    .flatten();
    let Some(found) = found else {
        // (an eliminant of the radicals free of x: solutions only where it vanishes; sqrt(x + a) = sqrt(x) was left
        // unsolved)
        if f.free_symbols().iter().any(|s| s != x) {
            return constant_eliminant_set(f, x, &reals());
        }
        return Ok(None);
    };
    if f.free_symbols().iter().any(|s| s != x) {
        if let Some(radical) = radical_roots_real(f, x, &found)? {
            return Ok(Some(radical));
        }
    }
    // (a root under a condition on the parameters, a case of solve_equation: the equation is left unsolved
    // rather than given a root which is none for some values)
    if found.iter().any(is_case) {
        return Ok(None);
    }
    let tolerance: f64 = 10f64.powi(-((crate::settings::settings().precision / 2) as i32));
    let mut kept: Vec<Basic> = Vec::new();
    for v in found {
        let mut real: Option<bool> = is(&v, Predicate::real);
        if real.is_none() {
            let Some(value) = numeric(&v)? else { return Ok(None) };
            if value.1.abs() > tolerance * modulus(value).max(1.0) {
                real = Some(false);
            } else {
                return Ok(None);
            }
        }
        if real == Some(false) {
            continue;
        }
        match super::solvers::checksol(f, x, &v)? {
            Some(false) => continue,
            None => return Ok(None),
            Some(true) => {}
        }
        // checksol decides with the complex functions:
        // log(3*x + 4) - log(x - 4) = -3/2 held at a negative x, where
        // neither logarithm is real
        match real_functions_at(f, x, &v)? {
            Some(false) => continue,
            None => return Ok(None),
            Some(true) => kept.push(v),
        }
    }
    // (the inverses are the principal ones: another real root which the
    // isolation finds shows that the candidates are not all the roots)
    if f.free_symbols().iter().all(|s| s == x) {
        let isolated: Option<Vec<Basic>> = crate::timeout::attempt_within(crate::settings::settings().timeout, || {
            super::isolation::isolate_real_roots(f, x, &reals(), 4)
        })?
        .flatten();
        if isolated.is_some_and(|roots| roots.len() > kept.len()) {
            return Ok(None);
        }
    }
    Ok(Some(finite_or_empty(&kept)))
}

/// The real solutions of an equation with radicals and parameters from the
/// roots of [`super::solvers::solve_equation_with`] (with or without their
/// conditions over the complex numbers): each root under the condition of a
/// real solution, [`super::solvers::radical_condition`] with `real` (the root
/// real, each radical a nonnegative real number at it); `None` when a root has
/// no such condition (gaps round, task SR: `sqrt(x) + sqrt(x + a) = 1` over the
/// reals was left unsolved) (`_radical_roots_real`).
fn radical_roots_real(f: &Basic, x: &Basic, found: &[Basic]) -> PolyResult<Option<Basic>> {
    let mut parts: Vec<Basic> = Vec::new();
    for v in found {
        let root: Basic = if is_case(v) {
            let Some((root, _)) = conditional_root(v) else {
                return Ok(None);
            };
            root
        } else {
            v.clone()
        };
        let condition: Option<Basic> = crate::timeout::attempt_within(crate::settings::settings().timeout, || {
            super::solvers::radical_condition(f, x, &root, true)
        })?
        .flatten();
        let Some(condition) = condition else { return Ok(None) };
        if is_false(&condition) {
            continue;
        }
        let member: Basic = finite_set(&[root]);
        parts.push(if is_true(&condition) {
            member
        } else {
            condition_set(x, &condition, &member)?
        });
    }
    let generic: Basic = if parts.is_empty() { empty_set() } else { union(&parts)? };
    with_radical_degree_sets(f, x, generic, &reals()).map(Some)
}

/// The solutions `generic` of an equation with radicals and parameters with
/// those at the isolated values of a parameter where the eliminant of its
/// radicals drops its degree ([`super::solvers::radical_degree_values`]), each
/// under `Eq(p, value)`: the roots there may be none of the generic ones, which
/// may not be defined there (`sqrt(x) = a*x + 1` at `a = 0`: `x = 1`); the
/// equation at such a value which is not solved stays, as a `ConditionSet`
/// under `Eq(p, value)`.
///
/// Likewise the values where a factor of the eliminant free of `x` vanishes
/// ([`content_values`]), at which the eliminant is zero for every `x` and the
/// generic solutions, the roots of its other factors, need not be all (batch
/// 40, task B40S: `sqrt(x + a) - sqrt(x) + a*b = 0`, whose eliminant is
/// `a**2*(4*b**2*x - (a*b**2 - 1)**2)`, had no solution at `a = 0`, where every
/// `x` is one); where these values are not found, the equation stays unsolved
/// under the condition that the factor vanishes. The solutions at a value are
/// those of [`solutions_at`]: every point where `f` is defined when it vanishes
/// there for every `x`.
///
/// And the values where a statement `Ne(e, 0)` on the parameters in the
/// conditions of the generic solutions fails (the subresultant which gives the
/// value of a radical, a pole: [`super::solvers::radical_condition`]): the
/// generic solutions exclude them, and the equation may have solutions there
/// (`x - a*sqrt(x) - 2*a**2 = 0` had none at `a = 0`, where `x = 0` is one;
/// batch 40, task B40S) (`_with_radical_degree_sets`).
fn with_radical_degree_sets(f: &Basic, x: &Basic, generic: Basic, domain: &Basic) -> R {
    use crate::core::relational::eq;
    // (the solutions for every value of the parameters are not repeated under Eq(p, value))
    let members: Vec<Basic> = if matches!(generic.head(), Head::Union) {
        generic.args().to_vec()
    } else {
        vec![generic.clone()]
    };
    let plain: Vec<Basic> = members
        .iter()
        .filter(|part| matches!(part.head(), Head::FiniteSet))
        .flat_map(|part| part.args().iter().cloned())
        .collect();
    let mut pairs: Vec<ParameterValue> = super::solvers::radical_degree_values(f, x)?;
    let mut vanishing: Vec<(Basic, Option<Vec<ParameterValue>>)> = vec![content_values(f, x)?];
    for e in nonzero_conditions(&generic, x)? {
        let values: Option<Vec<ParameterValue>> = eliminant_values(&e)?;
        vanishing.push((e, values));
    }
    let mut pieces: Vec<Basic> = vec![generic];
    for (e, found) in vanishing {
        let Some(found) = found else {
            let both: Basic = crate::core::logic::and_(&[is_zero_relation(&e)?, is_zero_relation(f)?]);
            pieces.push(condition_set(x, &both, domain)?);
            continue;
        };
        for pair in found {
            if !pairs.contains(&pair) && super::solvers::defined_at(f, &pair.0, &pair.1)? {
                pairs.push(pair);
            }
        }
    }
    for (p, value) in pairs {
        // (an equation not solved at the value stays, as the ConditionSet of its case)
        let mut specialized: Basic = solutions_at(f, x, &p, &value, domain)?;
        if matches!(specialized.head(), Head::FiniteSet) {
            let kept: Vec<Basic> = specialized
                .args()
                .iter()
                .filter(|e| !plain.contains(e))
                .cloned()
                .collect();
            specialized = finite_or_empty(&kept);
        }
        pieces.push(condition_set(x, &eq(&p, &value)?, &specialized)?);
    }
    union(&pieces)
}

// -- an eliminant free of the unknown (batch 40, task B40S)

/// A parameter and a value of it.
type ParameterValue = (Basic, Basic);

/// The symbols among `free` in the order of their keys.
fn ordered_parameters(mut free: Vec<Basic>) -> Vec<Basic> {
    free.retain(Basic::is_symbol);
    free.sort_by_cached_key(crate::core::sorting::sort_key);
    free
}

/// Whether `e` is a polynomial in `symbols` (`is_polynomial(*symbols)`).
fn is_polynomial_in(e: &Basic, symbols: &[Basic]) -> bool {
    use crate::core::expr::{polynomial_like, PolynomialKind};
    polynomial_like(e, symbols, PolynomialKind::Polynomial) == Some(true)
}

/// The values of the parameters at which a polynomial `e` in them vanishes, as
/// pairs `(p, value)`, one or more for each irreducible factor: a factor linear
/// in a parameter with a number for its coefficient gives `p` in the other
/// parameters (`a = b` for `a - b`), a factor in one parameter its roots (`a =
/// -1` and `a = 1` for `a**2 - 1`); `None` for another factor, or when `e` is no
/// polynomial (`_eliminant_values`).
fn eliminant_values(e: &Basic) -> PolyResult<Option<Vec<ParameterValue>>> {
    use super::solvers::{caught_polynomial, coefficients, polynomial_roots};
    let free: Vec<Basic> = e.free_symbols().into_iter().collect();
    let count: usize = free.len();
    let parameters: Vec<Basic> = ordered_parameters(free);
    if parameters.is_empty() || parameters.len() != count || !is_polynomial_in(e, &parameters) {
        return Ok(None);
    }
    let Some((_, factors)) = caught_polynomial(crate::polys::polytools::factor_list(e, &parameters))? else {
        return Ok(None);
    };
    let mut values: Vec<ParameterValue> = Vec::new();
    for (factor, _) in &factors {
        let own: Vec<Basic> = ordered_parameters(factor.free_symbols().into_iter().collect());
        if own.is_empty() {
            continue;
        }
        let mut found: Option<Vec<ParameterValue>> = None;
        for p in &own {
            let Some(cs) = coefficients(factor, p)?.filter(|cs| max_degree(cs) == 1) else {
                continue;
            };
            let slope: Basic = coefficient(&cs, 1);
            if !slope.free_symbols().is_empty() || is(&slope, Predicate::zero) != Some(false) {
                continue;
            }
            let value: Basic = div(&neg(&coefficient(&cs, 0))?, &slope)?;
            found = Some(vec![(p.clone(), crate::core::function::expand_default(&value)?)]);
            break;
        }
        if let (None, [p]) = (&found, own.as_slice()) {
            let Some(cs) = coefficients(factor, p)?.filter(|cs| !cs.is_empty()) else {
                return Ok(None);
            };
            found = polynomial_roots(factor, p, max_degree(&cs) as usize)?
                .map(|roots| roots.into_iter().map(|r| (p.clone(), r)).collect());
        }
        let Some(found) = found else { return Ok(None) };
        for pair in found {
            if !values.contains(&pair) {
                values.push(pair);
            }
        }
    }
    Ok(Some(values))
}

/// Expressions in `x` which vanish exactly where one of `expressions` does: the
/// factors of a product, the bases of positive powers (`x + a` for `sqrt(x +
/// a)`, a factor of the denominator `sqrt(x)*sqrt(x + a)` of `1/sqrt(x + a) -
/// 1/sqrt(x)`) (`_zero_factors`).
fn zero_factors(expressions: Vec<Basic>, x: &Basic) -> Vec<Basic> {
    let mut found: Vec<Basic> = Vec::new();
    let mut pending: Vec<Basic> = expressions;
    while let Some(e) = pending.pop() {
        if !e.has(x) {
            continue;
        }
        if e.is_mul() {
            pending.extend(e.args().iter().cloned());
        } else if e.is_pow() && e.args()[1].as_rational().is_some() && yes(&e.args()[1], Predicate::positive) {
            pending.push(e.args()[0].clone());
        } else if !found.contains(&e) {
            found.push(e);
        }
    }
    found
}

/// The points where `f` is not defined over the complex numbers once `p =
/// value` is put in: the roots of its denominator and of the bases of its
/// negative powers, taken before the rule, which may cancel them (`a/x` at `a =
/// 0`); `None` when they are not found (`_poles_at`).
fn poles_at(f: &Basic, x: &Basic, p: &Basic, value: &Basic) -> PolyResult<Option<Vec<Basic>>> {
    use super::solvers::{coefficients, polynomial_roots};
    let denominator: Basic = fraction(f)?.1;
    let mut poles: Vec<Basic> = Vec::new();
    let mut denominators: Vec<Basic> = vec![denominator.clone()];
    denominators.extend(cancelled_denominators(f, x, &denominator)?);
    for d in zero_factors(denominators, x) {
        let at: Basic = put(&d, p, value)?;
        if !at.has(x) {
            if is(&at, Predicate::zero) != Some(false) {
                return Ok(None);
            }
            continue;
        }
        let Some(cs) = coefficients(&at, x)?.filter(|cs| !cs.iter().any(|(_, c)| c.has(x))) else {
            return Ok(None);
        };
        if cs.is_empty() {
            // (the error of the Python for a denominator whose coefficients are all hidden zeros)
            return Err(PolyError::Value("max() iterable argument is empty".to_string()));
        }
        let without: Basic = without_hidden_zeros(&at, x, &cs)?;
        let Some(roots) = polynomial_roots(&without, x, max_degree(&cs) as usize)? else {
            return Ok(None);
        };
        for r in roots {
            if !poles.contains(&r) {
                poles.push(r);
            }
        }
    }
    Ok(Some(poles))
}

/// The real `x` at which the real functions of `f`, an expression in radicals,
/// are defined once `p = value` is put in: each radical real (its base
/// nonnegative, positive under a negative exponent:
/// [`super::solvers::sign_statement`], exact for parameters which are not known
/// to be real) and no pole; the conditions of the terms which the rule cancels
/// are kept (`0*sqrt(-x)` is not real at `x > 0`). `None` when they are not
/// solved (`_real_domain_at`).
#[allow(clippy::mutable_key_type)]
fn real_domain_at(f: &Basic, x: &Basic, p: &Basic, value: &Basic) -> PolyResult<Option<Basic>> {
    use super::solvers::{sign_statement, SignOp};
    use crate::core::function::xreplace_evaluated;
    use crate::core::relational::ne;
    use std::collections::HashMap;
    // (the unknown is real: the statements on a plain symbol would be written with re and im)
    let plain: bool = !yes(x, Predicate::real);
    let t: Basic = if plain {
        crate::core::symbol::Dummy::new("x", &[(Predicate::real, true)]).0
    } else {
        x.clone()
    };
    let mut rule: HashMap<Basic, Basic> = HashMap::from([(p.clone(), value.clone())]);
    if plain {
        // (not x for itself: an equal symbol may be another node here, and the nodes above it, which the Python
        // keeps, would be evaluated again)
        rule.insert(x.clone(), t.clone());
    }
    let mut conditions: Vec<Basic> = Vec::new();
    for power in f.atoms(Some(&|e: &Basic| e.is_pow())) {
        let (base, exponent): (&Basic, &Basic) = (&power.args()[0], &power.args()[1]);
        if !base.has(x) || exponent.as_rational().is_none() {
            continue;
        }
        let base: Basic = xreplace_evaluated(base, &rule)?;
        if crate::core::expr::is_integer_class(exponent) {
            if yes(exponent, Predicate::negative) {
                conditions.push(ne(&base, &Basic::zero())?);
            }
            continue;
        }
        let op: SignOp = if yes(exponent, Predicate::positive) {
            SignOp::Ge
        } else {
            SignOp::Gt
        };
        conditions.push(sign_statement(&base, op)?);
    }
    let denominator: Basic = fraction(f)?.1;
    if denominator.has(x) {
        conditions.push(ne(&xreplace_evaluated(&denominator, &rule)?, &Basic::zero())?);
    }
    let formula: Basic = crate::core::logic::and_(&conditions);
    if !formula.has(&t) {
        return Ok(if is_true(&formula) {
            Some(reals())
        } else if is_false(&formula) {
            Some(empty_set())
        } else {
            None
        });
    }
    let found: Basic = match formula_solver(&formula, &t)?.filter(super::inequalities::is_solved) {
        Some(found) => found,
        None => {
            if formula.free_symbols().iter().all(|s| *s == t) {
                return Ok(None);
            }
            // (parameters which are not known to be real: the exact conditions, Eq(im(b), 0) & (x + re(b) >= 0) for
            // sqrt(x + b))
            condition_set(&t, &formula, &reals())?
        }
    };
    if !plain {
        return Ok(Some(found));
    }
    Ok(Some(put(&found, &t, x)?).filter(crate::sets::sets::is_set))
}

/// The solutions of `f = 0` at `p = value` (see [`constant_eliminant_set`]):
/// every point where `f` is defined when `f` vanishes there for every `x`, else
/// the solutions of the equation there without the points where `f` is not
/// defined; the `ConditionSet` of the equation when they are not found
/// (`_solutions_at`).
fn solutions_at(f: &Basic, x: &Basic, p: &Basic, value: &Basic, domain: &Basic) -> R {
    let unsolved: Basic = condition_set(x, &is_zero_relation(f)?, domain)?;
    let Some(g) = super::solvers::caught(crate::core::subs::subs(f, p, value))? else {
        return Ok(unsolved);
    };
    let defined: Option<Basic> = if matches!(domain.head(), Head::Reals) {
        real_domain_at(f, x, p, value)?
    } else {
        match poles_at(f, x, p, value)? {
            None => None,
            Some(poles) if poles.is_empty() => Some(complexes()),
            Some(poles) => Some(complement(&complexes(), &finite_set(&poles))?),
        }
    };
    if !g.has(x) {
        return match (pole_truth(&g)?, defined) {
            // (zero where the other parameters make it so: a*sqrt(x) + b at a = 0 is every x under Eq(b, 0))
            (None, Some(defined)) if !g.free_symbols().is_empty() => condition_set(x, &is_zero_relation(&g)?, &defined),
            (None, _) | (Some(true), None) => Ok(unsolved),
            (Some(true), Some(defined)) => Ok(defined),
            (Some(false), _) => Ok(empty_set()),
        };
    }
    let found: Basic = solveset(&is_zero_relation(&g)?, x, domain)?;
    // (the terms which the value cancels may not be defined: 0*sqrt(-x) is not real at x > 0; where this is not
    // found, the solutions of the equation at the value as they are)
    match defined {
        Some(defined) if lost_powers(f, &g, x, p, value)? => intersection(&[found, defined]),
        _ => Ok(found),
    }
}

/// Whether a power of `f` with `x` in its base and a fractional or negative
/// exponent is not in `g`, `f` with `p = value` put in: the rule cancelled a
/// term whose domain the equation still has (`_lost_powers`).
fn lost_powers(f: &Basic, g: &Basic, x: &Basic, p: &Basic, value: &Basic) -> PolyResult<bool> {
    let kept: Vec<Basic> = g.atoms(Some(&|e: &Basic| e.is_pow()));
    for q in f.atoms(Some(&|e: &Basic| e.is_pow())) {
        let (base, exponent): (&Basic, &Basic) = (&q.args()[0], &q.args()[1]);
        if base.has(x)
            && exponent.as_rational().is_some()
            && (!crate::core::expr::is_integer_class(exponent) || yes(exponent, Predicate::negative))
            && !kept.contains(&put(&q, p, value)?)
        {
            return Ok(true);
        }
    }
    Ok(false)
}

/// The expressions `e` of the statements `Ne(e, 0)` in the conditions of the
/// `ConditionSet` parts of `generic` which are polynomials in parameters (`x`
/// not among them) (`_nonzero_conditions`).
fn nonzero_conditions(generic: &Basic, x: &Basic) -> PolyResult<Vec<Basic>> {
    let mut found: Vec<Basic> = Vec::new();
    for part in generic.atoms(Some(&|e: &Basic| matches!(e.head(), Head::ConditionSet))) {
        for statement in part.args()[1].atoms(Some(&|e: &Basic| matches!(e.head(), Head::Relational(RelOp::Ne)))) {
            let e: Basic = crate::core::function::expand_default(&sub(&statement.args()[0], &statement.args()[1])?)?;
            let free: Vec<Basic> = e.free_symbols().into_iter().collect();
            if free.is_empty()
                || free.contains(x)
                || !free.iter().all(Basic::is_symbol)
                || !is_polynomial_in(&e, &free)
                || found.contains(&e)
            {
                continue;
            }
            found.push(e);
        }
    }
    Ok(found)
}

/// The product of the factors free of `x` of the eliminant of the radicals of
/// `f` ([`super::radical_equations`]) and the values of the parameters at which
/// it vanishes ([`eliminant_values`]): `(1, [])` when there is no such factor (or
/// the eliminant is not factored into polynomials in `x` and the parameters),
/// `(content, None)` when its zeros are not found (`_content_values`).
fn content_values(f: &Basic, x: &Basic) -> PolyResult<(Basic, Option<Vec<ParameterValue>>)> {
    let none = || (Basic::one(), Some(Vec::new()));
    let Some(elimination) = super::solvers::elimination_of(f, x)? else {
        return Ok(none());
    };
    let eliminant: &Basic = &elimination.eliminant;
    let parameters: Vec<Basic> = ordered_parameters(eliminant.free_symbols().into_iter().filter(|s| s != x).collect());
    if parameters.is_empty() {
        return Ok(none());
    }
    let content: Basic = if eliminant.has(x) {
        // (an eliminant which is no polynomial in the parameters, or not factored, is taken as it was before: without
        // such factors)
        let mut generators: Vec<Basic> = vec![x.clone()];
        generators.extend(parameters);
        if !is_polynomial_in(eliminant, &generators) {
            return Ok(none());
        }
        let factored = crate::polys::polytools::factor_list(eliminant, &generators);
        let Some((_, factors)) = super::solvers::caught_polynomial(factored)? else {
            return Ok(none());
        };
        let free: Vec<Basic> = factors
            .into_iter()
            .map(|(g, _)| g)
            .filter(|g| !g.has(x) && !g.free_symbols().is_empty())
            .collect();
        crate::core::mul::mul(&free)?
    } else {
        eliminant.clone()
    };
    if content.free_symbols().is_empty() {
        return Ok(none());
    }
    let values: Option<Vec<ParameterValue>> = eliminant_values(&content)?;
    Ok((content, values))
}

/// The solutions of an equation `f = 0` with radicals of `x` whose eliminant
/// ([`super::radical_equations`]) is free of `x` but not of the parameters: it
/// vanishes at every solution, so there are none where it does not, and at the
/// values of the parameters where it does ([`eliminant_values`]) the equation is
/// solved again, each as a case `Eq(p, value)` ([`with_radical_degree_sets`]):
/// every `x` where `f` is defined when `f` is zero there (`sqrt(x + a) =
/// sqrt(x)` at `a = 0`: every complex number, over the reals `[0, oo)`), else the
/// roots of the equation there (`sqrt(x + a) + sqrt(x) = 0` at `a = 0`: `{0}`).
/// `None` when the eliminant is not of this form or its zeros are not found.
/// Batch 40, task B40S: such equations were left unsolved.
///
/// The generic solutions (`generic` of [`solveset_with`]) are not given (the
/// callers leave the equation unsolved): the generic values of the parameters
/// have none, but the empty set would hide the cases from the callers which make
/// them (`solve` over the reals pins the values which the conditions of the
/// generic solutions exclude), and the complex cases, restricted to the reals by
/// such a caller, would keep the points where the real radicals are not defined
/// (`_constant_eliminant_set`).
fn constant_eliminant_set(f: &Basic, x: &Basic, domain: &Basic) -> PolyResult<Option<Basic>> {
    let Some(elimination) = super::solvers::elimination_of(f, x)? else {
        return Ok(None);
    };
    if elimination.eliminant.has(x)
        || elimination.eliminant.free_symbols().is_empty()
        || content_values(f, x)?.1.is_none()
    {
        return Ok(None);
    }
    with_radical_degree_sets(f, x, empty_set(), domain).map(Some)
}

/// Whether the logarithms of `f` have positive arguments and its powers with
/// exponents which are not integers nonnegative bases at `x = v` (the real
/// functions are defined there); `None` when a sign is not decided
/// (`_real_functions_at`).
fn real_functions_at(f: &Basic, x: &Basic, v: &Basic) -> PolyResult<Option<bool>> {
    for a in f.atoms(Some(&|e: &Basic| e.is_pow() || e.is_function(Function::Log))) {
        if !a.has(x) {
            continue;
        }
        let (argument, strict): (&Basic, bool) = if a.is_function(Function::Log) {
            (&a.args()[0], true)
        } else if !a.args()[1].has(x) && !yes(&a.args()[1], Predicate::integer) {
            (&a.args()[0], !yes(&a.args()[1], Predicate::nonnegative))
        } else {
            continue;
        };
        let value: Basic = crate::core::subs::subs(argument, x, v)?;
        let positive: Option<bool> = is(
            &value,
            if strict {
                Predicate::positive
            } else {
                Predicate::nonnegative
            },
        );
        if positive == Some(true) {
            continue;
        }
        if positive == Some(false) && yes(&value, Predicate::real) {
            return Ok(Some(false));
        }
        let sign: Option<i32> = if crate::core::assumptions::is_number(&value) {
            crate::assumptions::analysis::certified_sign(&value)?
        } else {
            None
        };
        let Some(sign) = sign else { return Ok(None) };
        if sign < 0 || (strict && sign == 0) {
            return Ok(Some(false));
        }
    }
    Ok(Some(true))
}

/// The solver given to the transcendental solver (`_formula_solver`).
fn formula_solver(formula: &Basic, v: &Basic) -> PolyResult<Option<Basic>> {
    match formula.head() {
        Head::BooleanTrue => return Ok(Some(reals())),
        Head::BooleanFalse => return Ok(Some(empty_set())),
        Head::Relational(_) => return solve_real(formula, v, false),
        Head::And | Head::Or => {
            let mut parts: Vec<Basic> = Vec::new();
            for a in formula.args() {
                let Some(part) = formula_solver(a, v)? else {
                    return Ok(None);
                };
                parts.push(part);
            }
            return Ok(Some(if matches!(formula.head(), Head::And) {
                intersection(&parts)?
            } else {
                union(&parts)?
            }));
        }
        _ => {}
    }
    Ok(None)
}

fn rel_op(e: &Basic) -> RelOp {
    match e.head() {
        Head::Relational(op) => *op,
        _ => unreachable!("a relation"),
    }
}

thread_local! {
    /// The inequalities being solved by `inequality_set` from [`solve_real`]
    /// (its guard against solving one twice) (`_INEQUALITIES_IN_PROGRESS`).
    static INEQUALITIES_IN_PROGRESS: std::cell::RefCell<Vec<Basic>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// An inequality in [`INEQUALITIES_IN_PROGRESS`], taken off when it is dropped
/// (also when a time limit unwinds the stack).
struct InProgress(Basic);

impl InProgress {
    /// The guard of the relation, `None` when it is being solved already.
    fn enter(relation: &Basic) -> Option<InProgress> {
        INEQUALITIES_IN_PROGRESS.with(|known| {
            let mut known = known.borrow_mut();
            if known.contains(relation) {
                return None;
            }
            known.push(relation.clone());
            Some(InProgress(relation.clone()))
        })
    }
}

impl Drop for InProgress {
    fn drop(&mut self) {
        INEQUALITIES_IN_PROGRESS.with(|known| known.borrow_mut().retain(|r| *r != self.0));
    }
}

/// The real solutions of `relation` in `x`, or `None`: the direct methods
/// first, then, for an inequality in `x` alone which they leave, the inequality
/// solver (periodic, rounding and extremum inequalities such as `sin(x) > 0`,
/// `Mod(x, pi) < 1`, `Max(x, exp(x)) < 2`; gaps round, task SI), taken only
/// when it solves it; the same for an equation with `floor`, `ceiling`, `frac`
/// or `Mod` of `x` (`floor(sin(x)) = 0`, which `solve` solved and this function
/// left unsolved; batch 40, task B40S) (`_solve_real`).
fn solve_real(relation: &Basic, x: &Basic, generic: bool) -> PolyResult<Option<Basic>> {
    let found: Option<Basic> = solve_real_direct(relation, x, generic)?;
    if found.is_some()
        || relation.free_symbols().iter().any(|s| s != x)
        || (rel_op(relation) == RelOp::Eq && !has_rounding(relation, x))
    {
        return Ok(found);
    }
    let Some(_guard) = InProgress::enter(relation) else {
        return Ok(None);
    };
    let better: Basic = super::inequalities::inequality_set(relation, x, None)?;
    Ok(super::inequalities::is_solved(&better).then_some(better))
}

/// Whether `x` occurs in a `floor`, `ceiling`, `frac` or `Mod` of the relation
/// (`_has_rounding`).
fn has_rounding(relation: &Basic, x: &Basic) -> bool {
    relation
        .atoms(Some(&super::inequalities_floor::is_rounding))
        .iter()
        .any(|a| a.has(x))
}

/// The real solutions of `relation` in `x` by the methods of this module, or
/// `None` (`_solve_real_direct`).
fn solve_real_direct(relation: &Basic, x: &Basic, generic: bool) -> PolyResult<Option<Basic>> {
    use super::solvers::coefficients;
    let f: Basic = sub(&relation.args()[0], &relation.args()[1])?;
    let op: RelOp = rel_op(relation);
    if !f.has(x) {
        return Ok(None);
    }
    let (numerator, denominator) = fraction(&f)?;
    // (rational as written: expanding cancels the logarithms of log(x) - log(2*x) + log(2), which is not defined
    // at x <= 0 over the reals; such a formula goes to the transcendental solver, sympy/sympy#31254)
    let rational: bool = rational_as_written(&f, x)
        && coefficients(&numerator, x)?.is_some()
        && coefficients(&denominator, x)?.is_some();
    if rational {
        if f.free_symbols().iter().all(|s| s == x) {
            return real_polynomial_solutions(&f, x, op);
        }
        let parametric: Option<Basic> = parametric_real(&f, x, op, generic)?;
        if parametric.is_none() && !matches!(op, RelOp::Eq | RelOp::Ne) {
            return band(&f, x, op);
        }
        return Ok(parametric);
    }
    // (the real solvers take the exponentials for real ones, which have no period, and lost the solutions
    // 2*pi*n +- 2*pi/3 of exp(I*x) + 1 + exp(-I*x) = 0, and gave {0} alone for exp(I*x) = 1; _has_complex_exponential)
    if super::transcendental::complex_exponential(&f, x)? {
        // (periodic along the real line: the real members of the complex solutions; inequalities between such
        // expressions are not solved here)
        if op != RelOp::Eq {
            return Ok(None);
        }
        if let Some(complex_solutions) = solve_complex(&f, x, false)? {
            return real_members(&complex_solutions, &f, x);
        }
        // (a product the complex solver leaves: its factors one by one, x*exp(I*x) = 0 at x = 0)
        if !numerator.is_mul() || denominator.has(x) {
            return Ok(None);
        }
        let mut parts: Vec<Basic> = Vec::new();
        for factor in numerator.args().iter().filter(|factor| factor.has(x)) {
            let Some(part) = solve_real(&is_zero_node(factor), x, generic)? else {
                return Ok(None);
            };
            parts.push(part);
        }
        return union(&parts).map(Some);
    }
    if op == RelOp::Eq && complex_argument(relation, x)? {
        // (a trigonometric or hyperbolic function of an argument which is not real for a real x: the real members of
        // the complex solutions, else the solutions of the real and imaginary parts together, sympy/sympy#32176 SS3)
        if let Some(complex_solutions) = solve_complex(&f, x, false)? {
            let members: Option<Basic> = real_members(&complex_solutions, &f, x)?;
            if members.is_some() {
                return Ok(members);
            }
        }
    }
    let solver = |formula: &Basic, v: &Basic| formula_solver(formula, v);
    let found: Option<Basic> = crate::timeout::attempt_within(crate::settings::settings().timeout, || {
        super::transcendental::solve_transcendental(relation, x, Some(&solver), None, true)
    })?
    .flatten();
    if found.is_some() {
        return Ok(found);
    }
    if op == RelOp::Eq && has_periodic_power(&f, x) {
        let Some(complex_solutions) = solve_complex(&f, x, false)? else {
            return Ok(None);
        };
        return real_members(&complex_solutions, &f, x);
    }
    if op != RelOp::Eq {
        return band(&f, x, op);
    }
    if positive_real_part(&f, x)? {
        return Ok(Some(empty_set()));
    }
    for method in [logarithm_sum, in_one_kernel, real_identity] {
        if let Some(special) = method(&f, x)? {
            return Ok(Some(special));
        }
    }
    if let Some(regions) = by_sign_regions(&f, x)? {
        return Ok(Some(regions));
    }
    if without_periodic(&f, x) {
        return candidates_real(&f, x);
    }
    periodic_real(&f, x, generic)
}

/// Whether `x` occurs in `e` in sums, products and integer powers only
/// (`_rational_as_written`).
fn rational_as_written(e: &Basic, x: &Basic) -> bool {
    if !e.has(x) || e == x {
        return true;
    }
    if e.is_add() || e.is_mul() {
        return e.args().iter().all(|a| rational_as_written(a, x));
    }
    e.is_pow() && crate::core::expr::is_integer_class(&e.args()[1]) && rational_as_written(&e.args()[0], x)
}

/// The most points at which [`by_sign_regions`] cuts the real line
/// (`_MAX_SIGN_POINTS`).
const MAX_SIGN_POINTS: usize = 12;

/// The truth of a relation between two numbers, an error when it is not
/// decided (Python's `bool` of a relation).
fn decided(relation: Basic) -> PolyResult<bool> {
    if is_true(&relation) || is_false(&relation) {
        return Ok(is_true(&relation));
    }
    Err(PolyError::Type(
        "cannot determine truth value of Relational".to_string(),
    ))
}
fn above(a: &Basic, b: &Basic) -> PolyResult<bool> {
    decided(crate::core::relational::gt(a, b)?)
}

/// A rational number strictly between `left` and `right` (either may be
/// infinite), `None` when the floats do not separate them
/// (`_rational_between`).
fn rational_between(left: &Basic, right: &Basic) -> PolyResult<Option<Basic>> {
    use crate::core::evalf::to_float;
    match (yes(left, Predicate::infinite), yes(right, Predicate::infinite)) {
        (true, true) => Ok(Some(Basic::zero())),
        (true, false) => Ok(Some(int(to_float(right)?.floor() as i64 - 1))),
        (false, true) => Ok(Some(int(to_float(left)?.ceil() as i64 + 1))),
        (false, false) => crate::sets::fancysets::rational_middle(left, right),
    }
}

/// Whether `e` is `Abs(u)` or `sign(u)`.
fn is_signed(e: &Basic) -> bool {
    e.is_function(Function::Abs) || e.is_function(Function::Sign)
}

/// The real roots of the polynomial `e` in `x`.
fn polynomial_real_roots(e: &Basic, x: &Basic) -> PolyResult<Vec<Basic>> {
    crate::polys::complexrootof::real_roots(e, Some(x), true)
}

/// The real solutions of `f = 0`, `f` a rational function of `x`, of `Abs(u)`,
/// `sign(u)` and of powers `B**r` with rational `r`, `u` and `B` polynomials
/// with rational coefficients: the real line is cut at the real roots of the
/// `u` and `B`; on each open piece `Abs(u)` is `u` or `-u` and `sign(u)` is `1`
/// or `-1`, and the powers of the positive bases are eliminated by resultants
/// (`y**q = B`), whose polynomial in `x` has every solution among its roots; a
/// piece on which a base of a fractional power is negative has none (the real
/// functions are not defined there). The candidates and the cut points are
/// kept when they are proved solutions. `real_root(x, 3)**2/x =
/// x/real_root(x**2 - 1, 3)**2` at `x = +-1/sqrt(2)` only (sympy/sympy#25711;
/// `0` and `+-1` make a denominator zero). `None` when `f` is not such an
/// expression or a candidate is not decided (`_by_sign_regions`).
#[allow(clippy::mutable_key_type)]
fn by_sign_regions(f: &Basic, x: &Basic) -> PolyResult<Option<Basic>> {
    use super::solvers::{checksol, coefficients};
    use std::collections::HashMap;
    if f.free_symbols() != std::collections::BTreeSet::from([x.clone()]) {
        return Ok(None);
    }
    let nodes: Vec<Basic> = f.atoms(Some(&|a: &Basic| (is_signed(a) || a.is_pow()) && a.has(x)));
    let signed: Vec<Basic> = nodes.iter().filter(|a| is_signed(a)).cloned().collect();
    let fractional = |a: &Basic| a.is_pow() && !yes(&a.args()[1], Predicate::integer);
    let powers: Vec<Basic> = nodes
        .iter()
        .filter(|a| fractional(a) && !a.args()[1].has(x))
        .cloned()
        .collect();
    if signed.is_empty()
        || nodes.iter().any(|a| a.is_pow() && a.args()[1].has(x))
        || powers.iter().any(|a| !a.args()[1].is_rational_class())
    {
        return Ok(None);
    }
    let mut arguments: Vec<Basic> = Vec::new();
    for a in &signed {
        if !arguments.contains(&a.args()[0]) {
            arguments.push(a.args()[0].clone());
        }
    }
    // the expression must be rational in x once the nodes are masked
    let masks: HashMap<Basic, Basic> = signed
        .iter()
        .chain(&powers)
        .map(|a| (a.clone(), crate::core::symbol::Dummy::new("m", &[]).0))
        .collect();
    let (numerator, denominator) = fraction(&f.xreplace(&masks))?;
    for part in [&numerator, &denominator] {
        if part
            .preorder()
            .iter()
            .any(|a| is_signed(a) || (fractional(a) && a.has(x)))
        {
            return Ok(None);
        }
    }
    let has_signed = |e: &Basic| e.preorder().iter().any(is_signed);
    let mut cuts: Vec<Basic> = Vec::new();
    let mut cut = |e: &Basic| -> PolyResult<()> {
        for r in polynomial_real_roots(e, x)? {
            if !cuts.contains(&r) {
                cuts.push(r);
            }
        }
        Ok(())
    };
    for u in &arguments {
        if has_signed(u) || coefficients(u, x)?.is_none() {
            return Ok(None);
        }
    }
    for u in &arguments {
        cut(u)?;
    }
    for power in &powers {
        // the bases which are polynomials change sign at their roots too
        let base: &Basic = &power.args()[0];
        if !has_signed(base) && coefficients(base, x)?.is_some() {
            cut(base)?;
        }
    }
    if cuts.len() > MAX_SIGN_POINTS {
        return Ok(None);
    }
    let mut keyed: Vec<(f64, Basic)> = Vec::new();
    for c in cuts {
        keyed.push((crate::core::evalf::to_float(&c)?, c));
    }
    keyed.sort_by(|a, b| a.0.total_cmp(&b.0));
    let cuts: Vec<Basic> = keyed.into_iter().map(|(_, c)| c).collect();
    let mut ends: Vec<Basic> = vec![Basic::negative_oo()];
    ends.extend(cuts.iter().cloned());
    ends.push(Basic::oo());
    let mut found: Vec<Basic> = Vec::new();
    for piece in ends.windows(2) {
        let (left, right): (&Basic, &Basic) = (&piece[0], &piece[1]);
        let Some(probe) = rational_between(left, right)? else {
            return Ok(None);
        };
        let mut rule: HashMap<Basic, Basic> = HashMap::new();
        for node in &signed {
            let argument: &Basic = &node.args()[0];
            let value: Basic = crate::core::subs::subs(argument, x, &probe)?;
            let Some(rational) = value.as_rational().filter(|v| !v.is_zero()) else {
                return Ok(None);
            };
            let sign: Basic = int(if crate::numbers::rat_is_negative(rational) {
                -1
            } else {
                1
            });
            let replaced: Basic = if node.is_function(Function::Abs) {
                mul2(&sign, argument)?
            } else {
                sign
            };
            rule.insert(node.clone(), replaced);
        }
        let Some(solved) = positive_radicals(&f.xreplace(&rule), x, left, right, &probe)? else {
            return Ok(None);
        };
        found.push(solved);
    }
    let mut points: Vec<Basic> = Vec::new();
    for c in &cuts {
        match checksol(f, x, c)? {
            None => {
                let value: Basic = match crate::core::subs::subs(f, x, c) {
                    Ok(value) => value,
                    Err(PolyError::ZeroDivision(_)) => continue,
                    Err(e) => return Err(e),
                };
                let undefined = |n: &Basic| matches!(n.head(), Head::ComplexInfinity | Head::NaN);
                if value.preorder().iter().any(undefined) || yes(&value, Predicate::infinite) {
                    continue;
                }
                return Ok(None);
            }
            Some(true) if real_functions_at(f, x, c)? == Some(true) => points.push(c.clone()),
            Some(_) => {}
        }
    }
    found.insert(0, finite_or_empty(&points));
    union(&found).map(Some)
}

/// The solutions of `g = 0` in the open interval `(left, right)`, `g` a
/// rational function of `x` and of powers `B**r`, `B` a polynomial with
/// rational coefficients without root in the interval: empty where a base is
/// negative; the real roots of the resultant otherwise, kept when proved
/// solutions ([`by_sign_regions`]) (`_positive_radicals`).
#[allow(clippy::mutable_key_type)]
fn positive_radicals(g: &Basic, x: &Basic, left: &Basic, right: &Basic, probe: &Basic) -> PolyResult<Option<Basic>> {
    use super::solvers::{checksol, coefficients};
    use crate::numbers::{denom, lcm, rat_from_int, rat_is_negative, Int};
    let inside = |r: &Basic| -> PolyResult<bool> { Ok(above(r, left)? && above(right, r)?) };
    let powers: Vec<Basic> = g.atoms(Some(&|a: &Basic| {
        a.is_pow() && a.args()[0].has(x) && !yes(&a.args()[1], Predicate::integer)
    }));
    // the bases with the common denominator of their exponents and the symbol of their root
    let mut bases: Vec<(Basic, Int, Basic)> = Vec::new();
    for a in &powers {
        let (base, exponent): (&Basic, &Basic) = (&a.args()[0], &a.args()[1]);
        let Some(exponent) = exponent.as_rational() else {
            return Ok(None);
        };
        if coefficients(base, x)?.is_none() {
            return Ok(None);
        }
        match bases.iter_mut().find(|(b, _, _)| b == base) {
            Some(known) => known.1 = lcm(&known.1, &denom(exponent)),
            None => bases.push((
                base.clone(),
                denom(exponent),
                crate::core::symbol::Dummy::new("y", &[]).0,
            )),
        }
    }
    for (base, _, _) in &bases {
        let value: Basic = crate::core::subs::subs(base, x, probe)?;
        let Some(value) = value.as_rational() else {
            return Ok(None);
        };
        for r in polynomial_real_roots(base, x)? {
            if inside(&r)? {
                return Ok(None); // the base changes sign inside the piece
            }
        }
        if rat_is_negative(value) {
            return Ok(Some(empty_set()));
        }
    }
    let mut rule: std::collections::HashMap<Basic, Basic> = std::collections::HashMap::new();
    for a in &powers {
        let known = bases.iter().find(|(b, _, _)| *b == a.args()[0]);
        if let (Some((_, q, y)), Some(exponent)) = (known, a.args()[1].as_rational()) {
            let k: Basic = Basic::from_rational(exponent * rat_from_int(q));
            rule.insert(a.clone(), crate::core::power::pow(y, &k)?);
        }
    }
    let mut eliminated: Basic = fraction(&g.xreplace(&rule))?.0;
    eliminated = fraction(&eliminated)?.0;
    for (base, q, y) in &bases {
        if !eliminated.has(y) {
            continue;
        }
        let power: Basic = crate::core::power::pow(y, &Basic::from_rational(rat_from_int(q)))?;
        eliminated =
            crate::polys::polytools::resultant_expr(&eliminated, &sub(&power, base)?, std::slice::from_ref(y))?;
    }
    let free = eliminated.free_symbols();
    if free != std::collections::BTreeSet::from([x.clone()]) || coefficients(&eliminated, x)?.is_none() {
        return Ok(if free.is_empty() { Some(empty_set()) } else { None });
    }
    let mut kept: Vec<Basic> = Vec::new();
    for c in polynomial_real_roots(&eliminated, x)? {
        if kept.contains(&c) || !inside(&c)? {
            continue;
        }
        match checksol(g, x, &c)? {
            None => return Ok(None),
            Some(true) if real_functions_at(g, x, &c)? == Some(true) => kept.push(c),
            Some(_) => {}
        }
    }
    Ok(Some(finite_or_empty(&kept)))
}

/// `abs(a*x + b) < c` and `k*x**2 < c` (or `<=`) for a positive number `c`, the
/// coefficients free of `x` and real where the relation holds: by the sign of
/// `a` (or `k`), every real number where it is zero and the constant satisfies
/// the relation (Wester's N15 and N16, sympy/sympy#31275 V300) (`_band`).
fn band(f: &Basic, x: &Basic, op: RelOp) -> PolyResult<Option<Basic>> {
    use super::solvers::coefficients;
    use crate::core::logic::and_;
    use crate::core::relational as rl;
    let zero: Basic = Basic::zero();
    let (f, strict): (Basic, bool) = match op {
        RelOp::Gt => (neg(f)?, true),
        RelOp::Ge => (neg(f)?, false),
        RelOp::Lt => (f.clone(), true),
        RelOp::Le => (f.clone(), false),
        _ => return Ok(None),
    };
    let (constant, rest) = crate::core::expr::as_independent(&f, x, true)?;
    let c: Basic = neg(&constant)?;
    if !crate::core::assumptions::is_number(&c) || !yes(&c, Predicate::positive) {
        return Ok(None);
    }
    let between = |low: &Basic, high: &Basic| -> R { interval(low, high, strict, strict) };
    let possible = |condition: &Basic| -> PolyResult<bool> {
        let real: Vec<Basic> = condition
            .free_symbols()
            .iter()
            .map(|s| crate::assumptions::facts::element(s, &reals()))
            .collect::<PolyResult<_>>()?;
        let verdict: Option<bool> =
            crate::timeout::attempt_within(Some(2.0), || crate::assumptions::ask::ask(condition, &real, None))?
                .flatten();
        Ok(verdict != Some(false))
    };
    let pieces: Vec<(Basic, Basic)> = if rest.is_function(Function::Abs) {
        let Some(cs) = coefficients(&rest.args()[0], x)? else {
            return Ok(None);
        };
        if max_degree(&cs) != 1 || cs.iter().any(|(_, v)| v.has(x)) {
            return Ok(None);
        }
        let (a, b) = (coefficient(&cs, 1), coefficient(&cs, 0));
        if a.free_symbols().is_empty() {
            return Ok(None);
        }
        let size: Basic = crate::functions::elementary::complexes::abs_(&b)?;
        let flat: Basic = if strict { rl::lt(&size, &c)? } else { rl::le(&size, &c)? };
        let low: Basic = div(&sub(&neg(&c)?, &b)?, &a)?;
        let high: Basic = div(&sub(&c, &b)?, &a)?;
        vec![
            (rl::gt(&a, &zero)?, between(&low, &high)?),
            (rl::lt(&a, &zero)?, between(&high, &low)?),
            (and_(&[rl::eq(&a, &zero)?, flat]), reals()),
        ]
    } else {
        let Some(cs) = coefficients(&rest, x)? else {
            return Ok(None);
        };
        let [(2, k)] = cs.as_slice() else {
            return Ok(None);
        };
        if k.has(x) || k.free_symbols().is_empty() {
            return Ok(None);
        }
        let end: Basic = crate::core::power::pow(&div(&c, k)?, &Basic::half())?;
        vec![
            (rl::gt(k, &zero)?, between(&neg(&end)?, &end)?),
            (rl::le(k, &zero)?, reals()),
        ]
    };
    let mut kept: Vec<Basic> = Vec::new();
    for (condition, piece) in &pieces {
        if possible(condition)? {
            kept.push(condition_set(x, condition, piece)?);
        }
    }
    union(&kept).map(Some)
}

/// Whether `f` is a sum of positive numbers and of principal powers `u**r`,
/// `Abs(r) <= 1/2`, with positive coefficients, one term at least a number:
/// `arg(u**r)` is between `-pi/2` and `pi/2`, so that `re(f) > 0` and `f = 0`
/// has no solution (`root(x + 1, 3) + root(x**2 - 2, 5) + 1`,
/// sympy/sympy#31275, V258) (`_positive_real_part`).
fn positive_real_part(f: &Basic, x: &Basic) -> PolyResult<bool> {
    let mut number: bool = false;
    let half = crate::numbers::rat(1, 2);
    for term in crate::core::expr::terms_of(f) {
        let (coefficient, rest) = crate::core::expr::as_independent(&term, x, false)?;
        if !yes(&coefficient, Predicate::positive) {
            return Ok(false);
        }
        if rest == Basic::one() {
            number = true;
            continue;
        }
        let small: bool = rest.is_pow()
            && rest.args()[1]
                .as_rational()
                .is_some_and(|r| *r <= half && *r >= -half.clone());
        if !small {
            return Ok(false);
        }
    }
    Ok(number)
}

/// The elements of a finite set of solutions; `None` for another set.
fn finite_elements(solved: &Basic) -> Option<Vec<Basic>> {
    match solved.head() {
        Head::EmptySet => Some(Vec::new()),
        Head::FiniteSet => Some(solved.args().to_vec()),
        _ => None,
    }
}

/// The real solutions of `c_1 log(u_1) + ... + c_n log(u_n) + r = 0` with
/// integers `c_i`, rational functions `u_i` of `x` and a real number `r`: the
/// roots of `u_1**c_1 ... u_n**c_n = exp(-r)` at which every `u_i` is positive
/// (`log(x - 3) + log(x + 3) = 0` was unsolved: sympy/sympy#31275, V271)
/// (`_logarithm_sum`).
fn logarithm_sum(f: &Basic, x: &Basic) -> PolyResult<Option<Basic>> {
    if f.free_symbols().iter().any(|s| s != x) || !f.has(x) {
        return Ok(None);
    }
    let mut product: Basic = Basic::one();
    let mut rest: Basic = Basic::zero();
    for term in crate::core::expr::terms_of(f) {
        if !term.has(x) {
            rest = add2(&rest, &term)?;
            continue;
        }
        let (coefficient, logarithm) = crate::core::expr::as_independent(&term, x, false)?;
        if !logarithm.is_function(Function::Log) || !coefficient.is_integer_value() {
            return Ok(None);
        }
        let u: &Basic = &logarithm.args()[0];
        let rational: Option<bool> =
            crate::core::expr::polynomial_like(u, std::slice::from_ref(x), crate::core::expr::PolynomialKind::Rational);
        if rational != Some(true) {
            return Ok(None);
        }
        product = mul2(&product, &crate::core::power::pow(u, &coefficient)?)?;
    }
    if !yes(&rest, Predicate::real) {
        return Ok(None);
    }
    let value: Basic = crate::functions::elementary::exponential::exp(&neg(&rest)?)?;
    let Some(solved) = solve_real(&is_zero_node(&sub(&product, &value)?), x, false)? else {
        return Ok(None);
    };
    let Some(elements) = finite_elements(&solved) else {
        return Ok(None);
    };
    let mut kept: Vec<Basic> = Vec::new();
    for v in elements {
        match real_functions_at(f, x, &v)? {
            None => return Ok(None),
            Some(true) => kept.push(v),
            Some(false) => {}
        }
    }
    Ok(Some(finite_or_empty(&kept)))
}

/// The real solutions of `g(h(x)) = 0`, `h` the sine or the cosine of `x` in
/// every place where `x` occurs and `g` not a polynomial: those of `h(x) = v`
/// for the roots `v` of `g` in `[-1, 1]` (`3**cos(x) = cos(x)**3` has none:
/// sympy/sympy#31275, V263) (`_in_one_kernel`).
fn in_one_kernel(f: &Basic, x: &Basic) -> PolyResult<Option<Basic>> {
    let mut kernels: Vec<Basic> = Vec::new();
    for node in f.preorder() {
        if (node.is_function(Function::Sin) || node.is_function(Function::Cos))
            && node.has(x)
            && !kernels.contains(&node)
        {
            kernels.push(node);
        }
    }
    let [kernel] = kernels.as_slice() else {
        return Ok(None);
    };
    if f.free_symbols().iter().any(|s| s != x) {
        return Ok(None);
    }
    let u: Basic = crate::core::symbol::Dummy::new("u", &[(Predicate::real, true)]).0;
    let g: Basic = put(f, kernel, &u)?;
    let polynomial: Option<bool> = crate::core::expr::polynomial_like(
        &g,
        std::slice::from_ref(&u),
        crate::core::expr::PolynomialKind::Polynomial,
    );
    if g.has(x) || polynomial == Some(true) {
        return Ok(None);
    }
    let Some(solved) = solve_real(&is_zero_node(&g), &u, false)? else {
        return Ok(None);
    };
    let Some(elements) = finite_elements(&solved) else {
        return Ok(None);
    };
    let mut pieces: Vec<Basic> = Vec::new();
    for v in &elements {
        let square: Basic = crate::core::power::pow(v, &int(2))?;
        let Some(outside) = crate::assumptions::analysis::certified_sign(&sub(&square, &int(1))?)? else {
            return Ok(None);
        };
        if outside > 0 {
            continue;
        }
        let Some(piece) = periodic_real(&sub(kernel, v)?, x, false)? else {
            return Ok(None);
        };
        pieces.push(piece);
    }
    if pieces.is_empty() {
        return Ok(Some(empty_set()));
    }
    union(&pieces).map(Some)
}

/// The real line when `f` is zero on it: its derivative is zero, it is zero at
/// a point, and it is made of functions defined and continuous on the whole
/// line, logarithms of positive functions among them (`log(exp(2*x) + 1) +
/// log(1 - tanh(x)) = log(2)`, sympy/sympy#31275, V273) (`_real_identity`).
fn real_identity(f: &Basic, x: &Basic) -> PolyResult<Option<Basic>> {
    use crate::simplify::structure::is_zero;
    if f.free_symbols().iter().any(|s| s != x) || !f.has(x) {
        return Ok(None);
    }
    let nodes: Vec<Basic> = f.preorder();
    for node in nodes.iter().filter(|n| n.has(x)) {
        let entire: bool = match node.head() {
            Head::Add | Head::Mul => true,
            Head::Pow => {
                let (base, exponent) = (&node.args()[0], &node.args()[1]);
                (exponent.is_integer_value() && !yes(exponent, Predicate::negative)) || yes(base, Predicate::positive)
            }
            Head::Function(g) => matches!(
                g,
                Function::Log
                    | Function::Exp
                    | Function::Sin
                    | Function::Cos
                    | Function::Sinh
                    | Function::Cosh
                    | Function::Tanh
            ),
            _ => node == x,
        };
        if !entire {
            return Ok(None);
        }
    }
    let third: Basic = Basic::from_rational(crate::numbers::rat(1, 3));
    let sample: Basic = crate::core::subs::subs(f, x, &third)?;
    let Some(value) = crate::numeric::reliable_value(&sample, 15, &[]) else {
        return Ok(None);
    };
    let (re, im) = crate::core::evalf::parts(&value);
    if re.to_f64().value().hypot(im.to_f64().value()) > 1e-9
        || is_zero(&crate::core::subs::subs(f, x, &Basic::zero())?, &[])? != Some(true)
        || is_zero(&crate::core::function::derivative(f, x)?, &[])? != Some(true)
    {
        return Ok(None);
    }
    for node in nodes.iter().filter(|n| n.is_function(Function::Log) && n.has(x)) {
        let positive: Basic = crate::core::relational::gt(&node.args()[0], &Basic::zero())?;
        let holds: bool = is_true(&positive)
            || (matches!(positive.head(), Head::Relational(_)) && solve_real(&positive, x, false)? == Some(reals()));
        if !holds {
            return Ok(None);
        }
    }
    Ok(Some(reals()))
}

// -- the complex equations

/// The branches of `g(u) = g(c)`, `g(c)` a number which is defined (`r`): `u` is
/// `c` or its mirror image, up to the period, whatever the principal value of
/// the inverse at `g(c)` (`tan(x + I) = tan(1 + I)` gave `n*pi - I + atan(tan(1 +
/// I))`, whose real members were not found, sympy/sympy#32176 SS3); `None` for
/// another right side (the first case of `_complex_branches`).
fn mirrored_branches(f: Function, r: &Basic) -> PolyResult<Option<Vec<(Basic, Basic)>>> {
    use crate::functions::elementary::{hyperbolic, trigonometric};
    if !r.is_function(f) || !crate::core::assumptions::is_number(r) || !yes(&r.args()[0], Predicate::finite) {
        return Ok(None);
    }
    let c: Basic = r.args()[0].clone();
    let pi: Basic = Basic::pi();
    let pi_i: Basic = mul2(&pi, &Basic::imaginary_unit())?;
    let (two_pi, two_pi_i): (Basic, Basic) = (mul2(&int(2), &pi)?, mul2(&int(2), &pi_i)?);
    Ok(Some(match f {
        Function::Exp => vec![(c, two_pi_i)],
        Function::Sin => vec![(c.clone(), two_pi.clone()), (sub(&pi, &c)?, two_pi)],
        Function::Cos => vec![(c.clone(), two_pi.clone()), (neg(&c)?, two_pi)],
        Function::Tan if pole_truth(&trigonometric::cos(&c)?)? == Some(false) => vec![(c, pi)],
        Function::Sinh => vec![(c.clone(), two_pi_i.clone()), (sub(&pi_i, &c)?, two_pi_i)],
        Function::Cosh => vec![(c.clone(), two_pi_i.clone()), (neg(&c)?, two_pi_i)],
        Function::Tanh if pole_truth(&hyperbolic::cosh(&c)?)? == Some(false) => vec![(c, pi_i)],
        _ => return Ok(None),
    }))
}

fn complex_branches(g: &Basic, r: &Basic) -> PolyResult<Option<Vec<(Basic, Basic)>>> {
    use crate::functions::elementary::{inverse as h, inverse as t};
    let pi: Basic = Basic::pi();
    let i: Basic = Basic::imaginary_unit();
    let two_pi: Basic = mul2(&crate::core::basic::Basic::int(2), &pi)?;
    let two_pi_i: Basic = mul2(&two_pi, &i)?;
    let Head::Function(f) = g.head() else { return Ok(None) };
    if let Some(mirrored) = mirrored_branches(*f, r)? {
        return Ok(Some(mirrored));
    }
    Ok(match f {
        Function::Exp => {
            if *r == Basic::zero() {
                Some(vec![])
            } else {
                Some(vec![(crate::functions::elementary::exponential::log(r)?, two_pi_i)])
            }
        }
        Function::Sin => {
            let a: Basic = t::asin(r)?;
            Some(vec![(a.clone(), two_pi.clone()), (sub(&pi, &a)?, two_pi)])
        }
        Function::Cos => {
            let a: Basic = t::acos(r)?;
            Some(vec![(a.clone(), two_pi.clone()), (sub(&two_pi, &a)?, two_pi)])
        }
        Function::Tan => Some(vec![(t::atan(r)?, pi)]),
        Function::Sinh => {
            let a: Basic = h::asinh(r)?;
            Some(vec![
                (a.clone(), two_pi_i.clone()),
                (sub(&mul2(&i, &pi)?, &a)?, two_pi_i),
            ])
        }
        Function::Cosh => {
            let a: Basic = h::acosh(r)?;
            Some(vec![(a.clone(), two_pi_i.clone()), (sub(&two_pi_i, &a)?, two_pi_i)])
        }
        Function::Tanh => Some(vec![(h::atanh(r)?, mul2(&pi, &i)?)]),
        _ => None,
    })
}

/// `f = 0` written `g = r`, the terms and factors free of `x` moved to the
/// right ([`peel`]).
struct Peeled {
    g: Basic,
    r: Basic,
    /// The factors free of `x` divided by, each with the right side `r` of
    /// `d*g = r` at that step: where `d` is zero, `f = 0` is `0 = r`.
    divisors: Vec<(Basic, Basic)>,
}

/// `(g, r)` with `f = 0` equivalent to `g = r`, with the factors divided by
/// (`_peel_divisors`, `_peel`).
fn peel(f: &Basic, x: &Basic) -> PolyResult<Peeled> {
    let mut lhs: Basic = f.clone();
    let mut r: Basic = Basic::zero();
    let mut divisors: Vec<(Basic, Basic)> = Vec::new();
    for _ in 0..50 {
        if lhs.is_add() {
            let (independent, dependent) = crate::core::expr::as_independent(&lhs, x, true)?;
            if independent == Basic::zero() {
                break;
            }
            r = sub(&r, &independent)?;
            lhs = dependent;
            continue;
        }
        if lhs.is_mul() {
            let (independent, dependent) = crate::core::expr::as_independent(&lhs, x, false)?;
            if independent == Basic::one() {
                break;
            }
            divisors.push((independent.clone(), r.clone()));
            r = div(&r, &independent)?;
            lhs = dependent;
            continue;
        }
        break;
    }
    Ok(Peeled { g: lhs, r, divisors })
}

/// The solutions `generic` of `f = 0`, found by [`peel`], under the condition
/// that the factors divided by are not zero, and where one is, the whole
/// domain or nothing as the right side of its step vanishes or not (the bug:
/// `a*exp(x) = 1` had the images `log(1/a) + 2*I*pi*n`, `zoo` at `a = 0`,
/// where there is no solution) (`_with_vanishing_divisors`).
fn with_vanishing_divisors(f: &Basic, x: &Basic, divisors: &[(Basic, Basic)], generic: Basic, domain: &Basic) -> R {
    let mut generic: Basic = generic;
    for (d, r) in divisors.iter().rev() {
        if pole_truth(d)? == Some(false) {
            continue;
        }
        generic = with_vanishing_slope(f, x, d, generic, domain, Some(r))?;
    }
    Ok(generic)
}

/// The solutions `generic` of `g(slope*x + b) = c`, found by a division by
/// `slope`, under the condition that it is not zero, and where it is, the
/// whole domain or nothing as `f`, then free of `x`, vanishes or not (the
/// bug: `sin(a*x) = 1/2` had the images `(2*n*pi + pi/6)/a`, `zoo` at
/// `a = 0`, where there is no solution; `sin(a*x) = 0` holds for every `x`
/// there). A slope linear in one parameter gives the case `Eq(p, v)` with
/// `p = v` substituted (`_with_vanishing_slope`).
fn with_vanishing_slope(
    f: &Basic,
    x: &Basic,
    slope: &Basic,
    generic: Basic,
    domain: &Basic,
    constant: Option<&Basic>,
) -> R {
    if slope.free_symbols().is_empty() || is(slope, Predicate::zero) == Some(false) {
        return Ok(generic);
    }
    let constant: Basic = match constant {
        Some(c) => c.clone(),
        None => put(f, x, &Basic::zero())?,
    };
    let case: Basic = if let Some((p, value)) = linear_zero(slope)? {
        crate::core::logic::and_(&[
            crate::core::relational::eq(&p, &value)?,
            is_zero_relation(&put(&constant, &p, &value)?)?,
        ])
    } else {
        crate::core::logic::and_(&[is_zero_relation(slope)?, is_zero_relation(&constant)?])
    };
    let nonzero: Basic = crate::core::relational::ne(slope, &Basic::zero())?;
    union(&[condition_set(x, &nonzero, &generic)?, condition_set(x, &case, domain)?])
}

/// `g(u(x)) = c` for an exponential, trigonometric or hyperbolic `g`: the
/// images of the integers, `u(x) = v + n*period` solved for `x` (by a
/// division for a linear `u`, whose slope may vanish:
/// [`with_vanishing_slope`], unless not `cases`; otherwise as an equation of
/// its own, [`images_over`]). The factors free of `x` divided by may vanish
/// too ([`with_vanishing_divisors`]) (`_periodic`).
fn periodic(f: &Basic, x: &Basic, cases: bool) -> PolyResult<Option<Basic>> {
    use crate::functions::elementary::exponential::log;
    let Peeled { g, r, divisors } = peel(f, x)?;
    if r.has(x) {
        return Ok(None);
    }
    // b**u(x) = r for a number b: exp(log(b)*u) (2**exp(y) = -2 was unsolved: sympy/sympy#31275, V268)
    let number_power: bool = g.is_pow()
        && !g.args()[0].has(x)
        && crate::core::assumptions::is_number(&g.args()[0])
        && is(&g.args()[0], Predicate::zero) == Some(false)
        && pole_truth(&log(&g.args()[0])?)? == Some(false);
    let (u, branches): (Basic, Vec<(Basic, Basic)>) = if number_power {
        let u: Basic = g.args()[1].clone();
        if !crate::core::function::derivative(&u, x)?.has(x) {
            // (linear: by exponential_polynomial, two_exponentials)
            return Ok(None);
        }
        let mut branches: Vec<(Basic, Basic)> = Vec::new();
        if r != Basic::zero() {
            let base: Basic = log(&g.args()[0])?;
            let turn: Basic = mul2(&mul2(&int(2), &Basic::pi())?, &Basic::imaginary_unit())?;
            branches.push((div(&log(&r)?, &base)?, div(&turn, &base)?));
        }
        (u, branches)
    } else if matches!(g.head(), Head::Function(_)) && g.args().len() == 1 {
        let Some(branches) = complex_branches(&g, &r)? else {
            return Ok(None);
        };
        (g.args()[0].clone(), branches)
    } else {
        return Ok(None);
    };
    let n: Basic = integer_dummy("n");
    let a: Basic = crate::core::function::derivative(&u, x)?;
    let linear: bool = !a.has(x) && a != Basic::zero();
    let finish = |found: Basic| -> PolyResult<Option<Basic>> {
        if !cases {
            return Ok(Some(found));
        }
        let found: Basic = if linear {
            with_vanishing_slope(f, x, &a, found, &complexes(), None)?
        } else {
            found
        };
        Ok(Some(with_vanishing_divisors(f, x, &divisors, found, &complexes())?))
    };
    // exp(u) = r has no solution where r = 0: the inverse images are under
    // Ne(r, 0) when r may vanish (exp(x) = a gave log(a) + 2*I*pi*n at a = 0)
    let mut nonzero: Option<Basic> = None;
    if (g.is_function(Function::Exp) || number_power) && !r.free_symbols().is_empty() {
        match pole_truth(&r)? {
            Some(true) => return finish(empty_set()),
            None => nonzero = Some(ne_node(&r, &Basic::zero())),
            Some(false) => {}
        }
    }
    // tan and tanh do not take their asymptotic values, +-I and +-1:
    // tan(x) = I gave the images n*pi + oo*I of atan(I) = oo*I, and
    // tan(x) = a had no case for a = +-I, where there is no solution
    if matches!(g.head(), Head::Function(Function::Tan | Function::Tanh)) {
        let one: Basic = if g.is_function(Function::Tan) {
            Basic::imaginary_unit()
        } else {
            Basic::one()
        };
        let mut conditions: Vec<Basic> = Vec::new();
        for value in [one.clone(), neg(&one)?] {
            match pole_truth(&sub(&r, &value)?)? {
                Some(true) => return finish(empty_set()),
                None => conditions.push(ne_node(&r, &value)),
                Some(false) => {}
            }
        }
        if !conditions.is_empty() {
            nonzero = Some(crate::core::logic::and_(&conditions));
        }
    }
    let b: Basic = if linear {
        crate::core::subs::subs(&u, x, &Basic::zero())?
    } else {
        Basic::zero()
    };
    let mut images: Vec<Basic> = Vec::new();
    let mut seen: Vec<Basic> = Vec::new();
    for (value, period) in branches {
        let target: Basic = add2(&value, &mul2(&n, &period)?)?;
        if linear {
            let expression: Basic = cancel(&div(&sub(&target, &b)?, &a)?)?;
            let mut duplicate: bool = false;
            for other in &seen {
                if cancel(&sub(&expression, other)?)? == Basic::zero() {
                    duplicate = true;
                    break;
                }
            }
            if duplicate {
                continue;
            }
            seen.push(expression.clone());
            images.push(image_set(vec![n.clone()], &expression, &[integers()])?);
            continue;
        }
        // u(x) = v + n*period solved as an equation of its own, with all its
        // solutions: by solve_equation, exp(exp(x)) = 1 had the images
        // log(2*I*pi*n) only (not those plus 2*I*pi*k, the other
        // logarithms), log(0) at n = 0 among them, and sin(1/x) = 0 the
        // images 1/(2*pi*n), zoo at n = 0
        let Some(inner) = solve_complex(&sub(&u, &target)?, x, false)? else {
            return Ok(None);
        };
        let Some(pieces) = images_over(&inner, &n, x, &[], &[])? else {
            return Ok(None);
        };
        for piece in pieces {
            if !images.contains(&piece) {
                images.push(piece);
            }
        }
    }
    let mut found: Basic = if images.is_empty() {
        empty_set()
    } else {
        union(&images)?
    };
    if let Some(condition) = &nonzero {
        found = condition_set(x, condition, &found)?;
    }
    finish(found)
}

fn integer_dummy(name: &str) -> Basic {
    crate::core::symbol::Dummy::new(name, &[(Predicate::integer, true)]).0
}

fn image_set(variables: Vec<Basic>, image: &Basic, bases: &[Basic]) -> R {
    crate::sets::fancysets::image_set(&tuple(variables), image, bases)
}

/// The integers `n` at which `e` vanishes, `None` when they are not found
/// (`_integer_zeros`).
fn integer_zeros(e: &Basic, n: &Basic) -> PolyResult<Option<Vec<Basic>>> {
    if !e.has(n) {
        return Ok((pole_truth(e)? == Some(false)).then(Vec::new));
    }
    if e.free_symbols().iter().any(|s| s != n) {
        // (the solutions for generic values of the parameters only)
        return Ok(None);
    }
    let found: Option<Vec<Basic>> = crate::timeout::attempt_within(crate::settings::settings().timeout, || {
        super::solvers::solve_equation(e, n)
    })?
    .flatten();
    let Some(found) = found else { return Ok(None) };
    let mut zeros: Vec<Basic> = Vec::new();
    for v in found {
        if is_case(&v) || !v.free_symbols().is_empty() {
            return Ok(None);
        }
        match is(&v, Predicate::integer) {
            Some(true) => zeros.push(v),
            Some(false) => {}
            None => return Ok(None),
        }
    }
    Ok(Some(zeros))
}

fn difference(relation: &Basic) -> R {
    sub(&relation.args()[0], &relation.args()[1])
}

/// The image of the integers `n` other than `excluded` and satisfying the
/// inequations `conditions`, and of the `bases` of the other `variables`
/// (`over` of `_images_over`).
#[allow(clippy::mutable_key_type)]
fn image_over(
    image: &Basic,
    variables: &[Basic],
    bases: &[Basic],
    n: &Basic,
    excluded: &[Basic],
    conditions: &[Basic],
) -> PolyResult<Option<Basic>> {
    // (the variables of the inner images renamed, which are Dummy('n') as
    // well)
    let renamed: Vec<Basic> = variables.iter().map(|_| integer_dummy("k")).collect();
    let rule: std::collections::HashMap<Basic, Basic> =
        variables.iter().cloned().zip(renamed.iter().cloned()).collect();
    let image: Basic = crate::core::function::xreplace_evaluated(image, &rule)?;
    if !image.has(n) {
        // (a solution for the integers but finitely many, or those of
        // inequations)
        return Ok(Some(if renamed.is_empty() {
            finite_set(&[image])
        } else {
            image_set(renamed, &image, bases)?
        }));
    }
    let denominator: Basic = fraction(&image)?.1;
    if renamed.iter().any(|v| denominator.has(v)) {
        return Ok(None);
    }
    let mut condition: Vec<Basic> = conditions.to_vec();
    let poles: Vec<Basic> = if denominator.has(n) {
        match integer_zeros(&denominator, n)? {
            Some(poles) => poles,
            None => {
                // (unless an inequation says so already)
                let mut said: bool = false;
                for c in &condition {
                    if matches!(c.head(), Head::Relational(_)) && !cancel(&div(&difference(c)?, &denominator)?)?.has(n)
                    {
                        said = true;
                        break;
                    }
                }
                if !said {
                    condition.push(ne_node(&denominator, &Basic::zero()));
                }
                Vec::new()
            }
        }
    } else {
        Vec::new()
    };
    let mut omitted: Vec<Basic> = Vec::new();
    for v in excluded.iter().chain(&poles) {
        if !omitted.contains(v) {
            omitted.push(v.clone());
        }
    }
    let mut base: Basic = if omitted.is_empty() {
        integers()
    } else {
        complement(&integers(), &finite_set(&omitted))?
    };
    if !condition.is_empty() {
        base = condition_set(n, &crate::core::logic::and_(&condition), &base)?;
    }
    let mut all: Vec<Basic> = vec![n.clone()];
    all.extend(renamed);
    let mut all_bases: Vec<Basic> = vec![base];
    all_bases.extend(bases.iter().cloned());
    Ok(Some(image_set(all, &image, &all_bases)?))
}

/// The solutions `s` in `x` of an equation with the integer `n` in it, as
/// images of the integers `n` other than `excluded` and satisfying the
/// inequations `conditions` (and not those at which a solution has a pole):
/// a finite set gives images over `n`, an image over `k` images over
/// `(n, k)`, a condition on `n` the integers excluded (`Ne`; a base
/// `ConditionSet` of `n` when they depend on the parameters) or the solutions
/// at the integers where it holds (`Eq`), a condition on the parameters alone
/// a `ConditionSet` of `x`; `None` for anything else (`_images_over`).
fn images_over(
    s: &Basic,
    n: &Basic,
    x: &Basic,
    excluded: &[Basic],
    conditions: &[Basic],
) -> PolyResult<Option<Vec<Basic>>> {
    let mut result: Vec<Basic> = Vec::new();
    match s.head() {
        Head::EmptySet => Ok(Some(result)),
        Head::FiniteSet => {
            for e in s.args() {
                let Some(piece) = image_over(e, &[], &[], n, excluded, conditions)? else {
                    return Ok(None);
                };
                result.push(piece);
            }
            Ok(Some(result))
        }
        Head::ImageSet => {
            let (variables, image) = (s.args()[0].args(), &s.args()[1]);
            if matches!(image.head(), Head::Tuple) || variables.contains(n) {
                return Ok(None);
            }
            Ok(image_over(image, variables, &s.args()[2..], n, excluded, conditions)?.map(|piece| vec![piece]))
        }
        Head::Union => {
            for t in s.args() {
                let Some(pieces) = images_over(t, n, x, excluded, conditions)? else {
                    return Ok(None);
                };
                result.extend(pieces);
            }
            Ok(Some(result))
        }
        Head::ConditionSet => {
            let (condition, base_set) = (&s.args()[1], &s.args()[2]);
            if condition.has(x) {
                // a condition at each of finitely many solutions
                if !matches!(base_set.head(), Head::FiniteSet) {
                    return Ok(None);
                }
                for e in base_set.args() {
                    let at: Basic = condition_set(x, &put(condition, x, e)?, &finite_set(std::slice::from_ref(e)))?;
                    let Some(pieces) = images_over(&at, n, x, excluded, conditions)? else {
                        return Ok(None);
                    };
                    result.extend(pieces);
                }
                return Ok(Some(result));
            }
            conditional_images_over(condition, base_set, n, x, excluded, conditions)
        }
        _ => Ok(None),
    }
}

/// [`images_over`] of the set `base_set` under a condition without `x`.
fn conditional_images_over(
    condition: &Basic,
    base_set: &Basic,
    n: &Basic,
    x: &Basic,
    excluded: &[Basic],
    conditions: &[Basic],
) -> PolyResult<Option<Vec<Basic>>> {
    let terms: Vec<Basic> = if matches!(condition.head(), Head::And) {
        condition.args().to_vec()
    } else {
        vec![condition.clone()]
    };
    if !terms
        .iter()
        .all(|t| matches!(t.head(), Head::Relational(RelOp::Eq | RelOp::Ne)))
    {
        return Ok(None);
    }
    let mut more: Vec<Basic> = excluded.to_vec();
    let mut more_conditions: Vec<Basic> = conditions.to_vec();
    let mut outer: Vec<Basic> = Vec::new();
    let mut equations: Vec<Basic> = Vec::new();
    for term in terms {
        let e: Basic = difference(&term)?;
        if !e.has(n) {
            // a condition on the parameters alone
            outer.push(term);
        } else if rel_op(&term) == RelOp::Eq {
            equations.push(e);
        } else {
            match integer_zeros(&e, n)? {
                None => more_conditions.push(term),
                Some(zeros) => more.extend(zeros),
            }
        }
    }
    let found: Vec<Basic> = if equations.is_empty() {
        let Some(found) = images_over(base_set, n, x, &more, &more_conditions)? else {
            return Ok(None);
        };
        found
    } else {
        if equations.len() != 1 || more_conditions.len() != conditions.len() {
            return Ok(None);
        }
        let Some(values) = integer_zeros(&equations[0], n)? else {
            return Ok(None);
        };
        let mut found: Vec<Basic> = Vec::new();
        for v in values {
            if more.contains(&v) {
                continue;
            }
            let mut verdicts: Vec<Option<bool>> = Vec::new();
            for c in &more_conditions {
                if matches!(c.head(), Head::Relational(_)) {
                    verdicts.push(pole_truth(&put(&difference(c)?, n, &v)?)?);
                }
            }
            if verdicts.iter().any(|v| v.is_none()) {
                return Ok(None);
            }
            if verdicts.contains(&Some(true)) {
                continue;
            }
            found.push(put(base_set, n, &v)?);
        }
        found
    };
    if outer.is_empty() {
        return Ok(Some(found));
    }
    let where_: Basic = crate::core::logic::and_(&outer);
    found
        .iter()
        .map(|piece| condition_set(x, &where_, piece))
        .collect::<PolyResult<Vec<Basic>>>()
        .map(Some)
}

/// Whether the image `piece` of integers (all of them or those but finitely
/// many, its poles) is real at each of them, by the assumptions
/// (`_real_on_base`).
#[allow(clippy::mutable_key_type)]
fn real_on_base(piece: &Basic) -> PolyResult<Option<bool>> {
    if !matches!(piece.head(), Head::ImageSet) || matches!(piece.args()[1].head(), Head::Tuple) {
        return Ok(None);
    }
    let mut rule: std::collections::HashMap<Basic, Basic> = std::collections::HashMap::new();
    for (v, base) in piece.args()[0].args().iter().zip(&piece.args()[2..]) {
        let replaced: Basic = match base.head() {
            Head::Integers => integer_dummy("n"),
            // (the integers but the poles of the image)
            Head::Complement
                if matches!(base.args()[0].head(), Head::Integers)
                    && matches!(base.args()[1].head(), Head::FiniteSet)
                    && base.args()[1].args().iter().all(|e| yes(e, Predicate::integer)) =>
            {
                if base.args()[1].args() == [Basic::zero()] {
                    crate::core::symbol::Dummy::new("n", &[(Predicate::integer, true), (Predicate::nonzero, true)]).0
                } else {
                    integer_dummy("n")
                }
            }
            _ => return Ok(None),
        };
        rule.insert(v.clone(), replaced);
    }
    let image: Basic = crate::core::function::xreplace_evaluated(&piece.args()[1], &rule)?;
    if let Some(verdict) = is(&image, Predicate::real) {
        return Ok(Some(verdict));
    }
    // a quotient of real expressions: real wherever it is defined, and
    // images_over left the integers at which its denominator vanishes out of
    // the base (3/(pi*(2*n + 1)) for sin(3/x) = 0, where the assumptions do
    // not see that 2*n + 1 is not zero)
    let (numerator, denominator) = fraction(&image)?;
    if rule.values().any(|v| denominator.has(v))
        && yes(&numerator, Predicate::real)
        && yes(&denominator, Predicate::real)
    {
        return Ok(Some(true));
    }
    Ok(None)
}

fn periodic_real(f: &Basic, x: &Basic, generic: bool) -> PolyResult<Option<Basic>> {
    let Peeled { g, r, .. } = peel(f, x)?;
    if !matches!(g.head(), Head::Function(Function::Sin | Function::Cos | Function::Tan))
        || r.has(x)
        || !yes(&r, Predicate::real)
    {
        return Ok(None);
    }
    if !matches!(g.head(), Head::Function(Function::Tan)) {
        let bound: Basic =
            crate::core::relational::le(&crate::functions::elementary::complexes::abs_(&r)?, &Basic::one())?;
        if !is_true(&bound) {
            return Ok(None);
        }
    }
    let Some(found) = periodic(f, x, false)? else {
        return Ok(None);
    };
    let pieces: Vec<Basic> = if matches!(found.head(), Head::Union) {
        found.args().to_vec()
    } else {
        vec![found.clone()]
    };
    let slope: Basic = crate::core::function::derivative(&g.args()[0], x)?;
    for piece in &pieces {
        if !matches!(piece.head(), Head::ImageSet) {
            return Ok(None);
        }
        let image: &Basic = &piece.args()[1];
        if matches!(image.head(), Head::Tuple) || is(image, Predicate::real) == Some(false) {
            return Ok(None);
        }
        // an argument which is not linear: the images must be real at every
        // integer of their base (the bug: sin(exp(x)) = 1/2 had the images
        // log(2*pi*n + pi/6), not real for n < 0, and sin(x*exp(x)) = 0 those
        // of LambertW(2*pi*n), not real for n < 0)
        if slope.has(x) && real_on_base(piece)? != Some(true) {
            return Ok(None);
        }
    }
    if slope.has(x) || generic {
        return Ok(Some(found));
    }
    Ok(Some(with_vanishing_slope(f, x, &slope, found, &reals(), None)?))
}

/// `(a*x + b)*exp(c*x + d) + e = 0` with `a`, `c` and `e` not zero and no
/// `x` in the coefficients, by all the branches of Lambert's function
/// (`_lambert`, not SymPy's, which leaves a `ConditionSet`): with
/// `t = c*x + c*b/a` it is `t*exp(t) = z`, `z = -(c*e/a)*exp(c*b/a - d)`,
/// so that `x = (W_n(z) - c*b/a)/c` for the integers `n`. The exponentials
/// of the terms may differ by factors free of `x`. An equation `a*x + b +
/// B*exp(c*x + d) = 0` is this one times `exp(-c*x)`, which does not vanish.
fn lambert(f: &Basic, x: &Basic) -> PolyResult<Option<Basic>> {
    lambert_at(f, x, 0)
}

/// [`lambert`], with `depth` 1 for an equation already divided by its
/// exponential.
#[allow(clippy::mutable_key_type)]
fn lambert_at(f: &Basic, x: &Basic, depth: usize) -> PolyResult<Option<Basic>> {
    use crate::core::add::sub;
    use crate::core::function::expand_default as expand;
    use crate::core::mul::{div, mul, neg};
    use crate::functions::elementary::exponential::{exp, lambertw};
    use crate::polys::polytools::cancel;
    let nodes: Vec<Basic> = f.preorder();
    let mut exponentials: Vec<Basic> = Vec::new();
    for node in &nodes {
        if node.is_function(Function::Exp) && node.has(x) && !exponentials.contains(node) {
            exponentials.push(node.clone());
        }
    }
    let other_function: bool = nodes.iter().any(|node| {
        matches!(node.head(), Head::Function(_) | Head::Undefined(_)) && !node.is_function(Function::Exp) && node.has(x)
    });
    let variable_power: bool = nodes.iter().any(|node| node.is_pow() && node.args()[1].has(x));
    if exponentials.is_empty() || other_function || variable_power {
        return Ok(None);
    }
    let zero: Basic = Basic::zero();
    let c: Basic = crate::core::function::derivative(&exponentials[0].args()[0], x)?;
    if c.has(x) || c == zero {
        return Ok(None);
    }
    let t: Basic = crate::core::symbol::Dummy::new("t", &[]).0;
    let mut rule: std::collections::HashMap<Basic, Basic> = std::collections::HashMap::new();
    for a in &exponentials {
        let shift: Basic = expand(&sub(&a.args()[0], &mul(&[c.clone(), x.clone()])?)?)?;
        if shift.has(x) {
            return Ok(None);
        }
        rule.insert(a.clone(), mul(&[exp(&shift)?, t.clone()])?);
    }
    let g: Basic = expand(&crate::core::function::xreplace_evaluated(f, &rule)?)?;
    // g = (a*x + b)*t + e
    let e: Basic = crate::core::subs::subs(&g, &t, &zero)?;
    let slope: Basic = expand(&sub(&g, &e)?)?;
    let linear: Basic = cancel(&div(&slope, &t)?, &[])?;
    if e.has(x) && !linear.has(x) && !linear.has(&t) && linear != zero && depth == 0 {
        // g = (a*x + b) + B*t: divided by the exponential, which does not vanish, it is (a*x + b)*exp(-c*x) + B
        // (x + exp(x) = 2 was left unsolved over the complex numbers; its solutions are 2 - W_n(exp(2)))
        let inverse: Basic = exp(&neg(&mul(&[c.clone(), x.clone()])?)?)?;
        let divided: Basic = expand(&mul(&[e, inverse])?)?;
        return lambert_at(&crate::core::add::add(&[divided, linear])?, x, 1);
    }
    if e.has(x) || e == zero || linear.has(&t) || expand(&sub(&mul(&[linear.clone(), t.clone()])?, &slope)?)? != zero {
        return Ok(None);
    }
    let b: Basic = crate::core::subs::subs(&linear, x, &zero)?;
    let a_: Basic = expand(&sub(&linear, &b)?)?;
    let quotient: Basic = cancel(&div(&a_, x)?, &[])?;
    if quotient.has(x) || quotient == zero || expand(&sub(&mul(&[quotient.clone(), x.clone()])?, &a_)?)? != zero {
        return Ok(None);
    }
    let n: Basic = crate::core::symbol::Dummy::new("n", &[(Predicate::integer, true)]).0;
    let z: Basic = mul(&[
        neg(&div(&mul(&[c.clone(), e.clone()])?, &quotient)?)?,
        exp(&div(&mul(&[c.clone(), b.clone()])?, &quotient)?)?,
    ])?;
    let image: Basic = sub(&div(&lambertw(&z, Some(&n))?, &c)?, &div(&b, &quotient)?)?;
    let mut family: Basic = image_set(vec![n], &image, &[integers()])?;
    if pole_truth(&e)? != Some(false) {
        // e = 0 for some values of the parameters: there the solution is the
        // root -b/a of the linear factor (x*exp(x) = a gave LambertW(0, n),
        // -oo for n != 0, at a = 0)
        let root: Basic = cancel(&div(&neg(&b)?, &quotient)?, &[])?;
        family = union(&[
            condition_set(x, &ne_node(&e, &zero), &family)?,
            condition_set(x, &is_zero_node(&e), &finite_set(&[root]))?,
        ])?;
    }
    // the divisions by c and a: x*exp(a*x) = 1 gave LambertW(a, n)/a, not a
    // number at a = 0, where the equation is x = 1
    let family: Basic = with_degenerate_divisor(f, x, &quotient, family)?;
    Ok(Some(with_degenerate_divisor(f, x, &c, family)?))
}

/// The solutions `generic` of `f = 0`, found by a division by `d`, under the
/// condition that `d` is not zero, and where it is, the solutions of `f = 0`
/// then: solved when `d` is linear in one parameter (the case `Eq(p, v)`,
/// `p = v` substituted), unsolved (a `ConditionSet`) otherwise
/// (`_with_degenerate_divisor`).
fn with_degenerate_divisor(f: &Basic, x: &Basic, d: &Basic, generic: Basic) -> R {
    if d.free_symbols().is_empty() || pole_truth(d)? == Some(false) {
        return Ok(generic);
    }
    let special: Basic = if let Some((p, value)) = linear_zero(d)? {
        let at: Basic = put(f, &p, &value)?;
        let solved: Option<Basic> = if at.has(x) {
            solve_complex(&at, x, false)?
        } else {
            Some(condition_set(x, &is_zero_relation(&at)?, &complexes())?)
        };
        let solved: Basic = match solved {
            Some(solved) => solved,
            None => condition_set(x, &is_zero_node(&at), &complexes())?,
        };
        condition_set(x, &crate::core::relational::eq(&p, &value)?, &solved)?
    } else {
        let both: Basic = crate::core::logic::and_(&[is_zero_relation(d)?, is_zero_node(f)]);
        condition_set(x, &both, &complexes())?
    };
    let nonzero: Basic = crate::core::relational::ne(d, &Basic::zero())?;
    union(&[condition_set(x, &nonzero, &generic)?, special])
}

/// An exponential `exp(c*x + d)` or `b**(c*x + d)` ([`exponential_atoms`]).
struct Exponential {
    atom: Basic,
    /// The slope of the exponent of `e` (`c*log(b)`).
    slope: Basic,
    /// Its value at `x = 0` (`d*log(b)`).
    offset: Basic,
}

/// The exponentials of `f` with `x` in them, `exp(c*x + d)` and
/// `b**(c*x + d)` for a nonzero number `b` free of `x`; `None` when `x`
/// occurs elsewhere or in an exponent which is not linear
/// (`_exponential_atoms`).
fn exponential_atoms(f: &Basic, x: &Basic) -> PolyResult<Option<Vec<Exponential>>> {
    let mut found: Vec<Exponential> = Vec::new();
    for a in f.atoms(Some(&|e: &Basic| e.is_pow() || e.is_function(Function::Exp))) {
        if !a.has(x) {
            continue;
        }
        let (exponent, base): (Basic, Option<Basic>) = if a.is_function(Function::Exp) {
            (a.args()[0].clone(), None)
        } else if !a.args()[1].has(x) {
            // (x in the base: an exponential there is replaced, x elsewhere
            // stays and fails below)
            continue;
        } else {
            let base: &Basic = &a.args()[0];
            if base.has(x) || !crate::core::assumptions::is_number(base) || is(base, Predicate::zero) != Some(false) {
                return Ok(None);
            }
            (a.args()[1].clone(), Some(base.clone()))
        };
        let slope: Basic = crate::core::function::derivative(&exponent, x)?;
        if slope.has(x) || slope == Basic::zero() {
            return Ok(None);
        }
        let at_zero: Basic = crate::core::subs::subs(&exponent, x, &Basic::zero())?;
        found.push(match base {
            None => Exponential {
                atom: a,
                slope,
                offset: at_zero,
            },
            Some(base) => {
                let l: Basic = crate::functions::elementary::exponential::log(&base)?;
                Exponential {
                    atom: a,
                    slope: mul2(&slope, &l)?,
                    offset: mul2(&at_zero, &l)?,
                }
            }
        });
    }
    Ok(Some(found))
}

/// `f = 0` for `f` rational in exponentials `exp(c_k*x + d_k)` and powers
/// `b_k**(c_k*x + d_k)` whose slopes are rational multiples of one another
/// (`exp(2*x) + 2*exp(x) = 4`, `2**x = 5`, `4**x - 2**x = 1`): with
/// `t = exp(c*x)` for the common measure `c` of the slopes it is a rational
/// equation in `t`, and each of its roots `r` gives the images
/// `(log(r) + 2*I*pi*n)/c` of the integers; a root `0` gives none, and a root
/// which may vanish with the parameters gives them under `Ne(r, 0)`
/// (`_exponential_polynomial`).
#[allow(clippy::mutable_key_type)]
fn exponential_polynomial(f: &Basic, x: &Basic) -> PolyResult<Option<Basic>> {
    use crate::core::function::expand_default as expand;
    use crate::core::mul::mul;
    use crate::functions::elementary::exponential::{exp, log};
    use crate::numbers::{denom, gcd, numer, Int};
    let atoms: Vec<Exponential> = match exponential_atoms(f, x)? {
        Some(atoms) if !atoms.is_empty() => atoms,
        _ => return Ok(None),
    };
    let first: &Basic = &atoms[0].slope;
    let mut ratios: Vec<(Int, Int)> = Vec::new();
    for a in &atoms {
        let q: Basic = cancel(&div(&a.slope, first)?)?;
        match q.as_rational().filter(|_| matches!(q.head(), Head::Rational { .. })) {
            Some(r) => ratios.push((numer(r), denom(r))),
            None => return Ok(None),
        }
    }
    let mut common: Int = Int::ONE;
    for (_, d) in &ratios {
        let g: Int = gcd(&common, d);
        common = &common * d / g;
    }
    let c: Basic = div(first, &Basic::integer(common.clone()))?;
    // t = exp(c*x + shift), the shift of the exponentials which most share
    // it: exp(x + I) and exp(2*x + 2*I) are t and t**2 (with numbers such as
    // exp(I) as coefficients the roots in t were not found)
    let powers: Vec<Basic> = ratios.iter().map(|(p, q)| Basic::integer(p * (&common / q))).collect();
    let mut shift: Option<(usize, Basic)> = None;
    for (a, m) in atoms.iter().zip(&powers) {
        let d: Basic = div(&a.offset, m)?;
        let mut count: usize = 0;
        for (other, k) in atoms.iter().zip(&powers) {
            if expand(&sub(&other.offset, &mul2(k, &d)?)?)? == Basic::zero() {
                count += 1;
            }
        }
        if !shift.as_ref().is_some_and(|(best, _)| count <= *best) {
            shift = Some((count, d));
        }
    }
    let shift: Basic = shift.expect("an exponential").1;
    let t: Basic = crate::core::symbol::Dummy::new("t", &[]).0;
    let mut rule: std::collections::HashMap<Basic, Basic> = std::collections::HashMap::new();
    for (a, m) in atoms.iter().zip(&powers) {
        let rest: Basic = expand(&sub(&a.offset, &mul2(m, &shift)?)?)?;
        let coefficient: Basic = if rest == Basic::zero() {
            Basic::one()
        } else {
            mul2(
                &crate::core::subs::subs(&a.atom, x, &Basic::zero())?,
                &exp(&neg(&mul2(m, &shift)?)?)?,
            )?
        };
        rule.insert(a.atom.clone(), mul2(&coefficient, &crate::core::power::pow(&t, m)?)?);
    }
    let g: Basic = crate::core::function::xreplace_evaluated(f, &rule)?;
    if g.has(x) {
        return Ok(None);
    }
    let Some(solved) = solve_complex(&g, &t, false)? else {
        return Ok(None);
    };
    let pieces: Vec<Basic> = if matches!(solved.head(), Head::Union) {
        solved.args().to_vec()
    } else {
        vec![solved]
    };
    let n: Basic = integer_dummy("n");
    let turns: Basic = mul(&[int(2), Basic::pi(), Basic::imaginary_unit(), n.clone()])?;
    let mut images: Vec<Basic> = Vec::new();
    for piece in pieces {
        let mut condition: Basic = crate::core::logic::true_();
        let mut piece: Basic = piece;
        if matches!(piece.head(), Head::ConditionSet) {
            if piece.args()[1].free_symbols().contains(&t) {
                return Ok(None);
            }
            condition = piece.args()[1].clone();
            piece = piece.args()[2].clone();
        }
        if matches!(piece.head(), Head::EmptySet) {
            continue;
        }
        if !matches!(piece.head(), Head::FiniteSet) {
            return Ok(None);
        }
        for root in piece.args() {
            let verdict: Option<bool> = pole_truth(root)?;
            if verdict == Some(true) {
                continue;
            }
            let numerator: Basic = sub(&add2(&log(root)?, &turns)?, &shift)?;
            let image: Basic = image_set(vec![n.clone()], &cancel(&div(&numerator, &c)?)?, &[integers()])?;
            let where_: Basic = if verdict == Some(false) {
                condition.clone()
            } else {
                crate::core::logic::and_(&[condition.clone(), ne_node(root, &Basic::zero())])
            };
            images.push(if is_true(&where_) {
                image
            } else {
                condition_set(x, &where_, &image)?
            });
        }
    }
    Ok(Some(if images.is_empty() {
        empty_set()
    } else {
        union(&images)?
    }))
}

// PORTED FROM SYMPY: sympy/solvers/solveset.py:_solve_trig1
/// `f = 0` over the complex numbers for `f` rational in trigonometric and
/// hyperbolic functions of arguments linear in `x` (and in exponentials): each
/// function written with exponentials (`sin(u) = -I*(exp(I*u) - exp(-I*u))/2`,
/// `tanh(u) = (exp(u) - exp(-u))/(exp(u) + exp(-u))`) and the equation solved by
/// [`exponential_polynomial`] (SymPy's `_solve_trig1`): `sin(x) = cos(x)` has
/// the solutions `pi/4 + 2*pi*n` and `-3*pi/4 + 2*pi*n`. The poles of the
/// functions (`tan`, `sec`, ...) are roots of the denominator in the
/// exponentials, which are no solutions. `None` when `x` occurs elsewhere, in an
/// argument which is not linear, or the slopes of the arguments are not
/// rational multiples of one another (`_in_exponentials`).
#[allow(clippy::mutable_key_type)]
fn in_exponentials(f: &Basic, x: &Basic) -> PolyResult<Option<Basic>> {
    use crate::core::function::xreplace_evaluated;
    use std::collections::HashMap;
    let trigonometric = |e: &Basic| {
        matches!(
            e.head(),
            Head::Function(
                Function::Sin
                    | Function::Cos
                    | Function::Tan
                    | Function::Cot
                    | Function::Sec
                    | Function::Csc
                    | Function::Sinh
                    | Function::Cosh
                    | Function::Tanh
                    | Function::Coth
                    | Function::Sech
                    | Function::Csch
            )
        )
    };
    let mut atoms: Vec<Basic> = f.atoms(Some(&trigonometric));
    atoms.retain(|a| a.has(x));
    if atoms.is_empty() {
        return Ok(None);
    }
    let t: Basic = crate::core::symbol::Dummy::new("t", &[]).0;
    let mut rule: HashMap<Basic, Basic> = HashMap::new();
    for a in atoms {
        let [argument] = a.args() else { return Ok(None) };
        if crate::core::function::derivative(argument, x)?.has(x) {
            return Ok(None);
        }
        let of_t: Basic = crate::core::function::rebuild_evaluated(&a, vec![t.clone()])?;
        let alone: Basic =
            crate::core::rewriting::rewrite(&of_t, &[], "exp", &crate::core::rewriting::RewriteHints::default())?;
        if alone.preorder().iter().any(trigonometric) {
            return Ok(None);
        }
        let written: Basic = xreplace_evaluated(&alone, &HashMap::from([(t.clone(), argument.clone())]))?;
        rule.insert(a, written);
    }
    exponential_polynomial(&xreplace_evaluated(f, &rule)?, x)
}

/// `log(u(x)) = r` with `r` free of `x`: `u(x) = exp(r)` where
/// `-pi < im(r) <= pi` (the range of the principal logarithm), no solution
/// elsewhere; the condition is kept on the solutions when it is not decided
/// (`_logarithmic`).
fn logarithmic(f: &Basic, x: &Basic) -> PolyResult<Option<Basic>> {
    let Peeled { g, r, divisors } = peel(f, x)?;
    if !g.is_function(Function::Log) || r.has(x) {
        return Ok(None);
    }
    let part: Basic = crate::functions::elementary::complexes::im(&r)?;
    let pi: Basic = Basic::pi();
    let bounds: [Basic; 2] = [
        crate::core::relational::lt(&neg(&pi)?, &part)?,
        crate::core::relational::le(&part, &pi)?,
    ];
    if bounds.iter().any(is_false) {
        return Ok(Some(with_vanishing_divisors(
            f,
            x,
            &divisors,
            empty_set(),
            &complexes(),
        )?));
    }
    let inner: Basic = sub(&g.args()[0], &crate::functions::elementary::exponential::exp(&r)?)?;
    let Some(solved) = solve_complex(&inner, x, false)? else {
        return Ok(None);
    };
    let open: Vec<Basic> = bounds.into_iter().filter(|b| !is_true(b)).collect();
    let found: Basic = if open.is_empty() {
        solved
    } else {
        condition_set(x, &crate::core::logic::and_(&open), &solved)?
    };
    Ok(Some(with_vanishing_divisors(f, x, &divisors, found, &complexes())?))
}

/// The complex solutions of `c_1 log(u_1) + ... + c_n log(u_n) + r = 0` with
/// integers `c_i`, rational functions `u_i` of `x` and a number `r`, the
/// logarithms principal: a solution is a root of `u_1**c_1 ... u_n**c_n =
/// exp(-r)`, at which the left side is `2*I*pi*k` for an integer `k`, and it is
/// one exactly when `k = 0`, which its reliable value decides (the values are
/// `2*pi` apart). `log(x) + log(5/2 - x) = 0` has the roots `1/2` and `2`;
/// `log(x) = log(2*x - 1)` the root `1`. `None` when a value is not decided or
/// the equation is not of this kind (`_complex_logarithm_sum`).
fn complex_logarithm_sum(f: &Basic, x: &Basic) -> PolyResult<Option<Basic>> {
    use crate::core::expr::{as_independent, polynomial_like, terms_of, PolynomialKind};
    if !f.free_symbols().iter().eq([x]) {
        return Ok(None);
    }
    let mut product: Basic = Basic::one();
    let mut rest: Basic = Basic::zero();
    let mut logarithms: usize = 0;
    for term in terms_of(f) {
        if !term.has(x) {
            rest = add2(&rest, &term)?;
            continue;
        }
        let (coefficient, logarithm) = as_independent(&term, x, false)?;
        if !logarithm.is_function(Function::Log) || !coefficient.is_integer_value() {
            return Ok(None);
        }
        let u: &Basic = &logarithm.args()[0];
        if polynomial_like(u, std::slice::from_ref(x), PolynomialKind::Rational) != Some(true) {
            return Ok(None);
        }
        product = mul2(&product, &crate::core::power::pow(u, &coefficient)?)?;
        logarithms += 1;
    }
    if logarithms < 2 {
        return Ok(None);
    }
    let value: Basic = crate::functions::elementary::exponential::exp(&neg(&rest)?)?;
    let (numerator, denominator) = fraction(&sub(&product, &value)?)?;
    let Some(solved) = solve_complex(&numerator, x, false)? else {
        return Ok(None);
    };
    let Some(elements) = finite_elements(&solved) else {
        return Ok(None);
    };
    let digits: usize = crate::settings::settings().precision.max(15);
    let mut kept: Vec<Basic> = Vec::new();
    for v in elements {
        if pole_truth(&crate::core::subs::subs(&denominator, x, &v)?)? != Some(false) {
            return Ok(None);
        }
        let at: Basic = crate::core::subs::subs(f, x, &v)?;
        let value: Option<(f64, f64)> =
            crate::numeric::reliable_complex(&at, digits, &[]).filter(|(re, im)| re.is_finite() && im.is_finite());
        let Some((_, imaginary)) = value else {
            return Ok(None);
        };
        if imaginary.abs() < std::f64::consts::PI {
            kept.push(v);
        }
    }
    Ok(Some(finite_or_empty(&kept)))
}

/// `k*exp(s*x + d)`, a product of exponentials and of powers `b**(c*x + e)`.
struct ExponentialTerm {
    k: Basic,
    slope: Basic,
    offset: Basic,
    /// The bases with symbols, which are not zero there.
    bases: Vec<Basic>,
}

/// `term` as an [`ExponentialTerm`]; `None` for another form
/// (`_exponential_term`).
fn exponential_term(term: &Basic, x: &Basic) -> PolyResult<Option<ExponentialTerm>> {
    let mut k: Basic = Basic::one();
    let mut slope: Basic = Basic::zero();
    let mut offset: Basic = Basic::zero();
    let mut bases: Vec<Basic> = Vec::new();
    for factor in crate::core::expr::factors_of(term) {
        if !factor.has(x) {
            k = mul2(&k, &factor)?;
            continue;
        }
        let (exponent, scale): (Basic, Basic) = if factor.is_function(Function::Exp) {
            (factor.args()[0].clone(), Basic::one())
        } else if factor.is_pow() && !factor.args()[0].has(x) && !yes(&factor.args()[0], Predicate::zero) {
            let base: &Basic = &factor.args()[0];
            if pole_truth(base)? != Some(false) && !bases.contains(base) {
                bases.push(base.clone());
            }
            (
                factor.args()[1].clone(),
                crate::functions::elementary::exponential::log(base)?,
            )
        } else {
            return Ok(None);
        };
        let c: Basic = crate::core::function::derivative(&exponent, x)?;
        if c.has(x) {
            return Ok(None);
        }
        slope = add2(&slope, &mul2(&c, &scale)?)?;
        let start: Basic = crate::core::subs::subs(&exponent, x, &Basic::zero())?;
        offset = add2(&offset, &mul2(&start, &scale)?)?;
    }
    Ok(Some(ExponentialTerm {
        k,
        slope,
        offset,
        bases,
    }))
}

/// `k_1*exp(s_1*x + d_1) + k_2*exp(s_2*x + d_2) = 0` with numbers `k_i` which
/// are not zero: `x = (log(-k_2/k_1) + d_2 - d_1 + 2*I*pi*n)/(s_1 - s_2)`
/// (`a**x = b**x` and `x**z*y**z = 2` for `z` were unsolved: sympy/sympy#31275,
/// V267, V269). A slope `s_1 - s_2` which may vanish gets its case, and the
/// solutions are under the condition that the bases are not zero; the equation
/// at a zero of a base is left as it is (`_two_exponentials`).
fn two_exponentials(f: &Basic, x: &Basic, generic_only: bool) -> PolyResult<Option<Basic>> {
    use crate::core::logic::and_;
    let terms: Vec<Basic> = crate::core::expr::terms_of(f);
    let [first, second] = terms.as_slice() else {
        return Ok(None);
    };
    let (Some(first), Some(second)) = (exponential_term(first, x)?, exponential_term(second, x)?) else {
        return Ok(None);
    };
    if pole_truth(&first.k)? != Some(false) || pole_truth(&second.k)? != Some(false) {
        return Ok(None);
    }
    let slope: Basic = sub(&first.slope, &second.slope)?;
    if pole_truth(&slope)? == Some(true) {
        return Ok(None);
    }
    let n: Basic = integer_dummy("n");
    let ratio: Basic = div(&neg(&second.k)?, &first.k)?;
    let turns: Basic = crate::core::mul::mul(&[int(2), Basic::imaginary_unit(), Basic::pi(), n.clone()])?;
    let value: Basic = crate::core::add::add(&[
        crate::functions::elementary::exponential::log(&ratio)?,
        second.offset.clone(),
        neg(&first.offset)?,
        turns,
    ])?;
    let mut found: Basic = image_set(vec![n], &div(&value, &slope)?, &[integers()])?;
    if generic_only {
        return Ok(Some(found));
    }
    found = with_vanishing_slope(f, x, &slope, found, &complexes(), None)?;
    let mut bases: Vec<Basic> = first.bases;
    for b in second.bases {
        if !bases.contains(&b) {
            bases.push(b);
        }
    }
    if !bases.is_empty() {
        let zero: Basic = Basic::zero();
        let nonzero: Vec<Basic> = bases
            .iter()
            .map(|b| crate::core::relational::ne(b, &zero))
            .collect::<PolyResult<_>>()?;
        let mut pieces: Vec<Basic> = vec![condition_set(x, &and_(&nonzero), &found)?];
        for b in &bases {
            let at_zero: Basic = and_(&[crate::core::relational::eq(b, &zero)?, is_zero_node(f)]);
            pieces.push(condition_set(x, &at_zero, &complexes())?);
        }
        found = union(&pieces)?;
    }
    Ok(Some(found))
}

/// Whether `e` is a product of factors free of `x` and powers of exponentials
/// (it is nowhere zero) (`_exponentials_only`).
fn exponentials_only(e: &Basic, x: &Basic) -> bool {
    crate::core::expr::factors_of(e).iter().all(|factor| {
        let base: &Basic = if factor.is_pow() && !factor.args()[1].has(x) {
            &factor.args()[0]
        } else {
            factor
        };
        !base.has(x) || base.is_function(Function::Exp)
    })
}

/// Whether the denominator `value` at a root is zero for every value of the
/// parameters (`Some(true)`), for none (`Some(false)`: a nonzero number over
/// something, `1/b`), or this is not decided (`_pole_truth`).
fn pole_truth(value: &Basic) -> PolyResult<Option<bool>> {
    let verdict: Option<bool> = super::solvers::zero_truth_with(value, false)?;
    if verdict.is_some() {
        return Ok(verdict);
    }
    if !value.free_symbols().is_empty() && crate::numeric::vanishes(value)? == Some(true) {
        // (zero for every value of the parameters without being written 0: 2 was a root of x**2 - 4 under the
        // condition Ne(4*(sin(a)**2 + cos(a)**2 - 1), 0), a pole of (x**2 - 4)/((sin(a)**2 + cos(a)**2 - 1)*x**2
        // + x - 2) for every a; known bugs, batch 39)
        return Ok(Some(true));
    }
    let top: Basic = fraction(value)?.0;
    if crate::core::assumptions::is_number(&top) && is(&top, Predicate::zero) == Some(false) {
        return Ok(Some(false));
    }
    // a number which a reliable value shows not to be zero (x + 1 at a
    // quartic root in radicals: the root was under Ne(x + 1, 0))
    if crate::core::assumptions::is_number(value) && super::solvers::numeric_truth(value) == Some(false) {
        return Ok(Some(false));
    }
    Ok(None)
}

/// The complex numbers but the poles of the rational function `f` with the
/// denominator `denominator` (the roots of the denominators which bringing
/// `f` together cancelled too), `None` when they are not found
/// (`_defined_set`).
fn defined_set(f: &Basic, x: &Basic, denominator: &Basic) -> PolyResult<Option<Basic>> {
    use super::solvers::{coefficients, polynomial_roots};
    let mut poles: Vec<Basic> = Vec::new();
    let mut denominators: Vec<Basic> = vec![denominator.clone()];
    denominators.extend(cancelled_denominators(f, x, denominator)?);
    for d in denominators.iter().filter(|d| d.has(x)) {
        let Some(cs) = coefficients(d, x)?.filter(|cs| !cs.iter().any(|(_, c)| c.has(x))) else {
            return Ok(None);
        };
        if max_degree(&cs) == 0 {
            continue;
        }
        let without: Basic = without_hidden_zeros(d, x, &cs)?;
        let Some(roots) = polynomial_roots(&without, x, max_degree(&cs) as usize)? else {
            return Ok(None);
        };
        for r in roots {
            if !poles.contains(&r) {
                poles.push(r);
            }
        }
    }
    Ok(Some(if poles.is_empty() {
        complexes()
    } else {
        complement(&complexes(), &finite_set(&poles))?
    }))
}

fn solve_complex(f: &Basic, x: &Basic, generic_only: bool) -> PolyResult<Option<Basic>> {
    use super::solvers::{checksol, coefficients, polynomial_roots, solve_equation_with};
    let (numerator, denominator) = fraction(f)?;
    let cs = coefficients(&numerator, x)?;
    if let Some(cs) = cs.filter(|c| !c.iter().any(|(_, v)| v.has(x))) {
        if coefficients(&denominator, x)?.is_some() {
            let numerator: Basic = without_hidden_zeros(&numerator, x, &cs)?;
            let degree: i64 = max_degree(&cs);
            if degree == 0 {
                // a numerator free of x: no solution unless it vanishes, and
                // then every point where f is defined (the bug: a/x = 0 was
                // EmptySet, also at a = 0, where it holds for every x but 0)
                let verdict: Option<bool> = pole_truth(&numerator)?;
                // (an identity has every point where it is defined for solutions, generic or not: generic_only
                // gave EmptySet for log(x) - log(2*x) + log(2), sympy/sympy#31254)
                if verdict == Some(false) || (generic_only && verdict != Some(true)) {
                    return Ok(Some(empty_set()));
                }
                let Some(defined) = defined_set(f, x, &denominator)? else {
                    return Ok(None);
                };
                if verdict == Some(true) {
                    return Ok(Some(defined));
                }
                return Ok(Some(condition_set(x, &is_zero_relation(&numerator)?, &defined)?));
            }
            let mut found: Option<Vec<Basic>> = polynomial_roots(&numerator, x, degree as usize)?;
            if found.is_none() {
                found = crate::timeout::attempt_within(crate::settings::settings().timeout, || {
                    solve_equation_with(&numerator, x, true, false)
                })?
                .flatten();
            }
            let Some(found) = found else { return Ok(None) };
            let found: Vec<Basic> = expanded_numbers(&found)?;
            let mut kept: Vec<Basic> = Vec::new();
            let mut open: Vec<Basic> = Vec::new();
            let mut denominators: Vec<Basic> = vec![denominator.clone()];
            denominators.extend(cancelled_denominators(f, x, &denominator)?);
            let denominators: Vec<Basic> = denominators
                .iter()
                .filter(|d| d.has(x))
                .map(|d| polynomial_without_hidden_zeros(d, x))
                .collect::<PolyResult<_>>()?;
            for r in found {
                let verdicts: Vec<Option<bool>> = denominators
                    .iter()
                    .map(|d| pole_truth(&crate::core::subs::subs(d, x, &r)?))
                    .collect::<PolyResult<_>>()?;
                if verdicts.iter().all(|v| *v == Some(false)) {
                    kept.push(r);
                } else if !verdicts.contains(&Some(true)) {
                    open.push(r);
                }
            }
            // a root which is a root of the denominator for some values of the
            // parameters is a solution under the condition that it is not
            // (SymPy's Complement with the roots of the denominator): {b - 1}
            // for (x**2 - 1)/(x - 1) = b held at b = 2, where b - 1 = 1 is a
            // pole
            let mut generic: Basic = finite_or_empty(&kept);
            if !open.is_empty() {
                let product: Basic = Basic::new(Head::Mul, denominators);
                generic = union(&[
                    generic,
                    condition_set(x, &ne_node(&product, &Basic::zero()), &finite_set(&open))?,
                ])?;
            }
            if generic_only {
                // (the generic solutions keep the cases of the formulas, which fail where the equation is of
                // the same degree, not those of a vanishing leading coefficient)
                return Ok(Some(with_degenerate_formulas(
                    &numerator,
                    x,
                    &cs,
                    generic,
                    &complexes(),
                    &denominator,
                )?));
            }
            let lower_solutions = |g: &Basic, substitution: Option<(&Basic, &Basic)>| -> PolyResult<Option<Basic>> {
                let at = |e: &Basic| match substitution {
                    None => Ok(e.clone()),
                    Some((p, v)) => put(e, p, v),
                };
                let d: Basic = at(&denominator)?;
                if *g == Basic::zero() {
                    // (every point where f is defined; was the whole
                    // plane, poles included)
                    return defined_set(&at(f)?, x, &d);
                }
                solve_complex(&div(g, &d)?, x, false)
            };
            return Ok(Some(with_vanishing_lead(
                &numerator,
                x,
                &cs,
                generic,
                &lower_solutions,
                &complexes(),
                &denominator,
            )?));
        }
    }
    if let Some(p) = periodic(f, x, !generic_only)? {
        return Ok(Some(p));
    }
    if let Some(found) = in_exponentials(f, x)? {
        return Ok(Some(found));
    }
    if let Some(found) = exponential_polynomial(f, x)? {
        return Ok(Some(found));
    }
    if !denominator.has(x) {
        if let Some(found) = two_exponentials(&numerator, x, generic_only)? {
            return Ok(Some(found));
        }
    }
    if let Some(found) = logarithmic(f, x)? {
        return Ok(Some(found));
    }
    if let Some(found) = complex_logarithm_sum(f, x)? {
        return Ok(Some(found));
    }
    // (a denominator which is a product of exponentials does not vanish:
    // x*exp(-x) = 6, brought together as (x - 6*exp(x))/exp(x), was left
    // unsolved)
    let family: Option<Basic> = if !denominator.has(x) {
        lambert(&numerator, x)?
    } else if exponentials_only(&denominator, x) {
        lambert(f, x)?
    } else {
        None
    };
    if family.is_some() {
        return Ok(family);
    }
    if positive_real_part(f, x)? {
        return Ok(Some(empty_set()));
    }
    if algebraic(f, x) {
        let candidates: Option<Vec<Basic>> =
            crate::timeout::attempt_within(crate::settings::settings().timeout, || {
                solve_equation_with(f, x, true, false)
            })?
            .flatten();
        let Some(candidates) = candidates else {
            // (an eliminant of the radicals free of x: sqrt(x + a) = sqrt(x) at a = 0 only, where every x is a
            // solution; it was left unsolved)
            if !generic_only && f.free_symbols().iter().any(|s| s != x) {
                return constant_eliminant_set(f, x, &complexes());
            }
            return Ok(None);
        };
        let mut kept: Vec<Basic> = Vec::new();
        let mut conditional: Vec<Basic> = Vec::new();
        for v in candidates {
            if is_case(&v) {
                // a root under its exact condition on the parameters (solve_equation's cases): a**2 where a = 0 or
                // -pi/2 < arg(a) <= pi/2 for sqrt(x) = a, which was left unsolved
                let Some((root, condition)) = conditional_root(&v) else {
                    return Ok(None);
                };
                conditional.push(condition_set(x, &condition, &finite_set(&[root]))?);
                continue;
            }
            match checksol(f, x, &v)? {
                Some(false) => continue,
                None => return Ok(None),
                Some(true) => kept.push(v),
            }
        }
        let mut parts: Vec<Basic> = vec![finite_or_empty(&kept)];
        parts.extend(conditional);
        let generic_set: Basic = union(&parts)?;
        if generic_only {
            return Ok(Some(generic_set));
        }
        return with_radical_degree_sets(f, x, generic_set, &complexes()).map(Some);
    }
    // rational in trigonometric and hyperbolic functions and exponentials of linear arguments, through t = exp(s*x), and
    // c*exp(u) + a*x + b by every branch of Lambert's function (solvers round, task TE: sin(x) = cos(x), sin(x)**2 =
    // -1, exp(x) = x + 2)
    solve_complex_exponential(f, x)
}

/// The root and its condition of `Piecewise((root, condition), (nan, True))`,
/// the form of the roots of [`super::solvers::solve_equation_with`] which hold
/// for some values of the parameters only; `None` for another form
/// (`_conditional_root`).
fn conditional_root(v: &Basic) -> Option<(Basic, Basic)> {
    let [first, last] = v.args() else { return None };
    let (root, condition): (&Basic, &Basic) = (&first.args()[0], &first.args()[1]);
    if !matches!(last.args()[0].head(), Head::NaN) || !is_true(&last.args()[1]) {
        return None;
    }
    if is_case(root) || root.has(&Basic::nan()) {
        return None;
    }
    Some((root.clone(), condition.clone()))
}

/// The largest modulus (times the denominators) of
/// [`solve_modular_exponential`] (`_MAX_MODULUS`).
const MAX_MODULUS: i64 = 100_000;

/// The integer solutions of `Mod(K*B**x + C, m) = r`, given as `e = Mod(...) -
/// r`, `K`, `C` and `r` rational, `B >= 2` and `m > 0` integers: for `x >= 0`
/// the powers `B**x` modulo `m` (times the denominators) are periodic after a
/// first stretch, so the solutions are finitely many points and families `j +
/// p*n`, `n >= 0`; for `x < 0`, `K/B**k + C - r` is a multiple of `m` for
/// finitely many `k = -x` only, as it tends to `C - r` without reaching it.
/// `Mod(2*2**x - 1, 42) = 0` holds at `x = -1` only (sympy/sympy#31048). `None`
/// for another equation (`_solve_modular_exponential`).
fn solve_modular_exponential(e: &Basic, x: &Basic) -> PolyResult<Option<Basic>> {
    use crate::core::expr::{as_independent, is_integer_class, terms_of};
    use crate::core::function::expand_default;
    use crate::core::power::pow;
    use crate::numbers::{denom, lcm, mod_floor, numer, rat_ceil, rat_floor, rat_from_int, rat_is_negative, Int, Rat};
    let mods: Vec<Basic> = terms_of(e)
        .into_iter()
        .filter(|t| t.is_function(Function::Mod))
        .collect();
    let [node] = mods.as_slice() else {
        return Ok(None);
    };
    let rest: Basic = sub(e, node)?;
    let (f, modulus): (&Basic, &Basic) = (&node.args()[0], &node.args()[1]);
    let (Some(rest), Some(modulus)) = (
        rest.as_rational(),
        modulus
            .as_rational()
            .filter(|m| is_integer_class(modulus) && **m > Rat::ZERO),
    ) else {
        return Ok(None);
    };
    let r: Rat = -rest.clone();
    let m: Int = numer(modulus);
    if rat_is_negative(&r) || r >= *modulus {
        return Ok(Some(empty_set()));
    }
    let (constant, power_part) = as_independent(f, x, true)?;
    let Some(constant) = constant.as_rational() else {
        return Ok(None);
    };
    let factor: Basic = crate::core::subs::subs(&power_part, x, &Basic::zero())?;
    let Some(k_value) = factor.as_rational().filter(|k| !k.is_zero()) else {
        return Ok(None);
    };
    let base: Basic = div(&crate::core::subs::subs(&power_part, x, &Basic::one())?, &factor)?;
    let Some(b) = base.as_rational().filter(|_| is_integer_class(&base)).map(numer) else {
        return Ok(None);
    };
    if b < Int::from(2) {
        return Ok(None);
    }
    if expand_default(&sub(&power_part, &mul2(&factor, &pow(&base, x)?)?)?)? != Basic::zero() {
        return Ok(None);
    }
    let d: Rat = constant - &r;
    // x >= 0: L*K*B**x + L*D = 0 modulo L*m, L the common denominator
    let l: Int = lcm(&denom(k_value), &denom(&d));
    let Some(big) = i64::try_from(&(&l * &m)).ok().filter(|big| *big <= MAX_MODULUS) else {
        return Ok(None);
    };
    let (k_int, d_int): (Int, Int) = (numer(&(k_value * rat_from_int(&l))), numer(&(&d * rat_from_int(&l))));
    let modulo = |v: &Int| -> Int { mod_floor(v, &Int::from(big)) };
    let mut seen: Vec<Option<usize>> = vec![None; big as usize];
    let mut residues: Vec<Int> = Vec::new();
    let mut value: Int = modulo(&Int::ONE);
    let start: usize = loop {
        let at: usize = usize::try_from(&value).unwrap_or(0);
        if let Some(start) = seen[at] {
            break start;
        }
        seen[at] = Some(residues.len());
        let next: Int = modulo(&(&value * &b));
        residues.push(std::mem::replace(&mut value, next));
    };
    let period: Basic = int((residues.len() - start) as i64);
    let mut points: Vec<Basic> = Vec::new();
    let mut families: Vec<Basic> = Vec::new();
    let n: Basic = crate::core::symbol::Dummy::new("n", &[]).0;
    let naturals: Basic = Basic::atom(Head::Naturals0);
    for (j, power) in residues.iter().enumerate() {
        if modulo(&(&k_int * power + &d_int)) != Int::ZERO {
            continue;
        }
        if j < start {
            points.push(int(j as i64));
        } else {
            let image: Basic = add2(&int(j as i64), &mul2(&period, &n)?)?;
            families.push(image_set(vec![n.clone()], &image, std::slice::from_ref(&naturals))?);
        }
    }
    // x = -k < 0: K/B**k + D in m*Z; |K/B**k| is at least the distance
    // delta from D to the other multiples of m
    let absolute = |v: Rat| if rat_is_negative(&v) { -v } else { v };
    let nearest: Rat = &d / modulus;
    let (below, above): (Int, Int) = (rat_floor(&nearest), rat_ceil(&nearest));
    let delta: Option<Rat> = [&below - Int::ONE, below.clone(), above.clone(), &above + Int::ONE]
        .iter()
        .map(|q| absolute(&d - rat_from_int(&(q * &m))))
        .filter(|distance| !distance.is_zero())
        .min();
    let Some(delta) = delta else { return Ok(None) };
    let size: Rat = absolute(k_value.clone());
    let base: Rat = rat_from_int(&b);
    let mut k: i64 = 1;
    let mut scale: Rat = base.clone();
    while &scale * &delta <= size {
        if ((k_value / &scale + &d) / modulus).is_int() {
            points.push(int(-k));
        }
        k += 1;
        scale = &scale * &base;
    }
    families.insert(0, finite_or_empty(&points));
    union(&families).map(Some)
}

/// The solutions of a relation in `x` in `domain` (`solveset`): the
/// `ConditionSet` of the relation when it is not solved.
///
/// Over the reals a relation holds only where its sides are defined, also
/// when terms cancel in their difference (sympy/sympy#32063 IT2): `sqrt(x) +
/// x > sqrt(x) - 1` is `Interval(0, oo)`.
///
/// The values of the parameters at which a formula fails get cases of their
/// own: a vanishing leading coefficient, a slope `c` of `g(c*x + d) = r`
/// which vanishes, a degenerate value of Cardano's formula
/// ([`solveset_with`] for the generic solutions).
///
/// A bare expression is the equation `expr = 0`, as in SymPy: a number is an
/// equation without the unknown (`0` gives the domain, `1` the empty set).
///
/// A zero of a numerator at a zero of the denominator is no solution (`0/0` is
/// undefined), and over the reals a periodic function of an argument which is
/// not real is solved over the complex numbers or by its real and imaginary
/// parts; `g(u) = g(c)` over the complex numbers is solved by `c` and its
/// mirror images (sympy/sympy#32176 SS2, SS3): `cos(x + I) = cos(I)` over the
/// reals is `2*pi*k`, `tan(x + I) = tan(1 + I)` over the complex numbers `1 +
/// pi*n`.
pub fn solveset(relation: &Basic, x: &Basic, domain: &Basic) -> R {
    let _evaluating = crate::core::parameters::evaluating();
    solveset_with(relation, x, domain, false)
}

/// [`solveset`], with `generic` the solutions for generic values of the
/// parameters, as SymPy's are (for callers which make these cases
/// themselves).
pub fn solveset_with(relation: &Basic, x: &Basic, domain: &Basic, generic: bool) -> R {
    let _evaluating = crate::core::parameters::evaluating();
    // a bare expression is the equation expr = 0 (SymPy's rule; known bugs, batch 34)
    let equation: Basic;
    let relation: &Basic = if crate::core::logic::is_boolean(relation) {
        relation
    } else if crate::core::expr::is_expr(relation) {
        equation = crate::core::relational::eq(relation, &Basic::zero())?;
        &equation
    } else {
        return Err(PolyError::Type(format!("an expression is expected, got {}", relation)));
    };
    match relation.head() {
        Head::BooleanTrue => return Ok(domain.clone()),
        Head::BooleanFalse => return Ok(empty_set()),
        _ => {}
    }
    let unsolved: Basic = condition_set(x, relation, domain)?;
    if !matches!(relation.head(), Head::Relational(_)) || !relation.has(x) {
        return Ok(unsolved);
    }
    if matches!(domain.head(), Head::Integers) && rel_op(relation) == RelOp::Eq {
        let e: Basic = sub(&relation.args()[0], &relation.args()[1])?;
        if let Some(modular) = solve_modular_exponential(&e, x)? {
            return Ok(modular);
        }
    }
    let is_reals: bool = matches!(domain.head(), Head::Reals);
    let real: bool = is_reals || crate::sets::sets::is_subset(domain, &reals())? == Some(true);
    if real {
        let Some(mut found) = solve_real(relation, x, generic)? else {
            return Ok(unsolved);
        };
        // (the nodes are immutable: their cached facts do not change the order)
        #[allow(clippy::mutable_key_type)]
        let symbols: std::collections::BTreeSet<Basic> = relation
            .free_symbols()
            .into_iter()
            .filter(|s| s == x || is(s, Predicate::real) == Some(true))
            .collect();
        let lost: Vec<Basic> = crate::solvers::domainrule::lost_conditions(relation, &symbols)?;
        if !lost.is_empty() {
            // (the conditions of definition of the terms which cancelled in the difference of the sides, which
            // solve_real solves: sqrt(x) + x > sqrt(x) - 1 was Interval.open(-1, oo), sympy/sympy#32063 IT2)
            let Some(defined) = formula_solver(&crate::core::logic::and_(&lost), x)? else {
                return Ok(unsolved);
            };
            found = intersection(&[found, defined])?;
        }
        return if is_reals {
            Ok(found)
        } else {
            intersection(&[found, domain.clone()])
        };
    }
    if rel_op(relation) != RelOp::Eq {
        return Ok(unsolved);
    }
    let Some(found) = solve_complex(&sub(&relation.args()[0], &relation.args()[1])?, x, generic)? else {
        return Ok(unsolved);
    };
    if matches!(domain.head(), Head::Complexes) {
        return Ok(found);
    }
    intersection(&[found, domain.clone()])
}

#[cfg(test)]
mod bare_expression_tests {
    use super::*;

    #[test]
    fn a_bare_expression_is_an_equation() {
        let x: Basic = crate::core::symbol::Symbol::new("x", &[]).0;
        let f: Basic = sub(&x, &Basic::int(2)).unwrap();
        let equation: Basic = crate::core::relational::eq(&f, &Basic::zero()).unwrap();
        let found: Basic = solveset(&f, &x, &reals()).unwrap();
        assert_eq!(found, solveset(&equation, &x, &reals()).unwrap());
        assert_eq!(found, finite_set(&[Basic::int(2)]));
        assert_eq!(solveset(&Basic::zero(), &x, &reals()).unwrap(), reals());
        assert_eq!(solveset(&Basic::int(1), &x, &reals()).unwrap(), empty_set());
        assert!(solveset(&reals(), &x, &reals()).is_err());
    }
}
