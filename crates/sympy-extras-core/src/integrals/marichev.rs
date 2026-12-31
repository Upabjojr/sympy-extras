//! Port of `sympy_extras/integrals/marichev.py`: definite integrals on
//! `(0, oo)` by Marichev's method. The integrand is decomposed into a power
//! times one or two kernels with known Mellin transforms; one kernel is
//! evaluated at a point of its transform, two by the Mellin convolution
//! theorem as a Meijer G-function expanded by Slater's theorem; the value
//! is tidied (polar numbers, Bessel forms, real logarithms).

#![allow(clippy::mutable_key_type)]

use std::collections::HashMap;

use crate::core::assumptions::Predicate;
use crate::core::basic::{Basic, Function, Head};
use crate::core::expr::is;
use crate::error::{PolyError, PolyResult};
use crate::integrals::conditions::ConditionalValue;
use crate::integrals::mellin::{GammaQuotient, Match, Product};

type R = PolyResult<Basic>;

fn int(n: i64) -> Basic {
    Basic::int(n)
}
fn m2(a: &Basic, b: &Basic) -> R {
    crate::core::mul::mul(&[a.clone(), b.clone()])
}
fn a2(a: &Basic, b: &Basic) -> R {
    crate::core::add::add(&[a.clone(), b.clone()])
}
fn d2(a: &Basic, b: &Basic) -> R {
    crate::core::mul::div(a, b)
}
fn neg(a: &Basic) -> R {
    crate::core::mul::neg(a)
}
fn pw(a: &Basic, b: &Basic) -> R {
    crate::core::power::pow(a, b)
}
fn mul_all(v: &[Basic]) -> R {
    crate::core::mul::mul(v)
}
fn add_all(v: &[Basic]) -> R {
    crate::core::add::add(v)
}
fn func(e: &Basic) -> Option<Function> {
    match e.head() {
        Head::Function(f) => Some(*f),
        _ => None,
    }
}
fn has_fn(e: &Basic, fs: &[Function]) -> bool {
    e.preorder()
        .iter()
        .any(|n| matches!(func(n), Some(f) if fs.contains(&f)))
}
fn has_head(e: &Basic, p: &dyn Fn(&Basic) -> bool) -> bool {
    e.preorder().iter().any(p)
}
fn has_infinity(e: &Basic) -> bool {
    has_head(e, &|n| {
        matches!(n.head(), Head::NaN | Head::ComplexInfinity | Head::Infinity)
    })
}
fn has_i(e: &Basic) -> bool {
    has_head(e, &|n| matches!(n.head(), Head::ImaginaryUnit))
}
fn yes(e: &Basic, p: Predicate) -> bool {
    is(e, p) == Some(true)
}
fn replaced(e: &Basic, rule: &[(Basic, Basic)]) -> R {
    if rule.is_empty() {
        return Ok(e.clone());
    }
    let map: HashMap<Basic, Basic> = rule.iter().cloned().collect();
    crate::core::function::xreplace_evaluated(e, &map)
}
fn timeout() -> Option<f64> {
    crate::settings::settings().timeout
}
fn budget() -> Option<f64> {
    timeout().map(|t| t / 4.0)
}
fn attempt<T>(seconds: Option<f64>, f: impl FnOnce() -> PolyResult<T>) -> PolyResult<Option<T>> {
    crate::timeout::attempt_within(seconds, f)
}
fn simplify(e: &Basic) -> R {
    crate::simplify::simplify::simplify(e, &crate::simplify::simplify::Options::default())
}
fn size(e: &Basic) -> i64 {
    crate::core::function::count_ops(e).unwrap_or(0)
}
fn ask(q: &Basic, assumptions: &[Basic]) -> PolyResult<Option<bool>> {
    crate::assumptions::ask::ask(q, assumptions, None)
}
fn atoms_of(e: &Basic, p: &dyn Fn(&Basic) -> bool) -> Vec<Basic> {
    let mut found: Vec<Basic> = Vec::new();
    for n in e.preorder() {
        if p(&n) && !found.contains(&n) {
            found.push(n);
        }
    }
    found
}
fn factors(e: &Basic) -> Vec<Basic> {
    if e.is_mul() {
        e.args().to_vec()
    } else {
        vec![e.clone()]
    }
}
fn terms(e: &Basic) -> Vec<Basic> {
    if e.is_add() {
        e.args().to_vec()
    } else {
        vec![e.clone()]
    }
}
fn exp_polar_of(e: &Basic) -> bool {
    func(e) == Some(Function::ExpPolar)
}

/// The value of the quotient at `point`, by a limit when it is singular
/// there (`evaluate_quotient`).
pub fn evaluate_quotient(quotient: &GammaQuotient, point: &Basic) -> PolyResult<Option<Basic>> {
    let value: Basic = quotient.as_expr(point)?;
    if !has_infinity(&value) {
        return Ok(Some(value));
    }
    let s: Basic = crate::core::symbol::Dummy::new("s", &[]).0;
    let expr: Basic = quotient.as_expr(&s)?;
    let found = attempt(timeout(), || crate::core::limits::limit(&expr, &s, point, "+"))?;
    match found {
        Some(f) if !has_infinity(&f) && !has_head(&f, &|n| matches!(n.head(), Head::Limit)) => Ok(Some(f)),
        _ => Ok(None),
    }
}

/// The relations of a condition beyond which it is not given to the solvers
/// (`_FACT_RELATIONS`).
const FACT_RELATIONS: usize = 8;

/// The condition and the assumptions as a list of statements. A condition of
/// more than [`FACT_RELATIONS`] relations, the union of many regions of the
/// parameters, settles no sign and is left out (the bug: the cases of
/// `t*sqrt((a + t)*(t + 1))/(b + t)` over `(1, 2)` ran out of memory in the
/// normal form of one) (`_facts`).
fn facts_of(assumptions: &[Basic], condition: &Basic) -> Vec<Basic> {
    let relations: Vec<Basic> = condition.atoms(Some(&|n| matches!(n.head(), Head::Relational(_))));
    let mut facts: Vec<Basic> = if *condition == crate::core::logic::true_() || relations.len() > FACT_RELATIONS {
        Vec::new()
    } else {
        vec![condition.clone()]
    };
    facts.extend(assumptions.iter().cloned());
    facts
}

/// The time which the cases of one value share for their last step
/// ([`checked_tidy`]): `seconds` in all, in the units of the settings,
/// divided among the `cases` which are still to come, so that what a case
/// does not use is left to the ones after it. Each simplification of a
/// case runs within what is left of its share (the bug: the cases of
/// `Integral(1/sqrt(t**3 - a), (t, 1, oo))` were tidied one after the
/// other for eleven seconds, each step of each under a quarter of the time
/// limit, after the twenty which finding them took of a limit of thirty)
/// (`SharedTime`).
pub struct SharedTime {
    end: f64,
    cases: usize,
    case_end: f64,
}

impl SharedTime {
    pub fn new(seconds: f64, cases: usize) -> SharedTime {
        let end: f64 = crate::timeout::clock() + seconds * crate::settings::settings().time_scale;
        SharedTime {
            end,
            cases: cases.max(1),
            case_end: end,
        }
    }

    /// The share of the next case: what is left, divided among the cases
    /// to come (`next_case`).
    pub fn next_case(&mut self) {
        let now: f64 = crate::timeout::clock();
        self.case_end = now + (self.end - now).max(0.0) / self.cases as f64;
        self.cases = (self.cases - 1).max(1);
    }

    /// The seconds left of the share of the current case (`left`).
    pub fn left(&self) -> f64 {
        (self.case_end - crate::timeout::clock()).max(0.0) / crate::settings::settings().time_scale
    }
}

/// The time of one simplification: a quarter of the time limit of the
/// settings, within what is left of the time the cases share
/// (`_step_time`).
fn step_time(shared: Option<&SharedTime>) -> Option<f64> {
    let budget: Option<f64> = timeout().map(|t| t / 4.0);
    let Some(shared) = shared else {
        return budget;
    };
    Some(match budget {
        None => shared.left(),
        Some(budget) => budget.min(shared.left()),
    })
}

/// The value made readable: the polar numbers resolved, the Bessel and
/// gamma forms simplified, the logarithms of negative numbers made real,
/// under the time limit of the settings; `refine` uses the assumptions
/// and the condition under which the value holds. With `shared` every
/// simplification runs within what is left of that time too, and is
/// skipped once it is spent (the rewritings which take no time are always
/// done) (`tidy`).
pub fn tidy(value: &Basic, assumptions: &[Basic], condition: &Basic, shared: Option<&SharedTime>) -> R {
    use Function as F;
    if legendre_reduction(value) || logarithms_at_roots(value) {
        return Ok(value.clone());
    }
    if collected_radicals(value) {
        return with_factored_arguments(value);
    }
    // a quarter of the budget for each simplification: `trigsimp` of a sine of a complex argument factors over
    // Q(i) for half a minute
    let within = |compute: &dyn Fn() -> R| -> PolyResult<Option<Basic>> {
        let budget: Option<f64> = step_time(shared);
        if budget.is_some_and(|b| b <= 0.0) {
            return Ok(None);
        }
        attempt(budget, compute)
    };
    let mut result: Basic = value.clone();
    if has_fn(&result, &[F::LowerGamma]) && has_fn(&result, &[F::ExpPolar]) {
        result = polar_lowergamma(&result)?;
    }
    if has_fn(&result, &[F::ExpPolar]) && has_fn(&result, &[F::EllipticK, F::EllipticE, F::EllipticF, F::EllipticPi]) {
        result = polar_elliptic(&result)?;
    }
    if has_fn(&result, &[F::PolarLift, F::ExpPolar]) {
        result = projected_sums(&result)?;
    }
    if has_fn(&result, &[F::ExpPolar, F::PolarLift, F::PrincipalBranch]) {
        let current: Basic = result.clone();
        if let Some(u) = within(&|| crate::functions::elementary::polar::unpolarify(&current, false))? {
            result = u;
        }
    }
    if has_fn(&result, &[F::PolyLog]) && has_fn(&result, &[F::ExpPolar, F::PolarLift]) {
        result = principal_polylogarithms(&result)?;
    }
    if has_head(&result, &|n| matches!(n.head(), Head::MeijerG)) {
        return Ok(result);
    }
    if has_fn(&result, &[F::BesselI]) {
        result = bessel_k_forms(&result)?;
    }
    if has_fn(&result, &[F::PolyGamma]) {
        let current: Basic = result.clone();
        if let Some(expanded) = within(&|| crate::functions::expand_func::expand_func(&current, true))? {
            if size(&expanded) < size(&result) {
                result = expanded;
            }
        }
    }
    if has_fn(&result, &[F::LerchPhi, F::DirichletEta]) {
        let current: Basic = result.clone();
        if let Some(expanded) = within(&|| simplify(&crate::functions::expand_func::expand_func(&current, true)?))? {
            if !has_fn(&expanded, &[F::LerchPhi, F::DirichletEta]) {
                result = expanded;
            }
        }
    }
    if has_head(&result, &is_hyper) {
        // (a sum of hypergeometric functions of one argument which is one)
        let current: Basic = result.clone();
        if let Some(combined) = within(&|| combined_hypergeometric(&current))? {
            result = combined;
        }
    }
    let current: Basic = result.clone();
    if let Some(simpler) = within(&|| simplify(&crate::simplify::gammasimp::gammasimp(&current)?))? {
        // (the reflection formula writes 1/gamma(-a/2) with sin(pi*a/2): a quotient with removable poles at the
        // integers, shorter than the value once the scale of cos(b*x) is (b**2)**(-s/2), integration round 32,
        // task MG1; the size alone kept it out before)
        if size(&simpler) <= size(&result) && !new_poles(&result, &simpler, assumptions, condition)? {
            result = simpler;
        }
    }
    let current: Basic = result.clone();
    let factored = within(&|| {
        crate::core::exprtools::factor_terms(
            &crate::polys::polytools::factor(&current, &[], false, true)?,
            false,
            false,
            false,
            true,
        )
    })?;
    if let Some(factored) = factored {
        if size(&factored) < size(&result) {
            result = factored;
        }
    }
    let facts: Vec<Basic> = facts_of(assumptions, condition);
    if has_fn(&result, &[F::Log]) {
        let current: Basic = result.clone();
        if let Some(real) = within(&|| real_logarithms(&current, &facts))? {
            result = real;
        }
    }
    if has_i(&result) {
        result = right_half_plane_powers(&result, &facts)?;
    }
    if result.free_symbols().is_empty() && has_complex_unit(&result) {
        let current: Basic = result.clone();
        if let Some(real) = within(&|| real_constant(&current))? {
            result = real;
        }
    }
    if !facts.is_empty() {
        let current: Basic = result.clone();
        if let Some(refined) = within(&|| crate::assumptions::refine::refine(&current, &facts, None))? {
            if size(&refined) <= size(&result) {
                result = refined;
            }
        }
    }
    if has_fn(&result, &[F::LowerGamma]) && has_fn(&result, &[F::ExpPolar]) {
        result = polar_lowergamma(&result)?;
    }
    if result.free_symbols().is_empty() {
        if let Some(current) = factored_radicands(&result)? {
            if let Some(simpler) = within(&|| simplify(&current))? {
                if size(&simpler) < size(&result) {
                    result = simpler;
                }
            }
        }
    }
    Ok(result)
}

/// `value` with the constant radicands of its roots factored, when that
/// changes them: `sqrt(exp(2) - 2*E + 1)` is `E - 1` (the real form of
/// `I*log(sqrt(1 - log(x)**2) - I*log(x))` over `(1, E)`, which is `pi/2`,
/// was `-2*atan(sqrt(-2*E + 1 + exp(2))/(1 - E))`; neither `simplify` here
/// nor SymPy's factors a radicand). `None` when no radicand changes (Python
/// returns `value` itself) (`_factored_radicands`).
pub fn factored_radicands(value: &Basic) -> PolyResult<Option<Basic>> {
    let mut rule: Vec<(Basic, Basic)> = Vec::new();
    for node in value.atoms(Some(&|n| n.is_pow())) {
        let (base, exponent) = (&node.args()[0], &node.args()[1]);
        if !base.is_add() || !exponent.is_rational_class() || !node.free_symbols().is_empty() {
            continue;
        }
        let factored: Basic = crate::polys::polytools::factor(base, &[], false, true)?;
        if factored != *base {
            let new: Basic = pw(&factored, exponent)?;
            if new != node {
                rule.push((node.clone(), new));
            }
        }
    }
    if rule.is_empty() {
        return Ok(None);
    }
    // without evaluation, as Python's xreplace: a merged product is smaller and `tidy` preferred it
    // (Integral(1/(x**2 - 34/5), (x, 0, 1)) came out in another form than Python's)
    Ok(Some(value.xreplace(&rule.into_iter().collect())))
}

/// The size (`_size`) from which a value in Legendre's elliptic integrals
/// is left as the reduction wrote it (`_LEGENDRE_SIZE`).
const LEGENDRE_SIZE: i64 = 100;

/// Whether [`tidy`] runs its simplifications on `value`: not on a number
/// or a symbol, nor on a large value of Legendre's reduction or in square
/// roots and logarithms, which it leaves nearly as it is. (The cases which take no time get no share of the time
/// the cases have together, [`SharedTime`]) (`takes_time`).
pub fn takes_time(value: &Basic) -> bool {
    !value.args().is_empty() && !legendre_reduction(value) && !collected_radicals(value) && !logarithms_at_roots(value)
}

/// The size from which a value in square roots, logarithms and inverse
/// trigonometric functions is not given to the simplifications
/// (`_RADICALS_SIZE`).
const RADICALS_SIZE: i64 = 40;

/// `value` with the common factors of the arguments of its functions, and
/// of its terms, taken out (the numbers of those of the logarithms as
/// logarithms of their own): `atan((a + 2)/sqrt(a))` for `atan((2*a +
/// 4)/(2*sqrt(a)))`, in no time (`_with_factored_arguments`).
pub fn with_factored_arguments(value: &Basic) -> R {
    use crate::functions::elementary::exponential::log;
    use crate::functions::elementary::inverse::{asin, atan};
    let factor_terms = |e: &Basic| crate::core::exprtools::factor_terms(e, false, false, false, true);
    let mut rule: HashMap<Basic, Basic> = HashMap::new();
    for node in value.atoms(Some(&|n| {
        matches!(func(n), Some(Function::Atan | Function::Asin | Function::Log))
    })) {
        let argument: Basic = factor_terms(&node.args()[0])?;
        if func(&node) == Some(Function::Log) {
            // (log(2*u) - log(u) is a number)
            let (content, rest) = crate::core::expr::as_coeff_mul(&argument);
            let positive: bool = content.as_rational().is_some_and(|q| *q > crate::numbers::Rat::ZERO);
            if positive && content != Basic::one() {
                rule.insert(node.clone(), a2(&log(&content)?, &log(&rest)?)?);
            }
            continue;
        }
        if argument != node.args()[0] {
            let rebuilt: Basic = if func(&node) == Some(Function::Atan) {
                atan(&argument)?
            } else {
                asin(&argument)?
            };
            rule.insert(node.clone(), rebuilt);
        }
    }
    let changed: Basic = if rule.is_empty() {
        value.clone()
    } else {
        value.xreplace(&rule)
    };
    let factored: Basic = factor_terms(&changed)?;
    let mut smallest: Basic = value.clone();
    for candidate in [changed, factored] {
        if size(&candidate) < size(&smallest) {
            smallest = candidate;
        }
    }
    Ok(smallest)
}

/// Whether `value` is a large sum of logarithms and inverse trigonometric
/// functions with square roots of the parameters, as the reduction of the
/// square root of a quadratic writes it
/// ([`crate::integrals::quadraticradicals`]), one coefficient in lowest
/// terms for each. The simplifications have little for it and took what was
/// left of the time limit, whatever it was (the bug: the cases of
/// `t*sqrt((a + t)*(t + 1))/(b + t)` over `(1, 2)`, found in seven seconds,
/// were tidied for twenty-three, the large ones without any change)
/// (`_collected_radicals`).
pub fn collected_radicals(value: &Basic) -> bool {
    use Function as F;
    if !has_fn(value, &[F::Log, F::Atan, F::Asin]) || size(value) < RADICALS_SIZE {
        return false;
    }
    let nodes: Vec<Basic> = value.preorder();
    if nodes
        .iter()
        .any(|n| matches!(func(n), Some(f) if !matches!(f, F::Log | F::Atan | F::Asin | F::Abs)))
    {
        return false;
    }
    let mut with_parameters: bool = false;
    for node in nodes.iter().filter(|n| n.is_pow()) {
        let exponent: Option<&crate::numbers::Rat> = node.args()[1].as_rational();
        if exponent.is_some_and(|q| q.is_int()) {
            continue;
        }
        if exponent.map_or(true, |q| crate::numbers::denom(q) != crate::numbers::Int::from(2u8)) {
            return false;
        }
        with_parameters = with_parameters || !node.free_symbols().is_empty();
    }
    with_parameters
}

/// Whether `value` is a large value in Legendre's elliptic integrals, as
/// their reduction writes it ([`crate::integrals::elliptic`]): a sum of
/// products of the integrals with coefficients in the field of the
/// constants, which are in their reduced forms. The simplifications have
/// nothing for it and do not end within their limits, a quarter of the
/// time limit each and for every case of the parameters (the bug: the four
/// cases of `t/sqrt(t**3 + t + a)` over `(0, 1)`, found in sixteen
/// seconds, were tidied for fifty-five, against a time limit of thirty),
/// and what the factorisation and the refinement did within theirs changed
/// with the load of the machine (`_legendre_reduction`).
pub fn legendre_reduction(value: &Basic) -> bool {
    use Function as F;
    has_fn(value, &[F::EllipticF, F::EllipticPi, F::EllipticE, F::EllipticK]) && size(value) >= LEGENDRE_SIZE
}

/// Whether `value` is a constant in logarithms at `CRootOf` numbers, as the
/// partial fractions of a rational function whose roots have no handy
/// radicals write it. The simplifications have nothing for it and spent
/// seconds on each `CRootOf` (the bug: the integral of `1/(x**4 + 2*I*x +
/// 1)` over `(0, 1)`, found in a fraction of a second, was tidied for
/// sixteen) (`_logarithms_at_roots`).
fn logarithms_at_roots(value: &Basic) -> bool {
    use Function as F;
    value.free_symbols().is_empty()
        && has_head(value, &|n| matches!(n.head(), Head::ComplexRootOf(_)))
        && has_fn(value, &[F::Log])
        && !has_head(value, &|n| {
            matches!(n.head(), Head::Function(_)) && !matches!(func(n), Some(F::Log | F::Atan | F::Abs))
        })
}

/// The highest power of the argument which a coefficient of a combined
/// hypergeometric function may have (`_MAX_ARGUMENT_POWER`).
const MAX_ARGUMENT_POWER: i64 = 4;

fn is_hyper(e: &Basic) -> bool {
    matches!(e.head(), Head::Hyper)
}

/// The coefficient of `z**k` in `hyper(ap, bq, z)` (`_series_term`).
fn series_term(ap: &[Basic], bq: &[Basic], k: &Basic) -> R {
    use crate::functions::combinatorial::factorials::{factorial, rf};
    let rising = |parameters: &[Basic]| -> R {
        let symbols: Vec<Basic> = parameters.iter().map(|a| rf(a, k)).collect::<PolyResult<_>>()?;
        mul_all(&symbols)
    };
    d2(&d2(&rising(ap)?, &rising(bq)?)?, &factorial(k)?)
}

/// A part of a sum of hypergeometric functions: `constant*z**power` times
/// `hyper(ap, bq, z)`, or alone without parameters.
struct HyperPart {
    constant: Basic,
    power: i64,
    parameters: Option<(Vec<Basic>, Vec<Basic>)>,
}

/// `value`, a sum of hypergeometric functions of one argument `z` times
/// constants and powers of `z` (and of such powers alone), as one
/// hypergeometric function when the series of the sum is one: its coefficient
/// of `z**k` is a hypergeometric term in `k`, the sum of those of the parts,
/// which differ from one of them by rational factors (parameters which differ
/// by integers). The parameters of the sum come from the linear factors of that
/// rational function; the coefficients of the first powers, where the parts
/// begin, are compared exactly. The function is then expanded by
/// [`crate::simplify::hyperexpand::hyperexpand`]. `value` itself otherwise
/// (known bugs, batch 30: the integral of `sin(a*sqrt(x**2 + b**2))/sqrt(x**2 +
/// b**2)` over `(0, oo)` came as `pi*(2*1F2(-1/2; 1/2, 1; -a**2*b**2/4) -
/// a**2*b**2*1F2(1/2; 3/2, 2; -a**2*b**2/4))/4`, which is
/// `pi*besselj(0, a*b)/2`) (`combined_hypergeometric`).
pub fn combined_hypergeometric(value: &Basic) -> R {
    use crate::core::expr::PolynomialKind;
    use crate::functions::special::hyper::{hyper, hyper_ap, hyper_bq};
    let cancel = |e: &Basic| -> R { crate::polys::polytools::cancel(e, &[]) };
    let unchanged = || -> R { Ok(value.clone()) };
    let nodes: Vec<Basic> = atoms_of(value, &is_hyper);
    if nodes.len() < 2 {
        return unchanged();
    }
    let z: Basic = nodes[0].args()[2].clone();
    let symbols = z.free_symbols();
    if symbols.is_empty() || nodes.iter().any(|node| node.args()[2] != z) {
        return unchanged();
    }
    // the parts: (constant, power of z, parameters or None for a power of z alone)
    let mut parts: Vec<HyperPart> = Vec::new();
    for term in terms(&crate::core::function::expand_default(value)?) {
        let (found, others): (Vec<Basic>, Vec<Basic>) = factors(&term).into_iter().partition(is_hyper);
        if found.len() > 1 || others.iter().any(|f| has_head(f, &is_hyper)) {
            return unchanged();
        }
        let coefficient: Basic = match found.first() {
            Some(function) => d2(&term, function)?,
            None => term.clone(),
        };
        let mut free: Option<(Basic, i64)> = None;
        for j in 0..=MAX_ARGUMENT_POWER {
            let constant: Basic = cancel(&d2(&coefficient, &pw(&z, &int(j))?)?)?;
            if constant.free_symbols().is_disjoint(&symbols) {
                free = Some((constant, j));
                break;
            }
        }
        let Some((constant, power)) = free else {
            return unchanged();
        };
        parts.push(HyperPart {
            constant,
            power,
            parameters: found
                .first()
                .map(|function| (hyper_ap(function).to_vec(), hyper_bq(function).to_vec())),
        });
    }
    let lowest: i64 = parts.iter().map(|part| part.power).min().unwrap_or(0);
    // (the first of the parts of the lowest power, as Python's min)
    let reference = parts
        .iter()
        .filter_map(|part| part.parameters.as_ref().map(|parameters| (part.power, parameters)))
        .min_by_key(|(power, _)| *power);
    let Some((first, (ap, bq))) = reference else {
        return unchanged();
    };
    if first != lowest {
        return unchanged();
    }
    let k: Basic =
        crate::core::symbol::Dummy::new("k", &[(Predicate::integer, true), (Predicate::nonnegative, true)]).0;
    let t_reference: Basic = series_term(ap, bq, &k)?;
    // the coefficient of z**(k + lowest) over that of the reference, for k beyond the powers alone
    let mut ratio: Basic = int(0);
    for part in &parts {
        let Some((ap, bq)) = &part.parameters else {
            continue;
        };
        let shifted: Basic = series_term(ap, bq, &a2(&k, &int(lowest - part.power))?)?;
        let quotient: Basic = crate::simplify::gammasimp::gammasimp(&d2(&shifted, &t_reference)?)?;
        if crate::core::expr::polynomial_like(&quotient, std::slice::from_ref(&k), PolynomialKind::Rational)
            != Some(true)
        {
            return unchanged();
        }
        ratio = a2(&ratio, &m2(&part.constant, &quotient)?)?;
    }
    let ratio: Basic = cancel(&ratio)?;
    if ratio == int(0) {
        return unchanged();
    }
    let (numerator, denominator) = crate::core::expr::as_numer_denom(&ratio)?;
    let (mut upper, mut lower): (Vec<Basic>, Vec<Basic>) = (ap.clone(), bq.clone());
    let mut scale: Basic = int(1);
    for (polynomial, into_upper) in [(numerator, true), (denominator, false)] {
        let (leading, found) = match crate::polys::polytools::factor_list(&polynomial, std::slice::from_ref(&k)) {
            Ok(found) => found,
            Err(PolyError::Polys(..) | PolyError::HeuristicGCDFailed(_) | PolyError::Value(_)) => return unchanged(),
            Err(PolyError::NotImplemented(m)) if !m.starts_with(crate::error::NOT_PORTED_PREFIX) => return unchanged(),
            Err(e) => return Err(e),
        };
        scale = if into_upper {
            m2(&scale, &leading)?
        } else {
            d2(&scale, &leading)?
        };
        for (factor, multiplicity) in found {
            let slope: Basic = crate::core::function::derivative(&factor, &k)?;
            if slope.has(&k) || slope == int(0) {
                return unchanged();
            }
            let root: Basic = cancel(&crate::core::add::sub(&d2(&factor, &slope)?, &k)?)?;
            if root.has(&k)
                || is(&root, Predicate::zero) != Some(false)
                || (yes(&root, Predicate::integer) && yes(&root, Predicate::nonpositive))
            {
                return unchanged();
            }
            let count: Option<i64> = multiplicity
                .as_rational()
                .filter(|m| m.is_int())
                .and_then(|m| i64::try_from(&crate::numbers::numer(m)).ok());
            let Some(count) = count else {
                return unchanged();
            };
            for _ in 0..count {
                // k + r = r*(r + 1)_k/(r)_k
                let step: Basic = m2(&slope, &root)?;
                let next: Basic = a2(&root, &int(1))?;
                if into_upper {
                    scale = m2(&scale, &step)?;
                    upper.push(next);
                    lower.push(root.clone());
                } else {
                    scale = d2(&scale, &step)?;
                    lower.push(next);
                    upper.push(root.clone());
                }
            }
        }
    }
    for e in upper.clone() {
        if let Some(j) = lower.iter().position(|b| *b == e) {
            lower.remove(j);
            if let Some(i) = upper.iter().position(|a| *a == e) {
                upper.remove(i);
            }
        }
    }
    // the coefficients from z**lowest on: the formula against the parts added up
    let highest: i64 = parts.iter().map(|part| part.power).max().unwrap_or(0);
    for m in 0..highest - lowest + 3 {
        let mut direct: Vec<Basic> = Vec::new();
        for part in &parts {
            let at: i64 = m - (part.power - lowest);
            match &part.parameters {
                Some((ap, bq)) if at >= 0 => direct.push(m2(&part.constant, &series_term(ap, bq, &int(at))?)?),
                None if at == 0 => direct.push(part.constant.clone()),
                _ => {}
            }
        }
        let formula: Basic = m2(&scale, &series_term(&upper, &lower, &int(m))?)?;
        if cancel(&crate::core::add::sub(&add_all(&direct)?, &formula)?)? != int(0) {
            return unchanged();
        }
    }
    let combined: Basic = mul_all(&[scale, pw(&z, &int(lowest))?, hyper(&upper, &lower, &z)?])?;
    let expanded: Option<Basic> = attempt(timeout().map(|t| t / 8.0), || {
        crate::simplify::hyperexpand::hyperexpand(
            &combined,
            false,
            crate::simplify::hyperexpand::Rewrite::Default,
            None,
        )
    })?;
    Ok(expanded.unwrap_or(combined))
}

/// [`tidy`] with a safety net: the tidied value when it cannot be told
/// from `value` numerically, `value` itself when the two differ at values
/// of the parameters satisfying the assumptions and the condition. Only a
/// difference which was seen rejects the tidied form; when nothing could
/// be compared, or not within a quarter of the time limit of the settings,
/// it is kept, and so it is when the numerical checks of the settings are
/// off. With `shared` (the time the cases of a value have together,
/// [`SharedTime`]) the simplifications run within it; the check keeps its
/// own limit, so that a form is neither kept unchecked nor dropped for
/// want of time (it takes a fraction of a second where the simplifications
/// take seconds) (`checked_tidy`).
pub fn checked_tidy(value: &Basic, assumptions: &[Basic], condition: &Basic, shared: Option<&SharedTime>) -> R {
    let tidied: Basic = tidy(value, assumptions, condition, shared)?;
    if tidied == *value {
        return Ok(tidied);
    }
    if new_poles(value, &tidied, assumptions, condition)? {
        return Ok(value.clone());
    }
    if !crate::settings::settings().numerical_checks {
        return Ok(tidied);
    }
    // under a time limit, as the simplifications are: the sampling asks the solver for an instance of the
    // assumptions and the condition (the check is not within the time the cases share: a form which was not
    // compared is not to be kept for want of time, nor dropped)
    let verdict = attempt(budget(), || {
        crate::integrals::conditions::numerical_verdict(value, &tidied, assumptions, condition, 3)
    })?;
    if verdict == Some(Some(false)) {
        return Ok(value.clone());
    }
    Ok(tidied)
}

/// The values `k/2` of one parameter at which a tidied form is compared with
/// the value, `k` in this range: the half-integers from -2 to 6, where the
/// reflection formulas of the gamma functions put their poles (`_LATTICE`).
const LATTICE: std::ops::RangeInclusive<i64> = -4..=12;

/// Whether `tidied` is undefined (`nan` or `zoo`) at a value of one
/// parameter on the lattice [`LATTICE`] at which `value` is defined, the
/// value not excluded by the assumptions nor by the condition. The
/// simplifications write `1/gamma(-a/2)` with `sin(pi*a/2)` by the
/// reflection formula, an entire function as a quotient with poles: the bug,
/// the integral of `x**(a - 1)*exp(-x)*cos(b*x)` over `(0, oo)` came out
/// with `sin(pi*a/2)*cos(pi*a/2)*gamma(1 - a)` in the denominator, `nan` at
/// every integer `a`, where the value of the Mellin method is defined
/// (`_new_poles`).
fn new_poles(value: &Basic, tidied: &Basic, assumptions: &[Basic], condition: &Basic) -> PolyResult<bool> {
    let undefined = |e: &Basic| -> bool { has_head(e, &|n| matches!(n.head(), Head::NaN | Head::ComplexInfinity)) };
    let of_value = value.free_symbols();
    let mut parameters: Vec<Basic> = tidied
        .free_symbols()
        .into_iter()
        .filter(|s| of_value.contains(s))
        .collect();
    parameters.sort_by_key(crate::integrals::antiderivative::symbol_name);
    for p in &parameters {
        for k in LATTICE {
            let v: Basic = d2(&int(k), &int(2))?;
            let rule: [(Basic, Basic); 1] = [(p.clone(), v.clone())];
            let compare = || -> PolyResult<Option<Basic>> {
                if !undefined(&replaced(tidied, &rule)?) || undefined(&replaced(value, &rule)?) {
                    return Ok(None);
                }
                replaced(condition, &rule).map(Some)
            };
            let held: Basic = match compare() {
                Ok(Some(held)) => held,
                Ok(None)
                | Err(
                    PolyError::Type(_) | PolyError::Value(_) | PolyError::ZeroDivision(_) | PolyError::Arithmetic(_),
                ) => continue,
                Err(error) => return Err(error),
            };
            if matches!(held.head(), Head::BooleanFalse)
                || ask(&crate::core::relational::ne(p, &v)?, assumptions)? == Some(true)
            {
                continue;
            }
            return Ok(true);
        }
    }
    Ok(false)
}

/// The polylogarithms of an argument written on the Riemann surface of the
/// logarithm with its projection on the complex plane as the argument:
/// `-polylog(2, a)` for `-polylog(2, -a*exp_polar(I*pi))`, the value of
/// `Integral(log(1 - a*t)/t, (t, 0, 1))` by Slater's theorem. The polar
/// factors record the path of the continuation and `unpolarify` keeps them
/// in a function with a branch cut; the numerical value of the function,
/// which the checks compare with the quadrature, is that of the
/// projection, and [`checked_tidy`] compares the two forms once more
/// (`principal_polylogarithms`).
pub fn principal_polylogarithms(value: &Basic) -> R {
    let mut rule: Vec<(Basic, Basic)> = Vec::new();
    for node in atoms_of(value, &|n| func(n) == Some(Function::PolyLog)) {
        let (order, argument) = (&node.args()[0], &node.args()[1]);
        if !has_fn(argument, &[Function::ExpPolar, Function::PolarLift])
            || has_fn(order, &[Function::ExpPolar, Function::PolarLift])
        {
            continue;
        }
        let projected: Basic = projected(argument)?;
        if !has_fn(&projected, &[Function::ExpPolar, Function::PolarLift]) {
            rule.push((
                node.clone(),
                crate::functions::special::zeta_functions::polylog(order, &projected)?,
            ));
        }
    }
    if rule.is_empty() {
        return Ok(value.clone());
    }
    // (Python's xreplace: the rebuilt nodes are not evaluated)
    let map: HashMap<Basic, Basic> = rule.into_iter().collect();
    Ok(value.xreplace(&map))
}

/// A summand with its polar factors replaced by their projections on the
/// complex plane (the projection of a product is the product of the
/// projections, of an integer power the power of the projection)
/// (`_projected`).
fn projected(e: &Basic) -> R {
    match func(e) {
        Some(Function::PolarLift) => return projected(&e.args()[0]),
        Some(Function::ExpPolar) => return crate::functions::elementary::exponential::exp(&projected(&e.args()[0])?),
        _ => {}
    }
    if e.is_mul() {
        let parts: Vec<Basic> = e.args().iter().map(projected).collect::<PolyResult<_>>()?;
        return mul_all(&parts);
    }
    if e.is_pow() && yes(&e.args()[1], Predicate::integer) {
        return pw(&projected(&e.args()[0])?, &e.args()[1]);
    }
    Ok(e.clone())
}

/// The sums with polar terms projected onto the plane (`projected_sums`).
pub fn projected_sums(value: &Basic) -> R {
    crate::core::function::replace_where(
        value,
        &|n| n.is_add() && has_fn(n, &[Function::PolarLift, Function::ExpPolar]),
        &|n| add_all(&terms(n).iter().map(projected).collect::<PolyResult<Vec<_>>>()?),
    )
}

fn split_polar(m: &Basic) -> PolyResult<(Basic, Basic)> {
    let fs: Vec<Basic> = factors(m);
    let free: Vec<Basic> = fs
        .iter()
        .filter(|f| !has_fn(f, &[Function::ExpPolar]))
        .cloned()
        .collect();
    let dependent: Vec<Basic> = fs
        .iter()
        .filter(|f| has_fn(f, &[Function::ExpPolar]))
        .cloned()
        .collect();
    Ok((mul_all(&free)?, mul_all(&dependent)?))
}

fn is_polar_minus_one(e: &Basic) -> PolyResult<bool> {
    Ok(exp_polar_of(e) && e.args()[0] == m2(&Basic::imaginary_unit(), &Basic::pi())?)
}

/// The parameters `m*exp_polar(I*pi)` of the elliptic integrals as `-m`
/// (`polar_elliptic`).
pub fn polar_elliptic(value: &Basic) -> R {
    use Function as F;
    let mut replacement: Vec<(Basic, Basic)> = Vec::new();
    for node in atoms_of(value, &|n| {
        matches!(
            func(n),
            Some(F::EllipticK | F::EllipticE | F::EllipticF | F::EllipticPi)
        )
    }) {
        let m: Basic = node.args()[node.args().len() - 1].clone();
        let (polar, rest) = split_polar(&m)?;
        if is_polar_minus_one(&rest)?
            && yes(&polar, Predicate::extended_real)
            && !replacement.iter().any(|(k, _)| *k == m)
        {
            replacement.push((m, neg(&polar)?));
        }
    }
    replaced(value, &replacement)
}

/// `lowergamma(a, w*exp_polar(I*pi))` as a hypergeometric function
/// (`polar_lowergamma`).
pub fn polar_lowergamma(value: &Basic) -> R {
    let mut replacement: Vec<(Basic, Basic)> = Vec::new();
    for node in atoms_of(value, &|n| func(n) == Some(Function::LowerGamma)) {
        let (a, argument) = (node.args()[0].clone(), node.args()[1].clone());
        let (polar, w) = split_polar(&argument)?;
        let form = |w: &Basic| -> R {
            let hyp: Basic = crate::functions::special::hyper::hyper(std::slice::from_ref(&a), &[a2(&a, &int(1))?], w)?;
            d2(&m2(&m2(&pw(&int(-1), &a)?, &pw(w, &a)?)?, &hyp)?, &a)
        };
        if is_polar_minus_one(&polar)? && yes(&w, Predicate::positive) {
            replacement.push((node.clone(), form(&w)?));
        } else if is_polar_minus_one(&w)? && yes(&polar, Predicate::positive) {
            replacement.push((node.clone(), form(&polar)?));
        }
    }
    replaced(value, &replacement)
}

/// `(w**2)**e` as `w**(2*e)` when `re(w) > 0` (`right_half_plane_powers`).
pub fn right_half_plane_powers(value: &Basic, assumptions: &[Basic]) -> R {
    let mut replacement: Vec<(Basic, Basic)> = Vec::new();
    for node in atoms_of(value, &|n| n.is_pow()) {
        let (base, exponent) = (&node.args()[0], &node.args()[1]);
        if !(base.is_pow() && base.args()[1] == int(2)) || yes(exponent, Predicate::integer) {
            continue;
        }
        let w: &Basic = &base.args()[0];
        if yes(w, Predicate::extended_real) {
            continue;
        }
        if ask(
            &crate::assumptions::facts::element(w, &crate::sets::sets::reals())?,
            assumptions,
        )? == Some(true)
        {
            continue;
        }
        let real_part: Basic = crate::functions::elementary::complexes::re(w)?;
        if has_fn(&real_part, &[Function::Re, Function::Im]) {
            continue;
        }
        if ask(&crate::core::relational::gt(&real_part, &int(0))?, assumptions)? == Some(true) {
            replacement.push((node.clone(), pw(w, &m2(&int(2), exponent)?)?));
        }
    }
    replaced(value, &replacement)
}

fn is_order_derivative_at_zero(node: &Basic) -> bool {
    if !matches!(node.head(), Head::Subs) {
        return false;
    }
    let point: &[Basic] = node.args()[2].args();
    if point.len() != 1 || point[0] != int(0) {
        return false;
    }
    let derivative: &Basic = &node.args()[0];
    if !matches!(derivative.head(), Head::Derivative) || func(&derivative.args()[0]) != Some(Function::BesselI) {
        return false;
    }
    if crate::core::function::has_symbolic_order(derivative) {
        return false;
    }
    let counts = crate::core::function::derivative_counts(derivative);
    let variables: Vec<Basic> = counts
        .iter()
        .flat_map(|(v, k)| std::iter::repeat(v.clone()).take(*k as usize))
        .collect();
    variables.len() == 1
        && variables[0] == derivative.args()[0].args()[0]
        && node.args()[1].args() == [variables[0].clone()]
}

/// The order derivatives of `besseli` at `0` as `-besselk(0, z)` and the
/// pairs `besseli(-nu, z)`, `besseli(nu, z)` in `besselk` (`bessel_k_forms`).
pub fn bessel_k_forms(value: &Basic) -> R {
    use crate::functions::special::bessel::bessel;
    let value: Basic = crate::core::function::replace_where(value, &is_order_derivative_at_zero, &|n| {
        neg(&bessel(
            Function::BesselK,
            &[int(0), n.args()[0].args()[0].args()[1].clone()],
        )?)
    })?;
    let nodes: Vec<Basic> = atoms_of(&value, &|n| func(n) == Some(Function::BesselI));
    let orders: Vec<(Basic, Basic)> = nodes
        .iter()
        .map(|n| (n.args()[0].clone(), n.args()[1].clone()))
        .collect();
    let mut replacement: Vec<(Basic, Basic)> = Vec::new();
    for node in &nodes {
        let (order, argument) = (&node.args()[0], &node.args()[1]);
        let minus: Basic = neg(order)?;
        if orders.iter().any(|(o, z)| *o == minus && z == argument)
            && crate::core::printing::could_extract_minus_sign(order)
        {
            let k: Basic = bessel(Function::BesselK, &[minus.clone(), argument.clone()])?;
            let sine: Basic = crate::functions::elementary::trigonometric::sin(&m2(&neg(&Basic::pi())?, order)?)?;
            let value_: Basic = a2(
                &bessel(Function::BesselI, &[minus.clone(), argument.clone()])?,
                &d2(&m2(&m2(&int(2), &sine)?, &k)?, &Basic::pi())?,
            )?;
            replacement.push((node.clone(), value_));
        }
    }
    if replacement.is_empty() {
        return Ok(value);
    }
    let rewritten: Basic = crate::polys::polytools::cancel(&replaced(&value, &replacement)?, &[])?;
    let simpler = attempt(timeout(), || {
        simplify(&crate::simplify::gammasimp::gammasimp(&rewritten)?)
    })?;
    Ok(simpler.unwrap_or(rewritten))
}

/// `log(x)` of a negative `x` as `log(-x) + I*pi` (`real_logarithms`).
pub fn real_logarithms(value: &Basic, assumptions: &[Basic]) -> R {
    let mut replacement: Vec<(Basic, Basic)> = Vec::new();
    let flipped = |argument: &Basic| -> R {
        a2(
            &crate::functions::elementary::exponential::log(&neg(argument)?)?,
            &m2(&Basic::imaginary_unit(), &Basic::pi())?,
        )
    };
    for node in atoms_of(value, &|n| func(n) == Some(Function::Log)) {
        let argument: Basic = node.args()[0].clone();
        if is(&argument, Predicate::extended_real) == Some(false) {
            continue;
        }
        if argument.free_symbols().is_empty() {
            // evalf(argument, 50) a negative Float
            let numeric = attempt(timeout(), || Ok(crate::core::evalf::numeric_value(&argument, 170)))?.flatten();
            if let Some(v) = numeric {
                let (re, im) = crate::core::evalf::parts(&v);
                if im == crate::core::evalf::Real::ZERO && re.to_f64().value() < -1e-40 {
                    replacement.push((node.clone(), flipped(&argument)?));
                }
            }
            continue;
        }
        let query = match crate::core::relational::lt(&argument, &int(0)) {
            Ok(q) => q,
            Err(PolyError::Type(_)) => continue,
            Err(e) => return Err(e),
        };
        if ask(&query, assumptions)? == Some(true) {
            replacement.push((node.clone(), flipped(&argument)?));
        }
    }
    if replacement.is_empty() {
        return Ok(value.clone());
    }
    let rewritten: Basic = replaced(value, &replacement)?;
    let simpler = attempt(timeout(), || simplify(&rewritten))?;
    Ok(simpler.unwrap_or(rewritten))
}

fn is_root_of_minus_one(n: &Basic) -> bool {
    n.is_pow() && n.args()[0] == int(-1) && is(&n.args()[1], Predicate::integer) != Some(true)
}

fn has_complex_unit(e: &Basic) -> bool {
    has_i(e) || has_head(e, &is_root_of_minus_one)
}

/// A constant written without the imaginary unit when it is real
/// (`real_constant`).
pub fn real_constant(value: &Basic) -> R {
    if !value.free_symbols().is_empty() || !has_complex_unit(value) {
        return Ok(value.clone());
    }
    if let Some((real, imaginary)) = crate::numeric::reliable_complex(value, 15, &[]) {
        if imaginary.abs() > 1e-6 * real.abs().max(1.0) {
            // not a real number: no real form to find (the value of 1/(x**2 + I) over (0, 1) spent seconds in the
            // simplification)
            return Ok(value.clone());
        }
    }
    let hints = crate::core::function::Hints {
        mul: false,
        multinomial: false,
        power_base: false,
        power_exp: false,
        log: false,
        force: false,
        complex: true,
        trig: false,
        func: false,
    };
    let candidate: Basic = simplify(&crate::core::function::expand_with(value, true, hints)?)?;
    if has_complex_unit(&candidate) || size(&candidate) > size(value) {
        return Ok(value.clone());
    }
    Ok(candidate)
}

fn one_kernel(product: &Product, assumptions: &[Basic]) -> PolyResult<Option<ConditionalValue>> {
    let quotient: GammaQuotient = product.matches[0].quotient(assumptions)?;
    let point: Basic = a2(&product.alpha, &int(1))?;
    let Some(value) = evaluate_quotient(&quotient, &point)? else {
        return Ok(None);
    };
    let condition: Basic = crate::core::logic::and_(&[quotient.strip_condition(&point)?, quotient.condition.clone()]);
    Ok(Some(ConditionalValue::new(m2(&product.constant, &value)?, condition)))
}

fn two_kernels(product: &Product, assumptions: &[Basic]) -> PolyResult<Option<ConditionalValue>> {
    let first: GammaQuotient = product.matches[0].quotient(assumptions)?;
    let second: GammaQuotient = product.matches[1].quotient(assumptions)?;
    if !first.is_gamma_quotient() || !second.is_gamma_quotient() {
        return Ok(None);
    }
    let point: Basic = a2(&product.alpha, &int(1))?;
    let integrand: GammaQuotient = first.times(&second.compose(&point, &int(-1))?)?.cancelled()?;
    let mut nonempty: Basic = crate::core::logic::true_();
    if !matches!(integrand.lower.head(), Head::NegativeInfinity) && !matches!(integrand.upper.head(), Head::Infinity) {
        nonempty = crate::core::relational::lt(&integrand.lower, &integrand.upper)?;
        if nonempty == crate::core::logic::false_() {
            return Ok(None);
        }
    }
    let Some(g) = crate::integrals::slater::mellin_barnes(&integrand)? else {
        return Ok(None);
    };
    let Some(line) = crate::integrals::slater::line_conditions(&g, &integrand.lower, &integrand.upper)? else {
        return Ok(None);
    };
    let Some(expanded) = crate::integrals::slater::expand_meijerg(&g, assumptions)? else {
        return Ok(None);
    };
    let condition: Basic =
        crate::core::logic::and_(&[nonempty, integrand.condition.clone(), line, expanded.condition.clone()]);
    Ok(Some(ConditionalValue::new(
        m2(&product.constant, &expanded.value)?,
        condition,
    )))
}

/// The integral on `(0, oo)` of a decomposed integrand (`integrate_product`).
pub fn integrate_product(
    product: &Product,
    assumptions: &[Basic],
    regularize: bool,
) -> PolyResult<Option<ConditionalValue>> {
    if product.matches.is_empty() {
        return Ok(None);
    }
    if product.one_minus_power > 0 {
        let beta: Basic = crate::core::symbol::Dummy::new("beta", &[(Predicate::positive, true)]).0;
        let mut matches: Vec<Match> = Vec::new();
        let mut parameter: Option<Basic> = None;
        // the condition of the kernel with its own parameter: the positive symbol of the derivative drops it
        // (the bug: (1 - t)**(b - 1)*log(1 - t) over (0, 1) was -1/b**2 for every b, also for b <= 0, where the
        // integral diverges)
        let mut kernel_condition: Basic = crate::core::logic::true_();
        for m in &product.matches {
            if m.kernel.name == crate::integrals::mellin::BETA_LOWER && parameter.is_none() {
                parameter = Some(m.kernel.parameters[0].clone());
                kernel_condition = m.quotient(assumptions)?.condition;
                matches.push(Match {
                    kernel: crate::integrals::mellin::beta_kernel(&beta)?,
                    beta: m.beta.clone(),
                    gamma: m.gamma.clone(),
                    constant: m.constant.clone(),
                    cutoff: m.cutoff,
                });
            } else {
                matches.push(m.clone());
            }
        }
        let Some(parameter) = parameter else { return Ok(None) };
        let shifted = Product {
            constant: product.constant.clone(),
            alpha: product.alpha.clone(),
            log_power: product.log_power,
            matches,
            one_minus_power: 0,
        };
        let Some(found) = integrate_product(&shifted, assumptions, regularize)? else {
            return Ok(None);
        };
        let mut value: Basic = found.value.clone();
        for _ in 0..product.one_minus_power {
            value = crate::core::function::derivative(&value, &beta)?;
        }
        return Ok(Some(ConditionalValue::new(
            crate::core::subs::subs(&value, &beta, &parameter)?,
            crate::core::logic::and_(&[
                crate::core::subs::subs(&found.condition, &beta, &parameter)?,
                kernel_condition,
            ]),
        )));
    }
    if product.log_power > 0 {
        let alpha: Basic = crate::core::symbol::Dummy::new("alpha", &[(Predicate::real, true)]).0;
        let shifted = Product {
            constant: product.constant.clone(),
            alpha: alpha.clone(),
            log_power: 0,
            matches: product.matches.clone(),
            one_minus_power: product.one_minus_power,
        };
        let Some(found) = integrate_product(&shifted, assumptions, regularize)? else {
            return Ok(None);
        };
        let mut value: Basic = found.value.clone();
        for _ in 0..product.log_power {
            value = crate::core::function::derivative(&value, &alpha)?;
        }
        return Ok(Some(ConditionalValue::new(
            crate::core::subs::subs(&value, &alpha, &product.alpha)?,
            crate::core::subs::subs(&found.condition, &alpha, &product.alpha)?,
        )));
    }
    let found = if product.matches.len() == 1 {
        one_kernel(product, assumptions)?
    } else {
        two_kernels(product, assumptions)?
    };
    let Some(found) = found else { return Ok(None) };
    if !regularize {
        return Ok(Some(found));
    }
    let kept: Vec<Basic> = product
        .matches
        .iter()
        .map(|m| Ok(m.quotient(assumptions)?.condition))
        .collect::<PolyResult<_>>()?;
    Ok(Some(ConditionalValue::new(
        found.value,
        crate::core::logic::and_(&kept),
    )))
}

fn combine_linear_exponentials(term: &Basic, x: &Basic) -> R {
    let mut linear: Vec<Basic> = Vec::new();
    let mut others: Vec<Basic> = Vec::new();
    for factor in factors(term) {
        let is_linear: bool = func(&factor) == Some(Function::Exp)
            && factor.has(x)
            && !crate::core::function::derivative(&factor.args()[0], x)?.has(x);
        if is_linear {
            linear.push(factor.args()[0].clone());
        } else {
            others.push(factor);
        }
    }
    if linear.len() < 2 {
        return Ok(term.clone());
    }
    let argument: Basic = crate::core::exprtools::factor_terms(&add_all(&linear)?, false, false, false, true)?;
    m2(
        &mul_all(&others)?,
        &crate::functions::elementary::exponential::exp(&argument)?,
    )
}

/// The trigonometric and hyperbolic factors as exponentials, the linear
/// exponentials of each summand combined (`exponential_form`).
pub fn exponential_form(term: &Basic, x: &Basic) -> R {
    use Function as F;
    let mut sums: Vec<Basic> = Vec::new();
    let mut others: Vec<Basic> = Vec::new();
    for piece in factors(term) {
        if piece.has(x) && matches!(func(&piece), Some(F::Sin | F::Cos | F::Sinh | F::Cosh)) {
            sums.push(crate::core::rewriting::rewrite(
                &piece,
                &[],
                "exp",
                &crate::core::rewriting::RewriteHints::default(),
            )?);
        } else {
            others.push(piece);
        }
    }
    if sums.is_empty() {
        return Ok(term.clone());
    }
    let rest: Basic = mul_all(&others)?;
    let summands: Vec<Basic> = terms(&crate::core::function::expand_default(&mul_all(&sums)?)?);
    let parts: Vec<Basic> = summands
        .iter()
        .map(|u| combine_linear_exponentials(&m2(u, &rest)?, x))
        .collect::<PolyResult<_>>()?;
    add_all(&parts)
}

/// The powers `(c + r(x))**e`, `e > 0` not an integer, split into
/// `(c + r)**(e - n)` times the expanded `(c + r)**n`
/// (`reduce_positive_powers`).
pub fn reduce_positive_powers(f: &Basic, x: &Basic) -> R {
    let rewrite = |node: &Basic| -> R {
        if !node.is_pow() || !node.args()[0].is_add() {
            return Ok(node.clone());
        }
        let (base, exponent) = (&node.args()[0], &node.args()[1]);
        if !yes(exponent, Predicate::positive) || is(exponent, Predicate::integer) != Some(false) || exponent.has(x) {
            return Ok(node.clone());
        }
        let (constant, rest) = crate::core::expr::as_independent(base, x, true)?;
        if constant == int(0) || crate::integrals::mellin::monomial(&rest, x)?.is_none() {
            return Ok(node.clone());
        }
        let n: Basic = crate::functions::elementary::integers::rounding(Function::Ceiling, exponent)?;
        if !matches!(
            n.head(),
            Head::Rational {
                integer_class: true,
                ..
            }
        ) {
            return Ok(node.clone());
        }
        let expanded: Basic = crate::core::function::expand_default(&pw(base, &n)?)?;
        let tail: Basic = pw(base, &crate::core::add::sub(exponent, &n)?)?;
        add_all(
            &terms(&expanded)
                .iter()
                .map(|t| m2(t, &tail))
                .collect::<PolyResult<Vec<_>>>()?,
        )
    };
    let mut result: Basic = f.clone();
    for node in atoms_of(f, &|n| n.is_pow()) {
        let replacement: Basic = rewrite(&node)?;
        if replacement != node {
            result = replaced(&result, &[(node, replacement)])?;
        }
    }
    if result == *f {
        return Ok(f.clone());
    }
    let hints = crate::core::function::Hints {
        mul: true,
        multinomial: false,
        power_base: true,
        power_exp: false,
        log: false,
        force: false,
        complex: false,
        trig: false,
        func: false,
    };
    crate::core::function::expand_with(&result, true, hints)
}

/// The integral of `f` on `(0, oo)` by Marichev's method, or `None`
/// (`mellin_integrate`).
pub fn mellin_integrate(
    f: &Basic,
    x: &Basic,
    assumptions: &[Basic],
    cutoff: Option<&str>,
    regularize: bool,
) -> PolyResult<Option<ConditionalValue>> {
    let g: Basic = distributed(f)?;
    let mut found: Option<ConditionalValue> = mellin_terms(f, x, assumptions, cutoff, regularize)?;
    if found.is_none() && g != *f {
        // x**(a - 1)*(x/(1 + x)**2 - exp(-x)): a product with a sum, distributed over its terms (expand writes
        // (1 + x)**2 out, which the table does not read; the integral was left unevaluated)
        found = mellin_terms(&g, x, assumptions, cutoff, regularize)?;
    }
    if regularize || found.as_ref().is_some_and(|v| unconditional(&v.condition)) {
        return Ok(found);
    }
    let widened: Option<ConditionalValue> = widened_strip(&g, x, assumptions, cutoff)?;
    Ok(widened.or(found))
}

fn unconditional(condition: &Basic) -> bool {
    matches!(condition.head(), Head::BooleanTrue)
}

/// A value with a polar number left.
fn polar(e: &Basic) -> bool {
    has_fn(e, &[Function::ExpPolar, Function::PolarLift, Function::PrincipalBranch])
}

/// The products of `f` with a sum among their factors distributed over its
/// terms, one level deep, the exponentials of each term combined
/// (`exp(-b*t)*exp(-s*t)` is `exp(-t*(b + s))`, one kernel of the table, not
/// a product of two) (`_distributed`).
fn distributed(f: &Basic) -> R {
    use crate::simplify::powsimp::{powsimp, Combine};
    if !terms(f)
        .iter()
        .any(|term| term.is_mul() && term.args().iter().any(|a| a.is_add()))
    {
        return Ok(f.clone());
    }
    let parts: Vec<Basic> = terms(&crate::core::function::expand_mul(f, false)?)
        .iter()
        .map(|term| powsimp(term, false, Combine::Exp, false, &crate::core::function::count_ops))
        .collect::<PolyResult<_>>()?;
    add_all(&parts)
}

/// The value of `x**alpha * h(x)`, `h` a sum free of the parameters, on the
/// whole strip of convergence of the integral rather than on the
/// intersection of the strips of the terms of `h` (the bug: `x**(a -
/// 1)*(exp(-x) - exp(-2*x))` over `(0, oo)` had the value `gamma(a) -
/// gamma(a)/2**a` for `a > 0` alone, where each exponential converges, and
/// neither the values for `-1 < a < 0` nor the isolated value `log(2)` at `a
/// = 0`). The sum of the Mellin transforms of the terms, continued
/// analytically, is meromorphic and agrees with the transform of `h` on the
/// common strip of the terms when there is one, hence on the whole strip of
/// `h` (the order of `h` at 0 and its decay at infinity), the poles there
/// cancelling: the points at which the formula is undefined are the isolated
/// values which the callers give their own cases. When the strips of the
/// terms have nothing in common (`x**(a - 1)*(log(1 + x) - x)`, whose terms
/// converge nowhere together but whose sum converges for `-2 < a < -1`), the
/// same holds on the range `(0, oo)`: the transform of each term, a gamma
/// quotient, is the sum of the continuations of its integrals over `(0, 1)`
/// and `(1, oo)`, and these add up to the integrals of `h` on its strip; a
/// term `c*x**p` has the continuations `c/(s + p)` and `-c/(s + p)`, and adds
/// nothing. `None` when the integrand is not of that form or the orders are
/// not found (`_widened_strip`).
fn widened_strip(
    f: &Basic,
    x: &Basic,
    assumptions: &[Basic],
    cutoff: Option<&str>,
) -> PolyResult<Option<ConditionalValue>> {
    use crate::core::relational::lt;
    // each term x**alpha_i * h_i, the exponents differing by numbers
    let mut alpha: Option<Basic> = None;
    let mut parts: Vec<Basic> = Vec::new();
    for term in terms(f) {
        let mut exponents: Vec<Basic> = Vec::new();
        let mut rest: Vec<Basic> = Vec::new();
        for factor in factors(&term) {
            if factor.is_pow() && factor.args()[0] == *x && !factor.args()[1].has(x) {
                exponents.push(factor.args()[1].clone());
            } else if factor == *x {
                exponents.push(int(1));
            } else {
                rest.push(factor);
            }
        }
        let exponent: Basic = add_all(&exponents)?;
        let first: Basic = alpha.get_or_insert_with(|| exponent.clone()).clone();
        let shift: Basic = crate::core::add::sub(&exponent, &first)?;
        if !shift.free_symbols().is_empty() {
            return Ok(None);
        }
        rest.insert(0, pw(x, &shift)?);
        parts.push(mul_all(&rest)?);
    }
    let Some(alpha) = alpha else {
        return Ok(None);
    };
    let h: Basic = add_all(&parts)?;
    let of_h = h.free_symbols();
    if !alpha.free_symbols().iter().any(|s| s != x) || of_h.len() != 1 || !of_h.contains(x) || terms(&h).len() < 2 {
        return Ok(None);
    }
    let mut generic: Option<ConditionalValue> = mellin_terms(f, x, &[], cutoff, false)?;
    if generic.is_none() {
        let expanded: Basic = crate::core::function::expand_default(f)?;
        if expanded != *f {
            generic = mellin_terms(&expanded, x, &[], cutoff, false)?;
        }
    }
    let empty: bool = match &generic {
        None => true,
        Some(v) => matches!(
            crate::assumptions::sat::satisfiable(&v.condition, &[], None)?,
            crate::assumptions::sat::Sat::Unsatisfiable
        ),
    };
    if empty && cutoff.is_none() {
        // the strips of the terms have no common point: the sum of the continuations of the transforms of the
        // terms with a kernel
        generic = continued_terms(f, x)?;
    } else if generic.as_ref().is_some_and(|v| unconditional(&v.condition)) {
        return Ok(None);
    }
    let Some(generic) = generic.filter(|v| !polar(&v.value)) else {
        return Ok(None);
    };
    let mut strip: Vec<Basic> = Vec::new();
    // (on the exponent itself, as the strips of the terms are written)
    let exponent: Basic = a2(&alpha, &int(1))?;
    if cutoff != Some("upper") {
        let lead = match attempt(timeout(), || crate::core::series::leadterm(&h, x, None, &int(0))) {
            Ok(lead) => lead,
            Err(PolyError::Pole(_)) => return Ok(None),
            Err(error) => return Err(error),
        };
        let Some((_, order)) = lead.filter(|(_, order)| order.as_rational().is_some()) else {
            return Ok(None);
        };
        strip.push(lt(&neg(&order)?, &exponent)?);
    }
    if cutoff != Some("lower") {
        let Some(decay) = decay(&h, x)? else {
            return Ok(None);
        };
        if !matches!(decay.head(), Head::Infinity) {
            strip.push(lt(&exponent, &decay)?);
        }
    }
    let Some(condition) = crate::integrals::conditions::decide(&crate::core::logic::and_(&strip), assumptions)?
        .filter(|c| !matches!(c.head(), Head::BooleanFalse))
    else {
        return Ok(None);
    };
    let value: Basic = tidy(&generic.value, assumptions, &condition, None)?;
    if polar(&value) || has_head(&value, &|n| matches!(n.head(), Head::Limit)) {
        return Ok(None);
    }
    Ok(Some(ConditionalValue::new(value, condition)))
}

/// The sum of the analytic continuations of the Mellin transforms of the
/// terms of `f` over `(0, oo)`, the terms `c*x**p` left out (their
/// continuation is 0); `None` when a term is not read by the table or the
/// sum is only of powers (`_continued_terms`).
fn continued_terms(f: &Basic, x: &Basic) -> PolyResult<Option<ConditionalValue>> {
    let all: Vec<Basic> = terms(f);
    let mut kept: Vec<Basic> = Vec::new();
    for term in &all {
        let (_, rest) = crate::core::expr::as_independent(term, x, false)?;
        let power: bool = factors(&rest)
            .iter()
            .all(|a| a == x || (a.is_pow() && a.args()[0] == *x && !a.args()[1].has(x)));
        if !power {
            kept.push(term.clone());
        }
    }
    if kept.is_empty() || (kept.len() == all.len() && all.len() == 1) {
        return Ok(None);
    }
    // (a condition on the kernels, which carry no parameter here)
    Ok(mellin_terms(&add_all(&kept)?, x, &[], None, true)?.filter(|v| unconditional(&v.condition)))
}

/// The order of decay of `h` at infinity (`h ~ x**(-e)`, or the bound of
/// convergence of an oscillation, `oo` for an exponential decay) as a number
/// or `oo`; for a sum whose order is not found as a whole the least order of
/// its terms, a bound which cancellations between them can only raise.
/// `None` when an order is not found (`_decay`).
fn decay(h: &Basic, x: &Basic) -> PolyResult<Option<Basic>> {
    use crate::integrals::brackets::order_at_infinity;
    let known = |e: &Basic| -> bool { e.as_rational().is_some() || matches!(e.head(), Head::Infinity) };
    if let Some(whole) = order_at_infinity(h, x)?.filter(|e| known(e)) {
        return Ok(Some(whole));
    }
    if !h.is_add() {
        return Ok(None);
    }
    let mut least: Basic = Basic::atom(Head::Infinity);
    for term in h.args() {
        let Some(order) = order_at_infinity(term, x)?.filter(|e| known(e)) else {
            return Ok(None);
        };
        if let Some(q) = order.as_rational() {
            if least.as_rational().map_or(true, |l| q < l) {
                least = order;
            }
        }
    }
    Ok(Some(least))
}

/// [`mellin_integrate`] term by term, each term in its own strip
/// (`_mellin_integrate`).
fn mellin_terms(
    f: &Basic,
    x: &Basic,
    assumptions: &[Basic],
    cutoff: Option<&str>,
    regularize: bool,
) -> PolyResult<Option<ConditionalValue>> {
    use crate::integrals::mellin::decompose_integrand;
    let mut total: Option<ConditionalValue> = None;
    for term in terms(&reduce_positive_powers(f, x)?) {
        let pieces: Vec<Basic> = if decompose_integrand(&term, x, cutoff)?.is_none() {
            terms(&exponential_form(&term, x)?)
        } else {
            vec![term.clone()]
        };
        for piece in pieces {
            let Some(product) = decompose_integrand(&piece, x, cutoff)? else {
                return Ok(None);
            };
            let Some(found) = integrate_product(&product, assumptions, regularize)? else {
                return Ok(None);
            };
            total = Some(match total {
                None => found,
                Some(t) => t.add(&found)?,
            });
        }
    }
    let Some(total) = total else { return Ok(None) };
    let Some(condition) = crate::integrals::conditions::decide(&total.condition, assumptions)? else {
        return Ok(None);
    };
    let value: Basic = tidy(&total.value, assumptions, &condition, None)?;
    if has_fn(
        &value,
        &[Function::ExpPolar, Function::PolarLift, Function::PrincipalBranch],
    ) || has_head(&value, &|n| matches!(n.head(), Head::Limit))
    {
        return Ok(None);
    }
    Ok(Some(ConditionalValue::new(value, condition)))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `2*1F2(-1/2; 1/2, 1; -w**2/4) - w**2*1F2(1/2; 3/2, 2; -w**2/4)` is
    /// `2*besselj(0, w)`.
    #[test]
    fn hypergeometric_functions_of_one_argument() {
        use crate::functions::special::hyper::hyper;
        let w: Basic = crate::core::symbol::Symbol::new("w", &[(Predicate::positive, true)]).0;
        let square: Basic = pw(&w, &int(2)).unwrap();
        let z: Basic = d2(&neg(&square).unwrap(), &int(4)).unwrap();
        let half: Basic = Basic::half();
        let first: Basic = hyper(&[neg(&half).unwrap()], &[half.clone(), int(1)], &z).unwrap();
        let lower: Basic = d2(&int(3), &int(2)).unwrap();
        let second: Basic = hyper(&[half], &[lower, int(2)], &z).unwrap();
        let value: Basic =
            crate::core::add::sub(&m2(&int(2), &first).unwrap(), &m2(&square, &second).unwrap()).unwrap();
        assert_eq!(combined_hypergeometric(&value).unwrap().to_string(), "2*besselj(0, w)");
        assert_eq!(combined_hypergeometric(&first).unwrap(), first);
    }
}
