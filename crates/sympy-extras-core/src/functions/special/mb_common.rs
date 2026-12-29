//! Port of `sympy_extras/functions/special/_mb_common.py`: the helpers
//! shared by the Struve, Anger-Weber, Lommel, Kelvin, Whittaker and
//! parabolic cylinder functions ([`super::struve`], [`super::lommel`],
//! [`super::kelvin`], [`super::whittaker`], [`super::parabolic_cylinder`]):
//! the conditions of the isolated parameter values where a formula fails,
//! G-functions with their cancelling parameters removed, and the series at a
//! zero of the argument from a form whose expansion is known; and the
//! dispatch of the class methods of those functions and of the Wright and
//! Mittag-Leffler functions ([`super::foxh`]).

use crate::core::assumptions::{facts_of, FactList, Predicate};
use crate::core::basic::{Basic, Function, Head};
use crate::core::evalf::Complex;
use crate::core::expr::{is, is_false, is_true};
use crate::core::float::evaluated_floats;
use crate::core::parameters::evaluate;
use crate::core::subs::subs;
use crate::error::PolyResult;

/// The functions of `struve.py`, `lommel.py`, `kelvin.py`, `whittaker.py`,
/// `parabolic_cylinder.py` and the applied functions of `foxh.py`.
pub fn is_mb_function(f: Function) -> bool {
    is_order_argument(f) || matches!(f, Function::WrightPhi | Function::MittagLeffler)
}

/// The subclasses of `OrderArgumentFunction`.
fn is_order_argument(f: Function) -> bool {
    matches!(
        f,
        Function::StruveH
            | Function::StruveL
            | Function::AngerJ
            | Function::WeberE
            | Function::LommelS1
            | Function::LommelS2
            | Function::KelvinBer
            | Function::KelvinBei
            | Function::KelvinKer
            | Function::KelvinKei
            | Function::WhittakerM
            | Function::WhittakerW
            | Function::ParabolicCylinderD
            | Function::ParabolicCylinderV
    )
}

/// The Python module of the class of `f` (a function of [`is_mb_function`]).
pub fn module_of(f: Function) -> &'static str {
    match f {
        Function::StruveH | Function::StruveL | Function::AngerJ | Function::WeberE => "struve",
        Function::LommelS1 | Function::LommelS2 => "lommel",
        Function::KelvinBer | Function::KelvinBei | Function::KelvinKer | Function::KelvinKei => "kelvin",
        Function::WhittakerM | Function::WhittakerW => "whittaker",
        Function::ParabolicCylinderD | Function::ParabolicCylinderV => "parabolic_cylinder",
        _ => "foxh",
    }
}

/// The unevaluated node.
pub(crate) fn node(f: Function, args: &[Basic]) -> Basic {
    Basic::new(Head::Function(f), args.to_vec())
}

/// The evaluating function of the head `f` (`cls.apply`).
pub fn mb_function(f: Function, args: &[Basic]) -> PolyResult<Basic> {
    if f == Function::MittagLeffler && args.len() == 2 {
        return mb_function(f, &[args[0].clone(), Basic::one(), args[1].clone()]);
    }
    if !evaluate() {
        return Ok(node(f, args));
    }
    match eval(f, args)? {
        Some(value) => Ok(value),
        None => evaluated_floats(node(f, args)),
    }
}

/// `cls.eval`: the evaluation rules, `None` when the node stays.
fn eval(f: Function, args: &[Basic]) -> PolyResult<Option<Basic>> {
    if is_order_argument(f) {
        if let Some(unpolar) = unpolarified(f, args)? {
            return Ok(Some(unpolar));
        }
    }
    match module_of(f) {
        "struve" => super::struve::eval(f, args),
        "lommel" => super::lommel::eval(f, args),
        "kelvin" => super::kelvin::eval(f, args),
        "whittaker" => super::whittaker::eval(f, args),
        "parabolic_cylinder" => super::parabolic_cylinder::eval(f, args),
        _ => super::foxh::eval(f, args),
    }
}

/// The function with the polar numbers of its parameters (and of its argument
/// when it is entire) made ordinary numbers, `None` when there is none: the
/// functions are entire in their parameters (`hyperexpand` leaves
/// `exp_polar(I*pi)` in them) (`OrderArgumentFunction.unpolarified`).
fn unpolarified(f: Function, args: &[Basic]) -> PolyResult<Option<Basic>> {
    use crate::functions::elementary::polar::unpolarify;
    let last: usize = args.len() - 1;
    let mut plain: Vec<Basic> = Vec::with_capacity(args.len());
    for a in &args[..last] {
        plain.push(unpolarify(a, false)?);
    }
    let z: Basic = if entire_in_argument(f, &plain)? {
        unpolarify(&args[last], false)?
    } else {
        args[last].clone()
    };
    plain.push(z);
    if plain == args {
        return Ok(None);
    }
    mb_function(f, &plain).map(Some)
}

/// Whether the function of these parameters is entire in its argument
/// (`struveh` of an integer order is) (`entire_in_argument`).
fn entire_in_argument(f: Function, parameters: &[Basic]) -> PolyResult<bool> {
    Ok(match f {
        Function::StruveH
        | Function::StruveL
        | Function::KelvinBer
        | Function::KelvinBei
        // z**(mu + 1) times an even entire function
        | Function::LommelS1 => is_true(&parameters[0], Predicate::integer),
        Function::WhittakerM => is_true(
            &crate::core::add::add(&[parameters[1].clone(), Basic::half()])?,
            Predicate::integer,
        ),
        _ => is_entire(f),
    })
}

/// The classes with `entire = True` (no cut on the negative axis).
fn is_entire(f: Function) -> bool {
    matches!(
        f,
        Function::AngerJ | Function::WeberE | Function::ParabolicCylinderD | Function::ParabolicCylinderV
    )
}

/// The partial derivative in the argument `argindex` (from 1, `fdiff`).
pub fn mb_fdiff(f: Function, e: &Basic, argindex: usize) -> PolyResult<Basic> {
    if argindex != e.args().len() {
        return super::hyper::default_fdiff(e, argindex);
    }
    match module_of(f) {
        "struve" => super::struve::fdiff(f, e),
        "lommel" => super::lommel::fdiff(f, e),
        "kelvin" => super::kelvin::fdiff(f, e),
        "whittaker" => super::whittaker::fdiff(f, e),
        "parabolic_cylinder" => super::parabolic_cylinder::fdiff(f, e),
        _ => super::foxh::fdiff(f, e),
    }
}

/// The conjugate `f(conjugate(params), conjugate(z))`, off the negative real
/// axis unless the function is entire in `z` (`_eval_conjugate`); `None` when
/// unknown.
pub fn mb_conjugate(f: Function, e: &Basic) -> PolyResult<Option<Basic>> {
    use crate::functions::elementary::complexes::conjugate;
    if !is_order_argument(f) {
        // (DefinedFunction._eval_conjugate)
        if is_true(e, Predicate::extended_real) {
            return Ok(Some(e.clone()));
        }
        if is_true(e, Predicate::imaginary) {
            return crate::core::mul::mul(&[Basic::negative_one(), e.clone()]).map(Some);
        }
        return Ok(None);
    }
    let args: &[Basic] = e.args();
    let last: usize = args.len() - 1;
    if entire_in_argument(f, &args[..last])? || is_false(&args[last], Predicate::extended_negative) {
        let turned: Vec<Basic> = args.iter().map(conjugate).collect::<PolyResult<_>>()?;
        return mb_function(f, &turned).map(Some);
    }
    Ok(None)
}

/// The facts (`_eval_facts`).
pub fn mb_facts(f: Function, args: &[Basic]) -> FactList {
    let mut facts: FactList = FactList::new();
    facts.set(Predicate::commutative, true);
    if !is_order_argument(f) {
        return facts;
    }
    let known = |a: &Basic, p: Predicate| facts_of(a).get(&p) == Some(&true);
    let (parameters, z) = (&args[..args.len() - 1], &args[args.len() - 1]);
    let real = |a: &Basic| known(a, Predicate::extended_real) && known(a, Predicate::finite);
    let real_parameters: bool = parameters.iter().all(real);
    if real_parameters && (known(z, Predicate::positive) || (is_entire(f) && real(z))) {
        facts.set(Predicate::extended_real, true);
    }
    // (z/2)**nu times a real entire function: real at a real z for an integer order
    if matches!(
        f,
        Function::StruveH | Function::StruveL | Function::KelvinBer | Function::KelvinBei
    ) && known(&parameters[0], Predicate::integer)
        && real(z)
    {
        facts.set(Predicate::extended_real, true);
    }
    facts
}

/// The numerical value at the values of the arguments (`numeric`), `None`
/// where mpmath raises or gives an infinite value (`mp_value`).
pub fn mb_value(f: Function, e: &Basic, values: &[Complex], prec: usize) -> Option<Complex> {
    if !is_order_argument(f) {
        return super::foxh::applied_value(f, e, values, prec);
    }
    super::mb_numeric::order_argument_value(f, values, prec)
}

/// `_eval_nseries` of the classes which have a form of their own at a zero of
/// the argument ([`series_at_zero`]), `None` where the generic expansion of
/// `DefinedFunction` applies.
pub(crate) fn mb_nseries(
    e: &Basic,
    x: &Basic,
    n: i64,
    logx: Option<&Basic>,
    cdir: &Basic,
) -> PolyResult<Option<Basic>> {
    let Head::Function(f) = e.head() else {
        return Ok(None);
    };
    // (the Wright and Mittag-Leffler functions and pcfv have no method of their own)
    if !is_order_argument(*f) || *f == Function::ParabolicCylinderV {
        return Ok(None);
    }
    let form = || -> PolyResult<Option<Basic>> {
        match module_of(*f) {
            "struve" => super::struve::series_form(*f, e),
            "lommel" => super::lommel::series_form(*f, e),
            "kelvin" => super::kelvin::series_form(*f, e, x, n),
            "whittaker" => super::whittaker::series_form(*f, e),
            _ => super::parabolic_cylinder::series_form(e),
        }
    };
    series_at_zero(e, &form, x, n, logx, cdir)
}

/// Whether `z` depends on `x` and is 0 at `x = 0` (`vanishes_at_zero`).
fn vanishes_at_zero(z: &Basic, x: &Basic) -> PolyResult<bool> {
    if !z.has(x) {
        return Ok(false);
    }
    Ok(is_true(&subs(z, x, &Basic::zero())?, Predicate::zero))
}

/// Whether `e` is an integer `<= 0`: `None` when unknown
/// (`nonpositive_integer`).
fn nonpositive_integer(e: &Basic) -> Option<bool> {
    if is_false(e, Predicate::integer) || is_true(e, Predicate::positive) {
        return Some(false);
    }
    if is_true(e, Predicate::integer) && is_true(e, Predicate::nonpositive) {
        return Some(true);
    }
    None
}

/// `Contains(e, Integers)` (`integer_condition`).
pub(crate) fn integer_condition(e: &Basic) -> PolyResult<Basic> {
    crate::assumptions::facts::element(e, &Basic::atom(Head::Integers))
}

/// `Contains(e, Integers) & (e <= 0)`, `True` or `False` when known
/// (`nonpositive_integer_condition`).
pub(crate) fn nonpositive_integer_condition(e: &Basic) -> PolyResult<Basic> {
    use crate::core::logic::{and_, boolean, false_};
    if let Some(known) = nonpositive_integer(e) {
        return Ok(boolean(known));
    }
    let integer: Basic = integer_condition(e)?;
    if matches!(integer.head(), Head::BooleanFalse) || is(e, Predicate::extended_real) == Some(false) {
        return Ok(false_());
    }
    Ok(and_(&[integer, crate::core::relational::le(e, &Basic::zero())?]))
}

/// A value built on demand (a form not defined at other parameters must not
/// be built there: `meijerg` refuses some) (`Lazy`).
pub(crate) type Lazy<'a> = &'a dyn Fn() -> PolyResult<Basic>;

/// `generic()` with the isolated parameter values where it fails as cases
/// (the first of `cases` first): `Piecewise((v1, c1), ..., (generic, True))`;
/// the value of the first case whose condition is `True` (the earlier ones
/// `False`), `generic()` alone when every condition is `False` (`with_cases`).
pub(crate) fn with_cases(generic: Lazy<'_>, cases: &[(Lazy<'_>, Basic)]) -> PolyResult<Basic> {
    use crate::functions::elementary::piecewise::piecewise;
    let mut pairs: Vec<(Basic, Basic)> = Vec::new();
    for (value, condition) in cases {
        if matches!(condition.head(), Head::BooleanFalse) {
            continue;
        }
        let certain: bool = matches!(condition.head(), Head::BooleanTrue);
        if certain && pairs.is_empty() {
            return value();
        }
        pairs.push((value()?, condition.clone()));
        if certain {
            return piecewise(&pairs);
        }
    }
    if pairs.is_empty() {
        return generic();
    }
    pairs.push((generic()?, crate::core::logic::true_()));
    piecewise(&pairs)
}

/// `meijerg(an, aother, bm, bother, z)` with the parameters which cancel
/// removed: an `a` of `aother` equal to a `b` of `bm`, an `a` of `an` equal to
/// a `b` of `bother` (their gamma functions cancel in the Mellin-Barnes
/// integral). mpmath's `meijerg` does not cancel them and is wrong with them:
/// `meijerg([[], [1]], [[1/2, 1, -1/2, 0], [1]], 1/4)` is not `meijerg([[],
/// []], [[1/2, -1/2, 0], [1]], 1/4)` (`g_function`).
pub(crate) fn g_function(
    an: &[Basic],
    aother: &[Basic],
    bm: &[Basic],
    bother: &[Basic],
    z: &Basic,
) -> PolyResult<Basic> {
    let cancelled = |upper: &[Basic], lower: &[Basic]| -> (Vec<Basic>, Vec<Basic>) {
        let mut kept: Vec<Basic> = Vec::new();
        let mut rest: Vec<Basic> = lower.to_vec();
        for a in upper {
            if let Some(k) = rest.iter().position(|b| a == b) {
                rest.remove(k);
            } else {
                kept.push(a.clone());
            }
        }
        (kept, rest)
    };
    let (a_other, b_m) = cancelled(aother, bm);
    let (a_n, b_other) = cancelled(an, bother);
    super::hyper::meijerg(&a_n, &a_other, &b_m, &b_other, z)
}

/// The series of `f` in `x`: where its last argument vanishes at `x = 0`,
/// that of `form()` (an expression of `f` valid near the zero whose terms
/// have series of their own), else `None` for the generic Taylor series
/// (`series_at_zero`).
fn series_at_zero(
    f: &Basic,
    form: &dyn Fn() -> PolyResult<Option<Basic>>,
    x: &Basic,
    n: i64,
    logx: Option<&Basic>,
    cdir: &Basic,
) -> PolyResult<Option<Basic>> {
    let args: &[Basic] = f.args();
    let (parameters, z) = (&args[..args.len() - 1], &args[args.len() - 1]);
    if vanishes_at_zero(z, x)? && !parameters.iter().any(|a| a.has(x)) {
        if let Some(written) = form()? {
            return crate::core::series::eval_nseries(&written, x, n, logx, cdir).map(Some);
        }
    }
    Ok(None)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_cancelling_parameters_of_a_g_function_are_removed() {
        let z: Basic = crate::core::symbol::Symbol::new("z", &[]).0;
        let one: Basic = Basic::one();
        let g: Basic = g_function(
            &[],
            std::slice::from_ref(&one),
            &[Basic::half(), one.clone()],
            std::slice::from_ref(&one),
            &z,
        )
        .unwrap();
        assert_eq!(g.to_string(), "meijerg(((), ()), ((1/2,), (1,)), z)");
    }

    #[test]
    fn a_case_whose_condition_holds_is_the_value() {
        let one = || Ok(Basic::one());
        let two = || Ok(Basic::int(2));
        let cases: [(Lazy<'_>, Basic); 1] = [(&two, crate::core::logic::true_())];
        assert_eq!(with_cases(&one, &cases).unwrap(), Basic::int(2));
        assert_eq!(with_cases(&one, &[]).unwrap(), Basic::one());
    }
}
