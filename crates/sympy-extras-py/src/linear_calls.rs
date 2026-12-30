//! The calls of the bridge on linear differential equations
//! (`logic_call('ode', ...)`): the special functions (`solvers/special.py`), the
//! proofs by their equations (`solvers/special_check.py`), the Hermite reduction
//! of `solvers/linear_ode.py` and the series solutions (`solvers/series_ode.py`).

use sympy_extras_core::core::basic::{Basic, Head};
use sympy_extras_core::error::{value_error, PolyResult};
use sympy_extras_core::solvers::{
    hypergeometric_pullbacks, linear_ode, series_ode, special, special_check, special_pullbacks,
};

type R = PolyResult<Basic>;

fn tuple(v: Vec<Basic>) -> Basic {
    Basic::new(Head::Tuple, v)
}

fn symbol(name: &str) -> Basic {
    sympy_extras_core::core::symbol::Symbol::new(name, &[]).0
}

fn yes_or_no(b: bool) -> Basic {
    symbol(if b { "yes" } else { "no" })
}

fn given(b: &Basic) -> Option<&Basic> {
    Some(b).filter(|b| b.to_string() != "NONE")
}

fn list_or_none(found: Option<Vec<Basic>>) -> Basic {
    found.map_or_else(|| symbol("NONE"), tuple)
}

/// A natural number.
fn whole(e: &Basic) -> PolyResult<usize> {
    e.to_string()
        .parse()
        .map_err(|_| value_error(format!("{} is no natural number", e)))
}

/// A time limit: a number of seconds, or `NONE` for that of the settings.
fn limit(e: &Basic) -> PolyResult<Option<f64>> {
    match given(e) {
        None => Ok(None),
        Some(e) => Ok(Some(whole(e)? as f64)),
    }
}

/// The initial values `Tuple(Tuple(key, value), ...)`.
fn initial_values(e: &Basic) -> PolyResult<Vec<(Basic, Basic)>> {
    e.args()
        .iter()
        .map(|pair| match pair.args() {
            [key, value] => Ok((key.clone(), value.clone())),
            _ => Err(value_error(format!("{} is no initial value", pair))),
        })
        .collect()
}

/// `Tuple(kind, series, truncated, Tuple(constants), Tuple(basis), particular,
/// Tuple(Tuple(exponent, multiplicity), ...), recurrence | NONE, ratio | NONE,
/// complete, closed form | NONE)`, the kind and the recurrence as symbols.
fn shown(s: &series_ode::SeriesSolution, closed: bool) -> R {
    let none = || symbol("NONE");
    let (recurrence, ratio) = match &s.recurrence {
        Some(r) => (symbol(&r.repr()?), r.ratio()?.unwrap_or_else(none)),
        None => (none(), none()),
    };
    let summed: Basic = if closed {
        s.closed_form()?.unwrap_or_else(none)
    } else {
        none()
    };
    Ok(tuple(vec![
        symbol(s.kind.name()),
        s.series.clone(),
        s.truncated.clone(),
        tuple(s.constants.clone()),
        tuple(s.basis.clone()),
        s.particular.clone(),
        tuple(
            s.exponents
                .iter()
                .map(|(rho, m)| tuple(vec![rho.clone(), Basic::int(*m as i64)]))
                .collect(),
        ),
        recurrence,
        ratio,
        yes_or_no(s.complete),
        summed,
    ]))
}

/// The ops:
/// (special_solutions, equation, f), (bessel_solutions | whittaker_solutions |
/// hypergeometric_solutions, r, x) -> Tuple | NONE;
/// (whittaker_m | whittaker_w, kappa, mu, t) -> expr;
/// (solves_by_special_odes, equation, f, value) -> yes | no;
/// (second_order_equation, node, t), (hermite_split, v, leading, x) -> Tuple of
/// three | NONE;
/// (pullback_solutions, a, b, c, x), (hypergeometric_pullback_solutions, a, b, c,
/// x, max_degree, seconds | NONE) -> Tuple | NONE;
/// (bessel_pullback, r, x) -> Tuple(f, nu2) | NONE; (whittaker_pullback, r, x) ->
/// Tuple(f, kappa, mu2) | NONE; (bessel_invariant, f, nu2, x),
/// (whittaker_invariant, f, kappa, mu2, x) -> expr;
/// (projective_gauge, r, s, x) -> Tuple(R, A, B) | NONE;
/// (hypergeometric_pullback, r, x, max_degree, seconds | NONE) -> Tuple(f, e0,
/// e1, einf) | NONE; (pullback_invariant, f, Tuple(e0, e1, einf), x) -> expr |
/// NONE;
/// (classify_point, equation, f, x0) -> the kind;
/// (series_solution, equation, f, x0 | NONE, n, Tuple(Tuple(key, value), ...),
/// special values, closed form, numerical checks) -> Tuple of [`shown`].
pub fn call(a: &[Basic]) -> R {
    let flag = |b: &Basic| b.to_string() == "yes";
    let triple = |found: Option<(Basic, Basic, Basic)>| list_or_none(found.map(|(u, v, w)| vec![u, v, w]));
    let op: String = a[0].to_string();
    match op.as_str() {
        "special_solutions" => Ok(list_or_none(special::special_solutions(&a[1], &a[2])?)),
        "bessel_solutions" => Ok(list_or_none(special::bessel_solutions(&a[1], &a[2])?)),
        "whittaker_solutions" => Ok(list_or_none(special::whittaker_solutions(&a[1], &a[2])?)),
        "hypergeometric_solutions" => Ok(list_or_none(special::hypergeometric_solutions(&a[1], &a[2])?)),
        "whittaker_m" => special::whittaker_m(&a[1], &a[2], &a[3]),
        "whittaker_w" => special::whittaker_w(&a[1], &a[2], &a[3]),
        "solves_by_special_odes" => Ok(yes_or_no(special_check::solves_by_special_odes(
            &a[1],
            &a[2],
            &a[3],
            special_check::PROOF_SECONDS,
        )?)),
        "second_order_equation" => Ok(triple(special_check::second_order_equation(&a[1], &a[2])?)),
        "hermite_split" => Ok(triple(linear_ode::hermite_split(&a[1], &a[2], &a[3])?)),
        "pullback_solutions" => Ok(list_or_none(special_pullbacks::pullback_solutions(
            &a[1], &a[2], &a[3], &a[4],
        )?)),
        "bessel_pullback" => Ok(list_or_none(
            special_pullbacks::bessel_pullback(&a[1], &a[2])?.map(|p| vec![p.f, p.nu2]),
        )),
        "whittaker_pullback" => Ok(list_or_none(
            special_pullbacks::whittaker_pullback(&a[1], &a[2])?.map(|p| vec![p.f, p.kappa, p.mu2]),
        )),
        "bessel_invariant" => special_pullbacks::bessel_invariant(&a[1], &a[2], &a[3]),
        "whittaker_invariant" => special_pullbacks::whittaker_invariant(&a[1], &a[2], &a[3], &a[4]),
        "projective_gauge" => Ok(list_or_none(
            special_pullbacks::projective_gauge(&a[1], &a[2], &a[3])?.map(|g| vec![g.r, g.a, g.b]),
        )),
        "hypergeometric_pullback_solutions" => {
            let (degree, seconds) = (whole(&a[5])?, limit(&a[6])?);
            Ok(list_or_none(
                hypergeometric_pullbacks::hypergeometric_pullback_solutions(
                    &a[1], &a[2], &a[3], &a[4], degree, seconds,
                )?,
            ))
        }
        "hypergeometric_pullback" => {
            let (degree, seconds) = (whole(&a[3])?, limit(&a[4])?);
            let found = hypergeometric_pullbacks::hypergeometric_pullback(&a[1], &a[2], degree, seconds)?;
            Ok(list_or_none(
                found.map(|p| vec![p.f, p.exponents.0, p.exponents.1, p.exponents.2]),
            ))
        }
        "pullback_invariant" => {
            let exponents: (Basic, Basic, Basic) = match a[2].args() {
                [e0, e1, ei] => (e0.clone(), e1.clone(), ei.clone()),
                _ => return Err(value_error(format!("{} are no three exponent differences", a[2]))),
            };
            let found = hypergeometric_pullbacks::pullback_invariant(&a[1], &exponents, &a[3])?;
            Ok(found.unwrap_or_else(|| symbol("NONE")))
        }
        "classify_point" => Ok(symbol(series_ode::classify_point(&a[1], &a[2], &a[3])?.name())),
        "series_solution" => {
            let _guard = sympy_extras_core::settings::configure(&sympy_extras_core::settings::Changes {
                numerical_checks: Some(flag(&a[8])),
                ..Default::default()
            })?;
            let n: i64 = a[4]
                .to_string()
                .parse()
                .map_err(|_| value_error(format!("{} is no order", a[4])))?;
            let ics: Vec<(Basic, Basic)> = initial_values(&a[5])?;
            let found = series_ode::series_solution(&a[1], &a[2], given(&a[3]), n, &ics, flag(&a[6]))?;
            Ok(tuple(
                found.iter().map(|s| shown(s, flag(&a[7]))).collect::<PolyResult<_>>()?,
            ))
        }
        _ => Err(value_error(format!("unknown op {}", op))),
    }
}
