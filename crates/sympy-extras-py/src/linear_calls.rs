//! The calls of the bridge on linear differential equations
//! (`logic_call('ode', ...)`): the special functions (`solvers/special.py`), the
//! proofs by their equations (`solvers/special_check.py`), the Hermite reduction
//! of `solvers/linear_ode.py`, the series solutions (`solvers/series_ode.py`) and
//! the third order equations (`solvers/third_order.py`).

use sympy_extras_core::core::basic::{Basic, Head};
use sympy_extras_core::error::{value_error, PolyResult};
use sympy_extras_core::solvers::linear_ode::{self, LinearOperator};
use sympy_extras_core::solvers::{series_ode, special, special_check, third_order};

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

/// The operator with the coefficients `Tuple(a_0, ..., a_n)`.
fn operator(e: &Basic, x: &Basic) -> LinearOperator {
    LinearOperator::new(e.args(), x)
}

fn coefficients(l: &LinearOperator) -> Basic {
    tuple(l.coefficients.clone())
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
/// (classify_point, equation, f, x0) -> the kind;
/// (series_solution, equation, f, x0 | NONE, n, Tuple(Tuple(key, value), ...),
/// special values, closed form, numerical checks) -> Tuple of [`shown`];
/// the third order equations, an operator the Tuple of its coefficients:
/// (symmetric_power, L, x, m) -> operator; (symmetric_square_root, L, x) ->
/// operator | NONE; (gauge_image, L, x, R) -> Tuple(operator, operator) | NONE;
/// (conic_point, c, d, x) -> Tuple of three | NONE; (exponents_allow_square, L,
/// x) -> yes | no; (reduce_to_second_order, L, x) -> Tuple(operator, operator,
/// rho) | NONE; (hypergeometric_third_order | third_order_solutions, L, x) ->
/// Tuple | NONE.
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
        "symmetric_power" => {
            let m: usize = a[3]
                .to_string()
                .parse()
                .map_err(|_| value_error(format!("{} is no power", a[3])))?;
            Ok(coefficients(&operator(&a[1], &a[2]).symmetric_power(m)?))
        }
        "symmetric_square_root" => {
            let root = third_order::symmetric_square_root(&operator(&a[1], &a[2]))?;
            Ok(root.map_or_else(|| symbol("NONE"), |l| coefficients(&l)))
        }
        "gauge_image" => {
            let found = third_order::gauge_image(&operator(&a[1], &a[2]), &operator(&a[3], &a[2]))?;
            Ok(list_or_none(found.map(|(image, inverse)| {
                vec![coefficients(&image), coefficients(&inverse)]
            })))
        }
        "conic_point" => Ok(list_or_none(
            third_order::conic_point(&a[1], &a[2], &a[3])?.map(|p| p.to_vec()),
        )),
        "exponents_allow_square" => Ok(yes_or_no(third_order::exponents_allow_square(&operator(&a[1], &a[2]))?)),
        "reduce_to_second_order" => {
            let found = third_order::reduce_to_second_order(a[1].args(), &a[2])?;
            Ok(list_or_none(found.map(|r| {
                vec![coefficients(&r.second_order), coefficients(&r.inverse_gauge), r.rho]
            })))
        }
        "hypergeometric_third_order" => Ok(list_or_none(third_order::hypergeometric_third_order(
            a[1].args(),
            &a[2],
        )?)),
        "third_order_solutions" => Ok(list_or_none(third_order::third_order_solutions(a[1].args(), &a[2])?)),
        _ => Err(value_error(format!("unknown op {}", op))),
    }
}
