//! The calls of the bridge on the solvers of partial differential equations
//! (`logic_call('systems', [Symbol(name), ...])` with the names of the functions
//! of `solvers/pde*.py`): an equation and its unknown, then the options; `NONE`
//! stands for `None`, flags are `yes`/`no`, sequences `Tuple`s.

use sympy_extras_core::core::basic::{Basic, Head};
use sympy_extras_core::core::logic::{false_, true_};
use sympy_extras_core::error::{PolyError, PolyResult};
use sympy_extras_core::solvers::{
    pde, pde_common, pde_constant, pde_first_order, pde_second_order,
    pde_separation::{self, SeparationKind},
};

type R = PolyResult<Basic>;

fn tuple(v: Vec<Basic>) -> Basic {
    Basic::new(Head::Tuple, v)
}

fn symbol(name: &str) -> Basic {
    sympy_extras_core::core::symbol::Symbol::new(name, &[]).0
}

fn none() -> Basic {
    symbol("NONE")
}

fn boolean(b: bool) -> Basic {
    if b {
        true_()
    } else {
        false_()
    }
}

fn is(e: Option<&Basic>, name: &str) -> bool {
    e.is_some_and(|e| e.to_string() == name)
}

fn small(e: &Basic) -> PolyResult<usize> {
    e.to_string()
        .parse()
        .map_err(|_| PolyError::Type(format!("a natural number is expected, got {}", e)))
}

/// `Tuple(Tuple(key, value), ...)` as a dictionary, empty for `NONE`.
fn conditions(e: Option<&Basic>) -> Vec<(Basic, Basic)> {
    match e {
        Some(e) if e.to_string() != "NONE" => e
            .args()
            .iter()
            .map(|pair| (pair.args()[0].clone(), pair.args()[1].clone()))
            .collect(),
        _ => Vec::new(),
    }
}

fn optional(found: Option<Vec<Basic>>) -> Basic {
    found.map_or_else(none, tuple)
}

/// The names which [`call`] takes.
pub const NAMES: [&str; 18] = [
    "pdsolve",
    "pdsolve_first_order",
    "cauchy_problem",
    "quasilinear_equation",
    "first_integrals",
    "some_first_integrals",
    "pde_polynomial_first_integrals",
    "pdsolve_constant",
    "linear_factors",
    "exponential_solutions",
    "pde_particular_solution",
    "classify_pde",
    "canonical_form",
    "pdsolve_second_order",
    "separate_variables",
    "product_solutions",
    "check_implicit",
    "isolated_root",
];

/// The call named by the first argument (`a[1]`, `a[2]`: the equation and the
/// unknown unless said otherwise).
pub fn call(a: &[Basic]) -> R {
    let name: String = a[0].to_string();
    Ok(match name.as_str() {
        // (equation, u[, conditions])
        "pdsolve" => tuple(pde::pdsolve(
            &a[1],
            &a[2],
            &conditions(a.get(3)),
            pde::default_timeout(),
        )?),
        "pdsolve_first_order" => tuple(pde_first_order::pdsolve_first_order(&a[1], &a[2], None)?),
        // (equation, u, conditions)
        "cauchy_problem" => tuple(pde_first_order::cauchy_problem(
            &a[1],
            &a[2],
            &conditions(a.get(3)),
            None,
        )?),
        // the linear equation as its text: the symbol of the unknown is a dummy
        "quasilinear_equation" => match pde_first_order::quasilinear_equation(&a[1], &a[2])? {
            Some(q) => tuple(vec![symbol(&q.repr()), boolean(q.linear)]),
            None => none(),
        },
        // (Tuple(field), Tuple(variables))
        "first_integrals" => optional(pde_first_order::first_integrals(a[1].args(), a[2].args(), None)?),
        // (Tuple(field), Tuple(variables), stop_after)
        "some_first_integrals" => tuple(pde_first_order::some_first_integrals(
            a[1].args(),
            a[2].args(),
            None,
            small(&a[3])?,
        )?),
        // (Tuple(field), Tuple(variables), degree); the one of ode_systems has the plain name
        "pde_polynomial_first_integrals" => tuple(pde_first_order::polynomial_first_integrals(
            a[1].args(),
            a[2].args(),
            small(&a[3])?,
            None,
        )?),
        "pdsolve_constant" => tuple(pde_constant::pdsolve_constant(&a[1], &a[2])?),
        // (symbol, Tuple(xi)): Tuple(Tuple(Tuple(a), c, multiplicity), ...)
        "linear_factors" => match pde_constant::linear_factors(&a[1], a[2].args())? {
            Some(factors) => tuple(
                factors
                    .into_iter()
                    .map(|f| tuple(vec![tuple(f.a), f.c, Basic::int(f.multiplicity as i64)]))
                    .collect(),
            ),
            None => none(),
        },
        "exponential_solutions" => tuple(pde_constant::exponential_solutions(&a[1], &a[2])?),
        "pde_particular_solution" => pde_constant::particular_solution(&a[1], &a[2])?.unwrap_or_else(none),
        // Tuple(discriminant, Tuple(Tuple(kind, condition), ...), kind)
        "classify_pde" => {
            let found = pde_second_order::classify_pde(&a[1], &a[2])?;
            let kind: Basic = found.kind().map_or_else(none, symbol);
            let regions: Vec<Basic> = found
                .regions
                .into_iter()
                .map(|(k, c)| tuple(vec![symbol(k), c]))
                .collect();
            tuple(vec![found.discriminant.unwrap_or_else(none), tuple(regions), kind])
        }
        // (equation, u, kind | NONE): Tuple(kind, xi, eta, equation, inverted)
        "canonical_form" => {
            let kind: Option<String> = a.get(3).map(Basic::to_string).filter(|k| k != "NONE");
            let form = pde_second_order::canonical_form(&a[1], &a[2], kind.as_deref(), ("xi", "eta"))?;
            tuple(vec![
                symbol(&form.kind),
                form.xi,
                form.eta,
                form.equation,
                boolean(form.inverted),
            ])
        }
        "pdsolve_second_order" => tuple(pde_second_order::pdsolve_second_order(&a[1], &a[2])?),
        // (equation, u, product | sum): Tuple(ansatz, functions, constants, equations)
        "separate_variables" => {
            let kind = SeparationKind::from_name(&a[3].to_string())?;
            match pde_separation::separate_variables(&a[1], &a[2], kind)? {
                Some(s) => tuple(vec![
                    s.ansatz,
                    tuple(s.functions),
                    tuple(s.constants),
                    tuple(s.equations),
                ]),
                None => none(),
            }
        }
        "product_solutions" => tuple(pde_separation::product_solutions(&a[1], &a[2])?),
        // (equation, u, relation)
        "check_implicit" => boolean(pde_common::check_implicit(&a[1], &a[2], &a[3], None)?),
        // (e, v, injective)
        "isolated_root" => pde_common::isolated_root(&a[1], &a[2], is(a.get(3), "yes"))?.unwrap_or_else(none),
        _ => return Err(PolyError::Value(format!("unknown call {}", name))),
    })
}
