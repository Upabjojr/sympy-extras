//! The call `diophantine` of `logic_call`: the integer equations and the
//! quadratic forms (`ntheory.quadratic_forms`, `ntheory.residue_ntheory`,
//! `solvers.diophantine`, `solvers.diophantine_quadratic`,
//! `solvers.diophantine_curves`, `solvers.diophantine_exponential`,
//! `solvers.thue_equation`).
//!
//! The first argument is a symbol with the name of the function, `None` is
//! the symbol `NONE`, a truth value the integer 0 or 1, sets and lists are
//! `Tuple`s.

use pyo3::prelude::*;

use sympy_extras_core::core::basic::{Basic, Head};
use sympy_extras_core::error::PolyResult;
use sympy_extras_core::ntheory::quadratic_forms as qf;
use sympy_extras_core::ntheory::{factor_, primetest, residue_ntheory};
use sympy_extras_core::numbers::{denom, numer, Int, Rat};
use sympy_extras_core::solvers::diophantine as dio;
use sympy_extras_core::solvers::diophantine_curves as dc;
use sympy_extras_core::solvers::diophantine_exponential as de;
use sympy_extras_core::solvers::diophantine_quadratic as dq;
use sympy_extras_core::solvers::thue_equation as th;

fn invalid(message: &'static str) -> PyErr {
    pyo3::exceptions::PyValueError::new_err(message)
}

fn tuple(v: Vec<Basic>) -> Basic {
    Basic::new(Head::Tuple, v)
}

fn none() -> Basic {
    sympy_extras_core::core::symbol::Symbol::new("NONE", &[]).0
}

fn optional(v: Option<Basic>) -> Basic {
    v.unwrap_or_else(none)
}

fn integer(n: &Int) -> Basic {
    Basic::integer(n.clone())
}

fn small(n: i64) -> Basic {
    Basic::int(n)
}

fn truth(v: bool) -> Basic {
    Basic::int(i64::from(v))
}

fn row(v: &[Int]) -> Basic {
    tuple(v.iter().map(integer).collect())
}

fn rows<'a>(v: impl IntoIterator<Item = &'a Vec<Int>>) -> Basic {
    tuple(v.into_iter().map(|r| row(r)).collect())
}

fn points_of(v: &[Vec<i64>]) -> Basic {
    tuple(v.iter().map(|r| tuple(r.iter().map(|c| small(*c)).collect())).collect())
}

fn pairs<'a>(v: impl IntoIterator<Item = &'a (Int, Int)>) -> Basic {
    tuple(v.into_iter().map(|(x, y)| row(&[x.clone(), y.clone()])).collect())
}

fn expr_pairs(v: Vec<(Basic, Basic)>) -> Basic {
    tuple(v.into_iter().map(|(x, y)| tuple(vec![x, y])).collect())
}

fn solutions(v: dio::Solutions) -> Basic {
    tuple(v.into_iter().map(tuple).collect())
}

fn fraction(v: &Rat) -> PolyResult<Basic> {
    Basic::rational(numer(v), denom(v))
}

fn form(f: &qf::BinaryQuadraticForm) -> Basic {
    row(&[f.a.clone(), f.b.clone(), f.c.clone()])
}

/// The arguments after the name of the function.
struct Arguments<'a>(&'a [Basic]);

impl Arguments<'_> {
    fn at(&self, i: usize) -> PyResult<&Basic> {
        self.0.get(i).ok_or_else(|| invalid("too few arguments"))
    }

    /// An optional argument.
    fn given(&self, i: usize) -> Option<&Basic> {
        self.0.get(i).filter(|b| **b != none())
    }

    fn int(&self, i: usize) -> PyResult<Int> {
        integer_of(self.at(i)?)
    }

    fn small(&self, i: usize) -> PyResult<i64> {
        machine_integer(&self.int(i)?)
    }

    fn size(&self, i: usize) -> PyResult<usize> {
        usize::try_from(self.small(i)?).map_err(|_| invalid("a size"))
    }

    fn flag(&self, i: usize) -> PyResult<bool> {
        match self.given(i) {
            Some(b) => Ok(integer_of(b)? != Int::ZERO),
            None => Ok(false),
        }
    }

    fn limit(&self, i: usize) -> PyResult<Option<usize>> {
        self.given(i).map(|_| self.size(i)).transpose()
    }

    fn ints(&self, i: usize) -> PyResult<Vec<Int>> {
        self.at(i)?.args().iter().map(integer_of).collect()
    }

    fn machine_ints(&self, i: usize) -> PyResult<Vec<i64>> {
        self.ints(i)?.iter().map(machine_integer).collect()
    }

    fn integer_rows(&self, i: usize) -> PyResult<Vec<Vec<Int>>> {
        self.at(i)?
            .args()
            .iter()
            .map(|r| r.args().iter().map(integer_of).collect())
            .collect()
    }

    fn array<const N: usize>(&self, i: usize) -> PyResult<[Int; N]> {
        <[Int; N]>::try_from(self.ints(i)?).map_err(|_| invalid("a tuple of another length"))
    }

    fn form(&self, i: usize) -> PyResult<qf::BinaryQuadraticForm> {
        let [a, b, c] = self.array::<3>(i)?;
        Ok(qf::BinaryQuadraticForm::new(a, b, c))
    }

    fn matrix(&self, i: usize) -> PyResult<Vec<Vec<Rat>>> {
        self.at(i)?
            .args()
            .iter()
            .map(|r| r.args().iter().map(rational_of).collect())
            .collect()
    }

    fn symbols(&self, i: usize) -> Option<Vec<Basic>> {
        self.given(i).map(|b| b.args().to_vec())
    }
}

fn integer_of(b: &Basic) -> PyResult<Int> {
    match b.as_rational() {
        Some(v) if v.is_int() => Ok(v.numerator().clone()),
        _ => Err(invalid("an integer")),
    }
}

fn machine_integer(n: &Int) -> PyResult<i64> {
    i64::try_from(n).map_err(|_| invalid("a machine integer"))
}

fn rational_of(b: &Basic) -> PyResult<Rat> {
    b.as_rational().cloned().ok_or_else(|| invalid("a rational number"))
}

/// The tuples of a generator, all of them.
fn collected(run: impl FnOnce(dio::Visit) -> PolyResult<bool>) -> PolyResult<Basic> {
    let mut found: Vec<Vec<Int>> = Vec::new();
    run(&mut |v: Vec<Int>| {
        found.push(v);
        Ok(true)
    })?;
    Ok(rows(&found))
}

pub(crate) fn call(args: &[Basic]) -> PyResult<Basic> {
    let e = crate::convert::err;
    let name: String = args
        .first()
        .ok_or_else(|| invalid("the name of a function"))?
        .to_string();
    let a = Arguments(&args[1..]);
    if let Some(value) = call_ntheory(&name, &a)? {
        return Ok(value);
    }
    let equation = |i: usize| -> PyResult<dio::DiophantineEquation> {
        dio::DiophantineEquation::new(a.at(i)?, a.symbols(i + 1).as_deref()).map_err(e)
    };
    Ok(match name.as_str() {
        // eq, param, syms, permute
        "diophantine" => {
            solutions(dio::diophantine(a.at(0)?, a.given(1), a.symbols(2).as_deref(), a.flag(3)?).map_err(e)?)
        }
        "diop_solve" => solutions(dio::diop_solve(a.at(0)?, a.given(1)).map_err(e)?),
        // (symbols, ((term, coefficient), ...), type)
        "classify_diop" => {
            let (symbols, coefficients, kind) = dio::classify_diop(a.at(0)?).map_err(e)?;
            tuple(vec![
                tuple(symbols),
                tuple(
                    coefficients
                        .into_iter()
                        .map(|(m, c)| tuple(vec![m, Basic::integer(c)]))
                        .collect(),
                ),
                sympy_extras_core::core::symbol::Symbol::new(kind, &[]).0,
            ])
        }
        "kind" => sympy_extras_core::core::symbol::Symbol::new(equation(0)?.kind.unwrap_or("NONE"), &[]).0,
        "diop_linear" => optional(dio::diop_linear(a.at(0)?, a.given(1)).map_err(e)?.map(tuple)),
        "diop_quadratic" => solutions(dio::diop_quadratic(a.at(0)?, a.given(1)).map_err(e)?),
        "diop_DN" => expr_pairs(dio::diop_DN(&a.int(0)?, &a.int(1)?, a.given(2)).map_err(e)?),
        "diop_bf_DN" => expr_pairs(dio::diop_bf_DN(&a.int(0)?, &a.int(1)?, a.given(2)).map_err(e)?),
        // P_0, Q_0, D, the number of terms
        "PQa" => {
            let terms = dio::PQa::new(&a.int(0)?, &a.int(1)?, &a.int(2)?).take(a.size(3)?);
            let terms: Vec<[Int; 6]> = terms.collect::<PolyResult<_>>().map_err(e)?;
            tuple(terms.iter().map(|t| row(t)).collect())
        }
        "transformation_to_DN" => {
            let (p, q) = dio::transformation_to_DN(a.at(0)?).map_err(e)?;
            tuple(vec![tuple(p.into_iter().map(tuple).collect()), tuple(q)])
        }
        "find_DN" => {
            let (d, n) = dio::find_DN(a.at(0)?).map_err(e)?;
            row(&[d, n])
        }
        "diop_ternary_quadratic" => optional(dio::diop_ternary_quadratic(a.at(0)?).map_err(e)?.map(|s| row(&s))),
        "diop_general_pythagorean" => tuple(dio::diop_general_pythagorean(a.at(0)?, a.given(1)).map_err(e)?),
        // eq, limit
        "diop_general_sum_of_squares" => solutions(dio::diop_general_sum_of_squares(a.at(0)?, a.limit(1)?).map_err(e)?),
        "diop_general_sum_of_even_powers" => {
            solutions(dio::diop_general_sum_of_even_powers(a.at(0)?, a.limit(1)?).map_err(e)?)
        }
        "cornacchia" => pairs(&dio::cornacchia(&a.int(0)?, &a.int(1)?, &a.int(2)?).map_err(e)?),
        "square_factor" => integer(&dio::square_factor(&a.int(0)?)),
        "prime_as_sum_of_two_squares" => optional(
            dio::prime_as_sum_of_two_squares(&a.int(0)?)
                .map_err(e)?
                .map(|(x, y)| row(&[x, y])),
        ),
        "sum_of_three_squares" => optional(dio::sum_of_three_squares(&a.int(0)?).map_err(e)?.map(|s| row(&s))),
        "sum_of_four_squares" => row(&dio::sum_of_four_squares(&a.int(0)?).map_err(e)?),
        // n, k, zeros
        "partition" => {
            let (n, k, zeros) = (a.int(0)?, a.limit(1)?, a.flag(2)?);
            collected(|visit| dio::partition(&n, k, zeros, visit)).map_err(e)?
        }
        // n, p, k, zeros
        "power_representation" => {
            let (n, p, k, zeros) = (a.int(0)?, a.size(1)? as u64, a.size(2)?, a.flag(3)?);
            collected(|visit| dio::power_representation(&n, p, k, zeros, visit)).map_err(e)?
        }
        "sum_of_squares" => {
            let (n, k, zeros) = (a.int(0)?, a.size(1)?, a.flag(2)?);
            collected(|visit| dio::sum_of_squares(&n, k, zeros, visit)).map_err(e)?
        }
        "permute_signs" => rows(&dio::permute_signs(&a.ints(0)?)),
        "signed_permutations" => rows(&dio::signed_permutations(&a.ints(0)?)),
        // the quadrics: eq, syms, ...
        "solve_quadratic" => solutions(dq::solve_quadratic(&equation(0)?, a.at(2)?).map_err(e)?),
        "local_obstruction" => optional(dq::local_obstruction(&equation(0)?).map_err(e)?.as_ref().map(integer)),
        "integer_points" => rows(&dq::integer_points(&equation(0)?, a.small(2)?).map_err(e)?),
        "quadratic_point" => {
            let bound: i64 = if a.given(2).is_some() { a.small(2)? } else { 50 };
            optional(dq::quadratic_point(&equation(0)?, bound).map_err(e)?.map(|p| row(&p)))
        }
        "rational_parametrization" => {
            let point: Vec<Rat> = a.at(2)?.args().iter().map(rational_of).collect::<PyResult<_>>()?;
            tuple(dq::rational_parametrization(&equation(0)?, &point, a.symbols(3).as_deref()).map_err(e)?)
        }
        // the curves
        "mordell" => pairs(&dc::mordell(&a.int(0)?).map_err(e)?),
        // the integer points (s, w) of w**2 = A*s**4 + B*s**2 + C
        "even_quartic_points" => optional(
            dc::even_quartic_points(&a.int(0)?, &a.int(1)?, &a.int(2)?)
                .map_err(e)?
                .as_ref()
                .map(pairs),
        ),
        "superelliptic" => pairs(&dc::superelliptic(a.at(0)?, a.at(1)?, a.size(2)?).map_err(e)?),
        "diop_curve" => solutions(dc::diop_curve(a.at(0)?, a.symbols(1).as_deref(), a.given(2)).map_err(e)?),
        "reduced_cubic_forms" => tuple(
            dc::reduced_cubic_forms(&a.int(0)?, a.flag(1)?)
                .map_err(e)?
                .iter()
                .map(|f| row(f))
                .collect(),
        ),
        "cubic_discriminant" => integer(&dc::cubic_discriminant(&a.array::<4>(0)?)),
        "cubic_hessian" => row(&dc::cubic_hessian(&a.array::<4>(0)?)),
        // the solutions by the walk along the units
        "walked_thue" => pairs(&dc::walked_thue(&a.array::<4>(0)?, &a.int(1)?).map_err(e)?),
        // coefficients, m, bound of the logarithms of the units
        "thue_coefficients" => {
            let mut prepared = th::ThueEquation::new(&a.ints(0)?, &a.int(1)?, 64).map_err(e)?;
            pairs(&prepared.solve().map_err(e)?)
        }
        // the simple roots of a monic polynomial modulo a prime: coefficients, q
        "thue_roots_mod" => {
            let q: u64 = a.size(1)? as u64;
            tuple(
                th::roots_mod(&a.ints(0)?, q)
                    .map_err(e)?
                    .into_iter()
                    .map(|r| integer(&Int::from(r)))
                    .collect(),
            )
        }
        // the ideals of Z[alpha] of a given index (bases in Hermite normal form): coefficients, index
        "thue_ideals" => {
            let order = th::Order::new(&a.ints(0)?, th::PRECISION).map_err(e)?;
            let found = th::ideals_of_index(&order, &a.int(1)?).map_err(e)?;
            optional(found.map(|ideals| tuple(ideals.iter().map(rows).collect())))
        }
        // rows, modulus, n
        "thue_lattice" => rows(&th::lattice(&a.integer_rows(0)?, &a.int(1)?, a.size(2)?).map_err(e)?),
        // the grid of a box of logarithmic vectors: weights, limits (rational numbers)
        "thue_grid" => {
            let limits: Vec<Rat> = a.at(1)?.args().iter().map(rational_of).collect::<PyResult<_>>()?;
            let limits: Vec<f64> = limits.iter().map(|v| v.to_f64().value()).collect();
            points_of(&th::grid_points(&a.machine_ints(0)?, &limits).map_err(e)?)
        }
        // the points reduced modulo units: coefficients, points, units
        "thue_reduced" => {
            let order = th::Order::new(&a.ints(0)?, th::PRECISION).map_err(e)?;
            let points: Vec<Vec<i64>> = a
                .integer_rows(1)?
                .iter()
                .map(|r| r.iter().map(machine_integer).collect())
                .collect::<PyResult<_>>()?;
            points_of(&th::reduced_points(&order, points, &a.integer_rows(2)?).map_err(e)?)
        }
        // the cases of the exponents of two factors: primes, u, the bases of V, its exponents; each case as
        // pairs (unknown, value)
        "coprime_cases" => {
            let in_v: Vec<usize> = a.machine_ints(3)?.into_iter().map(|k| k as usize).collect();
            let cases = de::coprime_cases(&a.ints(0)?, &a.int(1)?, &a.ints(2)?, &in_v);
            tuple(
                cases
                    .iter()
                    .map(|case| {
                        tuple(
                            case.iter()
                                .map(|(k, v)| tuple(vec![small(*k as i64), small(*v)]))
                                .collect(),
                        )
                    })
                    .collect(),
            )
        }
        _ => return Err(invalid("no such function of the Diophantine equations")),
    })
}

/// The functions of `ntheory`.
fn call_ntheory(name: &str, a: &Arguments) -> PyResult<Option<Basic>> {
    let e = crate::convert::err;
    let matrix = |m: &qf::Matrix2| row(m);
    Ok(Some(match name {
        "divisors" => row(&factor_::divisors(&a.int(0)?).map_err(e)?),
        "is_square" => truth(primetest::is_square(&a.int(0)?)),
        "sqrt_mod" => optional(
            residue_ntheory::sqrt_mod(&a.int(0)?, &a.int(1)?)
                .map_err(e)?
                .as_ref()
                .map(integer),
        ),
        "sqrt_mod_all" => row(&residue_ntheory::sqrt_mod_all(&a.int(0)?, &a.int(1)?).map_err(e)?),
        // the forms are given by (a, b, c)
        "form_is_reduced" => truth(a.form(0)?.is_reduced().map_err(e)?),
        "form_reduction" => {
            let (g, m) = a.form(0)?.reduction().map_err(e)?;
            tuple(vec![form(&g), matrix(&m)])
        }
        "form_cycle" => tuple(a.form(0)?.cycle().map_err(e)?.iter().map(form).collect()),
        "form_equivalence" => optional(a.form(0)?.equivalence(&a.form(1)?).map_err(e)?.as_ref().map(matrix)),
        "form_automorphs" => tuple(a.form(0)?.automorphs().map_err(e)?.iter().map(matrix).collect()),
        "form_fundamental_automorph" => matrix(&a.form(0)?.fundamental_automorph().map_err(e)?),
        // form, n -> (points, automorph)
        "form_representations" => {
            let found = a.form(0)?.representations(&a.int(1)?).map_err(e)?;
            tuple(vec![
                pairs(&found.points),
                optional(found.automorph.as_ref().map(matrix)),
            ])
        }
        "form_representations_within" => {
            let found = a.form(0)?.representations(&a.int(1)?).map_err(e)?;
            pairs(&found.within(&a.int(2)?))
        }
        "reduced_forms" => {
            let primitive: bool = a.given(1).is_none() || a.flag(1)?;
            tuple(
                qf::reduced_forms(&a.int(0)?, primitive)
                    .map_err(e)?
                    .iter()
                    .map(form)
                    .collect(),
            )
        }
        "class_number" => small(qf::class_number(&a.int(0)?, a.flag(1)?).map_err(e)? as i64),
        "hurwitz_class_number" => fraction(&qf::hurwitz_class_number(&a.int(0)?).map_err(e)?).map_err(e)?,
        "fundamental_pell4" => {
            let norm: i32 = i32::try_from(a.small(1)?).map_err(|_| invalid("1 or -1"))?;
            let (t, u) = qf::fundamental_pell4(&a.int(0)?, norm).map_err(e)?;
            row(&[t, u])
        }
        "kronecker_symbol" => small(i64::from(qf::kronecker_symbol(&a.int(0)?, &a.int(1)?).map_err(e)?)),
        "squares_r" => integer(&qf::squares_r(a.small(0)?, &a.int(1)?).map_err(e)?),
        "hilbert_symbol" => small(i64::from(
            qf::hilbert_symbol(&a.int(0)?, &a.int(1)?, &a.int(2)?).map_err(e)?,
        )),
        "is_local_square" => truth(qf::is_local_square(&a.int(0)?, &a.int(1)?).map_err(e)?),
        "is_locally_isotropic" => truth(qf::is_locally_isotropic(&a.ints(0)?, &a.int(1)?).map_err(e)?),
        "anisotropic_place" => optional(qf::anisotropic_place(&a.ints(0)?).map_err(e)?.as_ref().map(integer)),
        "is_isotropic" => truth(qf::is_isotropic(&a.ints(0)?).map_err(e)?),
        "rational_diagonalization" => {
            let (d, t) = qf::rational_diagonalization(&a.matrix(0)?);
            let line =
                |v: &Vec<Rat>| -> PolyResult<Basic> { Ok(tuple(v.iter().map(fraction).collect::<PolyResult<_>>()?)) };
            let columns: Vec<Basic> = t.iter().map(line).collect::<PolyResult<_>>().map_err(e)?;
            tuple(vec![line(&d).map_err(e)?, tuple(columns)])
        }
        "form_anisotropic_place" => optional(
            qf::form_anisotropic_place(&a.matrix(0)?)
                .map_err(e)?
                .as_ref()
                .map(integer),
        ),
        "represents_rationally" => optional(
            qf::represents_rationally(&a.matrix(0)?, &rational_of(a.at(1)?)?)
                .map_err(e)?
                .as_ref()
                .map(integer),
        ),
        "pell_fundamental_solutions" => pairs(&qf::pell_fundamental_solutions(&a.int(0)?, &a.int(1)?).map_err(e)?),
        _ => return Ok(None),
    }))
}
