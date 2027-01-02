//! The calls of the bridge on the towers of the Risch algorithm
//! (`logic_call('risch_tower', ...)` and `logic_call('risch_forms', ...)`): the
//! functions of `integrals/risch/` which the comparison tests run on towers given
//! by hand (`DifferentialExtension.manual`).

use sympy_extras_core::core::basic::{Basic, Head};
use sympy_extras_core::core::logic::{false_, true_};
use sympy_extras_core::error::{PolyError, PolyResult};
use sympy_extras_core::integrals::risch::polymatrix::FieldMatrix;
use sympy_extras_core::integrals::risch::risch::{self, DifferentialExtension, Extension, TFunc};
use sympy_extras_core::integrals::risch::tower::{RationalFunction, TowerPoly};
use sympy_extras_core::integrals::risch::{
    algebraic, algebraic_exponential as exponential, algebraic_primitive as primitive, algebraic_solutions, arcs,
    cancellation, constants, error_functions, higher_polylogarithms, hyperbolic, logarithmic_integrals,
    logderivative as ld, mixed_exponential, mixed_primitive, nonlinear, parametric as elementary, polylogarithms, prde,
    radical_tower, ratsols, rde, riccati, specials,
};
use sympy_extras_core::numbers::Rat;
use sympy_extras_core::polys::functionfields::function_field;
use sympy_extras_core::polys::puiseux::rationals;

type R = PolyResult<Basic>;
type Pair = (TowerPoly, TowerPoly);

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

fn small(e: &Basic) -> PolyResult<i64> {
    e.to_string()
        .parse()
        .map_err(|_| PolyError::Type(format!("an integer is expected, got {}", e)))
}

fn polys(v: &[TowerPoly]) -> R {
    Ok(tuple(v.iter().map(TowerPoly::as_expr).collect::<PolyResult<_>>()?))
}

fn pairs(v: &[Pair]) -> R {
    let mut out: Vec<Basic> = Vec::new();
    for (a, d) in v {
        out.push(tuple(vec![a.as_expr()?, d.as_expr()?]));
    }
    Ok(tuple(out))
}

/// `Tuple(rows, columns, Tuple(entries))`.
fn matrix(m: &FieldMatrix) -> R {
    let (rows, cols) = m.shape();
    let entries: Vec<Basic> = m
        .flat()
        .iter()
        .map(RationalFunction::as_expr)
        .collect::<PolyResult<_>>()?;
    Ok(tuple(vec![
        Basic::int(rows as i64),
        Basic::int(cols as i64),
        tuple(entries),
    ]))
}

fn parametric(found: (Vec<TowerPoly>, FieldMatrix)) -> R {
    Ok(tuple(vec![polys(&found.0)?, matrix(&found.1)?]))
}

fn terms(v: &prde::Terms) -> Basic {
    tuple(v.iter().map(|(a, b)| tuple(vec![a.clone(), b.clone()])).collect())
}

fn affine(space: Option<ld::QAffine>) -> Basic {
    let vector = |v: &ld::QVector| tuple(v.iter().map(|q| Basic::from_rational(q.clone())).collect());
    space.map_or_else(none, |s| {
        tuple(vec![vector(&s.point), tuple(s.basis.iter().map(vector).collect())])
    })
}

/// The elements of the field as a tuple of expressions.
fn field(v: &[RationalFunction]) -> R {
    Ok(tuple(
        v.iter().map(RationalFunction::as_expr).collect::<PolyResult<_>>()?,
    ))
}

/// The polynomials of the special primes and the special ones of higher degree.
fn primes_and_others(found: &specials::PrimesAndOthers) -> R {
    let primes: Vec<TowerPoly> = found.0.iter().map(|prime| prime.p.clone()).collect();
    Ok(tuple(vec![polys(&primes)?, polys(&found.1)?]))
}

fn elements(e: &Basic) -> PolyResult<Vec<RationalFunction>> {
    e.args().iter().map(RationalFunction::from_expr).collect()
}

/// `Tuple(Tuple(generators), Tuple(derivations), Tuple(types), Tuple(arguments),
/// Tuple(functions))`, the functions as expressions of the first generator; the type
/// `NONE` and the argument `NONE` stand for Python's `None` (a monomial which is not
/// labeled).
fn tower(e: &Basic) -> PolyResult<DifferentialExtension> {
    let part = |k: usize| e.args()[k].args();
    let gens: &[Basic] = part(0);
    let derivations: Vec<TowerPoly> = part(1)
        .iter()
        .zip(gens)
        .map(|(d, t)| TowerPoly::from_expr(d, t))
        .collect::<PolyResult<_>>()?;
    let mut exts: Vec<Option<Extension>> = Vec::new();
    for name in part(2) {
        exts.push(Some(match name.to_string().as_str() {
            "NONE" => {
                exts.push(None);
                continue;
            }
            "exp" => Extension::Exp,
            "log" => Extension::Log,
            "tan" => Extension::Tan,
            "atan" => Extension::Atan,
            other => return Err(PolyError::Value(format!("unknown extension {}", other))),
        }));
    }
    let extargs: Vec<Option<Basic>> = part(3).iter().map(|e| (*e != none()).then(|| e.clone())).collect();
    let mut de: DifferentialExtension = DifferentialExtension::manual(derivations, exts, extargs, None, None, None);
    if !part(4).is_empty() {
        de.Tfuncs = part(4)
            .iter()
            .map(|f| TFunc {
                var: gens[0].clone(),
                body: f.clone(),
            })
            .collect();
    }
    Ok(de)
}

/// `(name, tower, arguments...)`: the polynomials as expressions in the top
/// generator, the answers as tuples of expressions, `NONE` for Python's `None`.
pub(crate) fn risch_tower(a: &[Basic]) -> R {
    let name: String = a[0].to_string();
    let mut de: DifferentialExtension = tower(&a[1])?;
    let de: &mut DifferentialExtension = &mut de;
    let t: Basic = de.t.clone();
    let a: &[Basic] = &a[2..];
    let p = |k: usize| TowerPoly::from_expr(&a[k], &t);
    let list =
        |k: usize| -> PolyResult<Vec<TowerPoly>> { a[k].args().iter().map(|e| TowerPoly::from_expr(e, &t)).collect() };
    let fractions = |k: usize| -> PolyResult<Vec<Pair>> {
        let mut out: Vec<Pair> = Vec::new();
        for e in a[k].args() {
            out.push((
                TowerPoly::from_expr(&e.args()[0], &t)?,
                TowerPoly::from_expr(&e.args()[1], &t)?,
            ));
        }
        Ok(out)
    };
    let n = |k: usize| small(&a[k]);
    let element = |k: usize| RationalFunction::from_expr(&a[k]);
    let log_derivative = |found: Option<(i64, i64, RationalFunction)>| -> R {
        match found {
            Some((n, m, v)) => Ok(tuple(vec![Basic::int(n), Basic::int(m), v.as_expr()?])),
            None => Ok(none()),
        }
    };
    let radical = |found: Option<(prde::Terms, Basic, i64, Basic)>| {
        found.map_or_else(none, |(v, u, n, c)| tuple(vec![terms(&v), u, Basic::int(n), c]))
    };
    let primes = |found: Vec<specials::SpecialPrime>| -> R {
        polys(&found.into_iter().map(|prime| prime.p).collect::<Vec<_>>())
    };
    Ok(match name.as_str() {
        "cases" => tuple(de.cases.iter().map(|c| symbol(c.name())).collect()),
        "integrate" => {
            let mut de: DifferentialExtension = de.clone();
            de.fa = p(0)?;
            de.fd = p(1)?;
            let f: Basic = de.fa.as_element()?.div(&de.fd.as_element()?)?.as_expr()?;
            let x: Basic = de.x.clone();
            risch::risch_integrate(&f, &x, Some(de), "log", None, "piecewise")?
        }
        // (a, d): (elementary part, the part proved not elementary or 0)
        "integrate_separate" | "integrate_unlabeled" => {
            de.fa = p(0)?;
            de.fd = p(1)?;
            let f: Basic = de.fa.as_element()?.div(&de.fd.as_element()?)?.as_expr()?;
            let (answer, rest) = if name == "integrate_unlabeled" {
                elementary::integrate_unlabeled(&f, de, "piecewise")?
            } else {
                risch::risch_integrate_separate(&f, &de.x, Some(de.clone()), "log", None, "piecewise")?
            };
            tuple(vec![answer, rest])
        }
        "integrate_other_monomial" => {
            let (answer, rest, b) = nonlinear::integrate_other_monomial(&p(0)?, &p(1)?, de, None)?;
            tuple(vec![answer, rest, boolean(b)])
        }
        "has_unlabeled_monomials" => boolean(elementary::has_unlabeled_monomials(de)),
        "elementary_space" => match elementary::elementary_space(&element(0)?, &elements(&a[1])?, de)? {
            Some(space) => tuple(vec![
                field(&space.point)?,
                tuple(space.basis.iter().map(|v| field(v)).collect::<PolyResult<_>>()?),
            ]),
            None => none(),
        },
        "laurent_series" => {
            let (da, dd, h) = risch::laurent_series(&p(0)?, &p(1)?, &p(2)?, n(3)? as usize, de)?;
            tuple(vec![da.as_expr()?, dd.as_expr()?, polys(&h)?])
        }
        "recognize_derivative" => boolean(risch::recognize_derivative(&p(0)?, &p(1)?, de)?),
        "recognize_log_derivative" => boolean(risch::recognize_log_derivative(&p(0)?, &p(1)?, de)?),
        "hypertangent" => {
            let (answer, rest, b) = risch::integrate_hypertangent(&p(0)?, &p(1)?, de)?;
            tuple(vec![answer, rest, boolean(b)])
        }
        "hypertangent_reduced" => {
            let (qa, qd, b) = risch::integrate_hypertangent_reduced(&p(0)?, &p(1)?, de)?;
            tuple(vec![qa.as_expr()?, qd.as_expr()?, boolean(b)])
        }
        "hypertangent_polynomial" => {
            let (q, c) = risch::integrate_hypertangent_polynomial(&p(0)?, de)?;
            tuple(vec![q.as_expr()?, c.as_expr()?])
        }
        // (z, Tuple(Tuple(s in z, S in t)...))
        "residue_derivation" | "residue_derivation_element" => {
            let mut h: Vec<Pair> = Vec::new();
            for e in a[1].args() {
                h.push((
                    TowerPoly::from_expr(&e.args()[0], &a[0])?,
                    TowerPoly::from_expr(&e.args()[1], &t)?,
                ));
            }
            if name == "residue_derivation" {
                risch::residue_reduce_derivation(&h, de, &a[0])?
            } else {
                risch::residue_derivation_element(&h, de, &a[0])?.as_expr()?
            }
        }
        "special_denom" => {
            let (a, b, c, h) = rde::special_denom(&p(0)?, &p(1)?, &p(2)?, &p(3)?, &p(4)?, de, None)?;
            polys(&[a, b, c, h])?
        }
        "bound_degree" => Basic::int(rde::bound_degree(&p(0)?, &p(1)?, &list(2)?, de, None)?),
        "risch_de" => {
            let (a, d) = rde::risch_de(&p(0)?, &p(1)?, &p(2)?, &p(3)?, de)?;
            polys(&[a, d])?
        }
        "normal_denom" => {
            let (a, (ba, bd), (ca, cd), h) = rde::normal_denom(&p(0)?, &p(1)?, &p(2)?, &p(3)?, de)?;
            polys(&[a, ba, bd, ca, cd, h])?
        }
        "weak_normalizer" => {
            let (q, (n, d)) = rde::weak_normalizer(&p(0)?, &p(1)?, de)?;
            polys(&[q, n, d])?
        }
        // (b, c, n) -> Tuple(q), Tuple(q, b, c) or Tuple(q, m, c)
        "no_cancel_b_small" => match rde::no_cancel_b_small(&p(0)?, &p(1)?, n(2)?, de)? {
            rde::NoCancel::Done(q) => polys(&[q])?,
            rde::NoCancel::Small(q, b, c) => polys(&[q, b, c])?,
            rde::NoCancel::Equal(q, m, c) => tuple(vec![q.as_expr()?, Basic::int(m), c.as_expr()?]),
        },
        "solve_poly_rde" => rde::solve_poly_rde(&p(0)?, &p(1)?, n(2)?, de)?.as_expr()?,
        "cancel_tan" => rde::cancel_tan(&p(0)?, &p(1)?, n(2)?, de)?.as_expr()?,
        "cancel_tan_projected" => cancellation::cancel_tan_projected(&p(0)?, &p(1)?, n(2)?, de)?.as_expr()?,
        "cancel_linear" => cancellation::cancel_linear(&p(0)?, &p(1)?, n(2)?, de)?.as_expr()?,
        "cancel_special" => cancellation::cancel_special(&p(0)?, &p(1)?, n(2)?, de, &element(3)?)?.as_expr()?,
        "linear_cancel_bound" => Basic::int(cancellation::linear_cancel_bound(&p(0)?, &p(1)?, de)?),
        "linear_bound_degree" => Basic::int(specials::linear_bound_degree(&p(0)?, &p(1)?, n(2)?, de)?),
        "special_points" => {
            let given: Vec<TowerPoly> = list(0)?;
            let given: Vec<&TowerPoly> = given.iter().collect();
            let mut out: Vec<Basic> = Vec::new();
            for (alpha, g) in cancellation::special_points(de, &given)? {
                out.push(tuple(vec![alpha.as_expr()?, g.unwrap_or_else(none)]));
            }
            tuple(out)
        }
        "constant_roots" => {
            let given: Vec<TowerPoly> = list(0)?;
            let given: Vec<&TowerPoly> = given.iter().collect();
            let found: Vec<RationalFunction> = cancellation::constant_roots(de, &given)?;
            tuple(found.iter().map(RationalFunction::as_expr).collect::<PolyResult<_>>()?)
        }
        "linear_special_point" => match specials::linear_special_point(de)? {
            Some(alpha) => alpha.as_expr()?,
            None => none(),
        },
        "degree_one_special_primes" => {
            let given: Vec<TowerPoly> = list(0)?;
            let given: Vec<&TowerPoly> = given.iter().collect();
            primes(specials::degree_one_special_primes(de, &given)?)?
        }
        "constant_coefficient_specials" => match specials::constant_coefficient_specials(de)? {
            Some(found) => primes_and_others(&found)?,
            None => none(),
        },
        "special_primes_and_others" => {
            let given: Vec<TowerPoly> = list(0)?;
            let given: Vec<&TowerPoly> = given.iter().collect();
            primes_and_others(&specials::special_primes_and_others(de, &given)?)?
        }
        "riccati_normal_form" => specials::riccati_normal_form(de)?.as_expr()?,
        "other_cancellation_order" => {
            specials::other_cancellation_order(&p(0)?, &p(1)?, de)?.map_or_else(none, Basic::int)
        }
        "riccati_special_primes" => primes(specials::riccati_special_primes(de)?)?,
        // (Tuple(points), the quadratic special polynomial or NONE)
        "riccati_specials" => {
            let found = riccati::riccati_specials(de)?;
            let quadratic: Basic = found.quadratic.map_or_else(|| Ok(none()), |q| q.as_expr())?;
            tuple(vec![field(&found.points)?, quadratic])
        }
        "quadratic_cancellation_order" => {
            riccati::quadratic_cancellation_order(&p(0)?, &p(1)?, de)?.map_or_else(none, Basic::int)
        }
        // Tuple(Tuple(mu, Tuple(coefficients of the factor), trace)...) or NONE
        "branch_traces" => algebraic_solutions::branch_traces(de)?.map_or_else(none, |traces| {
            tuple(
                traces
                    .into_iter()
                    .map(|(mu, q, trace)| {
                        tuple(vec![
                            Basic::from_rational(mu),
                            tuple(q.into_iter().map(Basic::from_rational).collect()),
                            Basic::from_rational(trace),
                        ])
                    })
                    .collect(),
            )
        }),
        "no_algebraic_solution_orbits" => boolean(specials::no_algebraic_solution_orbits(de)?),
        // (the index of a monomial of the tower)
        "is_liouvillian_level" => boolean(specials::is_liouvillian_level(de, n(0)? as usize)?),
        "no_algebraic_solutions" => boolean(algebraic_solutions::no_algebraic_solutions(de)?),
        "prde_special_denom" => {
            let (a, b, g, h) = prde::prde_special_denom(&p(0)?, &p(1)?, &p(2)?, &fractions(3)?, de, None)?;
            tuple(vec![a.as_expr()?, b.as_expr()?, pairs(&g)?, h.as_expr()?])
        }
        "param_risch_de" => {
            let (h, m) = prde::param_risch_de(&p(0)?, &p(1)?, &fractions(2)?, de)?;
            tuple(vec![pairs(&h)?, matrix(&m)?])
        }
        "limited_integrate_reduce" => {
            let (a, b, h, n, g, v) = prde::limited_integrate_reduce(&p(0)?, &p(1)?, &fractions(2)?, de)?;
            tuple(vec![polys(&[a, b, h])?, Basic::int(n), pairs(&[g])?, pairs(&v)?])
        }
        "param_poly_risch_de" => parametric(prde::param_poly_risch_de(&p(0)?, &p(1)?, &list(2)?, n(3)?, de)?)?,
        "prde_cancel_tan" => parametric(prde::prde_cancel_tan(&p(0)?, &list(1)?, n(2)?, de)?)?,
        "prde_cancel_liouvillian" => parametric(prde::prde_cancel_liouvillian(&p(0)?, &list(1)?, n(2)?, de)?)?,
        "prde_cancel_tan_projected" => {
            parametric(cancellation::prde_cancel_tan_projected(&p(0)?, &list(1)?, n(2)?, de)?)?
        }
        "prde_cancel_ode" => parametric(cancellation::prde_cancel_ode(&p(0)?, &list(1)?, n(2)?, de)?)?,
        "prde_cancel_nonlinear" => parametric(cancellation::prde_cancel_nonlinear(&p(0)?, &list(1)?, n(2)?, de)?)?,
        "cancel_nonlinear" => cancellation::cancel_nonlinear(&p(0)?, &p(1)?, n(2)?, de)?.as_expr()?,
        "prde_cancel_special" => parametric(cancellation::prde_cancel_special(
            &p(0)?,
            &list(1)?,
            n(2)?,
            de,
            &element(3)?,
        )?)?,
        "is_deriv_k" => {
            prde::is_deriv_k(&p(0)?, &p(1)?, de)?.map_or_else(none, |(v, u, c)| tuple(vec![terms(&v), u, c]))
        }
        "is_deriv_k_atan" => {
            prde::is_deriv_k_atan(&p(0)?, &p(1)?, de)?.map_or_else(none, |(v, u)| tuple(vec![terms(&v), u]))
        }
        "is_log_deriv_k_t_radical" => radical(prde::is_log_deriv_k_t_radical(&p(0)?, &p(1)?, de)?),
        "is_log_deriv_k_t_radical_tan" => radical(prde::is_log_deriv_k_t_radical_tan(&p(0)?, &p(1)?, de)?),
        // ((tan(theta_i), r_i)..., constant)
        "tangent_terms" => match prde::tangent_terms(&p(0)?, &p(1)?, de)? {
            Some((found, constant)) => tuple(vec![
                tuple(
                    found
                        .into_iter()
                        .map(|(value, r)| tuple(vec![value, Basic::from_rational(r)]))
                        .collect(),
                ),
                constant,
            ]),
            None => none(),
        },
        "exp_radical_tangents" => tuple(
            prde::exp_radical_tangents(&p(0)?, &p(1)?, de)?
                .into_iter()
                .map(|(i, m)| tuple(vec![Basic::int(i as i64), Basic::from_rational(m.into())]))
                .collect(),
        ),
        "is_log_deriv_k_t_radical_in_field" => {
            match prde::is_log_deriv_k_t_radical_in_field(&p(0)?, &p(1)?, de, None)? {
                Some((n, u)) => tuple(vec![Basic::int(n), u.as_expr()?]),
                None => none(),
            }
        }
        "parametric_log_deriv" => log_derivative(prde::parametric_log_deriv(&p(0)?, &p(1)?, &p(2)?, &p(3)?, de)?)?,
        "parametric_log_deriv_structure" => log_derivative(prde::parametric_log_deriv_structure(
            &p(0)?,
            &p(1)?,
            &p(2)?,
            &p(3)?,
            de,
        )?)?,
        "parametric_log_deriv_complete" => {
            log_derivative(ld::parametric_log_deriv_complete(&p(0)?, &p(1)?, &p(2)?, &p(3)?, de)?)?
        }
        "log_derivative_space" => affine(ld::log_derivative_space(&element(0)?, &elements(&a[1])?, de, None)?),
        // (f, Tuple(ws)): (f, Tuple(ws), Tuple(derivations)) in their normal form
        "normal_tower" => {
            let (f, ws, copy) = ld::normal_tower(&element(0)?, &elements(&a[1])?, de)?;
            tuple(vec![f.as_expr()?, field(&ws)?, polys(&copy.as_ref().unwrap_or(de).D)?])
        }
        // (Tuple(rows), right hand sides, number of unknowns)
        "rational_constant_solutions" => {
            let rows: Vec<Vec<RationalFunction>> = a[0].args().iter().map(elements).collect::<PolyResult<_>>()?;
            affine(ld::rational_constant_solutions(
                &rows,
                &elements(&a[1])?,
                n(2)? as usize,
                de,
            )?)
        }
        "irreducible_factors" => {
            let mut out: Vec<Basic> = Vec::new();
            for (q, k) in ld::irreducible_factors(&p(0)?, de, a[1].args())? {
                out.push(tuple(vec![q.as_expr()?, Basic::int(k as i64)]));
            }
            tuple(out)
        }
        other => return Err(PolyError::Value(format!("unknown function {}", other))),
    })
}

/// The class of a symbol with `s**index == power`.
fn radical_class(index: &Basic, power: &Basic) -> PolyResult<primitive::RadicalClass> {
    let Some(q) = power.as_rational() else {
        return Err(PolyError::Type(format!("a rational number is expected, got {}", power)));
    };
    Ok(primitive::RadicalClass::new(
        "s",
        power.clone(),
        small(index)?,
        q.clone(),
    ))
}

/// `(ans, i)` as a tuple, `NONE` when the integral is not decided.
fn integral(found: Option<(Basic, Basic)>) -> Basic {
    found.map_or_else(none, |(a, i)| tuple(vec![a, i]))
}

/// `Tuple(antiderivative, verdict, reason)`.
fn decision(antiderivative: Option<Basic>, verdict: Basic, reason: &str) -> Basic {
    tuple(vec![antiderivative.unwrap_or_else(none), verdict, symbol(reason)])
}

/// The functions without a tower: `(hyperbolic_exp_form, e)`; `(exp_to_hyperbolic,
/// expr, Tuple(args), x, antiderivative)`; `(radicands, f, x)`; `(extension, f, x,
/// rewrite_complex)` -> `Tuple(derivations, types, functions of x, back
/// substitutions, hyperbolic arguments)`; `(field_factors, e)`. The integrators over
/// radicals: `(radical_tower, f, x, handle_first, rewrite_complex, conds)`,
/// `(algebraic, f, x)`, `(parameter_cases, f, x, generic, Tuple(parts), conds)`, `(by_conic, f, x)`, `(primitive_over_curve, f, x)`,
/// `(algebraic_exponential, f, x, stage)`, `(mixed_radicals, f, x)`, `(exponential_of_radical,
/// f, x)`, `(risch_integrate_partial, f, x)` -> `Tuple(ans, i)`;
/// `(mixed_exponential_antiderivative, f, x)`; `(independent_error_functions, f, x)`; `(third_kind_part, g, x)`,
/// `(limited_integrate, g, Tuple(etas), x)` -> `Tuple(b, Tuple(c))`, `(radical_degree,
/// Tuple(exprs), x)`, `(whole_third_kind_part, g, x)`, `(rewrite_radical, e, base, symbol, q)`,
/// `(radical_coordinates, Tuple(exprs), x)` -> the pairs `Tuple(Tuple(numerator),
/// Tuple(denominator))` of every expression, `(isotypic_components, g, x)` ->
/// `Tuple(Tuple(c, monomial, cyclic, base, index)...)`, `(radical_classes, Tuple(etas), g, x)`
/// -> `Tuple(g, Tuple(Tuple(symbol, value, index, power)...))`, `(independent_radicals,
/// Tuple(Tuple(index, power)...))`, `(radical_values, index, power)` -> for every root the
/// `Tuple(a, b, c, coefficient)` of its monomials, and `(curve_rde, F, x, y, v, a)`: `b' + v' b = a` on the curve `F = 0`.
/// `(rational_solutions,
/// Tuple(Tuple(Tuple(operator), Tuple(right hand sides))...), m, x)`; `(apply_operator,
/// Tuple(operator), y, x)`; `(normalize_constants, Tuple(elements), Tuple(tower))`;
/// `(independence_obstacle, Tuple(Tuple(Tuple(constant, exponent)...)...))` and
/// `(generic_obstacle, Tuple(functions))` -> whether there is an obstacle;
/// `(rational_equations, Tuple(row), rhs)`; `(kovacic_excludes_degree_two, r, x)`;
/// `(rational_riccati_solutions, r, x)` and `(symmetric_square_solutions, r, x)`;
/// `(constant_relations, Tuple(exprs), Tuple(elements), Tuple(tower))` -> the pairs of the
/// rule sorted as strings; `(constant_value, e)`; `(check_under_schanuel, f, x, used,
/// elementary, nonelementary)` -> true when the answer passes the check (`used`: whether
/// the conjecture was used); `(erf_integral, f, x)`, `(li_integrate, f, x)` and
/// `(dilog_integrate, f, x)` -> `Tuple(antiderivative, verdict, reason)`, the reason as a
/// symbol; `(polylog_integrate, f, x)` -> `Tuple(antiderivative, weight, dilogarithmic,
/// reason)`, `(higher_polylog_integrate, f, x)` -> `Tuple(antiderivative, weight, reason)`,
/// `(polylog_real_forms, F)`, `(mixed_arcs, f, x)` -> `Tuple(ans, i)`, `(primitive_by_parts, f,
/// x, Tuple(assumptions))`; `(square_completions, B, Tuple(variables))` -> `Tuple(Tuple(Tuple(c, k,
/// w)...), complete)`.
#[allow(clippy::mutable_key_type)]
pub(crate) fn risch_forms(a: &[Basic]) -> R {
    Ok(match a[0].to_string().as_str() {
        "hyperbolic_exp_form" => hyperbolic::hyperbolic_exp_form(&a[1])?,
        "exp_to_hyperbolic" => hyperbolic::exp_to_hyperbolic(&a[1], a[2].args(), &a[3], a[4] == true_())?,
        "radicands" => tuple(algebraic::radicands(&a[1], &a[2])),
        "field_factors" => {
            let (c, factors) = ld::field_factors(&a[1])?;
            tuple(vec![
                c,
                tuple(factors.into_iter().map(|(q, k)| tuple(vec![q, k])).collect()),
            ])
        }
        "rational_solutions" => {
            let equations: Vec<ratsols::OperatorEquation> = a[1]
                .args()
                .iter()
                .map(|e| Ok((elements(&e.args()[0])?, elements(&e.args()[1])?)))
                .collect::<PolyResult<_>>()?;
            let mut out: Vec<Basic> = Vec::new();
            for (c, y) in ratsols::rational_solutions(&equations, small(&a[2])? as usize, &a[3], ratsols::MAX_DEGREE)? {
                out.push(tuple(vec![field(&c)?, y.as_expr()?]));
            }
            tuple(out)
        }
        "apply_operator" => {
            ratsols::apply_operator(&elements(&a[1])?, &RationalFunction::from_expr(&a[2])?, &a[3])?.as_expr()?
        }
        "normalize_constants" => field(&constants::normalize_constants(&elements(&a[1])?, a[2].args())?)?,
        "independence_obstacle" => {
            let mut monomials: Vec<constants::MonomialKey> = Vec::new();
            for monomial in a[1].args() {
                let mut key: constants::MonomialKey = constants::MonomialKey::new();
                for factor in monomial.args() {
                    key.insert((factor.args()[0].clone(), small(&factor.args()[1])? as u32));
                }
                monomials.push(key);
            }
            boolean(constants::independence_obstacle(&monomials)?.is_some())
        }
        "generic_obstacle" => boolean(constants::generic_obstacle(a[1].args())?.is_some()),
        "rational_equations" => {
            let mut out: Vec<Basic> = Vec::new();
            for (row, rhs) in constants::rational_equations(&elements(&a[1])?, &RationalFunction::from_expr(&a[2])?)? {
                out.push(tuple(vec![
                    tuple(row.into_iter().map(Basic::from_rational).collect()),
                    Basic::from_rational(rhs),
                ]));
            }
            tuple(out)
        }
        "rational_riccati_solutions" => field(&riccati::rational_riccati_solutions(
            &RationalFunction::from_expr(&a[1])?,
            &a[2],
        )?)?,
        "symmetric_square_solutions" => field(&riccati::symmetric_square_solutions(
            &RationalFunction::from_expr(&a[1])?,
            &a[2],
        )?)?,
        "constant_relations" => {
            let mut rule: Vec<Basic> = constants::constant_relations(a[1].args(), &elements(&a[2])?, a[3].args())?
                .into_iter()
                .map(|(g, value)| tuple(vec![g, value]))
                .collect();
            rule.sort_by_cached_key(|pair| pair.to_string());
            tuple(rule)
        }
        "constant_value" => constants::constant_value(&a[1])?,
        "check_under_schanuel" => {
            let before: Option<u64> = if a[3] == true_() {
                None
            } else {
                Some(constants::schanuel_uses())
            };
            constants::check_under_schanuel(&a[1], &a[2], before, &a[4], &a[5])?;
            true_()
        }
        "kovacic_excludes_degree_two" => boolean(specials::kovacic_excludes_degree_two(
            &RationalFunction::from_expr(&a[1])?,
            &a[2],
        )?),
        "extension" => {
            let de = DifferentialExtension::new(&a[1], &a[2], "log", true, rewrite_complex(&a[3]))?;
            let exts: Vec<Basic> = de.exts.iter().flatten().map(|e| symbol(e.name())).collect();
            let functions: Vec<Basic> = de.Tfuncs.iter().map(|f| f.apply(&de.x)).collect::<PolyResult<_>>()?;
            let backsubs: Vec<Basic> = de
                .backsubs
                .iter()
                .map(|(u, v)| tuple(vec![u.clone(), v.clone()]))
                .collect();
            tuple(vec![
                polys(&de.D)?,
                tuple(exts),
                tuple(functions),
                tuple(backsubs),
                tuple(de.hyperbolic_args),
            ])
        }
        // (power_branches, f, x): the branch constants log(a**b) - b*log(a) of the tower
        "power_branches" => tuple(DifferentialExtension::new(&a[1], &a[2], "log", true, None)?.power_branches),
        "radical_tower" => integral(radical_tower::integrate_radical_tower(
            &a[1],
            &a[2],
            &a[3].to_string(),
            rewrite_complex(&a[4]),
            &a[5].to_string(),
        )?),
        "algebraic" => integral(algebraic::integrate_algebraic(&a[1], &a[2], "log", None, "piecewise")?),
        "parameter_cases" => {
            algebraic::parameter_cases(&a[1], &a[2], &a[3], a[4].args(), "log", None, &a[5].to_string())?
        }
        "by_conic" => integral(Some(arcs::integrate_by_conic(&a[1], &a[2], "log", None, "piecewise")?)),
        "primitive_over_curve" => integral(primitive::integrate_primitive_over_curve(
            &a[1],
            &a[2],
            "log",
            "piecewise",
        )?),
        "algebraic_exponential" => {
            let stage: exponential::Stage = match a[3].to_string().as_str() {
                "first" => exponential::Stage::First,
                "last" => exponential::Stage::Last,
                "any" => exponential::Stage::Any,
                other => return Err(PolyError::Value(format!("unknown stage {}", other))),
            };
            integral(exponential::integrate_algebraic_exponential(&a[1], &a[2], stage)?)
        }
        "mixed_radicals" => integral(mixed_exponential::integrate_mixed_radicals(
            &a[1],
            &a[2],
            "log",
            None,
            "piecewise",
        )?),
        "exponential_of_radical" => integral(mixed_exponential::integrate_exponential_of_radical(&a[1], &a[2])?),
        "mixed_exponential_antiderivative" => {
            mixed_exponential::mixed_exponential_antiderivative(&a[1], &a[2])?.unwrap_or_else(none)
        }
        "risch_integrate_partial" => integral(risch::risch_integrate_partial(&a[1], &a[2])?),
        // whether the error functions of the integrand are proved independent (NONE: no tower)
        "independent_error_functions" => {
            error_functions::independent_error_functions(&a[1], &a[2])?.map_or_else(none, boolean)
        }
        "third_kind_part" => integral(primitive::third_kind_part(&a[1], &a[2])?),
        "limited_integrate" => match primitive::limited_integrate_on_curve(&a[1], a[2].args(), &a[3])? {
            Some((b, constants)) => tuple(vec![b, tuple(constants)]),
            None => none(),
        },
        "radical_degree" => primitive::radical_degree(a[1].args(), &a[2])?.map_or_else(none, Basic::int),
        "whole_third_kind_part" => integral(primitive::whole_third_kind_part(&a[1], &a[2])?),
        "rewrite_radical" => {
            primitive::rewrite_radical(&a[1], &a[2], &a[3], small(&a[4])? as u32)?.unwrap_or_else(none)
        }
        "radical_coordinates" => {
            let rationals = |v: &[Rat]| tuple(v.iter().cloned().map(Basic::from_rational).collect());
            let mut out: Vec<Basic> = Vec::new();
            for coordinates in primitive::coordinates(a[1].args(), &a[2])? {
                let pairs = coordinates.iter().map(|(n, d)| tuple(vec![rationals(n), rationals(d)]));
                out.push(tuple(pairs.collect()));
            }
            tuple(out)
        }
        "isotypic_components" => match primitive::isotypic_components(&a[1], &a[2])? {
            Some(components) => tuple(
                components
                    .into_iter()
                    .map(|c| tuple(vec![c.c, c.monomial, c.cyclic, c.base, Basic::int(i64::from(c.index))]))
                    .collect(),
            ),
            None => none(),
        },
        "radical_classes" => {
            let (g, classes) = primitive::radical_classes(a[1].args(), &a[2], &a[3])?;
            let shown = classes.into_iter().map(|c| {
                tuple(vec![
                    c.symbol,
                    c.value,
                    Basic::int(c.index),
                    Basic::from_rational(c.power),
                ])
            });
            tuple(vec![g, tuple(shown.collect())])
        }
        "independent_radicals" => {
            let classes: Vec<primitive::RadicalClass> = a[1]
                .args()
                .iter()
                .map(|c| radical_class(&c.args()[0], &c.args()[1]))
                .collect::<PolyResult<_>>()?;
            boolean(primitive::independent(&classes)?)
        }
        "radical_values" => match primitive::values(&radical_class(&a[1], &a[2])?)? {
            Some(values) => {
                let shown = |value: primitive::Cyclotomic| {
                    let terms = value.into_iter().map(|(m, c)| {
                        let mut term: Vec<Basic> = m.iter().map(|k| Basic::int(*k)).collect();
                        term.push(Basic::from_rational(c));
                        tuple(term)
                    });
                    tuple(terms.collect())
                };
                tuple(values.into_iter().map(shown).collect())
            }
            None => none(),
        },
        "erf_integral" => {
            let found = error_functions::erf_integral(&a[1], &a[2])?;
            decision(
                found.antiderivative,
                found.verdict.map_or_else(none, boolean),
                &found.reason,
            )
        }
        "li_integrate" => {
            let found = logarithmic_integrals::li_integrate(&a[1], &a[2])?;
            decision(found.antiderivative, symbol(found.verdict.name()), &found.reason)
        }
        "dilog_integrate" => {
            let found = polylogarithms::dilog_integrate(&a[1], &a[2])?;
            decision(
                found.antiderivative,
                found.expressible.map_or_else(none, boolean),
                &found.reason,
            )
        }
        "polylog_integrate" => {
            let found = polylogarithms::polylog_integrate(&a[1], &a[2])?;
            tuple(vec![
                found.antiderivative.unwrap_or_else(none),
                found.weight.map_or_else(none, Basic::int),
                found.dilogarithmic.map_or_else(none, boolean),
                symbol(&found.reason),
            ])
        }
        "higher_polylog_integrate" => {
            let found = higher_polylogarithms::higher_polylog_integrate(&a[1], &a[2])?;
            decision(
                found.antiderivative,
                found.weight.map_or_else(none, Basic::int),
                &found.reason,
            )
        }
        "polylog_real_forms" => higher_polylogarithms::real_forms(&a[1])?,
        "mixed_arcs" => integral(mixed_primitive::integrate_mixed_arcs(
            &a[1],
            &a[2],
            "log",
            None,
            "piecewise",
        )?),
        "primitive_by_parts" => {
            sympy_extras_core::integrals::primitive_parts::primitive_by_parts(&a[1], &a[2], a[3].args())?
                .unwrap_or_else(none)
        }
        "square_completions" => {
            let (found, complete) =
                error_functions::square_completions(&RationalFunction::from_expr(&a[1])?, a[2].args())?;
            let squares: Vec<Basic> = found
                .into_iter()
                .map(|(c, k, w)| field(&[c, k, w]))
                .collect::<PolyResult<_>>()?;
            tuple(vec![tuple(squares), boolean(complete)])
        }
        "curve_rde" => {
            let field = function_field(&a[1], &a[2], &a[3], rationals())?;
            let basis = field.normal_basis()?;
            let orders: Vec<i64> = field.pole_orders_at_infinity(&basis)?;
            let g = field.derivative(&field.element(&a[4])?)?;
            match exponential::solve_rde_on_curve(&field, &basis, &orders, &g, &field.element(&a[5])?)? {
                Some(b) => field.as_expr(&b)?,
                None => none(),
            }
        }
        other => return Err(PolyError::Value(format!("unknown function {}", other))),
    })
}

/// `True`, `False`, or anything else for Python's `None`.
pub(crate) fn rewrite_complex(e: &Basic) -> Option<bool> {
    if *e == true_() {
        Some(true)
    } else if *e == false_() {
        Some(false)
    } else {
        None
    }
}
