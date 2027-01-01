//! Port of `sympy_extras/solvers/pde_second_order.py`: second order partial
//! differential equations: classification, canonical forms and general
//! solutions in two variables.
//!
//! An equation `A u_xx + B u_xy + C u_yy + Phi(x, y, u, u_x, u_y) = 0` is
//! *hyperbolic* where the discriminant `Delta = B^2 - 4AC` is positive,
//! *parabolic* where it vanishes and *elliptic* where it is negative
//! ([`classify_pde`]; the regions are simplified by the quantifier elimination
//! over the reals, so that `u_xx + x u_yy` is elliptic for `x > 0`, parabolic
//! on `x = 0` and hyperbolic for `x < 0`). In `n` variables with constant
//! coefficients the type is that of the signature of the symmetric matrix of
//! the principal part, counted exactly by Descartes' rule of signs on its
//! characteristic polynomial (whose roots are real).
//!
//! The *canonical form* ([`canonical_form`]) comes from the characteristics,
//! the first integrals `xi, eta` of `A dy^2 - B dx dy + C dx^2 = 0`, that is
//! `dy/dx = (B +- sqrt(Delta))/(2A)`:
//!
//! * hyperbolic: `v_{xi eta} + ... = 0` with the two families;
//! * parabolic: `v_{eta eta} + ... = 0` with the one family `xi` and `eta = x`
//!   (or `y`);
//! * elliptic: `v_{alpha alpha} + v_{beta beta} + ... = 0` with `alpha, beta`
//!   the real and imaginary parts of a complex first integral, for constant
//!   coefficients;
//!
//! computed by the chain rule and written in the new variables when the change
//! of variables is inverted (verified by substitution); otherwise the
//! coefficients stay in `x, y` (`inverted` is false). See Zauderer, *Partial
//! differential equations of applied mathematics*, ch. 3, and
//! Tikhonov-Samarskii, ch. I.
//!
//! *General solutions* ([`pdsolve_second_order`]) of linear hyperbolic
//! equations come from the Laplace invariants of the canonical form
//! `v_{xi eta} + a v_xi + b v_eta + c v = 0`: when `h = a_xi + ab - c`
//! vanishes the operator is `(d_xi + b)(d_eta + a)`, when
//! `k = b_eta + ab - c` vanishes it is `(d_eta + a)(d_xi + b)`, and the
//! equation is integrated twice (Darboux, *Leçons sur la théorie générale des
//! surfaces* II, ch. II; Forsyth, *Theory of differential equations* VI). The
//! integral of an arbitrary function is an arbitrary function only when the
//! factor under it depends on the variable of integration alone: otherwise
//! nothing is returned. A parabolic canonical form without `v_xi` is an
//! ordinary differential equation in `eta` whose constants become arbitrary
//! functions of `xi`. Every general solution is verified by substitution in the
//! given equation.

#![allow(clippy::mutable_key_type)]

use std::sync::Arc;

use crate::core::assumptions::Predicate;
use crate::core::basic::{Basic, Head, RelOp, UndefinedFunction};
use crate::core::expr::is_true;
use crate::core::logic::is_boolean;
use crate::error::{PolyError, PolyResult};
use crate::matrices::dense::ExprMatrix;
use crate::polys::polytools::Poly;
use crate::solvers::names::{constants_in, free_name, names_in};
use crate::solvers::pde_common::{
    add, arbitrary_functions, as_zero, attempt, check_explicit, derivative_node, derivatives_of, diff, diff_counts,
    div, dummy, eq, exp, expand, has_any, int, is_zero_node, lookup, mul, neg, not_implemented, polynomial, pow,
    replaced, settings_timeout, simplified, sqrt, sub, symbol, undefined, value_error, variable_count, JetEquation,
    Rule, R,
};
use crate::solvers::pde_constant::multiplicity;

/// The type of a second order equation (`Classification`).
#[derive(Debug, Clone, PartialEq)]
pub struct Classification {
    /// `B^2 - 4AC` for two variables (`None` in more).
    pub discriminant: Option<Basic>,
    /// The types (`hyperbolic`, `parabolic`, `elliptic`, and in more variables
    /// `ultrahyperbolic` and `degenerate`) with the conditions where the
    /// equation has them; the conditions which cannot hold are left out.
    pub regions: Vec<(&'static str, Basic)>,
}

impl Classification {
    /// (`__repr__`)
    pub fn repr(&self) -> String {
        let shown: Vec<String> = self.regions.iter().map(|(k, c)| format!("{}: {}", k, c)).collect();
        format!("Classification({})", shown.join(", "))
    }

    /// The type when it is the same everywhere, else `None` (`kind`).
    pub fn kind(&self) -> Option<&'static str> {
        match self.regions.as_slice() {
            [(kind, condition)] if matches!(condition.head(), Head::BooleanTrue) => Some(kind),
            _ => None,
        }
    }
}

/// The symmetric matrix of the principal part and the rest of a second order
/// equation (`_SecondOrder`).
struct SecondOrder {
    jet: JetEquation,
    matrix: Vec<Vec<Basic>>,
}

/// The equation as `sum a_ij u_{x_i x_j} + Phi` with `Phi` free of the second
/// derivatives (`None` for another equation) (`_second_order`).
fn second_order(equation: &Basic, u: &Basic) -> PolyResult<Option<SecondOrder>> {
    let jet = JetEquation::new(equation, u)?;
    if jet.order != 2 {
        return Ok(None);
    }
    let n: usize = jet.variables.len();
    let second: Vec<(Vec<u64>, Basic)> = jet
        .jets
        .iter()
        .filter(|(index, _)| index.iter().sum::<u64>() == 2)
        .cloned()
        .collect();
    let symbols: Vec<Basic> = second.iter().map(|(_, s)| s.clone()).collect();
    let mut matrix: Vec<Vec<Basic>> = vec![vec![Basic::zero(); n]; n];
    for (index, s) in &second {
        let c: Basic = diff(&jet.expression, s)?;
        if has_any(&c, &symbols) {
            return Ok(None);
        }
        let positions: Vec<usize> = (0..n).filter(|i| index[*i] > 0).collect();
        match positions.as_slice() {
            [i, j] => {
                let half: Basic = div(&c, &int(2))?;
                matrix[*i][*j] = half.clone();
                matrix[*j][*i] = half;
            }
            _ => {
                let i: usize = positions[0];
                matrix[i][i] = c;
            }
        }
    }
    Ok(Some(SecondOrder { jet, matrix }))
}

/// A condition simplified over the reals (by quantifier elimination when it is
/// polynomial; as it is otherwise) (`_condition`).
fn condition_over_reals(relation: &Basic) -> R {
    let found: Option<Basic> = attempt(settings_timeout(), || {
        let reals: Basic = crate::sets::sets::reals();
        crate::assumptions::refine::simplify(relation, &[], Some(&reals), 1.7, false, true)
    })?;
    Ok(found.filter(is_boolean).unwrap_or_else(|| relation.clone()))
}

/// The discriminant `B^2 - 4AC`, simplified.
fn discriminant(a: &Basic, b: &Basic, c: &Basic) -> R {
    let product: Basic = mul(&[int(4), a.clone(), c.clone()])?;
    simplified(&expand(&sub(&pow(b, &int(2))?, &product)?)?)
}

/// The type of a second order equation, by regions in two variables (the
/// coefficients may depend on the variables; with `u` or its first derivatives
/// in them, the conditions are on the solution), and for constant coefficients
/// in more variables (`classify_pde`).
pub fn classify_pde(equation: &Basic, u: &Basic) -> PolyResult<Classification> {
    let Some(parts) = second_order(equation, u)? else {
        return Err(value_error(
            "a second order equation linear in the second derivatives is expected".to_string(),
        ));
    };
    let m = &parts.matrix;
    if m.len() == 2 {
        let b: Basic = mul(&[int(2), m[0][1].clone()])?;
        let delta: Basic = discriminant(&m[0][0], &b, &m[1][1])?;
        let mut regions: Vec<(&'static str, Basic)> = Vec::new();
        for (kind, op) in [
            ("hyperbolic", RelOp::Gt),
            ("parabolic", RelOp::Eq),
            ("elliptic", RelOp::Lt),
        ] {
            let relation: Basic = crate::core::relational::rel(op, &delta, &Basic::zero());
            let condition: Basic = condition_over_reals(&relation)?;
            if !matches!(condition.head(), Head::BooleanFalse) {
                regions.push((kind, back_boolean(&condition, &parts.jet)?));
            }
        }
        return Ok(Classification {
            discriminant: Some(parts.jet.back(&delta)?),
            regions,
        });
    }
    if m.iter().flatten().any(|e| !e.free_symbols().is_empty()) {
        return Err(not_implemented(
            "the classification in more than two variables needs constant coefficients".to_string(),
        ));
    }
    Ok(Classification {
        discriminant: None,
        regions: vec![(signature_type(m)?, crate::core::logic::true_())],
    })
}

/// A condition with `u` and its derivatives written back (`_back_boolean`).
fn back_boolean(condition: &Basic, jet: &JetEquation) -> R {
    let rule = jet.back_rule().into_iter().collect();
    let result: Basic = crate::core::function::xreplace_evaluated(condition, &rule)?;
    Ok(if is_boolean(&result) { result } else { condition.clone() })
}

/// The type of a constant symmetric matrix from its signature: the numbers of
/// positive, negative and zero eigenvalues by Descartes' rule of signs (exact
/// for a polynomial with real roots only) (`_signature_type`).
fn signature_type(m: &[Vec<Basic>]) -> PolyResult<&'static str> {
    let n: usize = m.len();
    let lam: Basic = dummy("lambda");
    let mut rows: Vec<Vec<Basic>> = m.to_vec();
    for (i, row) in rows.iter_mut().enumerate() {
        row[i] = sub(&row[i], &lam)?;
    }
    let characteristic: Basic = expand(&crate::matrices::linalg::det(&ExprMatrix::from_rows(&rows)?)?)?;
    let mut coefficients: Vec<Basic> = Poly::new(&characteristic, std::slice::from_ref(&lam))?.all_coeffs()?;
    let mut zero: usize = 0;
    while coefficients.last().is_some_and(is_zero_node) {
        coefficients.pop();
        zero += 1;
    }
    let positive: usize = sign_changes(&coefficients)?;
    let count: usize = coefficients.len();
    let mirrored: Vec<Basic> = coefficients
        .iter()
        .enumerate()
        .map(|(i, c)| {
            if (count - 1 - i) % 2 == 1 {
                neg(c)
            } else {
                Ok(c.clone())
            }
        })
        .collect::<PolyResult<_>>()?;
    let negative: usize = sign_changes(&mirrored)?;
    Ok(if zero == 0 {
        if positive == n || negative == n {
            "elliptic"
        } else if positive == 1 || negative == 1 {
            "hyperbolic"
        } else {
            "ultrahyperbolic"
        }
    } else if zero == 1 && (positive == n - 1 || negative == n - 1) {
        "parabolic"
    } else {
        "degenerate"
    })
}

/// The number of sign changes of the coefficients, zeros left out
/// (`_sign_changes`).
fn sign_changes(coefficients: &[Basic]) -> PolyResult<usize> {
    let mut signs: Vec<bool> = Vec::new();
    for c in coefficients.iter().filter(|c| !is_zero_node(c)) {
        if is_true(c, Predicate::positive) {
            signs.push(true);
        } else if is_true(c, Predicate::negative) {
            signs.push(false);
        } else {
            return Err(not_implemented(format!("the sign of {} is not known", c)));
        }
    }
    Ok(signs.windows(2).filter(|w| w[0] != w[1]).count())
}

// ---------------------------------------------------------------------------
// canonical forms

/// A second order equation in two variables in canonical form
/// (`CanonicalForm`).
#[derive(Debug, Clone)]
pub struct CanonicalForm {
    /// `hyperbolic`, `parabolic` or `elliptic`.
    pub kind: String,
    /// The new variables in terms of the old ones.
    pub xi: Basic,
    pub eta: Basic,
    /// The symbols standing for `xi` and `eta`.
    pub variables: (Basic, Basic),
    /// The unknown in the new variables.
    pub v: Basic,
    /// The equation (`= 0`) in `v`, divided by the coefficient of its leading
    /// term (`v_{xi eta}`, `v_{eta eta}`, `v_{xi xi}`).
    pub equation: Basic,
    /// Whether the coefficients are written in the new variables (the change
    /// of variables was inverted); in `x, y` otherwise.
    pub inverted: bool,
}

impl CanonicalForm {
    /// (`__repr__`)
    pub fn repr(&self) -> String {
        format!(
            "CanonicalForm({}, xi={}, eta={}, {})",
            self.kind, self.xi, self.eta, self.equation
        )
    }
}

/// A square root of `delta` (either sign: both are used), the square factors
/// taken out (`_square_root`).
fn square_root(delta: &Basic) -> R {
    let found = attempt(settings_timeout(), || crate::polys::polytools::factor_list(delta, &[]))?;
    let Some((c, factors)) = found else {
        return sqrt(delta);
    };
    let mut outside: Vec<Basic> = Vec::new();
    let mut inside: Vec<Basic> = vec![c];
    for (f, m) in factors {
        let m: usize = multiplicity(&m)?;
        outside.push(pow(&f, &int((m / 2) as i64))?);
        if m % 2 == 1 {
            inside.push(f);
        }
    }
    mul(&[mul(&outside)?, sqrt(&mul(&inside)?)?])
}

/// A first integral of `dy/dx = slope` (`_characteristic`).
fn characteristic(slope: &Basic, x: &Basic, y: &Basic) -> PolyResult<Option<Basic>> {
    let found = crate::solvers::pde_first_order::first_integrals(
        &[Basic::one(), slope.clone()],
        &[x.clone(), y.clone()],
        None,
    )?;
    Ok(found.and_then(|integrals| integrals.into_iter().next()))
}

/// The coefficients `A, B, C` of the second derivatives.
struct Principal {
    a: Basic,
    b: Basic,
    c: Basic,
    delta: Basic,
}

/// The new variables of the canonical form (`_characteristics`).
fn characteristics(p: &Principal, kind: &str, x: &Basic, y: &Basic) -> PolyResult<Option<(Basic, Basic)>> {
    let (a, b, c) = (&p.a, &p.b, &p.c);
    let twice_a: Basic = mul(&[int(2), a.clone()])?;
    if kind == "hyperbolic" {
        if is_zero_node(a) && is_zero_node(c) {
            return Ok(Some((x.clone(), y.clone())));
        }
        let root: Basic = square_root(&p.delta)?;
        let (first, second) = if is_zero_node(a) {
            // A = 0: dx/dy = (B +- B)/(2C): x = const and dx/dy = B/C
            (Some(x.clone()), characteristic(&simplified(&div(b, c)?)?, y, x)?)
        } else {
            let plus: Basic = div(&add(&[b.clone(), root.clone()])?, &twice_a)?;
            let minus: Basic = div(&sub(b, &root)?, &twice_a)?;
            (
                characteristic(&simplified(&plus)?, x, y)?,
                characteristic(&simplified(&minus)?, x, y)?,
            )
        };
        return Ok(first.zip(second));
    }
    if kind == "parabolic" {
        let xi: Option<Basic> = if !is_zero_node(a) {
            characteristic(&simplified(&div(b, &twice_a)?)?, x, y)?
        } else if !is_zero_node(c) {
            characteristic(&simplified(&div(b, &mul(&[int(2), c.clone()])?)?)?, y, x)?
        } else {
            return Ok(None);
        };
        let Some(xi) = xi else {
            return Ok(None);
        };
        let eta: Basic = if is_zero_node(&diff(&xi, y)?) {
            y.clone()
        } else {
            x.clone()
        };
        return Ok(Some((xi, eta)));
    }
    // elliptic, constant coefficients: the real and imaginary parts of a
    // complex linear first integral
    if [a, b, c].iter().any(|e| {
        let free = e.free_symbols();
        free.contains(x) || free.contains(y)
    }) || is_zero_node(a)
    {
        return Ok(None);
    }
    let i: Basic = Basic::imaginary_unit();
    let imaginary: Basic = mul(&[i.clone(), sqrt(&neg(&p.delta)?)?])?;
    let lam: Basic = simplified(&div(&add(&[b.clone(), imaginary])?, &twice_a)?)?;
    let conjugate: Basic = crate::functions::elementary::complexes::conjugate(&lam)?;
    let re: Basic = simplified(&div(&add(&[lam.clone(), conjugate.clone()])?, &int(2))?)?;
    let im: Basic = simplified(&div(&sub(&lam, &conjugate)?, &mul(&[int(2), i])?)?)?;
    Ok(Some((
        expand(&sub(y, &mul(&[re, x.clone()])?)?)?,
        expand(&mul(&[neg(&im)?, x.clone()])?)?,
    )))
}

/// The symbols of `v` and its derivatives by the order in `xi` and `eta`.
struct Jets {
    v: Basic,
    v1: Basic,
    v2: Basic,
    v11: Basic,
    v12: Basic,
    v22: Basic,
}

impl Jets {
    fn new() -> Jets {
        Jets {
            v: dummy("v00"),
            v1: dummy("v10"),
            v2: dummy("v01"),
            v11: dummy("v20"),
            v12: dummy("v11"),
            v22: dummy("v02"),
        }
    }

    fn all(&self) -> Vec<Basic> {
        [&self.v, &self.v1, &self.v2, &self.v11, &self.v12, &self.v22]
            .into_iter()
            .cloned()
            .collect()
    }
}

/// The equation with `u(x, y) = v(xi, eta)`, by the chain rule, in the symbols
/// of `v` and its derivatives (coefficients in `x, y`) (`_transformed`).
fn transformed(jet: &JetEquation, xi: &Basic, eta: &Basic, jets: &Jets) -> R {
    let value = |index: &[u64]| -> R {
        let counts: Vec<(Basic, u64)> = crate::solvers::pde_common::nonzero_counts(&jet.variables, index);
        let first_order = |counts: &[(Basic, u64)]| -> R {
            add(&[
                mul(&[jets.v1.clone(), diff_counts(xi, counts)?])?,
                mul(&[jets.v2.clone(), diff_counts(eta, counts)?])?,
            ])
        };
        match index.iter().sum::<u64>() {
            0 => Ok(jets.v.clone()),
            1 => first_order(&counts),
            _ => {
                // u_{ab} = v11 xi_a xi_b + v12 (xi_a eta_b + xi_b eta_a) +
                // v22 eta_a eta_b + v1 xi_{ab} + v2 eta_{ab}
                let (a, b) = (&counts[0].0, &counts[counts.len() - 1].0);
                let (xi_a, xi_b) = (diff(xi, a)?, diff(xi, b)?);
                let (eta_a, eta_b) = (diff(eta, a)?, diff(eta, b)?);
                let mixed: Basic = add(&[
                    mul(&[xi_a.clone(), eta_b.clone()])?,
                    mul(&[xi_b.clone(), eta_a.clone()])?,
                ])?;
                add(&[
                    mul(&[jets.v11.clone(), xi_a, xi_b])?,
                    mul(&[jets.v12.clone(), mixed])?,
                    mul(&[jets.v22.clone(), eta_a, eta_b])?,
                    first_order(&counts)?,
                ])
            }
        }
    };
    let rule: Rule = jet
        .jets
        .iter()
        .map(|(index, s)| Ok((s.clone(), value(index)?)))
        .collect::<PolyResult<_>>()?;
    expand(&replaced(&jet.expression, &rule)?)
}

/// Whether `e` is linear in `v` (`_linear_in`).
fn linear_in(e: &Basic, v: &Basic) -> PolyResult<bool> {
    let d: Basic = diff(e, v)?;
    Ok(!is_zero_node(&d) && !d.has(v))
}

/// `x, y` in terms of `xi = s, eta = w`, verified (`None` when not found)
/// (`_inverse_search`).
fn inverse_search(
    (xi, eta): (&Basic, &Basic),
    (x, y): (&Basic, &Basic),
    (s, w): (&Basic, &Basic),
) -> PolyResult<Option<Rule>> {
    use crate::solvers::pde_first_order::solve_for;
    let timeout = settings_timeout();
    // (the variable in which xi is linear first: its root is immediate)
    let mut orders: Vec<(&Basic, &Basic)> = vec![(y, x), (x, y)];
    if !linear_in(xi, y)? && linear_in(xi, x)? {
        orders.reverse();
    }
    for (target, other) in orders {
        for first in solve_for(&sub(xi, s)?, target, timeout, true)? {
            if first.has(target) {
                continue;
            }
            let reduced: Basic = simplified(&replaced(eta, &[(target.clone(), first.clone())])?)?;
            for second in solve_for(&sub(&reduced, w)?, other, timeout, true)? {
                if second.has(other) || second.has(target) {
                    continue;
                }
                let value: Basic = replaced(&first, &[(other.clone(), second.clone())])?;
                let values: Rule = vec![(other.clone(), second), (target.clone(), value)];
                if is_zero_node(&simplified(&sub(&replaced(xi, &values)?, s)?)?)
                    && is_zero_node(&simplified(&sub(&replaced(eta, &values)?, w)?)?)
                {
                    return Ok(Some(values));
                }
            }
        }
    }
    Ok(None)
}

/// The type of the equation, or of its open region when the other one is the
/// parabolic set `Delta = 0` (lower dimensional: `Delta` is not identically zero
/// when it has another type somewhere); a `Value` error when it is hyperbolic
/// somewhere and elliptic elsewhere (`_default_kind`).
fn default_kind(classification: &Classification) -> PolyResult<&'static str> {
    let kinds: Vec<&'static str> = classification.regions.iter().map(|(k, _)| *k).collect();
    let open: Vec<&'static str> = kinds.iter().filter(|k| **k != "parabolic").copied().collect();
    match open.as_slice() {
        [kind] => Ok(kind),
        [] if !kinds.is_empty() => Ok("parabolic"),
        _ => Err(value_error(
            "the equation is hyperbolic and elliptic in different regions: give the kind of the region".to_string(),
        )),
    }
}

/// The canonical form of a second order equation in two variables, linear in
/// the second derivatives, of one type (`kind`: for coefficients depending on
/// the variables, the type of the region of interest). By default it is the type
/// of the equation, or of its open region when the other one is the set where it
/// is parabolic (`x^2 u_xx - y^2 u_yy` is hyperbolic off the axes); a `Value`
/// error when it is hyperbolic in one region and elliptic in another (Tricomi's
/// `y u_xx + u_yy`), where the kind must be given (`canonical_form`).
pub fn canonical_form(
    equation: &Basic,
    u: &Basic,
    kind: Option<&str>,
    names: (&str, &str),
) -> PolyResult<CanonicalForm> {
    let Some(parts) = second_order(equation, u)?.filter(|p| p.jet.variables.len() == 2) else {
        return Err(value_error(
            "a second order equation in two variables, linear in the second derivatives, is expected".to_string(),
        ));
    };
    let jet: &JetEquation = &parts.jet;
    let (x, y) = (&jet.variables[0], &jet.variables[1]);
    let a: Basic = parts.matrix[0][0].clone();
    let b: Basic = simplified(&mul(&[int(2), parts.matrix[0][1].clone()])?)?;
    let c: Basic = parts.matrix[1][1].clone();
    let symbols: Vec<Basic> = jet.symbols();
    if [&a, &b, &c].iter().any(|e| has_any(e, &symbols)) {
        return Err(not_implemented(
            "the coefficients of the second derivatives depend on the unknown".to_string(),
        ));
    }
    let delta: Basic = discriminant(&a, &b, &c)?;
    let kind: &str = match kind {
        Some(kind) => kind,
        None => default_kind(&classify_pde(equation, u)?)?,
    };
    if !["hyperbolic", "parabolic", "elliptic"].contains(&kind) {
        return Err(value_error(format!("unknown kind {}", kind)));
    }
    let zero_form: Basic = as_zero(equation)?;
    let Some((xi, eta)) = characteristics(&Principal { a, b, c, delta }, kind, x, y)? else {
        return Err(not_implemented(format!(
            "the characteristics of {} are not integrated",
            zero_form
        )));
    };
    let mut taken = names_in(&[zero_form, u.clone()]);
    let (s_name, w_name) = (free_name(names.0, &taken), free_name(names.1, &taken));
    let (s, w) = (symbol(&s_name), symbol(&w_name));
    taken.insert(s_name);
    taken.insert(w_name);
    let v: Basic = undefined(&free_name("v", &taken)).apply(vec![s.clone(), w.clone()])?;
    let jets = Jets::new();
    let transformed: Basic = transformed(jet, &xi, &eta, &jets)?;
    let leading: &Basic = match kind {
        "hyperbolic" => &jets.v12,
        "parabolic" => &jets.v22,
        _ => &jets.v11,
    };
    let lead: Basic = diff(&transformed, leading)?;
    if is_zero_node(&lead) {
        return Err(not_implemented(
            "the leading coefficient of the canonical form vanishes".to_string(),
        ));
    }
    let inverse: Option<Rule> =
        attempt(settings_timeout(), || inverse_search((&xi, &eta), (x, y), (&s, &w)))?.flatten();
    // a coefficient over the leading one, in the new variables when inverted
    let scaled = |e: &Basic| -> R {
        let quotient: Basic = simplified(&div(e, &lead)?)?;
        match &inverse {
            Some(rule) => simplified(&replaced(&quotient, rule)?),
            None => Ok(quotient),
        }
    };
    let all: Vec<Basic> = jets.all();
    let linear: bool = polynomial(Poly::new(&transformed, &all))?.is_some_and(|p| p.total_degree() <= 1);
    let mut terms: Vec<Basic> = Vec::new();
    if linear {
        for d in &all {
            terms.push(mul(&[scaled(&diff(&transformed, d)?)?, d.clone()])?);
        }
        let zeros: Rule = all.iter().map(|d| (d.clone(), Basic::zero())).collect();
        terms.push(scaled(&replaced(&transformed, &zeros)?)?);
    } else {
        // (a nonlinear lower order part: divided as a whole)
        terms.push(scaled(&transformed)?);
    }
    let derivative = |counts: &[(&Basic, u64)]| -> Basic {
        let counts: Vec<(Basic, u64)> = counts.iter().map(|(z, m)| ((*z).clone(), *m)).collect();
        derivative_node(&v, &counts)
    };
    let derivative_of: Rule = vec![
        (jets.v.clone(), v.clone()),
        (jets.v1.clone(), derivative(&[(&s, 1)])),
        (jets.v2.clone(), derivative(&[(&w, 1)])),
        (jets.v11.clone(), derivative(&[(&s, 2)])),
        (jets.v12.clone(), derivative(&[(&s, 1), (&w, 1)])),
        (jets.v22.clone(), derivative(&[(&w, 2)])),
    ];
    let canonical: Basic = replaced(&add(&terms)?, &derivative_of)?;
    Ok(CanonicalForm {
        kind: kind.to_string(),
        xi,
        eta,
        variables: (s, w),
        v,
        equation: canonical,
        inverted: inverse.is_some(),
    })
}

// ---------------------------------------------------------------------------
// general solutions

/// An antiderivative in closed form (`_closed`).
fn closed(e: &Basic, v: &Basic) -> PolyResult<Option<Basic>> {
    if !e.has(v) {
        return mul(&[e.clone(), v.clone()]).map(Some);
    }
    Ok(attempt(settings_timeout(), || {
        crate::integrals::indefinite::closed_antiderivative(e, v, false, false, None)
    })?
    .flatten())
}

/// The factor `P(s)` of `e = P(s) Q(w)` (`None` when it does not factor so)
/// (`_separated`, whose second factor no caller uses).
fn separated(e: &Basic, s: &Basic, w: &Basic) -> PolyResult<Option<Basic>> {
    let e: Basic = simplified(e)?;
    if !e.has(w) {
        return Ok(Some(e));
    }
    if !e.has(s) {
        return Ok(Some(Basic::one()));
    }
    let at: Basic = replaced(&e, &[(s.clone(), Basic::one())])?;
    if is_zero_node(&at) {
        return Ok(None);
    }
    let p: Basic = simplified(&div(&e, &at)?)?;
    if p.has(w) || simplified(&div(&e, &p)?)?.has(s) {
        return Ok(None);
    }
    Ok(Some(p))
}

/// The general solution of `(d_s + b)(d_w + a) v = g` (`_laplace_solution`).
fn laplace_solution(
    (a, b, g): (&Basic, &Basic, &Basic),
    (s, w): (&Basic, &Basic),
    (f, h): (&Arc<UndefinedFunction>, &Arc<UndefinedFunction>),
) -> PolyResult<Option<Basic>> {
    // w1 = v_w + a v solves (d_s + b) w1 = g
    let (Some(big_b), Some(big_a)) = (closed(b, s)?, closed(a, w)?) else {
        return Ok(None);
    };
    // w1 = exp(-B) (int g exp(B) ds + G(w))
    let inner: Basic = if is_zero_node(g) {
        Basic::zero()
    } else {
        let integrand: Basic = simplified(&mul(&[g.clone(), exp(&big_b)?])?)?;
        match closed(&integrand, s)? {
            Some(found) => found,
            None => return Ok(None),
        }
    };
    // v = exp(-A) (int w1 exp(A) dw + F(s)): the arbitrary part
    // int G(w) exp(A - B) dw is an arbitrary function when exp(A - B)
    // separates as P(s) Q(w)
    let Some(p) = separated(&simplified(&exp(&sub(&big_a, &big_b)?)?)?, s, w)? else {
        return Ok(None);
    };
    let particular: Basic = if is_zero_node(&inner) {
        Basic::zero()
    } else {
        let integrand: Basic = simplified(&mul(&[exp(&neg(&big_b)?)?, inner, exp(&big_a)?])?)?;
        match closed(&integrand, w)? {
            Some(found) => found,
            None => return Ok(None),
        }
    };
    let general: Basic = add(&[
        particular,
        mul(&[p, h.apply(vec![w.clone()])?])?,
        f.apply(vec![s.clone()])?,
    ])?;
    mul(&[simplified(&exp(&neg(&big_a)?)?)?, general]).map(Some)
}

/// The general solution of a linear second order equation in two variables
/// (with variable coefficients) when its canonical form is factorable (a
/// Laplace invariant zero) or, parabolic, an ordinary differential equation in
/// one of the variables; empty otherwise (`pdsolve_second_order`).
pub fn pdsolve_second_order(equation: &Basic, u: &Basic) -> PolyResult<Vec<Basic>> {
    let Some(parts) = second_order(equation, u)?.filter(|p| p.jet.variables.len() == 2) else {
        return Ok(Vec::new());
    };
    let jet: &JetEquation = &parts.jet;
    let symbols: Vec<Basic> = jet.symbols();
    for d in &symbols {
        if !is_zero_node(&diff_counts(&jet.expression, &[(d.clone(), 2)])?) {
            return Ok(Vec::new());
        }
    }
    for d in &symbols {
        if has_any(&diff(&jet.expression, d)?, &symbols) {
            return Ok(Vec::new());
        }
    }
    let classification = classify_pde(equation, u)?;
    for kind in ["hyperbolic", "parabolic"] {
        if !classification.regions.iter().any(|(k, _)| *k == kind) {
            continue;
        }
        let form: CanonicalForm = match canonical_form(equation, u, Some(kind), ("xi", "eta")) {
            Ok(form) => form,
            Err(PolyError::Value(_)) => continue,
            Err(e) if crate::solvers::recurr::genuine_not_implemented(&e) => continue,
            Err(e) => return Err(e),
        };
        if !form.inverted {
            continue;
        }
        let Some(solution) = solve_canonical(&form, equation, u)? else {
            continue;
        };
        let rule: Rule = vec![
            (form.variables.0.clone(), form.xi.clone()),
            (form.variables.1.clone(), form.eta.clone()),
        ];
        let back: Basic = simplified(&replaced(&solution, &rule)?)?;
        if check_explicit(equation, u, &back, None)? {
            return Ok(vec![eq(u, &back)]);
        }
    }
    Ok(Vec::new())
}

/// The general solution of a linear canonical form (`_solve_canonical`).
fn solve_canonical(form: &CanonicalForm, equation: &Basic, u: &Basic) -> PolyResult<Option<Basic>> {
    let (s, w) = (&form.variables.0, &form.variables.1);
    let jet = JetEquation::new(&form.equation, &form.v)?;
    let mut taken = names_in(&[as_zero(equation)?, u.clone(), form.equation.clone()]);
    let functions = arbitrary_functions(&mut taken, 2);
    let (f, g) = (&functions[0], &functions[1]);
    let coefficient = |index: [u64; 2]| -> R {
        match lookup(&jet.jets, &index.to_vec()) {
            Some(d) => diff(&jet.expression, d),
            None => Ok(Basic::zero()),
        }
    };
    let (a, b, c) = (coefficient([1, 0])?, coefficient([0, 1])?, coefficient([0, 0])?);
    if form.kind == "hyperbolic" {
        let zeros: Rule = jet.jets.iter().map(|(_, d)| (d.clone(), Basic::zero())).collect();
        let source: Basic = neg(&replaced(&jet.expression, &zeros)?)?;
        let product: Basic = sub(&mul(&[a.clone(), b.clone()])?, &c)?;
        if is_zero_node(&simplified(&add(&[diff(&a, s)?, product.clone()])?)?) {
            return laplace_solution((&a, &b, &source), (s, w), (f, g));
        }
        if is_zero_node(&simplified(&add(&[diff(&b, w)?, product])?)?) {
            // (d_w + a)(d_s + b): the roles of the variables exchanged
            return laplace_solution((&b, &a, &source), (w, s), (g, f));
        }
        return Ok(None);
    }
    if form.kind == "parabolic" {
        if !is_zero_node(&a) || !is_zero_node(&coefficient([2, 0])?) || !is_zero_node(&coefficient([1, 1])?) {
            return Ok(None);
        }
        // an ordinary differential equation in w, s a parameter
        let y: Basic = undefined(&free_name("Y", &taken)).apply(vec![w.clone()])?;
        let ode: Basic = ode_in(form, &y, w)?;
        let solutions: Option<Vec<Basic>> = attempt(settings_timeout(), || crate::solvers::dsolve::dsolve(&ode, &y))?;
        for solution in solutions.unwrap_or_default() {
            let (lhs, rhs) = (&solution.args()[0], &solution.args()[1]);
            if *lhs != y || rhs.has(&y) {
                continue;
            }
            let constants: Vec<Basic> = constants_in(rhs);
            if constants.len() != 2 {
                continue;
            }
            let rule: Rule = vec![
                (constants[0].clone(), f.apply(vec![s.clone()])?),
                (constants[1].clone(), g.apply(vec![s.clone()])?),
            ];
            return replaced(rhs, &rule).map(Some);
        }
    }
    Ok(None)
}

/// The canonical form as an ordinary differential equation in `w` (`_ode_in`).
fn ode_in(form: &CanonicalForm, y: &Basic, w: &Basic) -> R {
    let mut rule: Rule = Vec::new();
    for d in derivatives_of(&form.equation, &form.v) {
        let order: u64 = variable_count(&d)?
            .iter()
            .filter(|(q, _)| q == w)
            .map(|(_, m)| *m)
            .sum();
        rule.push((d, diff_counts(y, &[(w.clone(), order)])?));
    }
    rule.push((form.v.clone(), y.clone()));
    replaced(&form.equation, &rule)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn descartes_counts_the_sign_changes() {
        let signs = |values: &[i64]| sign_changes(&values.iter().map(|v| int(*v)).collect::<Vec<Basic>>()).unwrap();
        assert_eq!(signs(&[1, 0, -1, 2]), 2);
        assert_eq!(signs(&[1, 2, 0]), 0);
    }

    #[test]
    fn types_of_constant_matrices() {
        let diagonal = |values: [i64; 3]| -> Vec<Vec<Basic>> {
            (0..3)
                .map(|i| (0..3).map(|j| int(if i == j { values[i] } else { 0 })).collect())
                .collect()
        };
        assert_eq!(signature_type(&diagonal([1, 2, 3])).unwrap(), "elliptic");
        assert_eq!(signature_type(&diagonal([1, -2, -3])).unwrap(), "hyperbolic");
        assert_eq!(signature_type(&diagonal([1, 1, 0])).unwrap(), "parabolic");
        assert_eq!(signature_type(&diagonal([1, 0, 0])).unwrap(), "degenerate");
    }
}
