//! Port of `sympy_extras/solvers/special_check.py`: proofs that special
//! functions solve a differential equation, by the differential equations of
//! the functions themselves.
//!
//! Every special function `F(g(x))` of the solution which satisfies a second
//! order linear equation `F'' = alpha(t) F' + beta(t) F` is replaced by a
//! symbol `U`, its derivative by a symbol `V`, and the derivatives of the
//! solution are taken with `U' = g' V`, `V' = g' (alpha(g) V + beta(g) U)`: the
//! residual is then linear in the `U` and `V`, with elementary coefficients,
//! and it is proved zero when each coefficient is
//! ([`crate::solvers::ode_cases::proved_identically_zero`]).
//!
//! This is sufficient, not necessary: the functions are taken as independent
//! of each other and of the elementary functions, so a residual which
//! vanishes only through a relation between them is not proved, and nothing
//! is decided then. The equations are those of DLMF 10.2.1, 10.25.1, 9.2.1,
//! 12.2.2, 13.2.1, 13.14.1, 14.2.2, 15.10.1, 18.8 table 1, 19.4.1 and
//! 16.21.1.

#![allow(clippy::mutable_key_type)]

use std::rc::Rc;

use crate::core::basic::{Basic, Function, Head};
use crate::error::{PolyError, PolyResult};
use crate::numbers::{Int, Rat};
use crate::solvers::kovacic::replaced;

type R = PolyResult<Basic>;

/// The seconds given to the proof that a coefficient vanishes
/// (`_PROOF_SECONDS`).
pub const PROOF_SECONDS: f64 = 4.0;

fn int(n: i64) -> Basic {
    Basic::int(n)
}
fn add(args: &[Basic]) -> R {
    crate::core::add::add(args)
}
/// `a*b*c*...` multiplied from the left, as the Python operators do.
fn times(factors: &[Basic]) -> R {
    let mut result: Basic = Basic::one();
    for f in factors {
        result = crate::core::mul::mul(&[result, f.clone()])?;
    }
    Ok(result)
}
fn pow(a: &Basic, b: &Basic) -> R {
    crate::core::power::pow(a, b)
}
fn sub(a: &Basic, b: &Basic) -> R {
    crate::core::add::sub(a, b)
}
fn neg(a: &Basic) -> R {
    crate::core::mul::neg(a)
}
fn div(a: &Basic, b: &Basic) -> R {
    crate::core::mul::mul(&[a.clone(), pow(b, &int(-1))?])
}
fn square(a: &Basic) -> R {
    pow(a, &int(2))
}
fn diff(e: &Basic, x: &Basic) -> R {
    crate::core::function::diff(e, &[(x.clone(), 1)])
}
fn dummy(name: &str) -> Basic {
    crate::core::symbol::Dummy::new(name, &[]).0
}
fn quarter() -> Basic {
    Basic::from_rational(Rat::from(1) / Rat::from(4))
}

/// Special functions of one argument `g(x)` as a first order system: the
/// symbols standing for them (`U` for `F`, `V` for `F'(t)`; or `K`, `E` for
/// the complete elliptic integrals of one parameter) and the derivatives in
/// `x` of the symbols, linear in them (`_Atom`).
#[derive(Debug)]
struct Atom {
    symbols: [Basic; 2],
    derivatives: [Basic; 2],
}

/// `(g, alpha, beta)`.
pub type SecondOrder = (Basic, Basic, Basic);

fn is_expr(e: &Basic) -> bool {
    crate::core::expr::is_expr(e)
}

/// The arguments of a node, `None` when one is no expression
/// (`_arguments`).
fn arguments(node: &Basic) -> Option<&[Basic]> {
    node.args().iter().all(is_expr).then(|| node.args())
}

/// `(g, alpha, beta)` for a special function `F(g)` satisfying `F'' =
/// alpha(t) F' + beta(t) F` in its argument `t` (`alpha`, `beta` written in
/// `t`), `None` for any other node (`second_order_equation`).
pub fn second_order_equation(node: &Basic, t: &Basic) -> PolyResult<Option<SecondOrder>> {
    use crate::functions::special::hyper::{hyper_ap, hyper_bq};
    let one: Basic = Basic::one();
    let half: Basic = Basic::half();
    // t (1 - t) and 1 - t**2
    let gauss = || times(&[t.clone(), sub(&int(1), t)?]);
    let legendre = || sub(&int(1), &square(t)?);
    if matches!(node.head(), Head::Hyper) {
        let (ap, bq, z) = (hyper_ap(node), hyper_bq(node), node.args()[2].clone());
        return Ok(match (ap, bq) {
            ([a, b], [c]) => {
                // t (1 - t) F'' + (c - (a + b + 1) t) F' - a b F = 0
                let top: Basic = sub(&times(&[add(&[a.clone(), b.clone(), one])?, t.clone()])?, c)?;
                Some((
                    z,
                    div(&top, &gauss()?)?,
                    div(&times(&[a.clone(), b.clone()])?, &gauss()?)?,
                ))
            }
            // t F'' + (b - t) F' - a F = 0
            ([a], [b]) => Some((z, div(&sub(t, b)?, t)?, div(a, t)?)),
            // t F'' + b F' - F = 0
            ([], [b]) => Some((z, div(&neg(b)?, t)?, div(&one, t)?)),
            _ => None,
        });
    }
    if matches!(node.head(), Head::MeijerG) {
        return meijer_equation(node, t);
    }
    let Head::Function(function) = node.head() else {
        return Ok(None);
    };
    let Some((z, parameters)) = arguments(node).and_then(|v| v.split_last()) else {
        return Ok(None);
    };
    let z: Basic = z.clone();
    let zero: Basic = Basic::zero();
    let minus_inverse = || div(&int(-1), t);
    Ok(match (function, parameters) {
        (Function::BesselJ | Function::BesselY | Function::Hankel1 | Function::Hankel2, [nu]) => {
            Some((z, minus_inverse()?, add(&[int(-1), div(&square(nu)?, &square(t)?)?])?))
        }
        (Function::BesselI | Function::BesselK, [nu]) => {
            Some((z, minus_inverse()?, add(&[one, div(&square(nu)?, &square(t)?)?])?))
        }
        (Function::AiryAi | Function::AiryBi, []) => Some((z, zero, t.clone())),
        (Function::WhittakerM | Function::WhittakerW, [kappa, mu]) => Some((
            z,
            zero,
            add(&[
                sub(&quarter(), &div(kappa, t)?)?,
                div(&sub(&square(mu)?, &quarter())?, &square(t)?)?,
            ])?,
        )),
        (Function::ParabolicCylinderD, [nu]) => Some((z, zero, sub(&sub(&div(&square(t)?, &int(4))?, nu)?, &half)?)),
        (Function::ParabolicCylinderV, [a]) => Some((z, zero, add(&[div(&square(t)?, &int(4))?, a.clone()])?)),
        (Function::Legendre, [n]) => {
            let bottom: Basic = legendre()?;
            Some((
                z,
                div(&times(&[int(2), t.clone()])?, &bottom)?,
                div(&times(&[neg(n)?, add(&[n.clone(), one])?])?, &bottom)?,
            ))
        }
        (Function::AssocLegendre, [n, m]) => {
            let bottom: Basic = legendre()?;
            let product: Basic = times(&[n.clone(), add(&[n.clone(), one])?])?;
            Some((
                z,
                div(&times(&[int(2), t.clone()])?, &bottom)?,
                div(&sub(&div(&square(m)?, &bottom)?, &product)?, &bottom)?,
            ))
        }
        (Function::Jacobi, [n, a, b]) => {
            let bottom: Basic = legendre()?;
            let slope: Basic = times(&[add(&[a.clone(), b.clone(), int(2)])?, t.clone()])?;
            Some((
                z,
                div(&sub(&add(&[slope, a.clone()])?, b)?, &bottom)?,
                div(
                    &times(&[neg(n)?, add(&[n.clone(), a.clone(), b.clone(), one])?])?,
                    &bottom,
                )?,
            ))
        }
        (Function::Gegenbauer, [n, a]) => {
            let bottom: Basic = legendre()?;
            let twice: Basic = times(&[int(2), a.clone()])?;
            Some((
                z,
                div(&times(&[add(&[twice.clone(), one])?, t.clone()])?, &bottom)?,
                div(&times(&[neg(n)?, add(&[n.clone(), twice])?])?, &bottom)?,
            ))
        }
        (Function::ChebyshevT, [n]) => {
            let bottom: Basic = legendre()?;
            Some((z, div(t, &bottom)?, div(&neg(&square(n)?)?, &bottom)?))
        }
        (Function::ChebyshevU, [n]) => {
            let bottom: Basic = legendre()?;
            Some((
                z,
                div(&times(&[int(3), t.clone()])?, &bottom)?,
                div(&times(&[neg(n)?, add(&[n.clone(), int(2)])?])?, &bottom)?,
            ))
        }
        (Function::Hermite, [n]) => Some((z, times(&[int(2), t.clone()])?, times(&[int(-2), n.clone()])?)),
        (Function::HermiteProb, [n]) => Some((z, t.clone(), neg(n)?)),
        (Function::Laguerre, [n]) => Some((z, div(&sub(t, &one)?, t)?, div(&neg(n)?, t)?)),
        (Function::AssocLaguerre, [n, a]) => Some((z, div(&sub(&sub(t, a)?, &one)?, t)?, div(&neg(n)?, t)?)),
        (Function::EllipticK, []) => {
            // t (1 - t) K'' + (1 - 2 t) K' - K/4 = 0
            let bottom: Basic = gauss()?;
            Some((
                z,
                div(&sub(&times(&[int(2), t.clone()])?, &one)?, &bottom)?,
                div(&quarter(), &bottom)?,
            ))
        }
        (Function::EllipticE, []) => {
            // t (1 - t) E'' + (1 - t) E' + E/4 = 0
            Some((z, minus_inverse()?, div(&neg(&quarter())?, &gauss()?)?))
        }
        _ => None,
    })
}

/// `K(g)` and `E(g)`: `dK/dm = (E - (1 - m) K)/(2 m (1 - m))`, `dE/dm = (E -
/// K)/(2 m)` (DLMF 19.4.1) (`_elliptic_atom`).
fn elliptic_atom(g: &Basic, x: &Basic) -> PolyResult<Atom> {
    let (k, e) = (dummy("K"), dummy("E"));
    let dg: Basic = diff(g, x)?;
    let rest: Basic = sub(&int(1), g)?;
    let of_k: Basic = div(
        &times(&[dg.clone(), sub(&e, &times(&[rest.clone(), k.clone()])?)?])?,
        &times(&[int(2), g.clone(), rest])?,
    )?;
    let of_e: Basic = div(&times(&[dg, sub(&e, &k)?])?, &times(&[int(2), g.clone()])?)?;
    Ok(Atom {
        symbols: [k, e],
        derivatives: [of_k, of_e],
    })
}

/// `[c0, c1, c2]` of `prod (theta + s)` over at most two shifts
/// (`_theta_coefficients`).
fn theta_coefficients(shifts: &[Basic]) -> PolyResult<Option<[Basic; 3]>> {
    if shifts.len() > 2 {
        return Ok(None);
    }
    let mut c: [Basic; 3] = [Basic::one(), Basic::zero(), Basic::zero()];
    for s in shifts {
        c = [
            times(&[c[0].clone(), s.clone()])?,
            add(&[times(&[c[1].clone(), s.clone()])?, c[0].clone()])?,
            add(&[times(&[c[2].clone(), s.clone()])?, c[1].clone()])?,
        ];
    }
    Ok(Some(c))
}

/// The four lists of parameters `an, aother, bm, bother` of a `MeijerG`
/// node.
fn meijer_lists(node: &Basic) -> [&[Basic]; 4] {
    let (top, bottom) = (node.args()[0].args(), node.args()[1].args());
    [top[0].args(), top[1].args(), bottom[0].args(), bottom[1].args()]
}

/// The equation of a G-function with `max(p, q) = 2`: `((-1)**(p - m - n) t
/// prod (theta - a_j + 1) - prod (theta - b_j)) G = 0` (DLMF 16.21.1), `theta =
/// t d/dt` (`_meijer_equation`).
fn meijer_equation(node: &Basic, t: &Basic) -> PolyResult<Option<SecondOrder>> {
    let [an, aother, bm, bother] = meijer_lists(node);
    let (p, q) = (an.len() + aother.len(), bm.len() + bother.len());
    if p.max(q) != 2 {
        return Ok(None);
    }
    let above: Vec<Basic> = an
        .iter()
        .chain(aother)
        .map(|a| sub(&int(1), a))
        .collect::<PolyResult<_>>()?;
    let below: Vec<Basic> = bm.iter().chain(bother).map(neg).collect::<PolyResult<_>>()?;
    let (Some(upper), Some(lower)) = (theta_coefficients(&above)?, theta_coefficients(&below)?) else {
        return Ok(None);
    };
    let odd: bool = (p + bm.len() + an.len()) % 2 == 1;
    let sign: Basic = int(if odd { -1 } else { 1 });
    let mut c: Vec<Basic> = Vec::new();
    for (u, v) in upper.iter().zip(&lower) {
        c.push(sub(&times(&[sign.clone(), t.clone(), u.clone()])?, v)?);
    }
    if c[2] == Basic::zero() {
        return Ok(None);
    }
    // c2 (t**2 G'' + t G') + c1 t G' + c0 G = 0
    Ok(Some((
        node.args()[2].clone(),
        div(
            &neg(&add(&[c[2].clone(), c[1].clone()])?)?,
            &times(&[c[2].clone(), t.clone()])?,
        )?,
        div(&neg(&c[0])?, &times(&[c[2].clone(), square(t)?])?)?,
    )))
}

/// A special function of the value, its system and the symbol standing for
/// it.
type Standing = (Basic, Rc<Atom>, Basic);

/// The special functions of `value` depending on `x`, each with its system
/// and the symbol standing for it; `None` when one of them has `x` in a
/// parameter or another special function in its argument (`_atoms`).
fn atoms(value: &Basic, x: &Basic) -> PolyResult<Option<Vec<Standing>>> {
    let mut found: Vec<Standing> = Vec::new();
    let mut elliptic: Vec<(Basic, Rc<Atom>)> = Vec::new();
    let t: Basic = dummy("t");
    let depends = |e: &Basic| e.free_symbols().contains(x);
    for node in value.preorder() {
        if found.iter().any(|(n, _, _)| *n == node) || !depends(&node) {
            continue;
        }
        let Some((g, alpha, beta)) = second_order_equation(&node, &t)? else {
            continue;
        };
        let parameters: Vec<Basic> = match node.head() {
            Head::Hyper => node.args()[..2].iter().flat_map(|l| l.args().to_vec()).collect(),
            Head::MeijerG => meijer_lists(&node).iter().flat_map(|l| l.to_vec()).collect(),
            _ => node.args()[..node.args().len() - 1].to_vec(),
        };
        if parameters.iter().any(depends) {
            return Ok(None);
        }
        for inner in g.preorder() {
            if second_order_equation(&inner, &t)?.is_some() {
                return Ok(None);
            }
        }
        if node.is_function(Function::EllipticK) || node.is_function(Function::EllipticE) {
            let known: Option<Rc<Atom>> = elliptic.iter().find(|(h, _)| *h == g).map(|(_, a)| Rc::clone(a));
            let atom: Rc<Atom> = match known {
                Some(atom) => atom,
                None => {
                    let atom: Rc<Atom> = Rc::new(elliptic_atom(&g, x)?);
                    elliptic.push((g, Rc::clone(&atom)));
                    atom
                }
            };
            let symbol: Basic = atom.symbols[usize::from(!node.is_function(Function::EllipticK))].clone();
            found.push((node, atom, symbol));
            continue;
        }
        let rule: [(Basic, Basic); 1] = [(t.clone(), g.clone())];
        let (alpha_x, beta_x) = (evaluated(&alpha, &rule)?, evaluated(&beta, &rule)?);
        let (Some(alpha_x), Some(beta_x)) = (alpha_x, beta_x) else {
            return Ok(None);
        };
        let (u, v) = (dummy("U"), dummy("V"));
        let dg: Basic = diff(&g, x)?;
        let of_v: Basic = times(&[
            dg.clone(),
            add(&[times(&[alpha_x, v.clone()])?, times(&[beta_x, u.clone()])?])?,
        ])?;
        let atom: Atom = Atom {
            derivatives: [times(&[dg, v.clone()])?, of_v],
            symbols: [u.clone(), v],
        };
        found.push((node, Rc::new(atom), u));
    }
    Ok(Some(found))
}

/// `e` with the rule applied, `None` when the value is no expression
/// (`_replaced`).
fn evaluated(e: &Basic, rule: &[(Basic, Basic)]) -> PolyResult<Option<Basic>> {
    let rule = rule.iter().cloned().collect();
    let value: Basic = crate::core::function::xreplace_evaluated(e, &rule)?;
    Ok(is_expr(&value).then_some(value))
}

/// `d e/dx`, the symbols of the atoms differentiated by their systems
/// (`_derivative`).
fn derivative(e: &Basic, x: &Basic, atoms: &[Rc<Atom>]) -> R {
    let mut result: Basic = diff(e, x)?;
    for atom in atoms {
        for (s, ds) in atom.symbols.iter().zip(&atom.derivatives) {
            result = add(&[result, times(&[diff(e, s)?, ds.clone()])?])?;
        }
    }
    Ok(result)
}

/// The order of differentiation of a `Derivative` node, over all its
/// variables.
fn count(d: &Basic) -> PolyResult<usize> {
    let mut total: Int = Int::ZERO;
    for pair in &d.args()[1..] {
        match pair.args()[1].as_rational() {
            Some(n) => total += crate::numbers::numer(n),
            None => return Err(PolyError::Type(format!("the order of {} is not a number", d))),
        }
    }
    usize::try_from(&total).map_err(|_| PolyError::Type(format!("the order of {} is not a number", d)))
}

/// Whether `f = value` is proved to satisfy `equation = 0` (an ordinary
/// differential equation in `f`, linear in `f` and its derivatives) through
/// the second order equations of the special functions of `value`. `false`
/// proves nothing: no such special function, an equation which is not
/// linear, or a residual not proved zero within about `seconds` per
/// coefficient (`solves_by_special_odes`; the default of `seconds` is
/// [`PROOF_SECONDS`]).
pub fn solves_by_special_odes(equation: &Basic, f: &Basic, value: &Basic, seconds: f64) -> PolyResult<bool> {
    match solves(equation, f, value, seconds) {
        Ok(found) => Ok(found),
        // a node the check cannot take proves nothing
        Err(PolyError::Value(_) | PolyError::Type(_) | PolyError::ZeroDivision(_) | PolyError::Arithmetic(_)) => {
            Ok(false)
        }
        Err(PolyError::NotImplemented(m)) if !m.starts_with(crate::error::NOT_PORTED_PREFIX) => Ok(false),
        Err(e) => Err(e),
    }
}

/// (`_solves`).
fn solves(equation: &Basic, f: &Basic, value: &Basic, seconds: f64) -> PolyResult<bool> {
    let x: Basic = match f.args().first() {
        Some(x) if x.is_symbol() => x.clone(),
        _ => return Ok(false),
    };
    let has_piecewise = |e: &Basic| e.preorder().iter().any(|n| matches!(n.head(), Head::Piecewise));
    let mut value: Basic = value.clone();
    if has_piecewise(&value) {
        // each branch, when the conditions do not depend on x
        let folded: Basic = crate::functions::elementary::piecewise::piecewise_fold(&value, Some(true))?;
        if matches!(folded.head(), Head::Piecewise) {
            if folded
                .args()
                .iter()
                .any(|pair| pair.args()[1].free_symbols().contains(&x))
            {
                return Ok(false);
            }
            for pair in folded.args() {
                if !solves(equation, f, &pair.args()[0], seconds)? {
                    return Ok(false);
                }
            }
            return Ok(true);
        }
        if has_piecewise(&folded) {
            return Ok(false);
        }
        value = folded;
    }
    let Some(standing) = atoms(&value, &x)?.filter(|found| !found.is_empty()) else {
        return Ok(false);
    };
    let mut systems: Vec<Rc<Atom>> = Vec::new();
    for (_, atom, _) in &standing {
        if !systems.iter().any(|known| Rc::ptr_eq(known, atom)) {
            systems.push(Rc::clone(atom));
        }
    }
    let rule: Vec<(Basic, Basic)> = standing.iter().map(|(n, _, s)| (n.clone(), s.clone())).collect();
    let Some(symbolic) = evaluated(&value, &rule)? else {
        return Ok(false);
    };
    if standing.iter().any(|(node, _, _)| symbolic.has(node)) {
        return Ok(false);
    }
    let nodes: Vec<Basic> = equation
        .preorder()
        .into_iter()
        .filter(|d| matches!(d.head(), Head::Derivative) && d.args()[0] == *f)
        .collect();
    let mut order: usize = 0;
    for d in &nodes {
        order = order.max(count(d)?);
    }
    let mut derivatives: Vec<Basic> = vec![symbolic.clone()];
    for k in 0..order {
        derivatives.push(derivative(&derivatives[k], &x, &systems)?);
    }
    let mut substitution: Vec<(Basic, Basic)> = Vec::new();
    for d in nodes {
        let k: usize = count(&d)?;
        substitution.push((d, derivatives[k].clone()));
    }
    substitution.push((f.clone(), symbolic));
    let Some(residual) = evaluated(equation, &substitution)? else {
        return Ok(false);
    };
    if residual.has(f) {
        return Ok(false);
    }
    let symbols: Vec<Basic> = systems.iter().flat_map(|atom| atom.symbols.to_vec()).collect();
    let zero_rule: Vec<(Basic, Basic)> = symbols.iter().map(|s| (s.clone(), Basic::zero())).collect();
    let mut parts: Vec<Basic> = vec![replaced(&residual, &zero_rule)?];
    for s in &symbols {
        let coefficient: Basic = diff(&residual, s)?;
        if symbols.iter().any(|other| coefficient.has(other)) {
            // not linear in the special functions
            return Ok(false);
        }
        parts.push(coefficient);
    }
    for part in &parts {
        if *part != Basic::zero() && !crate::solvers::ode_cases::proved_identically_zero(part, seconds)? {
            return Ok(false);
        }
    }
    Ok(true)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn symbol(name: &str) -> Basic {
        crate::core::symbol::Symbol::new(name, &[]).0
    }

    #[test]
    fn equation_of_the_bessel_functions() {
        let (x, t, n) = (symbol("x"), symbol("t"), symbol("n"));
        let g: Basic = square(&x).unwrap();
        let node: Basic = crate::functions::special::bessel::besselj(&n, &g).unwrap();
        let (z, alpha, beta) = second_order_equation(&node, &t).unwrap().unwrap();
        assert_eq!(z, g);
        assert_eq!(alpha.to_string(), "-1/t");
        assert_eq!(beta.to_string(), "n**2/t**2 - 1");
    }

    #[test]
    fn coefficients_of_the_theta_products() {
        // (theta + 2) (theta + 3) = 6 + 5 theta + theta**2
        let found = theta_coefficients(&[int(2), int(3)]).unwrap().unwrap();
        assert_eq!(found, [int(6), int(5), int(1)]);
        assert!(theta_coefficients(&[int(1), int(1), int(1)]).unwrap().is_none());
    }
}
