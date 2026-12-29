//! Port of `sympy_extras/simplify/ratsimp.py`: [`ratsimp`], a rational
//! function as a polynomial plus a proper fraction (the numerator divided
//! by the denominator in the lexicographic order of the generators, the
//! remainder over the denominator cancelled), over `QQ`, `QQ_I` or `EX`.

// PORTED FROM SYMPY: sympy/simplify/ratsimp.py (ratsimp), sympy/polys/rings.py
// (PolyElement.div, one divisor over a field) (SymPy 1.14), through
// sympy_extras; BSD 3-clause license, see sympy_extras/LICENSE-SymPy.

use std::collections::BTreeMap;

use crate::core::add::add;
use crate::core::basic::Basic;
use crate::core::mul::mul;
use crate::core::power::pow;
use crate::error::{zero_division, PolyError, PolyResult, PolysErrorKind};
use crate::polys::domains::domain::Domain;
use crate::polys::domains::expressiondomain::EX;
use crate::polys::domains::gaussiandomains::QQ_I;
use crate::polys::domains::rationalfield::QQ;
use crate::polys::polytools::{cancel, joint_rings, joint_rings_ex, joint_rings_gaussian};
use crate::polys::rings::Monomial;

type Terms<E> = BTreeMap<Monomial, E>;

/// The quotient and the remainder of `f` by `g` over the field `k` in the
/// lexicographic order (`_divide`): the leading terms divided while the
/// leading monomial of `g` divides them, moved to the remainder otherwise.
fn divide<K: Domain>(f: &Terms<K::Elem>, g: &Terms<K::Elem>, k: &K) -> PolyResult<(Terms<K::Elem>, Terms<K::Elem>)> {
    let Some((lg, cg)) = g.iter().next_back() else {
        return Err(zero_division("polynomial division by zero"));
    };
    let mut p: Terms<K::Elem> = f.clone();
    let mut q: Terms<K::Elem> = Terms::new();
    let mut r: Terms<K::Elem> = Terms::new();
    while let Some((lp, cp)) = p.iter().next_back().map(|(m, c)| (m.clone(), c.clone())) {
        crate::timeout::check()?;
        if lp.iter().zip(lg).all(|(a, b)| a >= b) {
            let m: Monomial = lp.iter().zip(lg).map(|(a, b)| a - b).collect();
            let c: K::Elem = k.quo(&cp, cg)?;
            let total: K::Elem = k.add(&q.remove(&m).unwrap_or_else(|| k.zero()), &c);
            if !k.is_zero(&total) {
                q.insert(m.clone(), total);
            }
            // (the leading terms cancel, whatever their difference is found to be: zoo - zoo is nan, and the division
            // of -x/15 + zoo*(2 - 2*x) + 2/5 by 1 did not end)
            p.remove(&lp);
            for (mg, coefficient) in g {
                if mg == lg {
                    continue;
                }
                let at: Monomial = m.iter().zip(mg).map(|(a, b)| a + b).collect();
                let before: K::Elem = p.remove(&at).unwrap_or_else(|| k.zero());
                let value: K::Elem = k.sub(&before, &k.mul(&c, coefficient));
                if !k.is_zero(&value) {
                    p.insert(at, value);
                }
            }
        } else {
            let total: K::Elem = k.add(&r.remove(&lp).unwrap_or_else(|| k.zero()), &cp);
            r.insert(lp.clone(), total);
            p.remove(&lp);
        }
    }
    Ok((q, r))
}

fn expr_of<K: Domain>(terms: &Terms<K::Elem>, gens: &[Basic], domain: &K) -> PolyResult<Basic> {
    let mut parts: Vec<Basic> = Vec::new();
    for (m, c) in terms.iter().rev() {
        let mut factors: Vec<Basic> = vec![domain.to_expr(c)?];
        for (g, k) in gens.iter().zip(m) {
            if *k > 0 {
                factors.push(pow(g, &Basic::int(i64::from(*k)))?);
            }
        }
        parts.push(mul(&factors)?);
    }
    add(&parts)
}

/// `_quotient_and_remainder` of the two polynomials `reps`, `None` without
/// generators.
fn quotient_and_remainder<K: Domain>(
    gens: &[Basic],
    reps: &[Terms<K::Elem>],
    k: &K,
) -> PolyResult<Option<(Basic, Basic)>> {
    if gens.is_empty() {
        return Ok(None);
    }
    let (q, r) = divide(&reps[0], &reps[1], k)?;
    Ok(Some((expr_of(&q, gens, k)?, expr_of(&r, gens, k)?)))
}

fn is_coercion_failed(e: &PolyError) -> bool {
    matches!(e, PolyError::Polys(PolysErrorKind::CoercionFailed, _))
}

/// The cancelled expression as the quotient of its numerator by its
/// denominator plus the cancelled remainder over the denominator.
pub fn ratsimp(e: &Basic) -> PolyResult<Basic> {
    let _evaluating = crate::core::parameters::evaluating();
    let (f, g) = crate::core::expr::as_numer_denom(&cancel(e, &[])?)?;
    let both: [Basic; 2] = [f.clone(), g.clone()];
    let divided: Option<(Basic, Basic)> = match joint_rings(&both, false) {
        Ok((gens, reps)) => quotient_and_remainder(&gens, &reps, &QQ)?,
        Err(err) if is_coercion_failed(&err) => match joint_rings_gaussian(&both, false) {
            Ok((gens, reps)) => quotient_and_remainder(&gens, &reps, &QQ_I)?,
            Err(err) if is_coercion_failed(&err) => {
                let (gens, reps) = joint_rings_ex(&both)?;
                quotient_and_remainder(&gens, &reps, &EX)?
            }
            Err(err) => return Err(err),
        },
        Err(err) => return Err(err),
    };
    let inverse: Basic = pow(&g, &Basic::negative_one())?;
    let Some((q, r)) = divided else {
        // SymPy's ComputationFailed (no generators)
        return mul(&[f, inverse]);
    };
    add(&[q, cancel(&mul(&[r, inverse])?, &[])?])
}
