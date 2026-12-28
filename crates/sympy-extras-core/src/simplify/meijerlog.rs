//! Port of `sympy_extras/simplify/meijerlog.py`: Meijer G-functions with
//! coincident poles: the logarithmic cases of Slater's theorem which have
//! closed forms.
//!
//! When two of the parameters `b_1, ..., b_m` differ by an integer, the poles of
//! `Gamma(b_j - s)` in the Mellin-Barnes integral coincide, the residues have
//! logarithms and Slater's theorem (DLMF 16.17.2) gives no sum of
//! hypergeometric functions. `hyperexpand` expands such a function in two ways:
//!
//! - by a formula of the table of [`super::hyperexpand`] for a family whose
//!   coincident parameters are all congruent modulo 1 (the matchers below),
//!   every member being reached by the shift operators: Macdonald's function
//!   `K_0` (already in SymPy's table), Tricomi's function `U(1/2 + k, 1 + n, z)`
//!   written with `K_0` and `K_1`, the products `K_0(x)**2`, `I_0(x)*K_0(x)` and
//!   `J_0(x)*Y_0(x)` of Bessel functions, with their integer-order members
//!   `K_n(x)**2`, `I_n(x)*K_n(x)` and `J_n(x)*Y_n(x)`, and Bessel's function of
//!   the second kind `Y_0(2*x)` with its members `Y_n`;
//! - for `p = q = 2` by the representation of `G^{2,2}_{2,2}` and `G^{2,0}_{2,2}`
//!   as one Gauss function of `1 - z` ([`second_kind_2f1`]), whose expansion
//!   knows nothing of the coincident poles at `z = 0`.
//!
//! The formulas, with `x = sqrt(z)`:
//!
//! - `G^{2,0}_{1,2}(z | a; b1, b2) = z**b2*exp(-z)*U(a - b1, b2 - b1 + 1, z)` and
//!   `G^{2,1}_{1,2}(z | a; b1, b2) = Gamma(1 - a + b1)*Gamma(1 - a + b2)*z**b1*U(1 -
//!   a + b1, 1 + b1 - b2, z)` ([Luke] 5.6), with `U(1/2, 1, 2*y) =
//!   exp(y)*K_0(y)/sqrt(pi)` (DLMF 13.6.10);
//! - `K_nu(x)**2 = sqrt(pi)/2*G^{3,0}_{1,3}(x**2 | 1/2; 0, nu, -nu)`,
//!   `I_nu(x)*K_nu(x) = G^{2,1}_{1,3}(x**2 | 1/2; 0, nu; -nu)/(2*sqrt(pi))`,
//!   `J_nu(x)*Y_nu(x) = -G^{2,0}_{1,3}(x**2 | 1/2; 0, nu; -nu)/sqrt(pi)` ([PBM3]
//!   8.4.23, 8.4.19);
//! - `G^{2,0}_{1,3}(z | rho + 1/2; rho, rho; rho + 1/2) = -z**rho*Y_0(2*x)`, from
//!   the case `nu = 0` of `Y_nu(2*x) = G^{2,0}_{1,3}(z | -nu/2 - 1/2; nu/2, -nu/2;
//!   -nu/2 - 1/2)`, with the basis `z**rho*Y_0(2*x), z**(rho + 1/2)*Y_1(2*x)`;
//! - `G^{2,2}_{2,2}(z | a1, a2; b1, b2) = Gamma(1 - a1 + b1)*Gamma(1 - a1 +
//!   b2)*Gamma(1 - a2 + b1)*Gamma(1 - a2 + b2)/Gamma(2 - a1 - a2 + b1 + b2) *
//!   z**b1*2F1(1 - a1 + b1, 1 - a2 + b1; 2 - a1 - a2 + b1 + b2; 1 - z)` and, for `|z|
//!   < 1`, `G^{2,0}_{2,2}(z | a1, a2; b1, b2) = z**b1*(1 - z)**(s -
//!   1)/Gamma(s)*2F1(a2 - b2, a1 - b2; s; 1 - z)`, `s = a1 + a2 - b1 - b2` ([Luke]
//!   5.4, [PBM3] 8.4.49).
//!
//! References
//! ==========
//!
//! - [Luke] Y. L. Luke, The special functions and their approximations, volume 1,
//!   Academic Press, 1969, chapter 5.
//! - [PBM3] A. P. Prudnikov, Yu. A. Brychkov, O. I. Marichev, Integrals and
//!   series, volume 3: more special functions, Gordon and Breach, 1990, section
//!   8.4.
//! - [DLMF] NIST Digital Library of Mathematical Functions, 13.6.10, 16.17,
//!   <https://dlmf.nist.gov>.

use std::collections::HashMap;

use crate::core::basic::{Basic, Function};
use crate::core::function::{expand_default, xreplace_evaluated};
use crate::core::symbol::Dummy;
use crate::error::PolyResult;
use crate::functions::special::struve::{bessel_of, gamma_of, pi, sqrt_of};
use crate::functions::special::whittaker::exp_of;
use crate::integrals::expression::{ex, E};
use crate::matrices::dense::ExprMatrix;

use super::hyperexpand::{hyperexpand, mod1_pub, GFunction, HyperFunction, Matcher, MeijerFormula, Rewrite};
use super::multisection::{integer_of, vanishing};

/// The sizes of a family: the lengths of `an`, `ap`, `bm`, `bq`, one upper
/// parameter.
pub type Sizes = (usize, usize, usize, usize);

/// `u - v` when it is an integer (`_difference`).
fn difference(u: &Basic, v: &Basic) -> PolyResult<Option<i64>> {
    Ok(integer_of(&expand_default(&(ex(u) - v).get()?)?))
}

/// The lowest of parameters which differ by integers, `None` when two of them
/// do not (`_lowest`).
fn lowest(values: &[&Basic]) -> PolyResult<Option<Basic>> {
    let mut low: Basic = values[0].clone();
    for v in &values[1..] {
        match difference(v, &low)? {
            None => return Ok(None),
            Some(d) if d < 0 => low = (*v).clone(),
            Some(_) => {}
        }
    }
    Ok(Some(low))
}

/// Whether `u - v` is an integer plus one half (`_half_apart`).
fn half_apart(u: &Basic, v: &Basic) -> PolyResult<bool> {
    Ok(mod1_pub(&expand_default(&(ex(u) - v).get()?)?)? == Basic::half())
}

/// The function of a family with the lower parameters all `rho` and the upper
/// one `rho + 1/2` (in `an` or in `ap`) (`_family`).
fn family(sizes: Sizes, rho: &Basic) -> PolyResult<GFunction> {
    let upper: Basic = (ex(rho) + Basic::half()).get()?;
    GFunction::new(
        &vec![upper.clone(); sizes.0],
        &vec![upper; sizes.1],
        &vec![rho.clone(); sizes.2],
        &vec![rho.clone(); sizes.3],
    )
}

/// The matcher of the family of `sizes`: every lower parameter congruent to the
/// others modulo 1, the upper one half an integer away; the member of the
/// formula has them at the lowest lower parameter, which the shift operators
/// raise (`_matcher`).
pub(super) fn match_family(
    func: &GFunction,
    symbols: &[Basic],
    sizes: Sizes,
) -> PolyResult<Option<(Vec<(Basic, Basic)>, GFunction)>> {
    let Some(upper) = func.an.iter().chain(&func.ap).next() else {
        return Ok(None);
    };
    let lower: Vec<&Basic> = func.bm.iter().chain(&func.bq).collect();
    let Some(y) = lowest(&lower)? else {
        return Ok(None);
    };
    if !half_apart(upper, &y)? {
        return Ok(None);
    }
    let member: GFunction = family(sizes, &y)?;
    Ok(Some((vec![(symbols[0].clone(), y)], member)))
}

/// Append to `formulae` the families of G-functions with coincident poles
/// (module documentation): their basis `B`, `C` with `G = C*B` and `M` with
/// `z*d/dz B = M*B`.
pub(super) fn add_logarithmic_meijerg_formulae(formulae: &mut Vec<MeijerFormula>) -> PolyResult<()> {
    let z: Basic = Dummy::new("z", &[]).0;
    let rho: Basic = Dummy::new("rho", &[]).0;
    let x: Basic = sqrt_of(&z).get()?;
    let half = || ex(Basic::half());
    let mut put = |sizes: Sizes, b: Vec<E>, c: Vec<E>, m: Vec<Vec<E>>| -> PolyResult<()> {
        let list = |row: Vec<E>| -> PolyResult<Vec<Basic>> { row.into_iter().map(E::get).collect() };
        let zr: Basic = ex(&z).pow(&rho).get()?;
        let basis: Vec<E> = b.into_iter().map(|e| ex(&zr) * e).collect();
        let rows: Vec<Vec<Basic>> = m.into_iter().map(list).collect::<PolyResult<_>>()?;
        formulae.push(MeijerFormula::new(
            family(sizes, &rho)?,
            &z,
            std::slice::from_ref(&rho),
            ExprMatrix::column(list(basis)?),
            ExprMatrix::from_rows(&[list(c)?])?,
            ExprMatrix::from_rows(&rows)?,
            Some(Matcher::Family(sizes)),
        ));
        Ok(())
    };
    let zero = || ex(0);
    let r = || ex(&rho);
    let bessel = |f: Function, n: i64, w: &Basic| -> PolyResult<Basic> { bessel_of(f, ex(n), w).get() };
    let (i, j, k, y) = (
        Function::BesselI,
        Function::BesselJ,
        Function::BesselK,
        Function::BesselY,
    );
    // G^{2,0}_{1,2}(z | rho + 1/2; rho, rho) = z**rho*exp(-z/2)*K_0(z/2)/sqrt(pi)
    let h: Basic = (ex(&z) / 2).get()?;
    let (h0, h1): (Basic, Basic) = (bessel(k, 0, &h)?, bessel(k, 1, &h)?);
    let decaying = || exp_of(-ex(&h));
    put(
        (0, 1, 2, 0),
        vec![decaying() * &h0, ex(&z) * decaying() * &h1],
        vec![ex(1) / sqrt_of(pi()), zero()],
        vec![vec![r() - &h, -half()], vec![-ex(&z).pow(2) / 2, r() - &h]],
    )?;
    // G^{2,1}_{1,2}(z | rho + 1/2; rho, rho) = sqrt(pi)*z**rho*exp(z/2)*K_0(z/2)
    let growing = || exp_of(ex(&h));
    put(
        (1, 0, 2, 0),
        vec![growing() * &h0, ex(&z) * growing() * &h1],
        vec![sqrt_of(pi()), zero()],
        vec![vec![r() + &h, -half()], vec![-ex(&z).pow(2) / 2, r() + &h]],
    )?;
    // G^{3,0}_{1,3}(z | rho + 1/2; rho, rho, rho) = 2*z**rho*K_0(sqrt(z))**2/sqrt(pi)
    let (k0, k1): (Basic, Basic) = (bessel(k, 0, &x)?, bessel(k, 1, &x)?);
    put(
        (0, 1, 3, 0),
        vec![ex(&k0).pow(2), ex(&x) * &k0 * &k1, ex(&z) * ex(&k1).pow(2)],
        vec![ex(2) / sqrt_of(pi()), zero(), zero()],
        vec![
            vec![r(), ex(-1), zero()],
            vec![-ex(&h), r(), -half()],
            vec![zero(), -ex(&z), r()],
        ],
    )?;
    // G^{2,1}_{1,3}(z | rho + 1/2; rho, rho; rho) = 2*sqrt(pi)*z**rho*I_0(sqrt(z))*K_0(sqrt(z))
    let (i0, i1): (Basic, Basic) = (bessel(i, 0, &x)?, bessel(i, 1, &x)?);
    put(
        (1, 0, 2, 1),
        vec![
            ex(&i0) * &k0,
            ex(&x) * (ex(&i1) * &k0 - ex(&i0) * &k1),
            ex(&z) * &i1 * &k1,
        ],
        vec![ex(2) * sqrt_of(pi()), zero(), zero()],
        vec![
            vec![r(), half(), zero()],
            vec![ex(&z), r(), ex(-1)],
            vec![zero(), -ex(&h), r()],
        ],
    )?;
    // G^{2,0}_{1,3}(z | rho + 1/2; rho, rho; rho) = -sqrt(pi)*z**rho*J_0(sqrt(z))*Y_0(sqrt(z))
    let (j0, j1): (Basic, Basic) = (bessel(j, 0, &x)?, bessel(j, 1, &x)?);
    let (y0, y1): (Basic, Basic) = (bessel(y, 0, &x)?, bessel(y, 1, &x)?);
    put(
        (0, 1, 2, 1),
        vec![
            ex(&j0) * &y0,
            ex(&x) * (ex(&j1) * &y0 + ex(&j0) * &y1),
            ex(&z) * &j1 * &y1,
        ],
        vec![-sqrt_of(pi()), zero(), zero()],
        vec![
            vec![r(), -half(), zero()],
            vec![ex(&z), r(), ex(-1)],
            vec![zero(), ex(&h), r()],
        ],
    )?;
    // G^{2,0}_{1,3}(z | rho + 1/2; rho, rho; rho + 1/2) = -z**rho*Y_0(2*sqrt(z))
    let w: Basic = (ex(2) * &x).get()?;
    let zr: Basic = ex(&z).pow(&rho).get()?;
    formulae.push(MeijerFormula::new(
        bessely_member(&rho)?,
        &z,
        std::slice::from_ref(&rho),
        ExprMatrix::column(vec![
            (ex(&zr) * bessel(y, 0, &w)?).get()?,
            (ex(&zr) * &x * bessel(y, 1, &w)?).get()?,
        ]),
        ExprMatrix::from_rows(&[vec![Basic::int(-1), Basic::zero()]])?,
        ExprMatrix::from_rows(&[vec![rho.clone(), Basic::int(-1)], vec![z.clone(), rho.clone()]])?,
        Some(Matcher::BesselY),
    ));
    Ok(())
}

/// `G^{2,0}_{1,3}(z | rho + 1/2; rho, rho; rho + 1/2)`.
fn bessely_member(rho: &Basic) -> PolyResult<GFunction> {
    let upper: Basic = (ex(rho) + Basic::half()).get()?;
    GFunction::new(
        &[],
        std::slice::from_ref(&upper),
        &[rho.clone(), rho.clone()],
        std::slice::from_ref(&upper),
    )
}

/// The matcher of `G^{2,0}_{1,3}(z | a; b1, b2; b3)` with `b1 - b2` an integer and
/// `a` and `b3` half an integer away from them (the Bessel function `Y_n`, DLMF
/// 10.9 with 16.18): the member of the formula has the lower parameters `b1, b2`
/// at the lowest of them, which the shift operators raise (`_bessely_matcher`).
pub(super) fn match_bessely(
    func: &GFunction,
    symbols: &[Basic],
) -> PolyResult<Option<(Vec<(Basic, Basic)>, GFunction)>> {
    let lower: Vec<&Basic> = func.bm.iter().collect();
    let Some(y) = lowest(&lower)? else {
        return Ok(None);
    };
    if !half_apart(&func.ap[0], &y)? || !half_apart(&func.bq[0], &y)? {
        return Ok(None);
    }
    let member: GFunction = bessely_member(&y)?;
    Ok(Some((vec![(symbols[0].clone(), y)], member)))
}

/// `G^{2,2}_{2,2}(z)` (every `z` off the cut) or `G^{2,0}_{2,2}(z)` (`|z| < 1`) as
/// one Gauss function of `1 - z`, expanded by `hyperexpand` where it can be
/// (module documentation); `None` for other signatures, or where the formula is
/// a limit (a lower parameter of the Gauss function a nonpositive integer).
pub fn second_kind_2f1(an: &[Basic], ap: &[Basic], bm: &[Basic], bq: &[Basic], z: &Basic) -> PolyResult<Option<Basic>> {
    let ([b1, b2], []) = (bm, bq) else { return Ok(None) };
    let expanded = |e: E| -> PolyResult<Basic> { expand_default(&e.get()?) };
    let one = || ex(1);
    let (factor, upper, c): (E, [Basic; 2], Basic) = match (an, ap) {
        ([a1, a2], []) => {
            let c: Basic = expanded(ex(2) - a1 - a2 + b1 + b2)?;
            let factor: E = gamma_of(one() - a1 + b1)
                * gamma_of(one() - a1 + b2)
                * gamma_of(one() - a2 + b1)
                * gamma_of(one() - a2 + b2)
                / gamma_of(ex(&c));
            (factor, [expanded(one() - a1 + b1)?, expanded(one() - a2 + b1)?], c)
        }
        ([], [a1, a2]) => {
            let c: Basic = expanded(ex(a1) + a2 - b1 - b2)?;
            let factor: E = (one() - z).pow(ex(&c) - 1) / gamma_of(ex(&c));
            (factor, [expanded(ex(a2) - b2)?, expanded(ex(a1) - b2)?], c)
        }
        _ => return Ok(None),
    };
    if vanishing(&c) {
        return Ok(None);
    }
    let w: Basic = Dummy::new("w", &[]).0;
    let function: Basic = HyperFunction::new(&upper, &[c])?.call(&w)?;
    let closed: Basic = hyperexpand(&function, false, Rewrite::Default, None)?;
    let closed: Basic = xreplace_evaluated(&closed, &HashMap::from([(w, (one() - z).get()?)]))?;
    (factor * ex(z).pow(b1) * closed).get().map(Some)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The examples of the docstrings.
    #[test]
    fn logarithmic_cases() {
        let z: Basic = crate::core::symbol::Symbol::new("z", &[]).0;
        let zeros: [Basic; 2] = [Basic::zero(), Basic::zero()];
        let closed: Basic = second_kind_2f1(&zeros, &[], &zeros, &[], &z).unwrap().unwrap();
        assert_eq!(closed.to_string(), "-log(z)/(1 - z)");
        let positive: Basic =
            crate::core::symbol::Symbol::new("z", &[(crate::core::assumptions::Predicate::positive, true)]).0;
        let g: Basic = GFunction::new(&[], &[Basic::half()], &zeros, &[])
            .unwrap()
            .call(&positive)
            .unwrap();
        let expanded: Basic = hyperexpand(&g, false, Rewrite::Default, None).unwrap();
        assert_eq!(expanded.to_string(), "exp(-z/2)*besselk(0, z/2)/sqrt(pi)");
        let half: [Basic; 1] = [Basic::half()];
        let g: Basic = GFunction::new(&[], &half, &zeros, &half)
            .unwrap()
            .call(&positive)
            .unwrap();
        let expanded: Basic = hyperexpand(&g, false, Rewrite::Default, None).unwrap();
        assert_eq!(expanded.to_string(), "-bessely(0, 2*sqrt(z))");
    }
}
