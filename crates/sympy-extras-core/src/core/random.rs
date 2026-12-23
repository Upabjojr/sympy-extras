//! Port of `sympy_extras.core.random`: random complex numbers and the
//! numerical verification of identities and derivatives. The module
//! generator of Python is an argument here, a [`PyRandom`] (the same numbers
//! for the same seed).

use super::add::{add, sub};
use super::basic::Basic;
use super::evalf::{evalf, parts, value_to};
use super::mul::mul;
use super::subs::{subs, subs_mapping};
use super::sympify::from_f64;
use crate::error::{PolyError, PolyResult};
use crate::random::PyRandom;

/// The rectangle of the random points: `a <= x <= c` and `b <= y <= d`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Rectangle {
    pub a: f64,
    pub b: f64,
    pub c: f64,
    pub d: f64,
}

impl Default for Rectangle {
    fn default() -> Rectangle {
        Rectangle {
            a: 2.0,
            b: -1.0,
            c: 3.0,
            d: 1.0,
        }
    }
}

/// `random.uniform(a, b)`.
fn uniform(rng: &mut PyRandom, a: f64, b: f64) -> f64 {
    a + (b - a) * rng.random()
}

/// A random complex number `x + I*y` in the rectangle (floats, or rationals
/// when `rational` is set).
pub fn random_complex_number(
    rng: &mut PyRandom,
    region: Rectangle,
    rational: bool,
    tolerance: Option<f64>,
) -> PolyResult<Basic> {
    let x: f64 = uniform(rng, region.a, region.c);
    let y: f64 = uniform(rng, region.b, region.d);
    if !rational {
        return complex_expr((x, y));
    }
    let denominator: crate::numbers::Int = crate::numbers::Int::from(10).pow(tolerance_digits(tolerance));
    let nearest = |v: f64| -> PolyResult<Basic> {
        // (x*denominator is a product of floats in Python, rounded to even)
        let product: f64 = v * denominator.to_f64().value();
        let rounded: f64 = if product.fract().abs() == 0.5 {
            2.0 * (product / 2.0).round()
        } else {
            product.round()
        };
        let scaled: Basic = from_f64(rounded)?;
        let Some(value) = scaled.exact_value() else {
            return Err(PolyError::Value("cannot convert float NaN to integer".to_string()));
        };
        Ok(Basic::from_rational(value / crate::numbers::rat_from_int(&denominator)))
    };
    add(&[nearest(x)?, mul(&[nearest(y)?, Basic::imaginary_unit()])?])
}

/// The number of decimal digits of a tolerance (6 by default).
pub fn tolerance_digits(tolerance: Option<f64>) -> usize {
    let Some(tolerance) = tolerance else {
        return 6;
    };
    let mut digits: usize = 0;
    while digits < 50 && 10f64.powi(-(digits as i32)) > tolerance {
        digits += 1;
    }
    digits
}

/// `complex(e)` for a numerical expression (`to_complex`).
pub fn to_complex(e: &Basic) -> PolyResult<(f64, f64)> {
    let Some(value) = value_to(e, 53) else {
        return Err(PolyError::Type(format!("cannot convert {} to a complex number", e)));
    };
    let (re, im) = parts(&value);
    Ok((re.to_f64().value(), im.to_f64().value()))
}

fn complex_expr(t: (f64, f64)) -> PolyResult<Basic> {
    add(&[from_f64(t.0)?, mul(&[from_f64(t.1)?, Basic::imaginary_unit()])?])
}

/// Whether `f` and `g` agree at a random complex point for their symbols
/// (`z`, or all the free symbols).
pub fn verify_numerically(
    rng: &mut PyRandom,
    f: &Basic,
    g: &Basic,
    z: Option<&Basic>,
    tol: f64,
    region: Rectangle,
) -> PolyResult<bool> {
    let symbols: Vec<Basic> = match z {
        Some(z) => vec![z.clone()],
        None => {
            let mut free: Vec<Basic> = f.free_symbols().union(&g.free_symbols()).cloned().collect();
            free.sort_by_cached_key(|s| s.to_string());
            free
        }
    };
    let mut point: Vec<(Basic, Basic)> = Vec::with_capacity(symbols.len());
    for s in symbols {
        let value: Basic = random_complex_number(rng, region, false, None)?;
        point.push((s, value));
    }
    let difference: Basic = evalf(&subs_mapping(&sub(f, g)?, &point)?, 15, &[])?;
    let (re, im) = to_complex(&difference)?;
    Ok(re.hypot(im) < tol)
}

/// Whether the derivative of `f` in `z` agrees with a numerical derivative at
/// a random complex point (`test_derivative_numerically`).
pub fn derivative_agrees_numerically(
    rng: &mut PyRandom,
    f: &Basic,
    z: &Basic,
    tol: f64,
    region: Rectangle,
) -> PolyResult<bool> {
    let point: Basic = random_complex_number(rng, region, false, None)?;
    let derivative: Basic = super::function::diff(f, &[(z.clone(), 1)])?;
    let symbolic: (f64, f64) = to_complex(&evalf(&subs(&derivative, z, &point)?, 15, &[])?)?;
    let h: f64 = 1e-5;
    let centre: (f64, f64) = to_complex(&point)?;
    let at = |x: f64| -> PolyResult<(f64, f64)> {
        to_complex(&evalf(&subs(f, z, &complex_expr((x, centre.1))?)?, 30, &[])?)
    };
    let forward: (f64, f64) = at(centre.0 + h)?;
    let backward: (f64, f64) = at(centre.0 - h)?;
    let numeric: (f64, f64) = (
        (forward.0 - backward.0) / (2.0 * h),
        (forward.1 - backward.1) / (2.0 * h),
    );
    let error: f64 = (symbolic.0 - numeric.0).hypot(symbolic.1 - numeric.1);
    Ok(error < tol * symbolic.0.hypot(symbolic.1).max(1.0))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::symbol::Symbol;

    #[test]
    fn identities_at_random_points() {
        let mut rng = PyRandom::from_int(&crate::numbers::int(0));
        let x: Basic = Symbol::new("x", &[]).0;
        let square = |e: &Basic| crate::core::power::pow(e, &Basic::int(2)).unwrap();
        let f: Basic = square(&add(&[x.clone(), Basic::one()]).unwrap());
        let g: Basic = add(&[square(&x), Basic::one()]).unwrap();
        let expanded: Basic = add(&[g.clone(), mul(&[Basic::int(2), x.clone()]).unwrap()]).unwrap();
        let region = Rectangle::default();
        assert!(verify_numerically(&mut rng, &f, &expanded, None, 1e-6, region).unwrap());
        assert!(!verify_numerically(&mut rng, &f, &g, None, 1e-6, region).unwrap());
        assert!(derivative_agrees_numerically(&mut rng, &f, &x, 1e-6, region).unwrap());
        assert_eq!(tolerance_digits(Some(1e-3)), 3);
    }
}
