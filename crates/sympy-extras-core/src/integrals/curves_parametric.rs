//! Trager's algorithm on a general curve with symbolic parameters: the
//! field of constants is `C = QQ(a, b, ...)`, ported from
//! `sympy_extras.integrals.curves_parametric`.
//!
//! The integrand is rational in `x`, in radicals of rational functions of
//! `x` (nested or not, of any index, as for [`super::curves`]) and in
//! parameters which are not `x`; it is written in the function field
//! `C(x)[y]/(F)` of a primitive element `y = sum_i k_i g_i` of its radicals.
//! The steps of [`super::curves`] which hold over any field of constants of
//! characteristic zero are run over `C`:
//!
//! 0. **The curve.** The minimal polynomial `F` of `y` over `C(x)` is read
//!    off the powers of `y` in the monomial basis of the radicals; it is
//!    irreducible when a specialisation of the parameters and of `x` to
//!    integers keeping its degree is irreducible over the rationals (Gauss's
//!    lemma keeps the degrees), else by the multivariate factorisation.
//! 1. **The change of variable** `x = N + 1/z` with an integer `N` which is
//!    neither a pole of the integrand nor a root of the discriminant, and
//!    **the Hermite reduction** in an integral basis of the curve over `C[z]`
//!    normal at infinity: `f = g' + h`, `h = sum_i A_i w_i/D`, `D` squarefree.
//! 2. **Trager's criterion at infinity**: when `h z^2` is not integral at
//!    infinity the integral is **not elementary**.
//! 3. **A differential of the first kind.** The residues of `h dz` at the
//!    places above the roots of `D` all vanish exactly when `A = sum_i A_i
//!    w_i` vanishes at all of them, that is when `A^n` lies in `D O` (the
//!    ramification is at most `n`). Then `h dz` is a nonzero differential of
//!    the first kind and the integral is **not elementary**.
//! 4. **Trager's torsion test by specialisation**, on a curve without
//!    parameters and with one pole at most which moves with them: a divisor
//!    at a good specialisation proved not torsion by
//!    [`super::curves_torsion`] proves the generic integral **not
//!    elementary**. Two specialisations are tried, each within the time limit
//!    of the package.
//!
//! 5. **The logarithmic part** over the field of the residues
//!    ([`super::curves_parametric_logs`]): the residues at the places above
//!    the roots of `D` where the curve does not ramify are the eigenvalues of
//!    `A/D'` on `O/D O`; their splitting field `K` over `C` is built by
//!    primitive elements; the divisors of a `Q`-basis of the residues are sums
//!    of classes of places of the same residue, found by idempotents, and a
//!    function with a multiple of each divisor by linear algebra over `K`. On
//!    a curve of genus zero every divisor is principal; otherwise the order of
//!    each divisor is that of its reduction at a good specialisation of the
//!    parameters (Trager's torsion test, bounded there by the reduction modulo
//!    primes), and a divisor whose reduction is not torsion proves the integral
//!    **not elementary**. The sum `sum_j c_j u_j'/u_j` is checked to be `h`
//!    exactly over `K`; the coefficients and the arguments of the logarithms
//!    are then written with radicals of the parameters when every step of the
//!    tower of `K` is a binomial or a quadratic. When the field of the residues
//!    is too large, a pole ramifies, or no good specialisation is found, the
//!    integral is left **undecided** with the remainder `h`, after step 4 for
//!    the moving pole.
//!
//! **Generic parameters.** The computation divides by rational functions of
//! the parameters: the elementary part is an antiderivative for the values
//! at which it is defined, and a verdict *not elementary* holds for all but
//! the values where a polynomial in the parameters vanishes (`(x^3 +
//! a)^(1/3)/x` is `1` at `a = 0`; docs/conventions.md).

// References: B. M. Trager, Integration of algebraic functions, PhD thesis, MIT, 1984, chapter 2;
// M. Bronstein, Symbolic integration tutorial, ISSAC 1998, section 2.

#![allow(clippy::mutable_key_type)]
// the matrix loops index as the Python ones do
#![allow(clippy::needless_range_loop)]

use std::collections::{BTreeSet, HashMap};

use crate::core::add::add;
use crate::core::basic::Basic;
use crate::core::function::xreplace_evaluated;
use crate::core::mul::mul;
use crate::core::power::pow;
use crate::core::{Dummy, Symbol};
use crate::error::{value_error, PolyError, PolyResult};
use crate::functions::elementary::exponential::log;
use crate::numbers::{Int, Rat};
use crate::polys::densebasic::{dup_degree, dup_strip};
use crate::polys::densetools::dup_eval;
use crate::polys::domains::{
    Domain, FracElement, FractionField, PolynomialRing, RationalField, SparseFracElement, SparseFractionField,
    SparsePolynomialRing, QQ,
};
use crate::polys::euclidtools::{dup_discriminant, dup_gcd};
use crate::polys::functionfields::{inverse_matrix, Element, FunctionField};
use crate::polys::polytools::{cancel, degree as poly_degree, factor_list};
use crate::polys::puiseux::{rationals, Number};
use crate::polys::rings::PolyElement;
use crate::random::PyRandom;
use crate::simplify::radsimp::fraction;

use super::curves::{
    self, combination, degree_of, divisors_of, function_with_divisor, generators_of, hermite_steps, int,
    is_rational_function, multiples_after_one, name_of, orders_needed, places_of, residue_field, substituted_fraction,
    unit_monomial, unless_value_error, Algebra, AlgebraicIntegrand, FactorKey, Generator, KPoly, Reduced,
};
use super::curves_parametric_logs::{logarithmic_part, ExtensionField, KElement, LogarithmicPart, ResidueField};

/// The field of the parameters.
pub type ConstantField = SparseFractionField<RationalField>;
/// An element of the field of the parameters.
pub type Constant = SparseFracElement<RationalField>;
/// A polynomial over the field of the parameters, highest degree first.
pub type CPoly = Vec<Constant>;
/// An element of `C(x)`.
pub type CFraction = FracElement<Constant>;
/// An element of the algebra of the radicals by its monomials.
type CAlgebraElement = curves::AlgebraElement<Constant>;
type CMatrix = Vec<Vec<CFraction>>;
type CField = FunctionField<ConstantField>;
type CElement = Element<ConstantField>;
/// The powers of the primitive element, the inverse of their matrix and the
/// curve.
type Found = (CMatrix, CMatrix, Vec<CPoly>);

// ---------------------------------------------------------------------
// The integrand

/// An integrand rational in `x`, in radicals and in parameters, as an
/// element of the function field over `C = QQ(parameters)` of a primitive
/// element of its radicals; `Value` when it is not one (no parameter, no
/// radical, a radical of the parameters alone, a function which is not
/// algebraic, dependent radicals) (`ParametricIntegrand`).
pub struct ParametricIntegrand {
    pub x: Basic,
    pub original: Basic,
    pub parameters: Vec<Basic>,
    pub c: ConstantField,
    /// the parameters as the typed polynomials write them back (by name)
    /// and as they are
    restore: HashMap<Basic, Basic>,
    pub generators: Vec<Generator>,
    pub algebra: Algebra<ConstantField>,
    pub y: Basic,
    pub weights: Vec<i64>,
    pub curve_coefficients: Vec<CPoly>,
    pub curve: Basic,
    pub field: CField,
    pub power_matrix: CMatrix,
    pub power_matrix_inverse: CMatrix,
    pub element: CElement,
}

/// An element of `C` as an expression in the parameters (`constant_expr`).
fn constant_expr(value: &Constant, c: &ConstantField, restore: &HashMap<Basic, Basic>) -> PolyResult<Basic> {
    let e: Basic = c.to_expr(value)?;
    if restore.is_empty() {
        return Ok(e);
    }
    xreplace_evaluated(&e, restore)
}

/// A polynomial over `C` as an expression in `x` (`poly_expr`).
fn poly_expr(p: &CPoly, x: &Basic, c: &ConstantField, restore: &HashMap<Basic, Basic>) -> PolyResult<Basic> {
    let mut parts: Vec<Basic> = Vec::new();
    for (i, coefficient) in p.iter().enumerate() {
        if !c.is_zero(coefficient) {
            let k: usize = p.len() - 1 - i;
            let value: Basic = constant_expr(coefficient, c, restore)?;
            parts.push(match k {
                0 => value,
                1 => mul(&[value, x.clone()])?,
                _ => mul(&[value, pow(x, &int(k as i64))?])?,
            });
        }
    }
    add(&parts)
}

/// `_curve_expr`.
fn curve_expr(
    curve: &[CPoly],
    x: &Basic,
    y: &Basic,
    c: &ConstantField,
    restore: &HashMap<Basic, Basic>,
) -> PolyResult<Basic> {
    let n: usize = curve.len() - 1;
    let mut parts: Vec<Basic> = Vec::new();
    for (i, p) in curve.iter().enumerate() {
        if !p.is_empty() {
            parts.push(mul(&[poly_expr(p, x, c, restore)?, pow(y, &int((n - i) as i64))?])?);
        }
    }
    add(&parts)
}

/// Whether the factors in `y` of a factorisation are one of degree `n`.
fn one_factor_in(factors: &[(Basic, Basic)], y: &Basic, n: usize) -> PolyResult<bool> {
    let in_y: Vec<&(Basic, Basic)> = factors.iter().filter(|(g, _)| g.free_symbols().contains(y)).collect();
    Ok(in_y.len() == 1 && in_y[0].1 == Basic::one() && poly_degree(&in_y[0].0, y)? == n as i64)
}

/// The parameters and `x` of the curve with the field of its constants: what
/// the tests of irreducibility need before the integrand is built.
struct Setting<'a> {
    x: &'a Basic,
    parameters: &'a [Basic],
    c: &'a ConstantField,
    restore: &'a HashMap<Basic, Basic>,
}

impl Setting<'_> {
    /// Whether the curve is irreducible over `C(x)`: irreducible over the
    /// rationals at a specialisation of the parameters and of `x` to integers
    /// which keeps its degree, else by the multivariate factorisation
    /// (`_is_irreducible`).
    fn is_irreducible(&self, curve: &[CPoly]) -> PolyResult<bool> {
        let n: usize = curve.len() - 1;
        let y: Basic = Dummy::new("y", &[]).0;
        let expression: Basic = curve_expr(curve, self.x, &y, self.c, self.restore)?;
        let numerator: Basic = fraction(&cancel(&expression, &[])?)?.0;
        let mut rng = PyRandom::from_int(&Int::from(n));
        let mut variables: Vec<Basic> = vec![self.x.clone()];
        variables.extend(self.parameters.iter().cloned());
        for _ in 0..8 {
            let values: HashMap<Basic, Basic> =
                variables.iter().map(|v| (v.clone(), int(rng.randint(-9, 9)))).collect();
            let specialised: Basic = xreplace_evaluated(&numerator, &values)?;
            if specialised.free_symbols().iter().any(|s| *s != y) {
                continue;
            }
            if poly_degree(&specialised, &y)? != n as i64 {
                continue;
            }
            let (_, factors) = factor_list(&specialised, std::slice::from_ref(&y))?;
            if one_factor_in(&factors, &y, n)? {
                return Ok(true);
            }
        }
        let mut all: Vec<Basic> = vec![y.clone()];
        all.extend(variables);
        let (_, factors) = factor_list(&numerator, &all)?;
        one_factor_in(&factors, &y, n)
    }

    /// The powers of `theta` in the monomial basis, the inverse of their
    /// matrix and the minimal polynomial of `theta` over `C(x)` with
    /// polynomial coefficients, when it has the degree of the algebra and is
    /// irreducible (`None` otherwise) (`_minimal_polynomial`).
    fn minimal_polynomial(
        &self,
        algebra: &Algebra<ConstantField>,
        theta: &CAlgebraElement,
    ) -> PolyResult<Option<Found>> {
        let kx = &algebra.kx;
        let r = &algebra.r;
        let n: usize = algebra.dimension;
        let mut power: CAlgebraElement = CAlgebraElement::from([(vec![0; algebra.generators.len()], kx.one())]);
        let mut rows: CMatrix = Vec::new();
        for _ in 0..n {
            rows.push(algebra.vector(&power));
            power = algebra.multiply(&power, theta);
        }
        let inverse: CMatrix = match inverse_matrix(&rows, kx) {
            Ok(inverse) => inverse,
            Err(PolyError::ZeroDivision(_)) => return Ok(None),
            Err(other) => return Err(other),
        };
        let last: Vec<CFraction> = algebra.vector(&power);
        let mut a: Vec<CFraction> = vec![kx.zero(); n];
        for i in 0..n {
            for j in 0..n {
                if !last[i].numer.is_empty() && !inverse[i][j].numer.is_empty() {
                    a[j] = kx.add(&a[j], &kx.mul(&last[i], &inverse[i][j]));
                }
            }
        }
        let mut monic: Vec<CFraction> = vec![kx.one()];
        monic.extend((0..n).map(|k| kx.neg(&a[n - 1 - k])));
        let mut denominator: CPoly = r.one();
        for c in &monic {
            if !c.numer.is_empty() {
                denominator = r.lcm(&denominator, &c.denom);
            }
        }
        let mut curve: Vec<CPoly> = Vec::new();
        for c in &monic {
            curve.push(if c.numer.is_empty() {
                r.zero()
            } else {
                r.exquo(&r.mul(&c.numer, &denominator), &c.denom)?
            });
        }
        if !self.is_irreducible(&curve)? {
            return Ok(None);
        }
        Ok(Some((rows, inverse, curve)))
    }
}

impl ParametricIntegrand {
    pub fn new(f: &Basic, x: &Basic) -> PolyResult<ParametricIntegrand> {
        let mut parameters: Vec<Basic> = f.free_symbols().into_iter().filter(|s| s != x).collect();
        parameters.sort_by_key(name_of);
        if parameters.is_empty() {
            return Err(value_error(format!("{} has no parameter", f)));
        }
        let names: Vec<String> = parameters.iter().map(name_of).collect();
        if names.iter().collect::<BTreeSet<_>>().len() != names.len() || names.contains(&name_of(x)) {
            return Err(value_error("parameters with the same name".to_string()));
        }
        let c: ConstantField = SparseFractionField::new(SparsePolynomialRing::sympy(QQ, names));
        let restore: HashMap<Basic, Basic> = parameters
            .iter()
            .map(|p| (Symbol::new(&name_of(p), &[]).0, p.clone()))
            .filter(|(plain, p)| plain != p)
            .collect();
        let (generators, rewritten) = generators_of(f, x)?;
        if generators.is_empty() {
            return Err(value_error(format!("{} is rational in {}", f, x)));
        }
        if generators.iter().any(|g| !g.base.free_symbols().contains(x)) {
            return Err(value_error(format!("{} has a radical of the parameters alone", f)));
        }
        let mut syms: Vec<Basic> = vec![x.clone()];
        syms.extend(generators.iter().map(|g| g.symbol.clone()));
        syms.extend(parameters.iter().cloned());
        if is_rational_function(&rewritten, &syms) != Some(true) {
            return Err(value_error(format!(
                "{} is not an algebraic function of {} over the parameters",
                f, x
            )));
        }
        let algebra: Algebra<ConstantField> = Algebra::over(generators.clone(), x, c.clone())?;
        let y: Basic = Dummy::new("y", &[]).0;
        let m: usize = generators.len();
        let mut rng = PyRandom::from_string(&f.to_string());
        let mut weights: Vec<i64> = vec![1; m];
        let mut found: Option<Found> = None;
        let setting = Setting {
            x,
            parameters: &parameters,
            c: &c,
            restore: &restore,
        };
        for _ in 0..6 {
            let terms: CAlgebraElement = weights
                .iter()
                .enumerate()
                .map(|(i, k)| (unit_monomial(m, i), algebra.kx.from_int(*k)))
                .collect();
            found = setting.minimal_polynomial(&algebra, &algebra.reduce(&terms))?;
            if found.is_some() {
                break;
            }
            weights = (0..m).map(|_| rng.randint(1, 7)).collect();
        }
        let Some((powers, inverse, curve)) = found else {
            return Err(value_error(format!("the radicals of {} are dependent", f)));
        };
        let curve_expression: Basic = curve_expr(&curve, x, &y, &c, &restore)?;
        let field: CField = FunctionField::new(&curve, x, &y, c.clone())?;
        let mut integrand = ParametricIntegrand {
            x: x.clone(),
            original: f.clone(),
            parameters,
            c,
            restore,
            generators,
            algebra,
            y,
            weights,
            curve_coefficients: curve,
            curve: curve_expression,
            field,
            power_matrix: powers,
            power_matrix_inverse: inverse,
            element: Element {
                coefficients: Vec::new(),
            },
        };
        integrand.element = match integrand.to_field(&rewritten) {
            Err(PolyError::ZeroDivision(_)) => {
                return Err(value_error(format!(
                    "{} has a denominator which vanishes on the curve",
                    f
                )))
            }
            other => other?,
        };
        Ok(integrand)
    }

    /// An element of `C` as an expression in the parameters
    /// (`constant_expr`).
    pub fn constant_expr(&self, c: &Constant) -> PolyResult<Basic> {
        constant_expr(c, &self.c, &self.restore)
    }

    /// A polynomial over `C` as an expression in `x` (`poly_expr`).
    pub fn poly_expr(&self, p: &CPoly, x: &Basic) -> PolyResult<Basic> {
        poly_expr(p, x, &self.c, &self.restore)
    }

    /// The element of an expression rational in `x`, the generator symbols and
    /// the parameters (`_to_field`).
    pub(crate) fn to_field(&self, rewritten: &Basic) -> PolyResult<CElement> {
        let (numerator, denominator) = fraction(&cancel(rewritten, &[])?)?;
        let top: CElement = self.polynomial_to_field(&numerator)?;
        let bottom: CElement = self.polynomial_to_field(&denominator)?;
        Ok(self.field.mul(&top, &self.field.invert(&bottom)?))
    }

    /// `_polynomial_to_field`.
    fn polynomial_to_field(&self, p: &Basic) -> PolyResult<CElement> {
        let kx = &self.algebra.kx;
        let vector: Vec<CFraction> = self.algebra.vector(&self.algebra.from_expr(p)?);
        let n: usize = self.algebra.dimension;
        let mut coordinates: Vec<CFraction> = vec![kx.zero(); n];
        for (i, c) in vector.iter().enumerate() {
            if c.numer.is_empty() {
                continue;
            }
            let row: &Vec<CFraction> = &self.power_matrix_inverse[i];
            for j in 0..n {
                if !row[j].numer.is_empty() {
                    coordinates[j] = kx.add(&coordinates[j], &kx.mul(c, &row[j]));
                }
            }
        }
        let unit: CFraction = kx.from_ring(&self.field.unit);
        let mut result: Vec<CFraction> = Vec::new();
        let mut scale: CFraction = kx.one();
        for c in &coordinates {
            result.push(kx.quo(c, &scale)?);
            scale = kx.mul(&scale, &unit);
        }
        Ok(Element { coefficients: result })
    }

    /// The element with these coordinates (elements of `C(x)`) in the powers
    /// of the primitive element `y` written in the original radicals,
    /// cancelled (`radicals_expr`).
    pub fn radicals_expr(&self, coordinates: &[CFraction]) -> PolyResult<Basic> {
        let r = &self.algebra.r;
        let kx = &self.algebra.kx;
        let mut totals: Vec<CFraction> = Vec::new();
        for j in 0..self.algebra.monomials.len() {
            let mut total: CFraction = kx.zero();
            for (i, c) in coordinates.iter().enumerate() {
                let v: &CFraction = &self.power_matrix[i][j];
                if !c.numer.is_empty() && !v.numer.is_empty() {
                    total = kx.add(&total, &kx.mul(c, v));
                }
            }
            totals.push(total);
        }
        let mut denominator: CPoly = r.one();
        for c in &totals {
            if !c.numer.is_empty() {
                denominator = r.lcm(&denominator, &c.denom);
            }
        }
        let mut terms: Vec<Basic> = Vec::new();
        for (monomial, c) in self.algebra.monomials.iter().zip(&totals) {
            if c.numer.is_empty() {
                continue;
            }
            let numerator: CPoly = r.exquo(&r.mul(&c.numer, &denominator), &c.denom)?;
            let mut factors: Vec<Basic> = Vec::new();
            for (g, e) in self.generators.iter().zip(monomial) {
                factors.push(pow(&g.original, &int(i64::from(*e)))?);
            }
            terms.push(mul(&[self.poly_expr(&numerator, &self.x)?, mul(&factors)?])?);
        }
        if terms.is_empty() {
            return Ok(Basic::zero());
        }
        let inverse: Basic = pow(&self.poly_expr(&denominator, &self.x)?, &int(-1))?;
        cancel(&mul(&[add(&terms)?, inverse])?, &[])
    }

    /// An element of an extension of the field of the parameters as an
    /// expression in the parameters and radicals; `Value` when its generator
    /// has none (`field_expr`).
    pub fn field_expr(&self, field: &ResidueField, c: &KElement) -> PolyResult<Basic> {
        let Some(e) = field.expression(c)? else {
            return Err(value_error(
                "the generator of the field of the residues has no expression in radicals".to_string(),
            ));
        };
        if self.restore.is_empty() {
            return Ok(e);
        }
        xreplace_evaluated(&e, &self.restore)
    }

    /// `_field_poly_expr`.
    fn field_poly_expr(&self, field: &ResidueField, p: &[KElement]) -> PolyResult<Basic> {
        let mut parts: Vec<Basic> = Vec::new();
        for (i, c) in p.iter().enumerate() {
            if !c.is_empty() {
                let k: usize = p.len() - 1 - i;
                let value: Basic = self.field_expr(field, c)?;
                parts.push(match k {
                    0 => value,
                    1 => mul(&[value, self.x.clone()])?,
                    _ => mul(&[value, pow(&self.x, &int(k as i64))?])?,
                });
            }
        }
        add(&parts)
    }

    /// [`ParametricIntegrand::radicals_expr`] for coordinates over an
    /// extension of the field of the parameters (`radicals_expr_over`).
    pub fn radicals_expr_over(
        &self,
        coordinates: &[FracElement<KElement>],
        field: &ResidueField,
        kx: &FractionField<ExtensionField>,
    ) -> PolyResult<Basic> {
        let r = &kx.ring;
        let mut totals: Vec<FracElement<KElement>> = Vec::new();
        for j in 0..self.algebra.monomials.len() {
            let mut total: FracElement<KElement> = kx.zero();
            for (i, c) in coordinates.iter().enumerate() {
                let v: &CFraction = &self.power_matrix[i][j];
                if !c.numer.is_empty() && !v.numer.is_empty() {
                    let lifted: FracElement<KElement> = FracElement {
                        numer: field.constant_poly(&v.numer),
                        denom: field.constant_poly(&v.denom),
                    };
                    total = kx.add(&total, &kx.mul(c, &lifted));
                }
            }
            totals.push(total);
        }
        let mut denominator: Vec<KElement> = r.one();
        for c in &totals {
            if !c.numer.is_empty() {
                denominator = r.lcm(&denominator, &c.denom);
            }
        }
        let mut terms: Vec<Basic> = Vec::new();
        for (monomial, c) in self.algebra.monomials.iter().zip(&totals) {
            if c.numer.is_empty() {
                continue;
            }
            let numerator: Vec<KElement> = r.exquo(&r.mul(&c.numer, &denominator), &c.denom)?;
            let mut factors: Vec<Basic> = Vec::new();
            for (g, e) in self.generators.iter().zip(monomial) {
                factors.push(pow(&g.original, &int(i64::from(*e)))?);
            }
            terms.push(mul(&[self.field_poly_expr(field, &numerator)?, mul(&factors)?])?);
        }
        if terms.is_empty() {
            return Ok(Basic::zero());
        }
        let inverse: Basic = pow(&self.field_poly_expr(field, &denominator)?, &int(-1))?;
        cancel(&mul(&[add(&terms)?, inverse])?, &[])
    }
}

// ---------------------------------------------------------------------
// The curve in z = 1/(x - N)

/// The integrand and the curve after `x = N + 1/z`, over `C`
/// (`_Transformed`).
pub struct Transformed<'a> {
    pub integrand: &'a ParametricIntegrand,
    pub n: i64,
    pub z: Basic,
    forward_a: CPoly,
    forward_b: CPoly,
    pub field: CField,
    pub unit_ratio: CFraction,
    pub integrand_element: CElement,
}

impl<'a> Transformed<'a> {
    pub fn new(integrand: &'a ParametricIntegrand, n: i64) -> PolyResult<Transformed<'a>> {
        let c: &ConstantField = &integrand.c;
        let z: Basic = Dummy::new("z", &[]).0;
        let curve_x: &Vec<CPoly> = &integrand.curve_coefficients;
        let d: usize = curve_x.iter().map(|p| dup_degree(p).max(0) as usize).max().unwrap_or(0);
        let forward_a: CPoly = dup_strip(&[c.from_int(n), c.one()], c);
        let forward_b: CPoly = vec![c.one(), c.zero()];
        let curve: Vec<CPoly> = curve_x
            .iter()
            .map(|p| curves::substituted(p, &forward_a, &forward_b, d, c))
            .collect();
        let field: CField = FunctionField::new(&curve, &z, &integrand.y, c.clone())?;
        let kz = field.kx.clone();
        let unit_x: CFraction = substituted_fraction(
            &integrand.field.kx.from_ring(&integrand.field.unit),
            &forward_a,
            &forward_b,
            &kz,
        )?;
        let unit_ratio: CFraction = kz.quo(&unit_x, &kz.from_ring(&field.unit))?;
        let mut transformed = Transformed {
            integrand,
            n,
            z,
            forward_a,
            forward_b,
            field,
            unit_ratio,
            integrand_element: Element {
                coefficients: Vec::new(),
            },
        };
        let minus_z2: CFraction = kz.new_element(vec![c.from_int(-1)], vec![c.one(), c.zero(), c.zero()])?;
        let element: CElement = transformed.to_z(&integrand.element)?;
        transformed.integrand_element = transformed.field.scaled(&element, &minus_z2);
        Ok(transformed)
    }

    /// An element of the field in `x` as an element of the field in `z`
    /// (`to_z`).
    pub fn to_z(&self, e: &CElement) -> PolyResult<CElement> {
        let kz = &self.field.kx;
        let mut coefficients: Vec<CFraction> = Vec::new();
        let mut ratio: CFraction = kz.one();
        for c in &e.coefficients {
            let moved: CFraction = substituted_fraction(c, &self.forward_a, &self.forward_b, kz)?;
            coefficients.push(kz.mul(&moved, &ratio));
            ratio = kz.mul(&ratio, &self.unit_ratio);
        }
        Ok(Element { coefficients })
    }

    /// An element of the field in `z` as an expression in `x`, the original
    /// radicals and the parameters (`to_x_expr`).
    pub fn to_x_expr(&self, e: &CElement) -> PolyResult<Basic> {
        let c: &ConstantField = &self.integrand.c;
        let kz = &self.field.kx;
        let kx = &self.integrand.algebra.kx;
        let unit: CFraction = kz.from_ring(&self.field.unit);
        let a: CPoly = vec![c.one()];
        let b: CPoly = dup_strip(&[c.one(), c.from_int(-self.n)], c);
        let mut coordinates: Vec<CFraction> = Vec::new();
        let mut scale: CFraction = kz.one();
        for coefficient in &e.coefficients {
            coordinates.push(substituted_fraction(&kz.mul(coefficient, &scale), &a, &b, kx)?);
            scale = kz.mul(&scale, &unit);
        }
        self.integrand.radicals_expr(&coordinates)
    }

    /// An element of the field in `z` over an extension of the field of the
    /// parameters as an expression in `x`, the original radicals, the
    /// parameters and the radicals of the extension (`to_x_expr_over`).
    pub fn to_x_expr_over(&self, e: &Element<ExtensionField>, field: &ResidueField) -> PolyResult<Basic> {
        let k: &ExtensionField = &field.k;
        let kz: FractionField<ExtensionField> = FractionField::new(PolynomialRing::new(k.clone(), &name_of(&self.z)));
        let kx: FractionField<ExtensionField> =
            FractionField::new(PolynomialRing::new(k.clone(), &name_of(&self.integrand.x)));
        let unit: FracElement<KElement> = kz.from_ring(&field.constant_poly(&self.field.unit));
        let a: Vec<KElement> = vec![k.one()];
        let b: Vec<KElement> = dup_strip(&[k.one(), k.from_int(-self.n)], k);
        let mut coordinates: Vec<FracElement<KElement>> = Vec::new();
        let mut scale: FracElement<KElement> = kz.one();
        for c in &e.coefficients {
            coordinates.push(substituted_fraction(&kz.mul(c, &scale), &a, &b, &kx)?);
            scale = kz.mul(&scale, &unit);
        }
        self.integrand.radicals_expr_over(&coordinates, field, &kx)
    }
}

/// An integer which is neither a pole of the integrand nor a root of the
/// discriminant of the curve, as rational functions of the parameters
/// (`_regular_integer`).
pub(crate) fn regular_integer(integrand: &ParametricIntegrand) -> PolyResult<i64> {
    let c: &ConstantField = &integrand.c;
    let mut polynomials: Vec<CPoly> = vec![dup_discriminant(&integrand.curve_coefficients, &integrand.algebra.r)];
    polynomials.extend(integrand.element.coefficients.iter().map(|q| q.denom.clone()));
    polynomials.push(integrand.field.unit.clone());
    let mut expressions: Vec<Basic> = Vec::new();
    for g in &integrand.generators {
        expressions.push(fraction(&cancel(&g.base, &[])?)?.1);
    }
    'points: for n in [0i64, 1, -1, 2, -2, 3, -3, 5, -5, 7, -7, 11, 13, 17, 19, 23] {
        let point: Constant = c.from_int(n);
        if polynomials.iter().any(|p| c.is_zero(&dup_eval(p, &point, c))) {
            continue;
        }
        let rule: HashMap<Basic, Basic> = HashMap::from([(integrand.x.clone(), int(n))]);
        for d in &expressions {
            if xreplace_evaluated(d, &rule)? == Basic::zero() {
                continue 'points;
            }
        }
        return Ok(n);
    }
    Err(value_error("no regular integer found".to_string()))
}

// ---------------------------------------------------------------------
// The algorithm

/// What decided the integral (`ParametricCurveIntegral.reason`), or why the
/// logarithmic part is undecided (`LogarithmicPart.reason`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Reason {
    Elementary,
    PoleAtInfinity,
    FirstKind,
    NotTorsion,
    /// the logarithmic part undecided
    Residues,
    /// constants of the curve larger than the field of the parameters
    Constants,
    /// a residue at a ramified place
    RamifiedPoles,
    /// a splitting field of the residues which is too large
    FieldOfTheResidues,
    /// no bound on the torsion
    Torsion,
}

impl Reason {
    /// The string of the Python attribute.
    pub fn name(self) -> &'static str {
        match self {
            Reason::Elementary => "elementary",
            Reason::PoleAtInfinity => "pole at infinity",
            Reason::FirstKind => "first kind",
            Reason::NotTorsion => "not torsion",
            Reason::Residues => "residues",
            Reason::Constants => "constants",
            Reason::RamifiedPoles => "ramified poles",
            Reason::FieldOfTheResidues => "field of the residues",
            Reason::Torsion => "torsion",
        }
    }
}

/// The pieces of the integral of an algebraic integrand with parameters: the
/// elementary part `g` of the Hermite reduction, the verdict `nonelementary`
/// (`Some(true)` when the integral is proved not elementary for generic
/// parameters, `Some(false)` when the elementary part is an antiderivative,
/// `None` when undecided) with its reason, the integrand left by the Hermite
/// reduction (in `z`, `None` when nothing is left) and the logarithms which
/// integrate it when the integral is elementary (`ParametricCurveIntegral`).
pub struct ParametricCurveIntegral<'a> {
    pub transformed: Transformed<'a>,
    pub g: CElement,
    pub nonelementary: Option<bool>,
    pub reason: Reason,
    /// what the Hermite reduction leaves (`None` when nothing)
    pub remainder: Option<CElement>,
    /// the logarithmic part when it accounts for the whole remainder of the
    /// Hermite reduction (`None` otherwise)
    pub logarithms: Option<LogarithmicPart>,
}

impl ParametricCurveIntegral<'_> {
    /// The elementary part found, in `x`, the original radicals and the
    /// parameters, with the logarithms when the integral is elementary (their
    /// coefficients and arguments in radicals of the parameters: `Value` when
    /// the field of the residues has no generator in radicals)
    /// (`elementary_part`).
    pub fn elementary_part(&self) -> PolyResult<Basic> {
        let t = &self.transformed;
        let mut terms: Vec<Basic> = vec![t.to_x_expr(&self.g)?];
        if let Some(LogarithmicPart {
            field: Some(field),
            terms: logarithms,
            ..
        }) = &self.logarithms
        {
            for term in logarithms {
                let coefficient: Basic = t.integrand.field_expr(field, &term.coefficient)?;
                terms.push(mul(&[coefficient, log(&t.to_x_expr_over(&term.u, field)?)?])?);
            }
        }
        add(&terms)
    }

    /// The elementary part of the Hermite reduction alone (`hermite_part`).
    pub fn hermite_part(&self) -> PolyResult<Basic> {
        self.transformed.to_x_expr(&self.g)
    }

    /// The integrand left in `x`: zero when the logarithms account for it (see
    /// [`ParametricCurveIntegral::hermite_remainder_expr`])
    /// (`remainder_expr`).
    pub fn remainder_expr(&self) -> PolyResult<Basic> {
        if self.logarithms.is_some() && self.nonelementary == Some(false) {
            return Ok(Basic::zero());
        }
        self.hermite_remainder_expr()
    }

    /// The integrand left by the Hermite reduction alone, in `x`
    /// (`hermite_remainder_expr`).
    pub fn hermite_remainder_expr(&self) -> PolyResult<Basic> {
        let Some(remainder) = &self.remainder else {
            return Ok(Basic::zero());
        };
        let t = &self.transformed;
        // the remainder is a function of z integrated in dz = -dx/(x - N)^2
        let shift: Basic = pow(&add(&[t.integrand.x.clone(), int(-t.n)])?, &int(-2))?;
        cancel(&mul(&[int(-1), t.to_x_expr(remainder)?, shift])?, &[])
    }
}

/// The Hermite reduction of an algebraic integrand with parameters on the
/// curve of its radicals over `QQ(parameters)`, and the criteria which prove
/// its integral not elementary for generic parameters (a pole at infinity, a
/// differential of the first kind, a divisor of the residues not torsion at
/// a specialisation); `Value` when the constants of the curve are more than
/// the rational functions of the parameters
/// (`integrate_on_parametric_curve`).
pub fn integrate_on_parametric_curve(integrand: &ParametricIntegrand) -> PolyResult<ParametricCurveIntegral<'_>> {
    let transformed: Transformed = Transformed::new(integrand, regular_integer(integrand)?)?;
    let field = &transformed.field;
    let basis: Vec<CElement> = field.normal_basis()?;
    let orders: Vec<i64> = field.pole_orders_at_infinity(&basis)?;
    // the functions without poles, sum(c_i w_i) with deg c_i <= -k_i, are the
    // constants of the curve: they must be C (the curve absolutely
    // irreducible), as the criteria below read the places over C-bar
    if orders.iter().map(|k| (1 - k).max(0)).sum::<i64>() != 1 {
        return Err(value_error(
            "the constants of the curve are not the rational functions of the parameters".to_string(),
        ));
    }
    let (g, a, d) = hermite_steps(field, &basis, &transformed.integrand_element)?;
    // Trager's criterion: h z^2 integral at infinity
    let pole: Option<i64> = a
        .iter()
        .zip(&orders)
        .filter(|(p, _)| !p.is_empty())
        .map(|(p, k)| degree_of(p) - degree_of(&d) + k)
        .max();
    let Some(pole) = pole else {
        return Ok(ParametricCurveIntegral {
            transformed,
            g,
            nonelementary: Some(false),
            reason: Reason::Elementary,
            remainder: None,
            logarithms: None,
        });
    };
    let remainder: CElement = combination(field, &a, &d, &basis)?;
    let mut logarithms: Option<LogarithmicPart> = None;
    let (nonelementary, reason): (Option<bool>, Reason) = if pole > -2 {
        (Some(true), Reason::PoleAtInfinity)
    } else if vanishes_above_the_poles(field, &a, &d, &basis)? {
        (Some(true), Reason::FirstKind)
    } else {
        // the logarithmic part over the field of the residues, within the
        // time limit of the package (undecided otherwise)
        let found: Option<LogarithmicPart> =
            crate::timeout::attempt_within(crate::settings::settings().timeout, || {
                logarithmic_part(
                    field,
                    &basis,
                    &orders,
                    &a,
                    &d,
                    &remainder,
                    &integrand.curve_coefficients,
                )
            })?;
        match found {
            Some(part) if part.nonelementary == Some(false) => {
                logarithms = Some(part);
                (Some(false), Reason::Elementary)
            }
            Some(part) if part.nonelementary == Some(true) => (Some(true), part.reason),
            _ => {
                if not_torsion_at_a_specialisation(&transformed, &basis, &orders, &a, &d)? {
                    (Some(true), Reason::NotTorsion)
                } else {
                    (None, Reason::Residues)
                }
            }
        }
    };
    Ok(ParametricCurveIntegral {
        transformed,
        g,
        nonelementary,
        reason,
        remainder: Some(remainder),
        logarithms,
    })
}

/// The logarithmic part of the integrand itself, without the criteria which
/// [`integrate_on_parametric_curve`] applies before it nor the test at a
/// specialisation after it.
pub fn logarithmic_part_alone(integrand: &ParametricIntegrand) -> PolyResult<LogarithmicPart> {
    let transformed: Transformed = Transformed::new(integrand, regular_integer(integrand)?)?;
    let field = &transformed.field;
    let basis: Vec<CElement> = field.normal_basis()?;
    let orders: Vec<i64> = field.pole_orders_at_infinity(&basis)?;
    let (_, a, d) = hermite_steps(field, &basis, &transformed.integrand_element)?;
    let remainder: CElement = combination(field, &a, &d, &basis)?;
    logarithmic_part(
        field,
        &basis,
        &orders,
        &a,
        &d,
        &remainder,
        &integrand.curve_coefficients,
    )
}

/// Whether `A = sum_i A_i w_i` vanishes at every place above the roots of
/// `D`: `A^n` lies in `D O` (the ramification indices are at most `n`), so
/// that the residues of `A/D dz` all vanish (`_vanishes_above_the_poles`).
fn vanishes_above_the_poles(field: &CField, a: &[CPoly], d: &CPoly, basis: &[CElement]) -> PolyResult<bool> {
    let mut element: CElement = field.zero();
    for (p, w) in a.iter().zip(basis) {
        if !p.is_empty() {
            element = field.add(&element, &field.scaled(w, &field.kx.from_ring(p)));
        }
    }
    let power: CElement = field.power(&element, field.n as u64);
    for c in field.coordinates(&power, basis)? {
        if c.numer.is_empty() {
            continue;
        }
        if dup_degree(&c.denom) > 0 {
            return Err(value_error(
                "an element of the integral basis which is not integral".to_string(),
            ));
        }
        if !field.r.rem(&c.numer, d)?.is_empty() {
            return Ok(false);
        }
    }
    Ok(true)
}

// ---------------------------------------------------------------------
// The torsion test at a specialisation of the parameters

/// The specialisations of the parameters tried for the torsion test
/// (`SPECIALISATIONS_TRIED`).
pub const SPECIALISATIONS_TRIED: usize = 12;
/// The most specialisations taken to the end (each runs the logarithmic part
/// over the rationals) (`SPECIALISATIONS_USED`).
pub const SPECIALISATIONS_USED: usize = 2;

/// The values of a single parameter tried first (`_VALUES`).
const VALUES: [i64; 12] = [2, 3, -2, 5, -3, 7, 4, -5, 11, 6, -7, 13];

/// `c` as a rational number when it involves no parameter
/// (`_rational_constant`).
fn rational_constant(c: &Constant) -> Option<Rat> {
    let constant = |p: &PolyElement<RationalField>| -> Option<Rat> {
        if p.terms.keys().any(|m| m.iter().any(|e| *e != 0)) {
            return None;
        }
        Some(p.terms.values().next().cloned().unwrap_or(Rat::ZERO))
    };
    let (numerator, denominator) = (constant(&c.numer)?, constant(&c.denom)?);
    Some(numerator / denominator)
}

/// `_polynomial_value`.
fn polynomial_value(p: &PolyElement<RationalField>, point: &[Rat]) -> Rat {
    let mut total: Rat = Rat::ZERO;
    for (m, c) in &p.terms {
        let mut term: Rat = c.clone();
        for (e, v) in m.iter().zip(point) {
            term *= QQ.pow(v, u64::from(*e));
        }
        total += term;
    }
    total
}

/// The value of `c` at `point` (`None` at a pole) (`_specialised`).
pub(crate) fn specialised(c: &Constant, point: &[Rat]) -> Option<Rat> {
    let denominator: Rat = polynomial_value(&c.denom, point);
    if denominator.is_zero() {
        return None;
    }
    Some(polynomial_value(&c.numer, point) / denominator)
}

/// The polynomial over the rationals of the values of the coefficients,
/// `None` when one has none.
fn converted(p: &CPoly, value: impl Fn(&Constant) -> Option<Rat>) -> Option<KPoly> {
    let k = rationals();
    let values: Option<Vec<Number>> = p.iter().map(|c| value(c).map(|v| k.from_rational(&v))).collect();
    values.map(|values| dup_strip(&values, &k))
}

/// `_specialised_poly`.
fn specialised_poly(p: &CPoly, point: &[Rat]) -> Option<KPoly> {
    converted(p, |c| specialised(c, point))
}

/// `_rational_poly`.
fn rational_poly(p: &CPoly) -> Option<KPoly> {
    converted(p, rational_constant)
}

/// The specialisations tried for `k` parameters (`_points`).
pub(crate) fn points(k: usize) -> Vec<Vec<Rat>> {
    let value = |v: i64| -> Rat { Rat::from(Int::from(v)) };
    if k == 1 {
        return VALUES
            .iter()
            .take(SPECIALISATIONS_TRIED)
            .map(|v| vec![value(*v)])
            .collect();
    }
    let mut rng = PyRandom::from_int(&Int::from(k));
    (0..SPECIALISATIONS_TRIED)
        .map(|_| (0..k).map(|_| value(*rng.choice(&VALUES).expect("a value"))).collect())
        .collect()
}

/// Whether a divisor of the residues of `h dz = sum_i A_i w_i/D dz` is proved
/// not torsion, so that the integral is not elementary for generic
/// parameters, on a curve without parameters (the parameters in the rational
/// part of the integrand only) (`_not_torsion_at_a_specialisation`).
///
/// One moving pole at most (the field of the residues of several is too
/// large at every specialisation).
///
/// The proof: if the integral of `h` were elementary, every divisor `delta_k`
/// of a basis of the residues over the rationals would be torsion (Trager's
/// theorem), `m delta_k = (u_k)` with `u_k` over a finite extension of `C`.
/// At a specialisation `a_0` of the parameters where `A` and `D` are defined
/// and `D(a_0)` is squarefree of the same degree, its roots which move with
/// the parameters away from the roots of the discriminant and of the leading
/// coefficient of the curve, the places above the moving roots of `D`
/// specialise to the `n` distinct unramified places above each moving root
/// of `D(a_0)`, those above the fixed roots stay, the residues (linear in the
/// `A_i`) specialise to those of `h(a_0) dz`, and the divisor of `u_k` (a
/// function on the constant family `curve x S`, after a power of a local
/// parameter of `S` at `a_0` is divided out) to a principal divisor: every
/// `delta_k(a_0)` is torsion, and so is every divisor of the residues of
/// `h(a_0) dz` (a combination of them with rational coefficients). So a
/// divisor of `h(a_0) dz` proved not torsion by the reduction modulo primes
/// proves the integral not elementary for generic values.
fn not_torsion_at_a_specialisation(
    t: &Transformed,
    basis: &[CElement],
    orders: &[i64],
    a: &[CPoly],
    d: &CPoly,
) -> PolyResult<bool> {
    let integrand: &ParametricIntegrand = t.integrand;
    if integrand
        .generators
        .iter()
        .any(|g| integrand.parameters.iter().any(|p| g.base.free_symbols().contains(p)))
    {
        return Ok(false);
    }
    let field = &t.field;
    let Some(curve_q) = field.curve.iter().map(rational_poly).collect::<Option<Vec<KPoly>>>() else {
        return Ok(false);
    };
    let originals: Vec<Basic> = integrand.generators.iter().map(|g| g.original.clone()).collect();
    let refused = |e: &PolyError| matches!(e, PolyError::Value(_) | PolyError::ZeroDivision(_));
    let rational_integrand: AlgebraicIntegrand = match AlgebraicIntegrand::new(&mul(&originals)?, &integrand.x) {
        Err(e) if refused(&e) => return Ok(false),
        other => other?,
    };
    let t_q: curves::Transformed = match curves::Transformed::new(&rational_integrand, t.n) {
        Err(e) if refused(&e) => return Ok(false),
        other => other?,
    };
    let field_q = &t_q.field;
    if field_q.curve != curve_q {
        return Ok(false);
    }
    // the basis over C(z) is one over Q(z) (the curve is over Q, and so is
    // every step of Round 2): an integral basis of Q[z], normal at infinity
    let kz = &field_q.kx;
    let mut basis_q: Vec<Element<_>> = Vec::new();
    for w in basis {
        let mut coefficients: Vec<curves::Fraction> = Vec::new();
        for c in &w.coefficients {
            let (Some(numerator), Some(denominator)) = (rational_poly(&c.numer), rational_poly(&c.denom)) else {
                return Ok(false);
            };
            coefficients.push(if numerator.is_empty() {
                kz.zero()
            } else {
                kz.new_element(numerator, denominator)?
            });
        }
        basis_q.push(Element { coefficients });
    }
    if field_q.pole_orders_at_infinity(&basis_q)? != orders {
        return Ok(false);
    }
    let k = rationals();
    let r = &field_q.r;
    let bad: KPoly = r.mul(&dup_discriminant(&field_q.curve, r), &field_q.curve[0]);
    // the poles above the branch points and the singular fibres stay where
    // they are: D = D_fixed D_moving, D_fixed = gcd(D, bad) has rational
    // coefficients (its roots are algebraic numbers)
    let r_c: &PolynomialRing<ConstantField> = &field.r;
    let bad_c: CPoly = r_c.mul(&dup_discriminant(&field.curve, r_c), &field.curve[0]);
    let fixed_c: CPoly = r_c.gcd(d, &bad_c);
    let Some(fixed) = rational_poly(&fixed_c) else {
        return Ok(false);
    };
    let moving: CPoly = r_c.exquo(d, &fixed_c)?;
    if degree_of(&moving) > 1 {
        // several moving poles: the field of their residues is large at every
        // specialisation (not tried)
        return Ok(false);
    }
    let mut used: usize = 0;
    for point in points(integrand.parameters.len()) {
        let Some(moving_0) = specialised_poly(&moving, &point) else {
            continue;
        };
        let Some(numerators) = a
            .iter()
            .map(|p| specialised_poly(p, &point))
            .collect::<Option<Vec<KPoly>>>()
        else {
            continue;
        };
        if degree_of(&moving_0) != degree_of(&moving) {
            continue;
        }
        let d_0: KPoly = r.mul(&moving_0, &fixed);
        // the moving poles stay distinct, away from the fixed ones, at
        // unramified places of finite y
        if degree_of(&dup_gcd(&d_0, &r.diff(&d_0), &k)) > 0 || degree_of(&dup_gcd(&moving_0, &bad, &k)) > 0 {
            continue;
        }
        if numerators.iter().all(|p| p.is_empty()) {
            continue;
        }
        used += 1;
        // within the time limit of the package (a field of residues too
        // large, a timeout: nothing proved at this point)
        let reduced = Reduced {
            g: field_q.zero(),
            numerators,
            d: d_0,
        };
        let verdict: Option<bool> = crate::timeout::attempt_within(crate::settings::settings().timeout, || {
            not_torsion(&t_q, &basis_q, orders, &reduced)
        })?;
        if verdict == Some(true) {
            return Ok(true);
        }
        if used == SPECIALISATIONS_USED {
            break;
        }
    }
    Ok(false)
}

/// Whether a divisor of the residues of `sum_i A_i w_i/D dz` on a curve over
/// the rationals has no principal multiple up to the bound on the torsion
/// from the reduction modulo primes (the steps of
/// [`curves::integrate_on_curve`]) (`_not_torsion`).
fn not_torsion(
    t: &curves::Transformed,
    basis: &[Element<crate::polys::domains::AlgebraicField>],
    orders: &[i64],
    reduced: &Reduced,
) -> PolyResult<bool> {
    let field = &t.field;
    let places = places_of(t, basis, reduced, &rationals(), &HashMap::new())?;
    let k = residue_field(&places)?;
    let e_k = FunctionField::new(&field.curve, &field.x, &field.y, k.clone())?;
    let (mut divisors, mut support) = divisors_of(t, basis, reduced, &k, &HashMap::new())?;
    if divisors.is_empty() {
        return Ok(false);
    }
    let Some(bound) = curves::torsion_bound(t.integrand, orders, &k)? else {
        return Ok(false);
    };
    let mut multiples: Vec<i64> = vec![1];
    multiples.extend(multiples_after_one(Some(&bound))?);
    let mut precision: HashMap<FactorKey, i64> = HashMap::new();
    for j in 0..divisors.len() {
        let mut principal: bool = false;
        for &n in &multiples {
            let needed = orders_needed(field, basis, &support, &divisors[j].2, n, &k)?;
            if needed
                .iter()
                .any(|(g, order)| *order > precision.get(g).copied().unwrap_or(0))
            {
                for (g, order) in needed {
                    let entry = precision.entry(g).or_insert(0);
                    *entry = (*entry).max(order);
                }
                (divisors, support) = divisors_of(t, basis, reduced, &k, &precision)?;
            }
            if function_with_divisor(t, basis, orders, &support, &divisors[j].2, n, &k, &e_k)?.is_some() {
                principal = true;
                break;
            }
        }
        if !principal {
            return Ok(true);
        }
    }
    Ok(false)
}

// ---------------------------------------------------------------------
// The public functions

/// `(F, h)` with `f == F' + h` for an algebraic function `f` with parameters:
/// the elementary part found (with the logarithms when the integral is
/// elementary) and the remaining integrand (zero when the integral is
/// elementary), or `None` when `f` is not such a function. When the logarithms
/// have coefficients without an expression in radicals of the parameters, `F`
/// is the Hermite part alone and `h` what it leaves
/// (`parametric_curve_reduce`).
pub fn parametric_curve_reduce(f: &Basic, x: &Basic) -> PolyResult<Option<(Basic, Basic)>> {
    let Some(integrand) = unless_value_error(ParametricIntegrand::new(f, x).map(Some))? else {
        return Ok(None);
    };
    let Some(result) = unless_value_error(integrate_on_parametric_curve(&integrand).map(Some))? else {
        return Ok(None);
    };
    let whole = || -> PolyResult<(Basic, Basic)> { Ok((result.elementary_part()?, result.remainder_expr()?)) };
    match unless_value_error(whole().map(Some))? {
        Some(found) => Ok(Some(found)),
        // logarithms whose coefficients have no expression in radicals of the
        // parameters: the Hermite reduction alone
        None => Ok(Some((result.hermite_part()?, result.hermite_remainder_expr()?))),
    }
}

/// An antiderivative of the algebraic function `f` with parameters when its
/// integral is elementary (valid for the values of the parameters at which it
/// is defined), or `None`
/// (`parametric_curve_antiderivative`).
pub fn parametric_curve_antiderivative(f: &Basic, x: &Basic) -> PolyResult<Option<Basic>> {
    unless_value_error((|| {
        let integrand = ParametricIntegrand::new(f, x)?;
        let result = integrate_on_parametric_curve(&integrand)?;
        if result.nonelementary != Some(false) {
            return Ok(None);
        }
        Ok(Some(result.elementary_part()?))
    })())
}

/// Whether the integral of the algebraic function `f` with parameters is not
/// elementary for generic values of the parameters: `Some(true)` when proved
/// (Trager's criterion at infinity, a nonzero differential of the first kind,
/// or a divisor of the residues not torsion at a specialisation of the
/// parameters), `Some(false)` when the integral is elementary (the Hermite
/// reduction and the logarithmic part over the field of the residues), `None`
/// when undecided (residues) or `f` is not such a function
/// (`is_nonelementary_on_parametric_curve`).
pub fn is_nonelementary_on_parametric_curve(f: &Basic, x: &Basic) -> PolyResult<Option<bool>> {
    unless_value_error((|| {
        let integrand = ParametricIntegrand::new(f, x)?;
        Ok(integrate_on_parametric_curve(&integrand)?.nonelementary)
    })())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn symbol(name: &str) -> Basic {
        Symbol::new(name, &[]).0
    }

    /// `(x^n + c)^(p/q)`.
    fn radical(n: i64, c: &Basic, p: i64, q: i64) -> PolyResult<Basic> {
        let base: Basic = add(&[pow(&symbol("x"), &int(n))?, c.clone()])?;
        pow(&base, &Basic::rational(Int::from(p), Int::from(q))?)
    }

    fn check(f: &Basic, reason: Reason, elementary: &str, remainder: &str) -> PolyResult<()> {
        let integrand = ParametricIntegrand::new(f, &symbol("x"))?;
        let result = integrate_on_parametric_curve(&integrand)?;
        assert_eq!(result.reason, reason, "{}", f);
        assert_eq!(result.elementary_part()?.to_string(), elementary);
        assert_eq!(result.remainder_expr()?.to_string(), remainder);
        Ok(())
    }

    #[test]
    fn verdicts_with_parameters() -> PolyResult<()> {
        let (x, a) = (symbol("x"), symbol("a"));
        let minus_a: Basic = mul(&[int(-1), a.clone()])?;
        let sum: Basic = add(&[radical(1, &a, 1, 2)?, radical(1, &minus_a, 1, 2)?])?;
        check(
            &pow(&sum, &int(-1))?,
            Reason::Elementary,
            "(a*sqrt(-a + x) + a*sqrt(a + x) - x*sqrt(-a + x) + x*sqrt(a + x))/(3*a)",
            "0",
        )?;
        check(
            &mul(&[radical(3, &a, 1, 3)?, pow(&x, &int(-2))?])?,
            Reason::Elementary,
            "(1/6 + sqrt(3)*I/6)*log(-sqrt(3)*I*a/3 - x**3/2 - sqrt(3)*I*x**3/2 - x**2*(a + \
             x**3)**(1/3)/2 + sqrt(3)*I*x**2*(a + x**3)**(1/3)/2 + x*(a + x**3)**(2/3)) - log(-a/2 - \
             sqrt(3)*I*a/6 - x**3/2 - sqrt(3)*I*x**3/2 - x**2*(a + x**3)**(1/3)/2 + sqrt(3)*I*x**2*(a + \
             x**3)**(1/3)/2 + x*(a + x**3)**(2/3))/3 - (a + x**3)**(1/3)/x",
            "0",
        )?;
        check(
            &mul(&[x.clone(), radical(4, &a, -1, 4)?])?,
            Reason::PoleAtInfinity,
            "(a + x**4)**(3/4)/x**2",
            "2*a/(x**3*(a + x**4)**(1/4))",
        )?;
        check(
            &radical(2, &minus_a, 1, 3)?,
            Reason::FirstKind,
            "3*x*(-a + x**2)**(1/3)/5",
            "-2*a/(5*(-a + x**2)**(2/3))",
        )?;
        let pole: Basic = pow(&add(&[x.clone(), minus_a])?, &int(-1))?;
        check(
            &mul(&[pole, radical(3, &int(1), -1, 3)?])?,
            Reason::NotTorsion,
            "0",
            "(x**3 + 1)**(2/3)/(-a*x**3 - a + x**4 + x)",
        )
    }

    /// The logarithms over a quadratic extension of the parameters, on
    /// curves of genus zero and one, and a divisor not torsion on a curve
    /// with the parameter.
    #[test]
    fn logarithms_with_parameters() -> PolyResult<()> {
        let (x, a) = (symbol("x"), symbol("a"));
        let over = |p: &Basic, w: Basic| -> PolyResult<Basic> { mul(&[pow(p, &int(-1))?, w]) };
        let minus_a: Basic = mul(&[int(-1), a.clone()])?;
        let f: Basic = over(&add(&[x.clone(), minus_a.clone()])?, radical(2, &int(1), -1, 2)?)?;
        let expected: &str = "log((a**2*x - a*sqrt(a**2 + 1)*sqrt(x**2 + 1) + a)/(-a*sqrt(a**2 + 1) + \
                              x*sqrt(a**2 + 1)))/sqrt(a**2 + 1)";
        check(&f, Reason::Elementary, expected, "0")?;
        let shown = parametric_curve_antiderivative(&f, &x)?.map(|e| e.to_string());
        assert_eq!(shown, Some(expected.to_string()));
        let quartic: Basic = mul(&[
            x.clone(),
            over(&add(&[pow(&x, &int(2))?, minus_a])?, radical(4, &int(1), -1, 2)?)?,
        ])?;
        assert_eq!(is_nonelementary_on_parametric_curve(&quartic, &x)?, Some(false));
        let cubic: Basic = over(&add(&[x.clone(), int(-1)])?, radical(3, &a, -1, 2)?)?;
        assert_eq!(is_nonelementary_on_parametric_curve(&cubic, &x)?, Some(true));
        Ok(())
    }

    #[test]
    fn refusals() -> PolyResult<()> {
        let (x, a) = (symbol("x"), symbol("a"));
        let half: Basic = Basic::rational(Int::ONE, Int::from(2))?;
        // a radical of the parameter alone; constants larger than Q(a)
        let alone: Basic = mul(&[pow(&a, &half)?, pow(&x, &half)?])?;
        let square: Basic = pow(&mul(&[a, pow(&x, &int(2))?])?, &half)?;
        let larger: Basic = mul(&[square, pow(&add(&[x.clone(), int(1)])?, &int(-1))?])?;
        for f in [alone, larger] {
            assert_eq!(parametric_curve_reduce(&f, &x)?, None);
            assert_eq!(is_nonelementary_on_parametric_curve(&f, &x)?, None);
        }
        Ok(())
    }
}
