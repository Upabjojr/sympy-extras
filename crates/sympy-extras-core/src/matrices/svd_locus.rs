//! Port of `sympy_extras/matrices/svd_locus.py`: arithmetic on the zeros
//! of an irreducible polynomial, for the singular value decomposition by
//! cases.
//!
//! Where the formulas of the generic decomposition of a matrix with
//! symbols fail on a curve `g(a, b) = 0` which is not the graph of a
//! polynomial (`a**2 + b**2 = 1`), or at an irrational number in a matrix
//! with another symbol (`a**2 = 2`), the matrix is decomposed again *on*
//! these zeros: with the entries taken modulo `g`. As `g` is irreducible
//! over the rational numbers, the polynomials modulo `g` are an integral
//! domain, and its field of fractions is
//!
//! `L = K[x] / (g)`, `K = QQ(the other symbols)`,
//!
//! for any symbol `x` of `g` (*the main symbol*). [`LocusField`] does the
//! arithmetic of `L` on expressions: an element is a quotient `P/Q` in
//! lowest terms of expanded polynomials, `P` of a degree in `x` below that
//! of `g` and `Q` without `x`, which is unique: an expression vanishes at
//! the generic point of the zeros of `g` when its form is 0. An inverse is
//! the solution of a linear system over `K` (the multiplication by an
//! element of `L` is a linear map of the vector space `L` over `K`).
//!
//! An identity between two such forms `P_1/Q_1 = P_2/Q_2` in `L` is the
//! statement that `g` divides `P_1 Q_2 - P_2 Q_1`, so that it holds at
//! *every* zero of `g` where neither denominator vanishes: the zeros of the
//! denominators which are used are among the special points of a
//! decomposition on the zeros of `g`.
//!
//! The imaginary unit of a matrix with complex entries is a symbol `j`
//! here with the relation `j**2 = -1` ([`LocusField::unit`]), so that all
//! the polynomials have rational coefficients; without a polynomial `g`
//! the field is that of the rational functions of the symbols, with `j`.
//!
//! The polynomials in one unknown over `L` are lists of coefficients, the
//! highest degree first. [`LocusField::classes`] is Yun's algorithm [1]:
//! the characteristic polynomial of the Gram matrix modulo `g` is the
//! product of the powers `h_i**i` of monic polynomials without multiple
//! roots, which are coprime, so that the roots of `h_i` are the
//! eigenvalues of multiplicity `i` at the generic point of the zeros of
//! `g`.
//!
//! References
//! ==========
//!
//! 1. D. Y. Y. Yun, *On square-free decomposition algorithms*, SYMSAC
//!    '76, 26-35.
//! 2. K. O. Geddes, S. R. Czapor, G. Labahn, *Algorithms for Computer
//!    Algebra*, Kluwer, 1992, Section 8.2 (the square-free factorisation)
//!    and Chapter 2 (quotient fields and extensions).

#![allow(clippy::mutable_key_type)]

use std::collections::HashMap;

use crate::core::basic::Basic;
use crate::error::{PolyError, PolyResult};
use crate::matrices::dense::ExprMatrix;
use crate::matrices::linalg::{det, linear_solve, normal, LinearSolution};
use crate::polys::polytools::Poly;

type R = PolyResult<Basic>;

fn int(n: i64) -> Basic {
    Basic::int(n)
}
fn m2(a: &Basic, b: &Basic) -> R {
    crate::core::mul::mul(&[a.clone(), b.clone()])
}
fn s2(a: &Basic, b: &Basic) -> R {
    crate::core::add::sub(a, b)
}
fn d2(a: &Basic, b: &Basic) -> R {
    crate::core::mul::div(a, b)
}
fn expand(e: &Basic) -> R {
    crate::core::function::expand_default(e)
}
fn power(x: &Basic, k: usize) -> R {
    crate::core::power::pow(x, &int(k as i64))
}

fn symbol_name(s: &Basic) -> String {
    use crate::core::basic::Head;
    match s.head() {
        Head::Symbol(d) | Head::Dummy(d, _) => d.name.clone(),
        Head::Wild(w) => w.symbol.name.clone(),
        _ => s.to_string(),
    }
}

/// The symbols of `e`, sorted by their names (`_symbols_of`).
fn symbols_of(e: &Basic) -> Vec<Basic> {
    let mut found: Vec<Basic> = e.free_symbols().into_iter().filter(|s| s.is_symbol()).collect();
    found.sort_by_key(symbol_name);
    found
}

/// The numerator and the denominator of a quotient of polynomials
/// (`_parts`).
fn parts(e: &Basic) -> PolyResult<(Basic, Basic)> {
    crate::core::expr::as_numer_denom(&crate::polys::rationaltools::together(e, false, true)?)
}

/// `sum(c*unknown**(top - k))` of coefficients, the highest degree first.
fn from_coefficients(polynomial: &[Basic], unknown: &Basic) -> R {
    let top: usize = polynomial.len().saturating_sub(1);
    let mut terms: Vec<Basic> = Vec::new();
    for (k, c) in polynomial.iter().enumerate() {
        terms.push(m2(c, &power(unknown, top - k)?)?);
    }
    crate::core::add::add(&terms)
}

/// The quotient and the remainder of a division by a monic polynomial.
pub type Division = (Vec<Basic>, Vec<Basic>);

/// A square-free factor `h` with its multiplicity `i` (`classes`).
pub type Class = (Vec<Basic>, usize);

/// The field of the rational functions on the zeros of `relation`, a
/// polynomial in symbols with rational coefficients which is irreducible
/// over the rational numbers (`None`: the rational functions of the
/// symbols), with the imaginary unit written as the symbol `unit` when it
/// is given (`LocusField`).
#[derive(Debug, Clone)]
pub struct LocusField {
    pub relation: Option<Basic>,
    pub unit: Option<Basic>,
    /// the main symbol and the coefficients of the relation in it, the
    /// highest degree first
    pub main: Option<Basic>,
    pub modulus: Vec<Basic>,
    /// whether the leading coefficient is a number: the remainders are
    /// polynomials
    pub monic: bool,
}

impl LocusField {
    pub fn new(relation: Option<&Basic>, unit: Option<&Basic>) -> PolyResult<LocusField> {
        let relation: Option<Basic> = match relation {
            None => None,
            Some(r) => Some(expand(r)?),
        };
        let mut field: LocusField = LocusField {
            relation: relation.clone(),
            unit: unit.cloned(),
            main: None,
            modulus: Vec::new(),
            monic: true,
        };
        if let Some(relation) = &relation {
            let mut best: Option<(usize, usize, String)> = None;
            for x in symbols_of(relation) {
                let coefficients: Vec<Basic> = Poly::new(relation, std::slice::from_ref(&x))?.all_coeffs()?;
                let key: (usize, usize, String) = (
                    if coefficients[0].is_rational_class() { 0 } else { 1 },
                    coefficients.len(),
                    symbol_name(&x),
                );
                if best.as_ref().map_or(true, |b| key < *b) {
                    best = Some(key);
                    field.main = Some(x.clone());
                    field.modulus = coefficients;
                }
            }
            if field.main.is_none() {
                return Err(PolyError::Value(format!("a relation without symbols: {}", relation)));
            }
            field.monic = field.modulus[0].is_rational_class();
        }
        Ok(field)
    }

    /// The degree of the field over the rational functions of the other
    /// symbols.
    pub fn degree(&self) -> usize {
        if self.modulus.is_empty() {
            1
        } else {
            self.modulus.len() - 1
        }
    }

    /// The complex conjugate, the symbols being real.
    pub fn conjugate(&self, e: &Basic) -> R {
        let Some(unit) = &self.unit else {
            return Ok(e.clone());
        };
        if !e.has(unit) {
            return Ok(e.clone());
        }
        let mut rule: HashMap<Basic, Basic> = HashMap::new();
        rule.insert(unit.clone(), crate::core::mul::neg(unit)?);
        let conjugated: Basic = e.xreplace(&rule);
        if crate::core::logic::is_boolean(&conjugated) {
            return Err(PolyError::Type(format!("not an expression: {}", conjugated)));
        }
        Ok(conjugated)
    }

    /// The polynomial with `unit**2` replaced by -1.
    fn without_unit_powers(&self, polynomial: &Basic) -> R {
        let polynomial: Basic = expand(polynomial)?;
        let Some(unit) = &self.unit else {
            return Ok(polynomial);
        };
        if !polynomial.has(unit) {
            return Ok(polynomial);
        }
        let mut coefficients: Vec<Basic> = Poly::new(&polynomial, std::slice::from_ref(unit))?.all_coeffs()?;
        coefficients.reverse();
        let signs: [i64; 4] = [1, 1, -1, -1];
        let mut real: Vec<Basic> = Vec::new();
        let mut imaginary: Vec<Basic> = Vec::new();
        for (k, c) in coefficients.iter().enumerate() {
            let term: Basic = m2(&int(signs[k % 4]), c)?;
            if k % 2 == 0 {
                real.push(term);
            } else {
                imaginary.push(term);
            }
        }
        let real: Basic = crate::core::add::add(&real)?;
        let imaginary: Basic = crate::core::add::add(&imaginary)?;
        expand(&crate::core::add::add(&[real, m2(&imaginary, unit)?])?)
    }

    /// The remainder of a polynomial in the main symbol (with coefficients
    /// which are rational functions of the others) by the relation.
    fn remainder(&self, polynomial: &Basic) -> R {
        let Some(x) = &self.main else {
            return Ok(polynomial.clone());
        };
        if !polynomial.has(x) {
            return Ok(polynomial.clone());
        }
        let mut coefficients: Vec<Basic> = Poly::new(polynomial, std::slice::from_ref(x))?.all_coeffs()?;
        let size: usize = self.modulus.len();
        let leading: &Basic = &self.modulus[0];
        while coefficients.len() >= size {
            let factor: Basic = d2(&coefficients[0], leading)?;
            for (k, coefficient) in coefficients.iter_mut().enumerate().take(size).skip(1) {
                let difference: Basic = s2(coefficient, &m2(&factor, &self.modulus[k])?)?;
                *coefficient = if self.monic {
                    expand(&difference)?
                } else {
                    normal(&difference)?
                };
            }
            coefficients.remove(0);
        }
        from_coefficients(&coefficients, x)
    }

    /// A numerator of a degree below that of the relation and a
    /// denominator without the main symbol nor the unit, of a quotient of
    /// polynomials.
    fn reduced(&self, e: &Basic) -> PolyResult<(Basic, Basic)> {
        let (mut numerator, mut denominator): (Basic, Basic) = parts(&normal(e)?)?;
        if let Some(unit) = &self.unit {
            if denominator.has(unit) {
                let other: Basic = self.conjugate(&denominator)?;
                numerator = m2(&numerator, &other)?;
                denominator = m2(&denominator, &other)?;
            }
            numerator = self.without_unit_powers(&numerator)?;
            denominator = self.without_unit_powers(&denominator)?;
        }
        if let Some(x) = &self.main {
            if denominator.has(x) {
                denominator = self.remainder(&expand(&denominator)?)?;
            }
            if denominator.has(x) {
                // a polynomial in the main symbol whose coefficients are rational functions of the others
                numerator = m2(&numerator, &self.inverse(&denominator)?)?;
                denominator = int(1);
            }
            let (top, lower): (Basic, Basic) = parts(&normal(&numerator)?)?;
            numerator = top;
            denominator = m2(&denominator, &lower)?;
            numerator = self.remainder(&expand(&numerator)?)?;
            if !self.monic {
                let (top, lower): (Basic, Basic) = parts(&normal(&numerator)?)?;
                numerator = top;
                denominator = m2(&denominator, &lower)?;
            }
        }
        Ok((self.without_unit_powers(&numerator)?, denominator))
    }

    /// The inverse of a polynomial of a degree below that of the relation
    /// in the main symbol, which is not zero: the solution `w` of
    /// `element*w = 1` as a linear system on the coordinates in the powers
    /// of the main symbol.
    fn inverse(&self, element: &Basic) -> R {
        let Some(x) = &self.main else {
            return Err(PolyError::Value("no relation".to_string()));
        };
        let size: usize = self.degree();
        let zero: Basic = int(0);
        let one: Basic = int(1);
        let mut columns: Vec<Vec<Basic>> = Vec::new();
        for k in 0..size {
            let multiple: Basic = m2(element, &power(x, k)?)?;
            let product: Basic = self.remainder(&if self.monic {
                expand(&multiple)?
            } else {
                normal(&multiple)?
            })?;
            let mut coefficients: Vec<Basic> = if product.has(x) {
                let mut found: Vec<Basic> = Poly::new(&product, std::slice::from_ref(x))?.all_coeffs()?;
                found.reverse();
                found
            } else {
                vec![product]
            };
            while coefficients.len() < size {
                coefficients.push(zero.clone());
            }
            columns.push(coefficients);
        }
        let mut entries: Vec<Basic> = Vec::new();
        for i in 0..size {
            for column in &columns {
                entries.push(column[i].clone());
            }
        }
        let matrix: ExprMatrix = ExprMatrix::new(size, size, entries)?;
        let mut right: Vec<Basic> = vec![one];
        right.extend(std::iter::repeat(zero).take(size - 1));
        let solution: Option<LinearSolution> = linear_solve(&matrix, &ExprMatrix::new(size, 1, right)?)?;
        let solution: LinearSolution = match solution {
            Some(found) if found.nullspace.is_empty() => found,
            _ => {
                return Err(PolyError::ZeroDivision(format!(
                    "{} vanishes on the zeros of {}",
                    element,
                    self.relation
                        .as_ref()
                        .map(|r| r.to_string())
                        .unwrap_or_else(|| "None".to_string())
                )))
            }
        };
        let mut terms: Vec<Basic> = Vec::new();
        for k in 0..size {
            terms.push(m2(solution.particular.at(k, 0), &power(x, k)?)?);
        }
        crate::core::add::add(&terms)
    }

    /// The form of a rational expression in the field: a quotient in
    /// lowest terms of expanded polynomials, the numerator of a degree
    /// below that of the relation in the main symbol and the denominator
    /// without it (and without the unit).
    pub fn normal(&self, e: &Basic) -> R {
        let (numerator, denominator): (Basic, Basic) = self.reduced(e)?;
        if numerator == int(0) {
            return Ok(numerator);
        }
        normal(&d2(&numerator, &denominator)?)
    }

    /// Whether the expression vanishes identically on the zeros of the
    /// relation.
    pub fn is_zero(&self, e: &Basic) -> PolyResult<bool> {
        Ok(self.reduced(e)?.0 == int(0))
    }

    /// The numerator and the denominator of the form of `e`.
    pub fn fraction(&self, e: &Basic) -> PolyResult<(Basic, Basic)> {
        parts(&self.normal(e)?)
    }

    // polynomials in one unknown over the field: the coefficients, the highest degree first

    /// The coefficients in the field of an expression which is a
    /// polynomial in `unknown` (`[]` for 0).
    pub fn coefficients(&self, e: &Basic, unknown: &Basic) -> PolyResult<Vec<Basic>> {
        let (numerator, denominator): (Basic, Basic) = parts(&self.normal(e)?)?;
        if numerator == int(0) {
            return Ok(Vec::new());
        }
        if !numerator.has(unknown) {
            return Ok(vec![normal(&d2(&numerator, &denominator)?)?]);
        }
        Poly::new(&numerator, std::slice::from_ref(unknown))?
            .all_coeffs()?
            .iter()
            .map(|c| normal(&d2(c, &denominator)?))
            .collect()
    }

    /// The polynomial as an expression in `unknown`.
    pub fn value(&self, polynomial: &[Basic], unknown: &Basic) -> R {
        from_coefficients(polynomial, unknown)
    }

    fn stripped(&self, polynomial: &[Basic]) -> PolyResult<Vec<Basic>> {
        let mut result: Vec<Basic> = polynomial.iter().map(|c| self.normal(c)).collect::<PolyResult<_>>()?;
        let zero: Basic = int(0);
        while !result.is_empty() && result[0] == zero {
            result.remove(0);
        }
        Ok(result)
    }

    pub fn monic_polynomial(&self, polynomial: &[Basic]) -> PolyResult<Vec<Basic>> {
        if polynomial.is_empty() {
            return Ok(Vec::new());
        }
        let one: Basic = int(1);
        if polynomial[0] == one {
            return Ok(polynomial.to_vec());
        }
        let mut result: Vec<Basic> = vec![one];
        for c in &polynomial[1..] {
            result.push(self.normal(&d2(c, &polynomial[0])?)?);
        }
        Ok(result)
    }

    /// The quotient and the remainder of `f` by the monic `g`.
    pub fn divide(&self, f: &[Basic], g: &[Basic]) -> PolyResult<Division> {
        let zero: Basic = int(0);
        if g.is_empty() || g[0] != int(1) {
            return Err(PolyError::Value("a divisor which is not monic".to_string()));
        }
        let mut remainder: Vec<Basic> = f.to_vec();
        let mut quotient: Vec<Basic> = Vec::new();
        while remainder.len() >= g.len() {
            let factor: Basic = remainder[0].clone();
            quotient.push(factor.clone());
            if factor != zero {
                for k in 1..g.len() {
                    remainder[k] = self.normal(&s2(&remainder[k], &m2(&factor, &g[k])?)?)?;
                }
            }
            remainder.remove(0);
        }
        while !remainder.is_empty() && remainder[0] == zero {
            remainder.remove(0);
        }
        Ok((quotient, remainder))
    }

    /// The monic greatest common divisor (Euclid's algorithm).
    pub fn gcd(&self, f: &[Basic], g: &[Basic]) -> PolyResult<Vec<Basic>> {
        let mut first: Vec<Basic> = f.to_vec();
        let mut second: Vec<Basic> = g.to_vec();
        while !second.is_empty() {
            second = self.monic_polynomial(&second)?;
            let remainder: Vec<Basic> = self.divide(&first, &second)?.1;
            first = second;
            second = remainder;
        }
        self.monic_polynomial(&first)
    }

    pub fn derivative(&self, f: &[Basic]) -> PolyResult<Vec<Basic>> {
        let top: usize = f.len().saturating_sub(1);
        let mut result: Vec<Basic> = Vec::new();
        for (k, c) in f.iter().take(top).enumerate() {
            result.push(self.normal(&m2(&int((top - k) as i64), c)?)?);
        }
        Ok(result)
    }

    pub fn subtract(&self, f: &[Basic], g: &[Basic]) -> PolyResult<Vec<Basic>> {
        let zero: Basic = int(0);
        let size: usize = f.len().max(g.len());
        let mut first: Vec<Basic> = vec![zero.clone(); size - f.len()];
        first.extend(f.iter().cloned());
        let mut second: Vec<Basic> = vec![zero; size - g.len()];
        second.extend(g.iter().cloned());
        let differences: Vec<Basic> = first
            .iter()
            .zip(&second)
            .map(|(x, y)| s2(x, y))
            .collect::<PolyResult<_>>()?;
        self.stripped(&differences)
    }

    pub fn multiply(&self, f: &[Basic], g: &[Basic]) -> PolyResult<Vec<Basic>> {
        if f.is_empty() || g.is_empty() {
            return Ok(Vec::new());
        }
        let mut result: Vec<Basic> = vec![int(0); f.len() + g.len() - 1];
        for (i, x) in f.iter().enumerate() {
            for (k, y) in g.iter().enumerate() {
                result[i + k] = crate::core::add::add(&[result[i + k].clone(), m2(x, y)?])?;
            }
        }
        result.iter().map(|c| self.normal(c)).collect()
    }

    /// `(h, i)` with `polynomial` (monic) the product of the `h**i`, the
    /// `h` monic without multiple roots and coprime: Yun's algorithm.
    pub fn classes(&self, polynomial: &[Basic]) -> PolyResult<Vec<Class>> {
        let f: Vec<Basic> = polynomial.to_vec();
        if f.len() < 2 {
            return Ok(Vec::new());
        }
        let derived: Vec<Basic> = self.derivative(&f)?;
        let common: Vec<Basic> = self.gcd(&f, &derived)?;
        let mut b: Vec<Basic> = self.divide(&f, &common)?.0;
        let mut c: Vec<Basic> = self.divide(&derived, &common)?.0;
        let mut found: Vec<Class> = Vec::new();
        let mut index: usize = 1;
        while b.len() > 1 {
            let d: Vec<Basic> = self.subtract(&c, &self.derivative(&b)?)?;
            let h: Vec<Basic> = self.gcd(&b, &d)?;
            if h.len() > 1 {
                found.push((h.clone(), index));
            }
            b = self.divide(&b, &h)?.0;
            c = self.divide(&d, &h)?.0;
            index += 1;
        }
        Ok(found)
    }

    /// The product of the values of the polynomial `element` at the roots
    /// of the monic `modulus` (their resultant): the determinant of the
    /// multiplication by the element modulo `modulus`.
    pub fn norm(&self, element: &[Basic], modulus: &[Basic]) -> R {
        let size: usize = modulus.len().saturating_sub(1);
        let zero: Basic = int(0);
        if size == 0 {
            return Ok(int(1));
        }
        let mut current: Vec<Basic> = self.divide(element, modulus)?.1;
        let mut columns: Vec<Vec<Basic>> = Vec::new();
        for _ in 0..size {
            let mut column: Vec<Basic> = vec![zero.clone(); size - current.len()];
            column.extend(current.iter().cloned());
            columns.push(column);
            let mut shifted: Vec<Basic> = current.clone();
            shifted.push(zero.clone());
            current = self.divide(&shifted, modulus)?.1;
        }
        let mut entries: Vec<Basic> = Vec::new();
        for i in 0..size {
            for column in &columns {
                entries.push(column[i].clone());
            }
        }
        self.normal(&det(&ExprMatrix::new(size, size, entries)?)?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(e: &str) -> Basic {
        crate::core::parsing::parse(e, true).expect("parsed")
    }

    #[test]
    fn doctests() {
        // the examples of the module docstring
        let (a, t) = (parse("a"), parse("t"));
        let field: LocusField = LocusField::new(Some(&parse("a**2 + b**2 - 1")), None).unwrap();
        assert_eq!(field.main, Some(a));
        assert_eq!(
            field.normal(&parse("a**3 + b**2")).unwrap().to_string(),
            "-a*b**2 + a + b**2"
        );
        assert_eq!(field.normal(&parse("1/a")).unwrap().to_string(), "-a/(b**2 - 1)");
        assert_eq!(field.normal(&parse("(1 - b**2)/a")).unwrap().to_string(), "a");
        let classes: Vec<Class> = field
            .classes(
                &field
                    .coefficients(&parse("(t - a**2)*(t + b**2 - 1)*(t - 2)"), &t)
                    .unwrap(),
            )
            .unwrap();
        let shown: Vec<String> = classes
            .iter()
            .map(|(h, i)| {
                let cs: Vec<String> = h.iter().map(|c| c.to_string()).collect();
                format!("([{}], {})", cs.join(", "), i)
            })
            .collect();
        assert_eq!(shown.join(", "), "([1, -2], 1), ([1, b**2 - 1], 2)");
        // the examples of the class docstring
        let j: Basic = parse("j");
        assert_eq!(
            LocusField::new(Some(&parse("a**2 - 2")), Some(&j))
                .unwrap()
                .normal(&parse("(a + j)**3/(a + b)"))
                .unwrap()
                .to_string(),
            "(-a*b - 5*a*j + 5*b*j + 2)/(b**2 - 2)"
        );
        assert_eq!(
            LocusField::new(Some(&parse("a*b - 1")), None)
                .unwrap()
                .normal(&parse("a**2 + b"))
                .unwrap()
                .to_string(),
            "(b**3 + 1)/b**2"
        );
    }
}
