//! Port of `sympy_extras/core/exprtools.py`, its main part: the terms as
//! `coeff * numer / denom` ([`Factors`], [`Term`], SymPy's), [`gcd_terms`]
//! (a sum over a common denominator with the common factors taken out),
//! [`factor_terms`] (the same in every node), [`decompose_power`] and the
//! `as_content_primitive` of the classes of the core.
//!
//! [`factor_nc`] factors the sums which do not commute, [`ExprFactors`] are
//! the `Factors` with symbolic exponents of `fu`.

use std::collections::HashMap;

use crate::error::{not_ported, PolyError, PolyResult};
use crate::numbers::*;

use super::add::add;
use super::assumptions::Predicate;
use super::basic::{Basic, Head};
use super::expr::{
    as_base_exp, as_coeff_add, as_coeff_mul, as_coeff_mul_tuple, as_numer_denom, extract_multiplicatively, factors_of,
    is_false, is_integer_class, is_rational_value, primitive,
};
use super::function::rebuild_evaluated;
use super::mul::{keep_coeff, keep_coeff_with, mul};
use super::power::pow;
use super::Dummy;

/// An exponent for the polynomials, whose degrees are machine integers.
fn small(n: &Int) -> PolyResult<i64> {
    i64::try_from(n).map_err(|_| not_ported("a huge exponent in exprtools"))
}

/// `(base, n)` with `e = base**n`, `n` an integer (`decompose_power`).
pub fn decompose_power_int(e: &Basic) -> PolyResult<(Basic, Int)> {
    let (mut base, exponent) = as_base_exp(e)?;
    if exponent.is_number_class() {
        if let Some(x) = exponent.as_rational() {
            if denom(x) != Int::ONE {
                base = pow(&base, &Basic::from_rational(rat_from_parts(Int::ONE, denom(x))))?;
            }
            return Ok((base, numer(x)));
        }
        return Ok((e.clone(), Int::ONE));
    }
    let (c, tail) = as_coeff_mul(&exponent);
    if let Some(v) = c.as_rational() {
        if *v == -Rat::ONE {
            return Ok((pow(&base, &tail)?, -Int::ONE));
        }
        if *v != Rat::ONE {
            let root: Basic = keep_coeff(&Basic::from_rational(rat_from_parts(Int::ONE, denom(v))), &tail)?;
            return Ok((pow(&base, &root)?, numer(v)));
        }
    }
    Ok((e.clone(), Int::ONE))
}

/// [`decompose_power_int`] with a machine integer.
pub fn decompose_power(e: &Basic) -> PolyResult<(Basic, i64)> {
    let (base, n) = decompose_power_int(e)?;
    Ok((base, small(&n)?))
}

fn lcm(a: &Int, b: &Int) -> Int {
    if a.is_zero() || b.is_zero() {
        return Int::ZERO;
    }
    abs(&(a / &gcd(a, b) * b))
}

/// SymPy's `Rational.gcd`; `1` for other numbers (`_number_gcd`).
fn number_gcd(a: &Basic, b: &Basic) -> Basic {
    match (a.as_rational(), b.as_rational()) {
        (Some(x), Some(y)) => {
            Basic::from_rational(rat_from_parts(gcd(&numer(x), &numer(y)), lcm(&denom(x), &denom(y))))
        }
        _ => Basic::one(),
    }
}

fn number_lcm(a: &Basic, b: &Basic) -> PolyResult<Basic> {
    if let (Some(x), Some(y)) = (a.as_rational(), b.as_rational()) {
        return Ok(Basic::from_rational(rat_from_parts(
            lcm(&numer(x), &numer(y)),
            gcd(&denom(x), &denom(y)),
        )));
    }
    let product: Basic = mul(&[a.clone(), b.clone()])?;
    Ok(if product.is_number_class() {
        product
    } else {
        Basic::one()
    })
}

fn as_number(e: Basic) -> Basic {
    if e.is_number_class() {
        e
    } else {
        Basic::one()
    }
}

// ---------------------------------------------------------------------
// Factors: an insertion-ordered map (a Python dict)

/// A product of bases with nonzero integer exponents (`Factors`; `I**2` is
/// folded into `-1`).
#[derive(Debug, Clone, PartialEq)]
pub struct Factors {
    pub factors: Vec<(Basic, Int)>,
}

fn position(map: &[(Basic, Int)], key: &Basic) -> Option<usize> {
    map.iter().position(|(k, _)| k == key)
}

fn get(map: &[(Basic, Int)], key: &Basic) -> Option<Int> {
    position(map, key).map(|i| map[i].1.clone())
}

fn set(map: &mut Vec<(Basic, Int)>, key: Basic, value: Int) {
    match position(map, &key) {
        Some(i) => map[i].1 = value,
        None => map.push((key, value)),
    }
}

fn remove(map: &mut Vec<(Basic, Int)>, key: &Basic) {
    if let Some(i) = position(map, key) {
        map.remove(i);
    }
}

impl Factors {
    pub fn new(factors: Vec<(Basic, Int)>) -> Factors {
        let mut result: Vec<(Basic, Int)> = Vec::new();
        for (base, n) in factors {
            if n != Int::ZERO {
                set(&mut result, base, n);
            }
        }
        let i: Basic = Basic::imaginary_unit();
        let exponent: Int = get(&result, &i).unwrap_or(Int::ZERO);
        let four: Int = Int::from(4);
        let unit: Int = (exponent % &four + &four) % &four;
        remove(&mut result, &i);
        let minus: Basic = Basic::negative_one();
        if unit >= Int::from(2) {
            let count: Int = get(&result, &minus).unwrap_or(Int::ZERO) + Int::ONE;
            set(&mut result, minus.clone(), count);
        }
        if unit == Int::ONE || unit == Int::from(3) {
            set(&mut result, i, Int::ONE);
        }
        match get(&result, &minus) {
            Some(count) if (&count % Int::from(2)) == Int::ZERO => remove(&mut result, &minus),
            Some(_) => set(&mut result, minus, Int::ONE),
            None => {}
        }
        Factors { factors: result }
    }

    pub fn is_one(&self) -> bool {
        self.factors.is_empty()
    }

    pub fn as_expr(&self) -> PolyResult<Basic> {
        let mut args: Vec<Basic> = Vec::new();
        for (factor, n) in &self.factors {
            if *n != Int::ONE {
                let (b, e) = as_base_exp(factor)?;
                args.push(pow(&b, &keep_coeff(&Basic::integer(n.clone()), &e)?)?);
            } else {
                args.push(factor.clone());
            }
        }
        mul(&args)
    }

    pub fn mul(&self, other: &Factors) -> Factors {
        let mut factors: Vec<(Basic, Int)> = self.factors.clone();
        for (factor, n) in &other.factors {
            let total: Int = get(&factors, factor).unwrap_or(Int::ZERO) + n;
            set(&mut factors, factor.clone(), total);
        }
        Factors::new(factors)
    }

    /// `self` and `other` with their common factors cancelled.
    pub fn normal(&self, other: &Factors) -> (Factors, Factors) {
        let (mut mine, mut theirs) = (self.factors.clone(), other.factors.clone());
        for (factor, n) in &self.factors {
            let Some(m) = get(&other.factors, factor) else {
                continue;
            };
            let d: Int = n - m;
            if d > Int::ZERO {
                set(&mut mine, factor.clone(), d);
                remove(&mut theirs, factor);
            } else {
                remove(&mut mine, factor);
                if d != Int::ZERO {
                    set(&mut theirs, factor.clone(), -d);
                } else {
                    remove(&mut theirs, factor);
                }
            }
        }
        (Factors::new(mine), Factors::new(theirs))
    }

    pub fn quo(&self, other: &Factors) -> Factors {
        let mut quotient: Vec<(Basic, Int)> = self.factors.clone();
        for (factor, n) in &other.factors {
            if let Some(q) = get(&quotient, factor) {
                let d: Int = q - n;
                if d <= Int::ZERO {
                    remove(&mut quotient, factor);
                } else {
                    set(&mut quotient, factor.clone(), d);
                }
            }
        }
        Factors::new(quotient)
    }

    pub fn gcd(&self, other: &Factors) -> Factors {
        Factors::new(
            self.factors
                .iter()
                .filter_map(|(f, n)| get(&other.factors, f).map(|m| (f.clone(), n.clone().min(m))))
                .collect(),
        )
    }

    pub fn pow(&self, n: &Int) -> Factors {
        Factors::new(self.factors.iter().map(|(f, e)| (f.clone(), e * n)).collect())
    }

    pub fn lcm(&self, other: &Factors) -> Factors {
        let mut factors: Vec<(Basic, Int)> = self.factors.clone();
        for (factor, n) in &other.factors {
            let value: Int = match get(&factors, factor) {
                Some(m) => n.clone().max(m),
                None => n.clone(),
            };
            set(&mut factors, factor.clone(), value);
        }
        Factors::new(factors)
    }
}

/// A commutative term as `coeff * numer / denom` (`Term`).
#[derive(Debug, Clone)]
pub struct Term {
    pub coeff: Basic,
    pub numer: Factors,
    pub denom: Factors,
}

impl Term {
    pub fn of(term: &Basic) -> PolyResult<Term> {
        if is_false(term, Predicate::commutative) {
            return Err(PolyError::Value("commutative expression expected".to_string()));
        }
        let (mut coeff, factors) = as_coeff_mul_tuple(term);
        let mut numer: Vec<(Basic, Int)> = Vec::new();
        let mut denominator: Vec<(Basic, Int)> = Vec::new();
        for factor in factors {
            let (mut base, n) = decompose_power_int(&factor)?;
            if base.is_add() {
                let (content, rest) = primitive(&base)?;
                base = rest;
                let scaled: Basic = mul(&[coeff.clone(), pow(&content, &Basic::integer(n.clone()))?])?;
                if scaled.is_number_class() {
                    coeff = scaled;
                }
            }
            if n > Int::ZERO {
                let total: Int = get(&numer, &base).unwrap_or(Int::ZERO) + n;
                set(&mut numer, base, total);
            } else {
                let total: Int = get(&denominator, &base).unwrap_or(Int::ZERO) - n;
                set(&mut denominator, base, total);
            }
        }
        Ok(Term {
            coeff,
            numer: Factors::new(numer),
            denom: Factors::new(denominator),
        })
    }

    pub fn as_expr(&self) -> PolyResult<Basic> {
        mul(&[
            self.coeff.clone(),
            self.numer.as_expr()?,
            pow(&self.denom.as_expr()?, &Basic::negative_one())?,
        ])
    }

    pub fn mul(&self, other: &Term) -> PolyResult<Term> {
        let coeff: Basic = mul(&[self.coeff.clone(), other.coeff.clone()])?;
        let (numer, denominator) = self.numer.mul(&other.numer).normal(&self.denom.mul(&other.denom));
        Ok(Term {
            coeff: as_number(coeff),
            numer,
            denom: denominator,
        })
    }

    pub fn inv(&self) -> PolyResult<Term> {
        let inverse: Basic = pow(&self.coeff, &Basic::negative_one())?;
        Ok(Term {
            coeff: as_number(inverse),
            numer: self.denom.clone(),
            denom: self.numer.clone(),
        })
    }

    pub fn quo(&self, other: &Term) -> PolyResult<Term> {
        self.mul(&other.inv()?)
    }

    pub fn gcd(&self, other: &Term) -> Term {
        Term {
            coeff: number_gcd(&self.coeff, &other.coeff),
            numer: self.numer.gcd(&other.numer),
            denom: self.denom.gcd(&other.denom),
        }
    }

    pub fn lcm(&self, other: &Term) -> PolyResult<Term> {
        Ok(Term {
            coeff: number_lcm(&self.coeff, &other.coeff)?,
            numer: self.numer.lcm(&other.numer),
            denom: self.denom.lcm(&other.denom),
        })
    }
}

// ---------------------------------------------------------------------
// gcd_terms

/// `(content, numerator, denominator)` of a sum of terms (`_gcd_terms`).
fn gcd_terms_parts(terms: &[Basic], isprimitive: bool, fraction: bool) -> PolyResult<(Basic, Basic, Basic)> {
    let mut parsed: Vec<Term> = Vec::new();
    for t in terms {
        if !(t.is_number_class() && is_rational_value(t, 0)) {
            parsed.push(Term::of(t)?);
        }
    }
    if parsed.is_empty() {
        return Ok((Basic::zero(), Basic::zero(), Basic::one()));
    }
    let (mut content, mut numer, denominator): (Basic, Basic, Basic);
    if parsed.len() == 1 {
        content = parsed[0].coeff.clone();
        numer = parsed[0].numer.as_expr()?;
        denominator = parsed[0].denom.as_expr()?;
    } else {
        let mut common: Term = parsed[0].clone();
        for term in &parsed[1..] {
            common = common.gcd(term);
        }
        let mut quotients: Vec<Term> = Vec::new();
        for term in &parsed {
            quotients.push(term.quo(&common)?);
        }
        let mut numers: Vec<Basic> = Vec::new();
        if fraction {
            let mut lcm_denom: Factors = quotients[0].denom.clone();
            for term in &quotients[1..] {
                lcm_denom = lcm_denom.lcm(&term.denom);
            }
            for term in &quotients {
                numers.push(mul(&[
                    term.coeff.clone(),
                    term.numer.mul(&lcm_denom.quo(&term.denom)).as_expr()?,
                ])?);
            }
            denominator = lcm_denom.as_expr()?;
        } else {
            for term in &quotients {
                numers.push(term.as_expr()?);
            }
            denominator = Basic::one();
        }
        content = common.as_expr()?;
        numer = add(&numers)?;
    }
    if !isprimitive && numer.is_add() {
        let (c, rest) = primitive(&numer)?;
        numer = rest;
        content = mul(&[content, c])?;
    }
    Ok((content, numer, denominator))
}

/// The noncommutative parts of the terms replaced by dummies (`_mask`).
fn mask(terms: &[Basic]) -> PolyResult<(Vec<Basic>, HashMap<Basic, Basic>)> {
    let mut masked: Vec<Basic> = Vec::new();
    let mut replacements: HashMap<Basic, Basic> = HashMap::new();
    for t in terms {
        if !is_false(t, Predicate::commutative) {
            masked.push(t.clone());
            continue;
        }
        let parts: Vec<Basic> = factors_of(t);
        let mut c: Vec<Basic> = parts
            .iter()
            .filter(|f| !is_false(f, Predicate::commutative))
            .cloned()
            .collect();
        let nc: Vec<Basic> = parts
            .iter()
            .filter(|f| is_false(f, Predicate::commutative))
            .cloned()
            .collect();
        let d: Basic = Dummy::new("Dummy", &[]).0;
        replacements.insert(d.clone(), mul(&nc)?);
        c.push(d);
        masked.push(mul(&c)?);
    }
    Ok((masked, replacements))
}

/// `gcd_terms` of a sum (`_gcd_terms_sum`).
pub fn gcd_terms_sum(terms: &[Basic], isprimitive: bool, clear: bool, fraction: bool) -> PolyResult<Basic> {
    let (masked, replacements) = mask(terms)?;
    let (content, mut numer, denominator) = gcd_terms_parts(&masked, isprimitive, fraction)?;
    if !replacements.is_empty() {
        numer = numer.xreplace(&replacements);
    }
    let (mut coeff, factors) = as_coeff_mul(&content);
    if !clear {
        let (c, rest) = as_coeff_mul(&coeff);
        if !is_integer_class(&c) && numer.is_add() {
            let (n, d) = as_numer_denom(&c)?;
            let divided: Basic = mul(&[numer.clone(), pow(&d, &Basic::negative_one())?])?;
            if divided.is_add() && divided.args().iter().any(|a| is_integer_class(&as_coeff_mul(a).0)) {
                numer = divided;
                coeff = as_number(mul(&[n, rest])?);
            }
        }
    }
    let rest: Basic = mul(&[factors, numer, pow(&denominator, &Basic::negative_one())?])?;
    keep_coeff_with(&coeff, &rest, clear, false)
}

/// The terms put over a common denominator with their content and their
/// common factors taken out (`gcd_terms`).
pub fn gcd_terms(e: &Basic, isprimitive: bool, clear: bool, fraction: bool) -> PolyResult<Basic> {
    let _evaluating = crate::core::parameters::evaluating();
    if e.is_add() {
        return gcd_terms_sum(e.args(), isprimitive, clear, fraction);
    }
    if e.args().is_empty() {
        return Ok(e.clone());
    }
    if e.is_mul() {
        let (c, factors) = as_coeff_mul_tuple(e);
        let mut parts: Vec<Basic> = Vec::new();
        for f in &factors {
            parts.push(gcd_terms(f, isprimitive, clear, fraction)?);
        }
        return keep_coeff_with(&c, &mul(&parts)?, clear, false);
    }
    let mut args: Vec<Basic> = Vec::new();
    for a in e.args() {
        args.push(gcd_terms(a, isprimitive, clear, fraction)?);
    }
    rebuild_evaluated(e, args)
}

// ---------------------------------------------------------------------
// as_content_primitive

/// SymPy's rule for `clear=False`: a fractional content is taken out of a
/// sum only when every term has a fractional coefficient (`_clearable`).
fn clearable(e: &Basic) -> bool {
    e.args()
        .iter()
        .all(|a| as_coeff_mul(a).0.as_rational().is_some_and(|v| !v.is_int()))
}

/// A positive rational content and the rest (`as_content_primitive`).
pub fn as_content_primitive(e: &Basic, radical: bool, clear: bool) -> PolyResult<(Basic, Basic)> {
    match e.head() {
        Head::Rational { value, .. } => {
            if value.is_zero() {
                return Ok((Basic::one(), e.clone()));
            }
            let magnitude: Rat = if rat_is_negative(value) {
                -value.clone()
            } else {
                value.clone()
            };
            // number_from_fraction(|p|/q): an integer content is an Integer
            let content: Basic = Basic::from_rational(magnitude);
            Ok((content, Basic::int(if rat_is_negative(value) { -1 } else { 1 })))
        }
        Head::Add => add_content_primitive(e, radical, clear),
        Head::Mul => {
            let mut content: Rat = Rat::ONE;
            let mut primitives: Vec<Basic> = Vec::new();
            for a in e.args() {
                let (c, p) = as_content_primitive(a, radical, clear)?;
                if let Some(v) = c.as_rational() {
                    content *= v.clone();
                }
                if !(is_integer_class(&p) && is_rational_value(&p, 1)) {
                    primitives.push(p);
                }
            }
            Ok((Basic::from_rational(content), mul(&primitives)?))
        }
        Head::Pow => pow_content_primitive(e, radical, clear),
        _ => Ok((Basic::one(), e.clone())),
    }
}

fn add_content_primitive(e: &Basic, radical: bool, clear: bool) -> PolyResult<(Basic, Basic)> {
    let mut rebuilt: Vec<Basic> = Vec::new();
    for t in e.args() {
        let (c, p) = as_content_primitive(t, radical, clear)?;
        rebuilt.push(mul(&[c, p])?);
    }
    if rebuilt.as_slice() != e.args() {
        let total: Basic = add(&rebuilt)?;
        if total.is_add() && total != *e {
            return as_content_primitive(&total, radical, clear);
        }
    }
    let (c, p) = primitive(e)?;
    let cv: Rat = c.as_rational().expect("a rational content").clone();
    let radicals = |x: Basic| -> PolyResult<Basic> {
        if radical {
            common_radicals(&x)
        } else {
            Ok(x)
        }
    };
    if clear || cv.is_int() || clearable(e) {
        return Ok((c, radicals(p)?));
    }
    if numer(&cv) == Int::ONE {
        return Ok((Basic::one(), radicals(e.clone())?));
    }
    let inverse: Basic = Basic::from_rational(rat_from_parts(Int::ONE, numer(&cv)));
    let mut terms: Vec<Basic> = Vec::new();
    for t in e.args() {
        terms.push(mul(&[inverse.clone(), t.clone()])?);
    }
    Ok((Basic::integer(numer(&cv)), radicals(add(&terms)?)?))
}

/// `prim` with the radicals of integers common to all its terms taken out
/// (`_common_radicals`): for each root index `q` present in every term,
/// the gcd `g` of the products of the `q`-th roots, `g**(1/q)`.
fn common_radicals(prim: &Basic) -> PolyResult<Basic> {
    if !prim.is_add() {
        return Ok(prim.clone());
    }
    let mut radicals: Vec<std::collections::BTreeMap<Int, Int>> = Vec::new();
    let mut common: Option<std::collections::BTreeSet<Int>> = None;
    for term in prim.args() {
        let mut products: std::collections::BTreeMap<Int, Int> = std::collections::BTreeMap::new();
        for f in factors_of(term) {
            if f.is_pow() {
                let (b, ex) = (&f.args()[0], &f.args()[1]);
                if let (Some(ev), true) = (ex.as_rational(), is_integer_class(b)) {
                    let p: Int = numer(ev);
                    if p > Int::ZERO {
                        let base: Int = abs(&numer(b.as_rational().expect("an integer")));
                        let power: Int = base.pow(usize::try_from(&p).map_err(|_| not_ported("a huge radical"))?);
                        let entry = products.entry(denom(ev)).or_insert(Int::ONE);
                        *entry = &*entry * &power;
                    }
                }
            }
        }
        if products.is_empty() {
            return Ok(prim.clone());
        }
        let keys: std::collections::BTreeSet<Int> = products.keys().cloned().collect();
        let both: std::collections::BTreeSet<Int> = match common {
            None => keys,
            Some(c) => c.intersection(&keys).cloned().collect(),
        };
        if both.is_empty() {
            return Ok(prim.clone());
        }
        common = Some(both);
        radicals.push(products);
    }
    let Some(common) = common else { return Ok(prim.clone()) };
    let mut taken: Vec<Basic> = Vec::new();
    for q in &common {
        let mut g: Int = Int::ZERO;
        for r in &radicals {
            g = gcd(&g, &r[q]);
        }
        if g != Int::ONE {
            taken.push(pow(
                &Basic::integer(g),
                &Basic::from_rational(rat_from_parts(Int::ONE, q.clone())),
            )?);
        }
    }
    if taken.is_empty() {
        return Ok(prim.clone());
    }
    let big_g: Basic = mul(&taken)?;
    let inverse: Basic = pow(&big_g, &Basic::negative_one())?;
    let mut terms: Vec<Basic> = Vec::new();
    for t in prim.args() {
        terms.push(mul(&[t.clone(), inverse.clone()])?);
    }
    mul(&[big_g, add(&terms)?])
}

fn pow_content_primitive(e: &Basic, radical: bool, clear: bool) -> PolyResult<(Basic, Basic)> {
    let (b0, e0) = as_base_exp(e)?;
    let (bc, bp) = as_content_primitive(&b0, radical, clear)?;
    let b: Basic = keep_coeff(&bc, &bp)?;
    let (ce, pe) = as_content_primitive(&e0, radical, clear)?;
    if let Some(bv) = b.as_rational() {
        let (h, t) = as_coeff_add(&pe);
        if let (Some(hv), Some(cev)) = (h.as_rational(), ce.as_rational()) {
            if !bv.is_zero() {
                let ceh: Rat = cev * hv;
                let mut c: Basic = pow(&b, &Basic::from_rational(ceh.clone()))?;
                let mut r: Basic = Basic::zero();
                if c.as_rational().is_none() {
                    let (p, q) = (numer(&ceh), denom(&ceh));
                    c = pow(&b, &Basic::integer(div_floor(&p, &q)))?;
                    r = Basic::integer(mod_floor(&p, &q));
                }
                if c.as_rational().is_some() {
                    let shift: Basic = mul(&[
                        r,
                        pow(&ce, &Basic::negative_one())?,
                        Basic::from_rational(rat_from_parts(Int::ONE, denom(&ceh))),
                    ])?;
                    return Ok((c, pow(&b, &keep_coeff(&ce, &add(&[t, shift])?)?)?));
                }
            }
        }
    }
    let exponent: Basic = keep_coeff(&ce, &pe)?;
    if exponent.as_rational().is_some() && b.is_mul() {
        let (h2, t2) = as_content_primitive(&b, radical, clear)?;
        let (c2, m2) = as_coeff_mul(&pow(&h2, &exponent)?);
        let (m3, me) = as_base_exp(&m2)?;
        if c2.is_number_class() && ((is_integer_class(&m3) && is_rational_value(&m3, 1)) || me == exponent) {
            return Ok((c2, pow(&keep_coeff(&m3, &t2)?, &exponent)?));
        }
    }
    Ok((Basic::one(), pow(&b, &exponent)?))
}

// ---------------------------------------------------------------------
// factor_terms

// PORTED FROM SYMPY: sympy/core/exprtools.py:_factor_sum_int
/// The factors free of the variables taken out of a sum, `None` when `e`
/// is not a sum (`_FactorTerms._factor_sum`).
fn factor_sum(e: &Basic, radical: bool, clear: bool, fraction: bool, sign: bool) -> PolyResult<Option<Basic>> {
    if !matches!(e.head(), Head::Sum) {
        return Ok(None);
    }
    let result: &Basic = &e.args()[0];
    if *result == Basic::zero() {
        return Ok(Some(Basic::zero()));
    }
    let wrt: Vec<Basic> = crate::concrete::expr_with_limits::limits(e)
        .into_iter()
        .map(|l| l.0)
        .collect();
    let f: Basic = factor_terms(result, radical, clear, fraction, sign)?;
    let depends = |t: &Basic| wrt.iter().any(|w| t.has(w));
    // as_independent(*wrt): the terms of a sum, the factors of a product
    let (i, d) = if f.is_add() {
        let (free, bound): (Vec<Basic>, Vec<Basic>) = f.args().iter().cloned().partition(|t| !depends(t));
        (add(&free)?, add(&bound)?)
    } else if f.is_mul() {
        let (free, bound): (Vec<Basic>, Vec<Basic>) = f.args().iter().cloned().partition(|t| !depends(t));
        (mul(&free)?, mul(&bound)?)
    } else if depends(&f) {
        (Basic::one(), f.clone())
    } else {
        (f.clone(), Basic::one())
    };
    let lims: Vec<Basic> = e.args()[1..].to_vec();
    if f.is_add() {
        let ones: Basic = crate::concrete::expr_with_limits::sum_(&Basic::one(), &lims)?;
        return Ok(Some(add(&[
            mul(&[i, ones])?,
            crate::concrete::expr_with_limits::sum_(&d, &lims)?,
        ])?));
    }
    Ok(Some(mul(&[i, crate::concrete::expr_with_limits::sum_(&d, &lims)?])?))
}

/// The common factors of the terms taken out, in every node
/// (`factor_terms`).
pub fn factor_terms(e: &Basic, radical: bool, clear: bool, fraction: bool, sign: bool) -> PolyResult<Basic> {
    let _evaluating = crate::core::parameters::evaluating();
    if e.args().is_empty() {
        return Ok(e.clone());
    }
    let not_expr: bool =
        crate::core::logic::is_boolean(e) || crate::sets::sets::is_set(e) || crate::series::nodes::is_basic_only(e);
    if e.is_pow() || matches!(e.head(), Head::Function(_) | Head::Undefined(_) | Head::Tuple) || not_expr {
        let mut new: Vec<Basic> = Vec::new();
        for a in e.args() {
            new.push(factor_terms(a, radical, clear, fraction, sign)?);
        }
        return if new.as_slice() == e.args() {
            Ok(e.clone())
        } else {
            rebuild_evaluated(e, new)
        };
    }
    if let Some(factored) = factor_sum(e, radical, clear, fraction, sign)? {
        return Ok(factored);
    }
    let (mut content, mut p) = as_content_primitive(e, radical, clear)?;
    if p.is_add() {
        let mut terms: Vec<Basic> = Vec::new();
        for a in p.args() {
            terms.push(factor_terms(a, radical, clear, fraction, sign)?);
        }
        let mut all_negative: bool = true;
        for t in &terms {
            if extract_multiplicatively(&as_coeff_mul(t).0, &Basic::negative_one())?.is_none() {
                all_negative = false;
                break;
            }
        }
        if all_negative {
            content = as_number(mul(&[content, Basic::negative_one()])?);
            let mut negated: Vec<Basic> = Vec::new();
            for t in terms {
                negated.push(mul(&[Basic::negative_one(), t])?);
            }
            terms = negated;
        }
        let mut special: HashMap<Basic, Basic> = HashMap::new();
        for t in terms.iter_mut() {
            let (_, exponent) = as_base_exp(t)?;
            if exponent.is_mul() && exponent != mul(exponent.args())? {
                let d: Basic = Dummy::new("Dummy", &[]).0;
                special.insert(d.clone(), t.clone());
                *t = d;
            }
        }
        let sum: Basic = if terms.len() > 1 {
            Basic::new(Head::Add, terms)
        } else {
            terms.remove(0)
        };
        let factored: Basic = gcd_terms(&sum, true, clear, fraction)?;
        p = if special.is_empty() {
            factored
        } else {
            factored.xreplace(&special)
        };
    } else if !p.args().is_empty() {
        let mut new: Vec<Basic> = Vec::new();
        for a in p.args() {
            new.push(factor_terms(a, radical, clear, fraction, sign)?);
        }
        p = rebuild_evaluated(&p, new)?;
    }
    keep_coeff_with(&content, &p, clear, sign)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::printing::sstr;
    use crate::core::Symbol;

    #[test]
    fn noncommutative_sums() {
        let x: Basic = Symbol::new("x", &[]).0;
        let nc = |name: &str| Symbol::new(name, &[(Predicate::commutative, false)]).0;
        let (a, b): (Basic, Basic) = (nc("A"), nc("B"));
        let m = |fs: &[&Basic]| mul(&fs.iter().map(|f| (*f).clone()).collect::<Vec<Basic>>()).unwrap();
        let show = |terms: &[Basic]| sstr(&factor_nc(&add(terms).unwrap()).unwrap());
        assert_eq!(show(&[m(&[&x, &a]), m(&[&x, &b])]), "x*(A + B)");
        let two: Basic = Basic::int(2);
        let (a2, b2): (Basic, Basic) = (pow(&a, &two).unwrap(), pow(&b, &two).unwrap());
        assert_eq!(
            show(&[
                a2,
                m(&[&Basic::negative_one(), &a, &b]),
                m(&[&Basic::negative_one(), &b, &a]),
                b2
            ]),
            "(A - B)**2"
        );
        assert_eq!(show(&[m(&[&a, &b, &x]), m(&[&a, &x])]), "x*A*(1 + B)");
    }

    #[test]
    fn huge_exponents() {
        // the exponents were machine integers
        let x: Basic = Symbol::new("x", &[]).0;
        let n: Basic = Basic::integer(Int::from(10).pow(30));
        let e: Basic = add(&[pow(&x, &n).unwrap(), x.clone()]).unwrap();
        let expected: String = format!("x*(x**{} + 1)", Int::from(10).pow(30) - Int::ONE);
        assert_eq!(sstr(&factor_terms(&e, false, false, false, true).unwrap()), expected);
    }

    #[test]
    fn docstring_examples() {
        let x: Basic = Symbol::new("x", &[]).0;
        let y: Basic = Symbol::new("y", &[]).0;
        let show = |e: PolyResult<Basic>| sstr(&e.unwrap());
        let two_x_four_y: Basic = add(&[
            mul(&[Basic::int(2), x.clone()]).unwrap(),
            mul(&[Basic::int(4), y.clone()]).unwrap(),
        ])
        .unwrap();
        assert_eq!(
            show(factor_terms(&two_x_four_y, false, false, false, true)),
            "2*(x + 2*y)"
        );
        let xy_x: Basic = add(&[mul(&[x.clone(), y.clone()]).unwrap(), x.clone()]).unwrap();
        assert_eq!(show(factor_terms(&xy_x, false, false, false, true)), "x*(y + 1)");
        let minus: Basic = add(&[
            mul(&[Basic::negative_one(), x.clone()]).unwrap(),
            mul(&[Basic::negative_one(), y.clone()]).unwrap(),
        ])
        .unwrap();
        assert_eq!(show(factor_terms(&minus, false, false, false, true)), "-(x + y)");
        let quarter: Basic = add(&[
            mul(&[Basic::half(), x.clone()]).unwrap(),
            mul(&[Basic::from_rational(rat(1, 4)), y.clone()]).unwrap(),
        ])
        .unwrap();
        assert_eq!(show(gcd_terms(&quarter, false, true, true)), "(2*x + y)/4");
        assert_eq!(
            decompose_power(&pow(&x, &Basic::from_rational(rat(3, 2))).unwrap())
                .unwrap()
                .1,
            3
        );
    }
}

/// SymPy's `Factors` of an expression with any exponents: `{base:
/// exponent}` in the order of first occurrence, `I` counted, rationals
/// split into numerator and denominator (`ExprFactors`).
#[derive(Clone, Debug, PartialEq)]
pub struct ExprFactors {
    pub factors: Vec<(Basic, Basic)>,
}

fn ef_get<'a>(factors: &'a [(Basic, Basic)], k: &Basic) -> Option<&'a Basic> {
    factors.iter().find(|(f, _)| f == k).map(|(_, e)| e)
}

fn ef_set(factors: &mut Vec<(Basic, Basic)>, k: Basic, v: Basic) {
    match factors.iter().position(|(f, _)| *f == k) {
        Some(i) => factors[i].1 = v,
        None => factors.push((k, v)),
    }
}

fn ef_del(factors: &mut Vec<(Basic, Basic)>, k: &Basic) {
    factors.retain(|(f, _)| f != k);
}

fn is_number_zero(e: &Basic) -> bool {
    e.is_number_class() && *e == Basic::zero()
}

impl ExprFactors {
    pub fn new(factors: Vec<(Basic, Basic)>) -> ExprFactors {
        ExprFactors { factors }
    }

    /// The factors of an expression (`ExprFactors.of`).
    pub fn of(e: &Basic) -> PolyResult<ExprFactors> {
        use super::assumptions::Predicate;
        if e.is_number_class() {
            return Self::of_number(e);
        }
        if e.args().is_empty() {
            return Ok(ExprFactors::new(vec![(e.clone(), Basic::one())]));
        }
        let all: Vec<Basic> = super::expr::factors_of(e);
        let commutative: Vec<Basic> = all
            .iter()
            .filter(|f| !super::expr::is_false(f, Predicate::commutative))
            .cloned()
            .collect();
        let noncommutative: Vec<Basic> = all
            .iter()
            .filter(|f| super::expr::is_false(f, Predicate::commutative))
            .cloned()
            .collect();
        let unit: Basic = Basic::imaginary_unit();
        let units: i64 = commutative.iter().filter(|f| **f == unit).count() as i64;
        let rest: Vec<Basic> = commutative.into_iter().filter(|f| *f != unit).collect();
        let mut powers: Vec<(Basic, Basic)> = match rest.len() {
            0 => Vec::new(),
            1 => super::expr::as_powers_dict(&rest[0])?,
            _ => super::expr::as_powers_dict(&super::mul::raw_mul(rest))?,
        };
        let keys: Vec<Basic> = powers.iter().map(|(k, _)| k.clone()).collect();
        for f in keys {
            let Some(v) = f
                .as_rational()
                .filter(|v| f.is_rational_class() && !v.is_int())
                .cloned()
            else {
                continue;
            };
            let ex: Basic = ef_get(&powers, &f).expect("present").clone();
            let (p, q) = (Basic::integer(numer(&v)), Basic::integer(denom(&v)));
            let pv: Basic = super::add::add(&[ef_get(&powers, &p).cloned().unwrap_or_else(Basic::zero), ex.clone()])?;
            ef_set(&mut powers, p, pv);
            let qv: Basic = super::add::add(&[
                ef_get(&powers, &q).cloned().unwrap_or_else(Basic::zero),
                super::mul::neg(&ex)?,
            ])?;
            ef_set(&mut powers, q, qv);
            ef_del(&mut powers, &f);
        }
        if units != 0 {
            let v: Basic = super::add::add(&[
                ef_get(&powers, &unit).cloned().unwrap_or_else(Basic::zero),
                Basic::int(units),
            ])?;
            ef_set(&mut powers, unit, v);
        }
        if !noncommutative.is_empty() {
            ef_set(&mut powers, super::mul::raw_mul(noncommutative), Basic::one());
        }
        Ok(ExprFactors::new(powers))
    }

    fn of_number(n: &Basic) -> PolyResult<ExprFactors> {
        if *n == Basic::zero() {
            return Ok(ExprFactors::new(vec![(Basic::zero(), Basic::one())]));
        }
        if *n == Basic::one() {
            return Ok(ExprFactors::new(vec![]));
        }
        let mut result: Vec<(Basic, Basic)> = Vec::new();
        let mut value: Basic = n.clone();
        if super::expr::is_true(&value, super::assumptions::Predicate::negative) {
            result.push((Basic::negative_one(), Basic::one()));
            let negated: Basic = super::mul::neg(&value)?;
            if negated.is_number_class() {
                value = negated;
            }
        }
        if !(super::expr::is_integer_class(&value) && value == Basic::one()) {
            match value.as_rational().filter(|v| value.is_rational_class() && !v.is_int()) {
                Some(v) => {
                    if !numer(v).is_one() {
                        result.push((Basic::integer(numer(v)), Basic::one()));
                    }
                    result.push((Basic::integer(denom(v)), Basic::negative_one()));
                }
                None => result.push((value, Basic::one())),
            }
        }
        Ok(ExprFactors::new(result))
    }

    pub fn is_zero(&self) -> bool {
        self.factors.len() == 1 && ef_get(&self.factors, &Basic::zero()).is_some()
    }

    pub fn is_one(&self) -> bool {
        self.factors.is_empty()
    }

    pub fn contains(&self, k: &Basic) -> bool {
        ef_get(&self.factors, k).is_some()
    }

    pub fn as_expr(&self) -> PolyResult<Basic> {
        let mut args: Vec<Basic> = Vec::new();
        for (factor, exponent) in &self.factors {
            if *exponent != Basic::one() {
                if super::expr::is_integer_class(exponent) {
                    let (b, e) = super::expr::as_base_exp(factor)?;
                    args.push(super::power::pow(&b, &super::mul::keep_coeff(exponent, &e)?)?);
                } else {
                    args.push(super::power::pow(factor, exponent)?);
                }
            } else {
                args.push(factor.clone());
            }
        }
        super::mul::mul(&args)
    }

    /// `self` and `other` with the common factors cancelled (`normal`).
    pub fn normal(&self, other: &ExprFactors) -> PolyResult<(ExprFactors, ExprFactors)> {
        use super::assumptions::Predicate;
        let mut mine: Vec<(Basic, Basic)> = self.factors.clone();
        let mut theirs: Vec<(Basic, Basic)> = other.factors.clone();
        for (factor, self_exp) in &self.factors {
            let Some(other_exp) = ef_get(&other.factors, factor).cloned() else {
                continue;
            };
            let exp: Basic = super::add::sub(self_exp, &other_exp)?;
            if is_number_zero(&exp) {
                ef_del(&mut mine, factor);
                ef_del(&mut theirs, factor);
            } else if exp.is_number_class() {
                if super::expr::is_true(&exp, Predicate::positive) {
                    ef_set(&mut mine, factor.clone(), exp);
                    ef_del(&mut theirs, factor);
                } else {
                    ef_del(&mut mine, factor);
                    ef_set(&mut theirs, factor.clone(), super::mul::neg(&exp)?);
                }
            } else if let Some(r) = super::expr::extract_additively(self_exp, &other_exp)? {
                if !is_number_zero(&r) {
                    ef_set(&mut mine, factor.clone(), r);
                    ef_del(&mut theirs, factor);
                } else {
                    ef_del(&mut mine, factor);
                    ef_del(&mut theirs, factor);
                }
            } else {
                let mut other_exp: Basic = other_exp;
                let (sc, sa) = super::expr::as_coeff_add(self_exp);
                if !is_number_zero(&sc) {
                    let (oc, oa) = super::expr::as_coeff_add(&other_exp);
                    let diff: Basic = super::add::sub(&sc, &oc)?;
                    let current = |m: &Vec<(Basic, Basic)>| ef_get(m, factor).cloned().expect("present");
                    if super::expr::is_true(&diff, Predicate::positive) {
                        let v: Basic = super::add::sub(&current(&mine), &oc)?;
                        ef_set(&mut mine, factor.clone(), v);
                        other_exp = oa;
                    } else if super::expr::is_true(&diff, Predicate::negative) {
                        let v: Basic = super::add::sub(&current(&mine), &sc)?;
                        ef_set(&mut mine, factor.clone(), v);
                        let w: Basic = super::add::sub(&current(&theirs), &sc)?;
                        ef_set(&mut theirs, factor.clone(), w);
                        other_exp = super::add::sub(&oa, &diff)?;
                    } else {
                        ef_set(&mut mine, factor.clone(), sa);
                        other_exp = oa;
                    }
                }
                if !is_number_zero(&other_exp) {
                    ef_set(&mut theirs, factor.clone(), other_exp);
                } else {
                    ef_del(&mut theirs, factor);
                }
            }
        }
        Ok((ExprFactors::new(mine), ExprFactors::new(theirs)))
    }

    /// SymPy's `Factors.quo` (`quo`).
    pub fn quo(&self, other: &ExprFactors) -> PolyResult<ExprFactors> {
        use super::assumptions::Predicate;
        let mut quotient: Vec<(Basic, Basic)> = self.factors.clone();
        for (factor, exp) in &other.factors {
            let Some(current) = ef_get(&quotient, factor).cloned() else {
                continue;
            };
            let d: Basic = super::add::sub(&current, exp)?;
            if d.is_number_class() {
                if !super::expr::is_true(&d, Predicate::positive) {
                    ef_del(&mut quotient, factor);
                }
                if !super::expr::is_true(&d, Predicate::negative) && !is_number_zero(&d) {
                    ef_set(&mut quotient, factor.clone(), d);
                }
            } else if let Some(r) = super::expr::extract_additively(&current, exp)? {
                if is_number_zero(&r) {
                    ef_del(&mut quotient, factor);
                } else {
                    ef_set(&mut quotient, factor.clone(), r);
                }
            }
        }
        Ok(ExprFactors::new(quotient))
    }

    /// The smaller exponents where their difference has a known sign
    /// (`gcd`).
    pub fn gcd(&self, other: &ExprFactors) -> PolyResult<ExprFactors> {
        if other.is_zero() {
            return Ok(self.clone());
        }
        let mut result: Vec<(Basic, Basic)> = Vec::new();
        for (factor, exp) in &self.factors {
            if let Some(o) = ef_get(&other.factors, factor) {
                match super::expr::is(&super::add::sub(exp, o)?, super::assumptions::Predicate::negative) {
                    Some(true) => result.push((factor.clone(), exp.clone())),
                    Some(false) => result.push((factor.clone(), o.clone())),
                    None => {}
                }
            }
        }
        Ok(ExprFactors::new(result))
    }
}

// ---------------------------------------------------------------------
// factor_nc

// PORTED FROM SYMPY: sympy/core/exprtools.py:_mask_nc (SymPy 1.14, BSD license; through
// sympy_extras/core/exprtools.py)
/// `eq` with its noncommutative objects replaced by dummies: a single
/// noncommutative symbol or object by a commutative dummy (it then factors
/// as usual), the other objects by noncommutative dummies; with the mapping
/// back and the noncommutative symbols (`_mask_nc`).
#[allow(clippy::type_complexity)]
fn mask_nc(eq: &Basic) -> PolyResult<(Basic, Vec<(Basic, Basic)>, Vec<Basic>)> {
    let mut counter: usize = 0;
    let mut dummy = |given: &[(Predicate, bool)]| -> Basic {
        let d: Basic = Dummy::new(&format!("mask{}", counter), given).0;
        counter += 1;
        d
    };
    if !is_false(eq, Predicate::commutative) {
        return Ok((eq.clone(), Vec::new(), Vec::new()));
    }
    let mut objects: Vec<Basic> = Vec::new();
    let mut symbols: Vec<Basic> = Vec::new();
    // (the nodes under a noncommutative symbol or object are skipped)
    let mut stack: Vec<Basic> = vec![eq.clone()];
    while let Some(a) = stack.pop() {
        if super::expr::is_expr(&a) && is_false(&a, Predicate::commutative) {
            if a.is_symbol() {
                if !symbols.contains(&a) {
                    symbols.push(a);
                }
                continue;
            }
            if !(a.is_add() || a.is_mul() || a.is_pow()) {
                if !objects.contains(&a) {
                    objects.push(a);
                }
                continue;
            }
        }
        stack.extend(a.args().iter().cloned());
    }
    let mut rep: Vec<(Basic, Basic)> = Vec::new();
    // a single noncommutative symbol or object factors as usual (polys would
    // complain): a commutative dummy
    if objects.len() == 1 && symbols.is_empty() {
        rep.extend(objects.pop().map(|o| (o, dummy(&[]))));
    } else if symbols.len() == 1 && objects.is_empty() {
        rep.extend(symbols.pop().map(|s| (s, dummy(&[]))));
    }
    // the other noncommutative objects: noncommutative dummies
    objects.sort_by_cached_key(super::sorting::sort_key);
    for n in objects {
        let nc: Basic = dummy(&[(Predicate::commutative, false)]);
        rep.push((n, nc.clone()));
        symbols.push(nc);
    }
    let masked: Basic = super::subs::subs_pairs(eq, &rep)?;
    symbols.sort_by_cached_key(super::sorting::sort_key);
    let back: Vec<(Basic, Basic)> = rep.into_iter().map(|(k, v)| (v, k)).collect();
    Ok((masked, back, symbols))
}

/// `Mul._from_args`: the product as it is.
fn product_as_is(factors: &[Basic]) -> Basic {
    match factors {
        [] => Basic::one(),
        [f] => f.clone(),
        _ => Basic::new(Head::Mul, factors.to_vec()),
    }
}

/// SymPy's `args_cnc`: the commutative prefix of the factors, its negative
/// number as `-1` and its opposite, and the rest.
fn commutative_prefix(t: &Basic) -> PolyResult<(Vec<Basic>, Vec<Basic>)> {
    let factors: Vec<Basic> = factors_of(t);
    let k: usize = factors
        .iter()
        .position(|f| !super::expr::is_true(f, Predicate::commutative))
        .unwrap_or(factors.len());
    let mut commutative: Vec<Basic> = factors[..k].to_vec();
    if let Some(first) = commutative.first().cloned() {
        if first.is_number_class()
            && super::expr::is_true(&first, Predicate::extended_negative)
            && first != Basic::negative_one()
        {
            commutative.splice(..1, [Basic::negative_one(), super::mul::neg(&first)?]);
        }
    }
    Ok((commutative, factors[k..].to_vec()))
}

/// The least exponent of the base of the first (or last) factors of the
/// noncommutative parts, when they are integer powers of the same base.
fn common_power(args: &[(Vec<Basic>, Vec<Basic>)], last: bool) -> PolyResult<Option<(Basic, Int)>> {
    let end = |nc: &[Basic]| if last { nc.last().cloned() } else { nc.first().cloned() };
    let mut found: Option<(Basic, Int)> = None;
    for (_, nc) in args {
        let Some(factor) = end(nc) else {
            return Ok(None);
        };
        let (b, e) = as_base_exp(&factor)?;
        if !is_integer_class(&e) {
            return Ok(None);
        }
        let Some(n) = e.as_rational().map(numer) else {
            return Ok(None);
        };
        found = Some(match found {
            None => (b, n),
            Some((base, least)) if base == b => (base, least.min(n)),
            Some(_) => return Ok(None),
        });
    }
    Ok(found)
}

/// The next permutation of the places in the lexicographic order, `false`
/// after the last one.
fn next_permutation(places: &mut [usize]) -> bool {
    let Some(i) = (1..places.len()).rev().find(|i| places[i - 1] < places[*i]) else {
        return false;
    };
    let pivot: usize = places[i - 1];
    if let Some(j) = (i..places.len()).rev().find(|j| places[*j] > pivot) {
        places.swap(i - 1, j);
    }
    places[i..].reverse();
    true
}

// PORTED FROM SYMPY: sympy/core/exprtools.py:factor_nc (SymPy 1.14, BSD license; through
// sympy_extras/core/exprtools.py)
/// The common factors of a noncommutative sum taken out: the commutative
/// gcd, the common noncommutative prefix and suffix (or common powers), the
/// rest factored as a commutative polynomial whose factors are put back in
/// an order which gives the sum (`factor_nc`).
pub fn factor_nc(expr: &Basic) -> PolyResult<Basic> {
    let _evaluating = crate::core::parameters::evaluating();
    use super::function::{expand_with, Hints};
    use super::subs::{subs_mapping, subs_pairs};
    use crate::polys::polytools::{factor, gcd_expr};
    if expr.args().is_empty() {
        return Ok(expr.clone());
    }
    if !expr.is_add() {
        let mut args: Vec<Basic> = Vec::new();
        for a in expr.args() {
            args.push(if super::expr::is_expr(a) {
                factor_nc(a)?
            } else {
                a.clone()
            });
        }
        return rebuild_evaluated(expr, args);
    }
    let none: Hints = Hints {
        mul: false,
        multinomial: false,
        power_base: false,
        power_exp: false,
        log: false,
        ..Hints::DEFAULT
    };
    let mut expanded: Vec<Basic> = Vec::new();
    for a in expr.args() {
        expanded.push(expand_with(
            a,
            true,
            Hints {
                power_exp: true,
                ..none
            },
        )?);
    }
    let e: Basic = add(&expanded)?;
    let (masked, rep, nc_symbols) = mask_nc(&e)?;
    if !rep.is_empty() {
        return subs_mapping(&factor(&masked, &[], false, false)?, &rep);
    }
    // the commutative and the noncommutative factors of the terms
    let mut args: Vec<(Vec<Basic>, Vec<Basic>)> = Vec::new();
    let terms: Vec<Basic> = if masked.is_add() {
        masked.args().to_vec()
    } else {
        vec![masked.clone()]
    };
    for t in &terms {
        args.push(commutative_prefix(t)?);
    }
    let one: Basic = Basic::one();
    let (mut c, mut g): (Basic, Basic) = (one.clone(), one.clone());
    let (mut left, mut right): (Basic, Basic) = (one.clone(), one.clone());
    let mut hit: bool = false;
    // a commutative gcd
    for (i, (commutative, _)) in args.iter().enumerate() {
        c = if i == 0 {
            product_as_is(commutative)
        } else if !commutative.is_empty() {
            gcd_expr(&c, &product_as_is(commutative), &[])?
        } else {
            one.clone()
        };
    }
    if c != one {
        hit = true;
        (c, g) = as_coeff_mul(&c);
        if g != one {
            for (commutative, _) in &mut args {
                let q: Basic = super::mul::div(&product_as_is(commutative), &g)?;
                *commutative = if q.is_mul() { q.args().to_vec() } else { vec![q] };
            }
        }
        for (commutative, _) in &mut args {
            match commutative.first_mut() {
                Some(first) => *first = super::mul::div(first, &c)?,
                None => commutative.push(super::mul::div(&one, &c)?),
            }
        }
    }
    // a common noncommutative prefix
    let mut common: Vec<Basic> = args.first().map(|(_, nc)| nc.clone()).unwrap_or_default();
    for (_, nc) in &args[1..] {
        let k: usize = common.iter().zip(nc).take_while(|(a, b)| a == b).count();
        common.truncate(k);
    }
    if !common.is_empty() {
        hit = true;
        left = mul(&common)?;
        for (_, nc) in &mut args {
            nc.drain(..common.len());
        }
    } else if let Some((b, least)) = common_power(&args, false)? {
        // a power which can be extracted
        hit = true;
        left = pow(&b, &Basic::integer(least.clone()))?;
        let inverse: Basic = pow(&b, &Basic::integer(-least))?;
        for (_, nc) in &mut args {
            nc[0] = mul(&[inverse.clone(), nc[0].clone()])?;
        }
    }
    // a common noncommutative suffix
    let mut common: Vec<Basic> = args.first().map(|(_, nc)| nc.clone()).unwrap_or_default();
    for (_, nc) in &args[1..] {
        let k: usize = common
            .iter()
            .rev()
            .zip(nc.iter().rev())
            .take_while(|(a, b)| a == b)
            .count();
        common.drain(..common.len() - k);
    }
    if !common.is_empty() {
        hit = true;
        right = mul(&common)?;
        for (_, nc) in &mut args {
            nc.truncate(nc.len() - common.len());
        }
    } else if let Some((b, least)) = common_power(&args, true)? {
        hit = true;
        right = pow(&b, &Basic::integer(least.clone()))?;
        let inverse: Basic = pow(&b, &Basic::integer(-least))?;
        for (_, nc) in &mut args {
            if let Some(last) = nc.last_mut() {
                *last = mul(&[last.clone(), inverse.clone()])?;
            }
        }
    }
    let mid: Basic = if hit {
        let mut sums: Vec<Basic> = Vec::new();
        for (commutative, nc) in &args {
            sums.push(mul(&[mul(commutative)?, mul(nc)?])?);
        }
        add(&sums)?
    } else {
        masked
    };
    // the symbols sorted so that the dummies come in the order of the
    // symbols (no factor -1 introduced: A**2 - B**2)
    let to_dummies: Vec<(Basic, Basic)> = nc_symbols
        .iter()
        .enumerate()
        .map(|(i, s)| (s.clone(), Dummy::new(&format!("nc_{:06}", i), &[]).0))
        .collect();
    let back: Vec<(Basic, Basic)> = to_dummies.iter().rev().map(|(s, d)| (d.clone(), s.clone())).collect();
    let (commuting, unmask, _) = mask_nc(&subs_pairs(&mid, &to_dummies)?)?;
    let factored: Basic = crate::simplify::powsimp::powsimp_default(&factor(&commuting, &[], false, false)?)?;
    let new_mid: Basic = subs_pairs(&subs_mapping(&factored, &unmask)?, &back)?;
    // the minimal hints to check the result
    let expand = |t: &Basic| {
        expand_with(
            t,
            true,
            Hints {
                mul: true,
                power_exp: true,
                multinomial: true,
                ..none
            },
        )
    };
    if new_mid.is_pow() {
        // the power of a noncommutative sum was found by commutative
        // factoring: it is kept only if it expands back to the sum
        // (sympy/sympy#6225: A**2 + 2*A*B + B**2 is not (A + B)**2)
        let candidate: Basic = mul(&[
            mul(&[mul(&[g.clone(), left.clone()])?, new_mid.clone()])?,
            right.clone(),
        ])?;
        if !is_false(&new_mid, Predicate::commutative) || expand(&candidate)? == expand(&super::mul::div(&e, &c)?)? {
            return keep_coeff(&c, &candidate);
        }
    }
    if new_mid.is_mul() {
        let mut commutative: Vec<Basic> = Vec::new();
        let mut noncommutative: Vec<Basic> = Vec::new();
        for f in new_mid.args() {
            if !is_false(f, Predicate::commutative) {
                commutative.push(f.clone());
                continue;
            }
            let (b, n) = as_base_exp(f)?;
            match n.as_rational().filter(|v| v.is_int() && **v > Rat::ZERO) {
                Some(v) => {
                    let count: usize =
                        usize::try_from(&numer(v)).map_err(|_| not_ported("a huge power in factor_nc"))?;
                    for _ in 0..count {
                        crate::timeout::check()?;
                        noncommutative.push(b.clone());
                    }
                }
                None => noncommutative.push(f.clone()),
            }
        }
        let before: Basic = mul(&[mul(&[g.clone(), mul(&commutative)?])?, left.clone()])?;
        let target: Basic = expand(&super::mul::div(&e, &c)?)?;
        let mut places: Vec<usize> = (0..noncommutative.len()).collect();
        loop {
            crate::timeout::check()?;
            let ordered: Vec<Basic> = places.iter().map(|i| noncommutative[*i].clone()).collect();
            let candidate: Basic = mul(&[mul(&[before.clone(), mul(&ordered)?])?, right.clone()])?;
            if expand(&candidate)? == target {
                return keep_coeff(&c, &candidate);
            }
            if !next_permutation(&mut places) {
                break;
            }
        }
    }
    // mid was a sum which did not factor
    keep_coeff(&c, &mul(&[mul(&[mul(&[g, left])?, mid])?, right])?)
}
