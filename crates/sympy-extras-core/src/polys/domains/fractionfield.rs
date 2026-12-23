//! Port of `sympy_extras/polys/domains/fractionfield.py`: fields of
//! fractions `K(x)` of polynomial rings, elements pairs `(numerator,
//! denominator)` of polynomials over `K`, reduced (coprime, the denominator
//! in canonical form).
//!
//! The conversion between different fraction fields goes through the
//! expressions of the core.

use crate::error::{value_error, zero_division, PolyResult};
use crate::numbers::*;

use super::super::densearith::{dup_exquo, dup_exquo_ground};
use super::super::densebasic::dup_is_one;
use super::super::euclidtools::dup_gcd;
use super::domain::{word_characteristic, ConvertFrom, Domain};
use super::finitefield::FiniteField;
use super::integerring::IntegerRing;
use super::polynomialring::PolynomialRing;
use super::rationalfield::RationalField;

/// A reduced fraction of two dense polynomials over `T`.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct FracElement<T> {
    pub numer: Vec<T>,
    pub denom: Vec<T>,
}

/// The field of fractions `K(x)` of the polynomial ring `K[x]`.
#[derive(Debug, Clone, PartialEq)]
pub struct FractionField<K: Domain> {
    pub ring: PolynomialRing<K>,
}

impl<K: Domain> FractionField<K> {
    pub fn new(ring: PolynomialRing<K>) -> FractionField<K> {
        FractionField { ring }
    }

    fn ground(&self) -> &K {
        &self.ring.ground
    }

    /// The reduced fraction `numer/denom` (`ZeroDivision` for a zero
    /// denominator).
    pub fn new_element(&self, numer: Vec<K::Elem>, denom: Vec<K::Elem>) -> PolyResult<FracElement<K::Elem>> {
        if denom.is_empty() {
            return Err(zero_division(&format!("zero denominator in {}", self.name())));
        }
        if numer.is_empty() {
            return Ok(FracElement {
                numer: Vec::new(),
                denom: self.ring.one(),
            });
        }
        let k: &K = self.ground();
        let (mut numer, mut denom): (Vec<K::Elem>, Vec<K::Elem>) = (numer, denom);
        let g: Vec<K::Elem> = dup_gcd(&numer, &denom, k);
        if !dup_is_one(&g, k) {
            numer = dup_exquo(&numer, &g, k).expect("the gcd divides the numerator");
            denom = dup_exquo(&denom, &g, k).expect("the gcd divides the denominator");
        }
        let u: Vec<K::Elem> = self.ring.canonical_unit(&denom);
        if !self.ring.is_one(&u) {
            numer = self.ring.mul(&numer, &u);
            denom = self.ring.mul(&denom, &u);
        }
        if k.is_field() {
            let lc: K::Elem = denom[0].clone();
            numer = dup_exquo_ground(&numer, &lc, k).expect("a nonzero element of a field");
            denom = dup_exquo_ground(&denom, &lc, k).expect("a nonzero element of a field");
        }
        Ok(FracElement { numer, denom })
    }

    fn reduced(&self, numer: Vec<K::Elem>, denom: Vec<K::Elem>) -> FracElement<K::Elem> {
        self.new_element(numer, denom)
            .expect("a product of nonzero denominators")
    }

    pub fn numer(&self, a: &FracElement<K::Elem>) -> Vec<K::Elem> {
        a.numer.clone()
    }

    pub fn denom(&self, a: &FracElement<K::Elem>) -> Vec<K::Elem> {
        a.denom.clone()
    }

    /// A polynomial as a fraction.
    pub fn from_ring(&self, a: &[K::Elem]) -> FracElement<K::Elem> {
        FracElement {
            numer: a.to_vec(),
            denom: self.ring.one(),
        }
    }
}

impl<K: Domain> Domain for FractionField<K> {
    type Elem = FracElement<K::Elem>;

    fn to_expr(&self, a: &FracElement<K::Elem>) -> PolyResult<crate::core::Basic> {
        let numer = self.ring.to_expr(&a.numer)?;
        if self.ring.is_one(&a.denom) {
            return Ok(numer);
        }
        let denom = self.ring.to_expr(&a.denom)?;
        crate::core::mul::mul(&[
            numer,
            crate::core::power::pow(&denom, &crate::core::Basic::negative_one())?,
        ])
    }

    /// A rational function of the variable: sums, products and integer
    /// powers evaluated in the field, the parts free of the variable
    /// converted by the ground domain (`from_expr`).
    fn from_expr(&self, e: &crate::core::Basic) -> PolyResult<FracElement<K::Elem>> {
        use crate::core::basic::Head;
        let name: &str = &self.ring.variable;
        let is_variable =
            |s: &crate::core::Basic| matches!(s.head(), Head::Symbol(d) | Head::Dummy(d, _) if d.name == name);
        if is_variable(e) {
            return Ok(self.from_ring(&[self.ring.ground.one(), self.ring.ground.zero()]));
        }
        if !e.free_symbols().iter().any(is_variable) {
            if let Some(v) = e.as_rational() {
                if !v.is_int() && !self.ring.ground.is_field() {
                    // 1/2 is an element of ZZ(x)
                    return self.new_element(self.ring.from_integer(&numer(v)), self.ring.from_integer(&denom(v)));
                }
            }
            let c = self.ring.ground.from_expr(e)?;
            return Ok(self.from_ring(&if self.ring.ground.is_zero(&c) {
                Vec::new()
            } else {
                vec![c]
            }));
        }
        match e.head() {
            Head::Add => {
                let mut total = self.zero();
                for a in e.args() {
                    total = self.add(&total, &self.from_expr(a)?);
                }
                Ok(total)
            }
            Head::Mul => {
                let mut product = self.one();
                for a in e.args() {
                    product = self.mul(&product, &self.from_expr(a)?);
                }
                Ok(product)
            }
            Head::Pow if crate::core::expr::is_integer_class(&e.args()[1]) => {
                let base = self.from_expr(&e.args()[0])?;
                let n: &Int = e.args()[1].as_rational().expect("an integer").numerator();
                let k: u64 = u64::try_from(&abs(n)).map_err(|_| value_error("a huge exponent".to_string()))?;
                if is_negative(n) {
                    Ok(self.pow(&self.invert(&base)?, k))
                } else {
                    Ok(self.pow(&base, k))
                }
            }
            _ => Err(value_error(format!("{} is not a rational function of {}", e, name))),
        }
    }

    fn name(&self) -> String {
        format!("{}({})", self.ground().name(), self.ring.variable)
    }

    fn is_field(&self) -> bool {
        true
    }

    fn is_ordered(&self) -> bool {
        self.ring.is_ordered()
    }

    fn characteristic(&self) -> Int {
        self.ring.characteristic()
    }

    fn zero(&self) -> FracElement<K::Elem> {
        FracElement {
            numer: Vec::new(),
            denom: self.ring.one(),
        }
    }

    fn one(&self) -> FracElement<K::Elem> {
        FracElement {
            numer: self.ring.one(),
            denom: self.ring.one(),
        }
    }

    fn is_zero(&self, a: &FracElement<K::Elem>) -> bool {
        a.numer.is_empty()
    }

    fn is_one(&self, a: &FracElement<K::Elem>) -> bool {
        self.ring.is_one(&a.numer) && self.ring.is_one(&a.denom)
    }

    fn is_negative(&self, a: &FracElement<K::Elem>) -> bool {
        self.ring.is_negative(&a.numer)
    }

    fn is_unit(&self, a: &FracElement<K::Elem>) -> bool {
        !a.numer.is_empty()
    }

    fn add(&self, a: &FracElement<K::Elem>, b: &FracElement<K::Elem>) -> FracElement<K::Elem> {
        let r: &PolynomialRing<K> = &self.ring;
        if a.denom == b.denom {
            return self.reduced(r.add(&a.numer, &b.numer), a.denom.clone());
        }
        self.reduced(
            r.add(&r.mul(&a.numer, &b.denom), &r.mul(&b.numer, &a.denom)),
            r.mul(&a.denom, &b.denom),
        )
    }

    fn sub(&self, a: &FracElement<K::Elem>, b: &FracElement<K::Elem>) -> FracElement<K::Elem> {
        self.add(a, &self.neg(b))
    }

    fn neg(&self, a: &FracElement<K::Elem>) -> FracElement<K::Elem> {
        FracElement {
            numer: self.ring.neg(&a.numer),
            denom: a.denom.clone(),
        }
    }

    fn mul(&self, a: &FracElement<K::Elem>, b: &FracElement<K::Elem>) -> FracElement<K::Elem> {
        let r: &PolynomialRing<K> = &self.ring;
        self.reduced(r.mul(&a.numer, &b.numer), r.mul(&a.denom, &b.denom))
    }

    fn exquo(&self, a: &FracElement<K::Elem>, b: &FracElement<K::Elem>) -> PolyResult<FracElement<K::Elem>> {
        if b.numer.is_empty() {
            return Err(zero_division(&format!("division by zero in {}", self.name())));
        }
        let r: &PolynomialRing<K> = &self.ring;
        self.new_element(r.mul(&a.numer, &b.denom), r.mul(&a.denom, &b.numer))
    }

    fn quo(&self, a: &FracElement<K::Elem>, b: &FracElement<K::Elem>) -> PolyResult<FracElement<K::Elem>> {
        self.exquo(a, b)
    }

    fn rem(&self, _a: &FracElement<K::Elem>, b: &FracElement<K::Elem>) -> PolyResult<FracElement<K::Elem>> {
        if b.numer.is_empty() {
            return Err(zero_division(&format!("division by zero in {}", self.name())));
        }
        Ok(self.zero())
    }

    fn invert(&self, a: &FracElement<K::Elem>) -> PolyResult<FracElement<K::Elem>> {
        if a.numer.is_empty() {
            return Err(zero_division("0 has no inverse"));
        }
        self.new_element(a.denom.clone(), a.numer.clone())
    }

    fn gcd(&self, a: &FracElement<K::Elem>, b: &FracElement<K::Elem>) -> FracElement<K::Elem> {
        if a.numer.is_empty() && b.numer.is_empty() {
            self.zero()
        } else {
            self.one()
        }
    }

    fn lcm(&self, a: &FracElement<K::Elem>, b: &FracElement<K::Elem>) -> FracElement<K::Elem> {
        if a.numer.is_empty() || b.numer.is_empty() {
            self.zero()
        } else {
            self.one()
        }
    }

    fn gcdex(
        &self,
        a: &FracElement<K::Elem>,
        b: &FracElement<K::Elem>,
    ) -> PolyResult<(FracElement<K::Elem>, FracElement<K::Elem>, FracElement<K::Elem>)> {
        if !a.numer.is_empty() {
            return Ok((self.invert(a)?, self.zero(), self.one()));
        }
        if !b.numer.is_empty() {
            return Ok((self.zero(), self.invert(b)?, self.one()));
        }
        Ok((self.zero(), self.zero(), self.zero()))
    }

    fn canonical_unit(&self, a: &FracElement<K::Elem>) -> FracElement<K::Elem> {
        if a.numer.is_empty() {
            self.one()
        } else {
            self.invert(a).expect("a nonzero fraction")
        }
    }

    fn derivations(&self, a: &FracElement<K::Elem>) -> PolyResult<Vec<FracElement<K::Elem>>> {
        let r: &PolynomialRing<K> = &self.ring;
        let square: Vec<K::Elem> = r.mul(&a.denom, &a.denom);
        r.derivations(&a.numer)?
            .iter()
            .zip(&r.derivations(&a.denom)?)
            .map(|(dn, dd)| self.new_element(r.sub(&r.mul(dn, &a.denom), &r.mul(&a.numer, dd)), square.clone()))
            .collect()
    }

    fn pth_root(&self, a: &FracElement<K::Elem>) -> PolyResult<FracElement<K::Elem>> {
        // n/d = n d**(p - 1)/d**p
        let r: &PolynomialRing<K> = &self.ring;
        let p: u64 = word_characteristic(self)?;
        self.new_element(r.pth_root(&r.mul(&a.numer, &r.pow(&a.denom, p - 1)))?, a.denom.clone())
    }

    fn from_int(&self, n: i64) -> FracElement<K::Elem> {
        FracElement {
            numer: self.ring.from_int(n),
            denom: self.ring.one(),
        }
    }

    fn from_integer(&self, n: &Int) -> FracElement<K::Elem> {
        FracElement {
            numer: self.ring.from_integer(n),
            denom: self.ring.one(),
        }
    }
}

impl<K: Domain> ConvertFrom<FractionField<K>> for FractionField<K> {
    /// The identity on this field; from another field of fractions through
    /// the expressions, when its characteristic is `0` or that of this one.
    fn convert(&self, a: &FracElement<K::Elem>, k0: &FractionField<K>) -> PolyResult<FracElement<K::Elem>> {
        if k0 == self {
            return Ok(a.clone());
        }
        self.check_characteristic(k0)?;
        self.from_expr(&k0.to_expr(a)?)
    }
}

/// A polynomial or a ground element as a fraction.
macro_rules! convert_through_ring {
    ($source:ty, $($bound:tt)*) => {
        impl<K: Domain> ConvertFrom<$source> for FractionField<K>
        where
            K: ConvertFrom<$source>,
            $($bound)*
        {
            fn convert(&self, a: &<$source as Domain>::Elem, k0: &$source) -> PolyResult<FracElement<K::Elem>> {
                Ok(self.from_ring(&self.ring.convert(a, k0)?))
            }
        }
    };
}

convert_through_ring!(IntegerRing,);
convert_through_ring!(RationalField,);
convert_through_ring!(FiniteField,);

impl<K0: Domain, K: Domain> ConvertFrom<PolynomialRing<K0>> for FractionField<K>
where
    K: ConvertFrom<K0>,
{
    fn convert(&self, a: &Vec<K0::Elem>, k0: &PolynomialRing<K0>) -> PolyResult<FracElement<K::Elem>> {
        Ok(self.from_ring(&self.ring.convert(a, k0)?))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::polys::densebasic::testing::{q, zz};
    use crate::polys::domains::{QQ, ZZ};

    #[test]
    fn doctests() {
        let f: FractionField<IntegerRing> = FractionField::new(PolynomialRing::new(ZZ, "x"));
        assert_eq!(f.name(), "ZZ(x)");
        let a = f.new_element(zz(&[1, 0, -1]), zz(&[1, 1])).unwrap();
        assert_eq!(
            a,
            FracElement {
                numer: zz(&[1, -1]),
                denom: zz(&[1])
            }
        );
        let inverse = f.invert(&f.new_element(zz(&[2, 0]), zz(&[1, 1])).unwrap()).unwrap();
        assert_eq!(
            inverse,
            FracElement {
                numer: zz(&[1, 1]),
                denom: zz(&[2, 0])
            }
        );
        let sum = f.add(
            &f.new_element(zz(&[1]), zz(&[1, 0])).unwrap(),
            &f.new_element(zz(&[1]), zz(&[1, 1])).unwrap(),
        );
        assert_eq!(
            sum,
            FracElement {
                numer: zz(&[2, 1]),
                denom: zz(&[1, 1, 0])
            }
        );
        assert!(f.new_element(zz(&[1]), Vec::new()).is_err());
    }

    #[test]
    fn rational_ground_and_signs() {
        // over QQ the denominator is monic; over ZZ its leading coefficient positive
        let g: FractionField<RationalField> = FractionField::new(PolynomialRing::new(QQ, "t"));
        let e = g.new_element(vec![q(3, 1)], vec![q(-2, 1), q(4, 1)]).unwrap();
        assert_eq!(
            e,
            FracElement {
                numer: vec![q(-3, 2)],
                denom: vec![q(1, 1), q(-2, 1)]
            }
        );
        let f: FractionField<IntegerRing> = FractionField::new(PolynomialRing::new(ZZ, "x"));
        let e = f.new_element(zz(&[3]), zz(&[-2, 4])).unwrap();
        assert_eq!(
            e,
            FracElement {
                numer: zz(&[-3]),
                denom: zz(&[2, -4])
            }
        );
        let one = f.mul(&e, &f.invert(&e).unwrap());
        assert!(f.is_one(&one));
        assert!(f.is_zero(&f.sub(&e, &e)));
        assert_eq!(f.convert(&int(4), &ZZ).unwrap(), f.from_int(4));
        // 1/2 is an element of ZZ(x)
        let half = f.from_expr(&crate::core::Basic::half()).unwrap();
        assert_eq!((half.numer, half.denom), (zz(&[1]), zz(&[2])));
    }

    #[test]
    fn conversions_between_characteristics() {
        // (2 of GF(3)(y) was 2 in GF(5)(y))
        let field = |p: u64| -> FractionField<FiniteField> {
            FractionField::new(PolynomialRing::new(FiniteField::new(p).unwrap(), "y"))
        };
        assert!(field(5).convert(&field(3).from_int(2), &field(3)).is_err());
        assert_eq!(
            field(5).convert(&field(5).from_int(2), &field(5)).unwrap(),
            field(5).from_int(2)
        );
    }
}
