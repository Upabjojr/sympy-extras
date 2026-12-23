//! Towers of simple extensions `K[t_1]/(f_1)[t_2]/(f_2)...` whose number of
//! levels is known at run time only. In the Python a tower is a
//! `QuotientField` over a `QuotientField` over ..., the type of the
//! elements growing at each level by recursion on the type of the field;
//! a Rust type cannot, so that the levels are the cases of
//! [`TowerField`], and the elements those of [`TowerElement`]. The
//! arithmetic is the one of [`QuotientField`].

use super::domain::Domain;
use super::quotientfield::QuotientField;
use crate::error::PolyResult;
use crate::numbers::Int;

/// An element of a [`TowerField`]: one of the field `K` at the bottom, a
/// dense polynomial over the level below otherwise.
#[derive(Debug, Clone, PartialEq)]
pub enum TowerElement<T> {
    Ground(T),
    Extension(Vec<TowerElement<T>>),
}

/// A field `K`, or a simple extension of a tower over it.
#[derive(Debug, Clone, PartialEq)]
pub enum TowerField<K: Domain> {
    Ground(K),
    Extension(Box<QuotientField<TowerField<K>>>),
}

/// The element of the bottom field.
fn ground<T>(a: &TowerElement<T>) -> &T {
    match a {
        TowerElement::Ground(c) => c,
        TowerElement::Extension(_) => unreachable!("an element of the bottom of the tower"),
    }
}

/// The polynomial over the level below.
fn extension<T>(a: &TowerElement<T>) -> &Vec<TowerElement<T>> {
    match a {
        TowerElement::Extension(v) => v,
        TowerElement::Ground(_) => unreachable!("an element of the top of the tower"),
    }
}

/// `$call` in the field of the level, its value wrapped as an element.
macro_rules! at_level {
    ($self:expr, $method:ident, $($a:expr),*) => {
        match $self {
            TowerField::Ground(k) => TowerElement::Ground(k.$method($(ground($a)),*)),
            TowerField::Extension(k) => TowerElement::Extension(k.$method($(extension($a)),*)),
        }
    };
}

/// [`at_level`] for the operations which can fail.
macro_rules! try_at_level {
    ($self:expr, $method:ident, $($a:expr),*) => {
        Ok(match $self {
            TowerField::Ground(k) => TowerElement::Ground(k.$method($(ground($a)),*)?),
            TowerField::Extension(k) => TowerElement::Extension(k.$method($(extension($a)),*)?),
        })
    };
}

impl<K: Domain> Domain for TowerField<K> {
    type Elem = TowerElement<K::Elem>;

    fn name(&self) -> String {
        match self {
            TowerField::Ground(k) => k.name(),
            TowerField::Extension(k) => k.name(),
        }
    }

    fn is_field(&self) -> bool {
        match self {
            TowerField::Ground(k) => k.is_field(),
            TowerField::Extension(_) => true,
        }
    }

    fn is_ordered(&self) -> bool {
        false
    }

    fn characteristic(&self) -> Int {
        match self {
            TowerField::Ground(k) => k.characteristic(),
            TowerField::Extension(k) => k.characteristic(),
        }
    }

    fn zero(&self) -> Self::Elem {
        at_level!(self, zero,)
    }

    fn one(&self) -> Self::Elem {
        at_level!(self, one,)
    }

    fn is_zero(&self, a: &Self::Elem) -> bool {
        match self {
            TowerField::Ground(k) => k.is_zero(ground(a)),
            TowerField::Extension(k) => k.is_zero(extension(a)),
        }
    }

    fn is_one(&self, a: &Self::Elem) -> bool {
        match self {
            TowerField::Ground(k) => k.is_one(ground(a)),
            TowerField::Extension(k) => k.is_one(extension(a)),
        }
    }

    fn add(&self, a: &Self::Elem, b: &Self::Elem) -> Self::Elem {
        at_level!(self, add, a, b)
    }

    fn sub(&self, a: &Self::Elem, b: &Self::Elem) -> Self::Elem {
        at_level!(self, sub, a, b)
    }

    fn neg(&self, a: &Self::Elem) -> Self::Elem {
        at_level!(self, neg, a)
    }

    fn mul(&self, a: &Self::Elem, b: &Self::Elem) -> Self::Elem {
        at_level!(self, mul, a, b)
    }

    fn invert(&self, a: &Self::Elem) -> PolyResult<Self::Elem> {
        try_at_level!(self, invert, a)
    }

    fn exquo(&self, a: &Self::Elem, b: &Self::Elem) -> PolyResult<Self::Elem> {
        try_at_level!(self, exquo, a, b)
    }

    fn quo(&self, a: &Self::Elem, b: &Self::Elem) -> PolyResult<Self::Elem> {
        try_at_level!(self, quo, a, b)
    }

    fn rem(&self, a: &Self::Elem, b: &Self::Elem) -> PolyResult<Self::Elem> {
        try_at_level!(self, rem, a, b)
    }

    fn gcd(&self, a: &Self::Elem, b: &Self::Elem) -> Self::Elem {
        at_level!(self, gcd, a, b)
    }

    fn gcdex(&self, a: &Self::Elem, b: &Self::Elem) -> PolyResult<(Self::Elem, Self::Elem, Self::Elem)> {
        match self {
            TowerField::Ground(k) => {
                let (s, t, g) = k.gcdex(ground(a), ground(b))?;
                Ok((
                    TowerElement::Ground(s),
                    TowerElement::Ground(t),
                    TowerElement::Ground(g),
                ))
            }
            TowerField::Extension(k) => {
                let (s, t, g) = k.gcdex(extension(a), extension(b))?;
                Ok((
                    TowerElement::Extension(s),
                    TowerElement::Extension(t),
                    TowerElement::Extension(g),
                ))
            }
        }
    }

    fn size(&self, a: &Self::Elem) -> u64 {
        match self {
            TowerField::Ground(k) => k.size(ground(a)),
            TowerField::Extension(k) => k.size(extension(a)),
        }
    }

    fn from_int(&self, n: i64) -> Self::Elem {
        match self {
            TowerField::Ground(k) => TowerElement::Ground(k.from_int(n)),
            TowerField::Extension(k) => TowerElement::Extension(k.from_int(n)),
        }
    }

    fn from_integer(&self, n: &Int) -> Self::Elem {
        match self {
            TowerField::Ground(k) => TowerElement::Ground(k.from_integer(n)),
            TowerField::Extension(k) => TowerElement::Extension(k.from_integer(n)),
        }
    }

    fn to_str(&self, a: &Self::Elem) -> String {
        match self {
            TowerField::Ground(k) => k.to_str(ground(a)),
            TowerField::Extension(k) => k.to_str(extension(a)),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::numbers::Rat;
    use crate::polys::domains::QQ;

    #[test]
    fn three_square_roots() {
        // sqrt(2)*sqrt(3)*sqrt(5) squared is 30, and its inverse is the conjugate over 30
        let mut field = TowerField::Ground(QQ);
        let mut product = field.one();
        for n in [2, 3, 5] {
            let modulus = vec![field.one(), field.zero(), field.neg(&field.from_int(n))];
            let next = QuotientField::new(field, modulus).unwrap();
            let lifted = next.from_ground(&product);
            product = TowerElement::Extension(next.mul(&lifted, &next.generator()));
            field = TowerField::Extension(Box::new(next));
        }
        assert_eq!(field.mul(&product, &product), field.from_int(30));
        let inverse = field.invert(&product).unwrap();
        assert!(field.is_one(&field.mul(&inverse, &product)));
        assert_eq!(field.mul(&inverse, &field.from_int(30)), product);
        assert_eq!(
            TowerField::Ground(QQ).add(&TowerElement::Ground(Rat::ONE), &TowerElement::Ground(Rat::ONE)),
            TowerElement::Ground(Rat::from(2))
        );
    }
}
