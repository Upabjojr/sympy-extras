//! Port of `sympy_extras/integrals/risch/arcs.py`: the inverse trigonometric
//! and hyperbolic functions with algebraic derivatives in the Risch algorithm,
//! by the rational parametrisation of their conic.
//!
//! The derivatives of `asin(v)`, `acos(v)`, `asinh(v)` and `acosh(v)` have the
//! square roots `r` of `1 - v**2`, `v**2 + 1` and `(v - 1)*(v + 1)`: the
//! generators are logarithms over an algebraic extension, which the
//! transcendental tower does not have. When `v` is a Moebius function of `x`
//! (`(a*x + b)/(c*x + d)`), the curve `r**2 == R(x)` is a conic with a rational
//! point, and a rational parametrisation `x = X(p)`, `r = Q(p)` makes the field
//! `C(x, r)` the rational function field `C(p)`:
//!
//! * `asin(v) == 2*atan(p)` with `p == v/(1 + sqrt(1 - v**2))`, `v == 2*p/(1 +
//!   p**2)`, `sqrt(1 - v**2) == (1 - p**2)/(1 + p**2)`; `acos(v) == pi/2 -
//!   asin(v)`;
//! * `asinh(v) == log(p)` with `p == v + sqrt(v**2 + 1)`, `v == (p - 1/p)/2`,
//!   `sqrt(v**2 + 1) == (p + 1/p)/2`;
//! * `acosh(v) == log(p)` with `p == v + sqrt(v - 1)*sqrt(v + 1)`, `v == (p +
//!   1/p)/2`, `sqrt(v - 1)*sqrt(v + 1) == (p - 1/p)/2`;
//!
//! `asec(u) == acos(1/u)`, `acsc(u) == asin(1/u)`, `asech(u) == acosh(1/u)` and
//! `acsch(u) == asinh(1/u)` by their definitions. These are identities between
//! the principal branches at every complex point where the functions are
//! analytic, and on the cuts too for the conventions of the core.
//!
//! [`integrate_by_conic`] integrates `g(p) = f(X(p))*X'(p)` by
//! [`risch_integrate_separate`] and writes the answer back through `p(x)`: the
//! rational functions of `p` are reduced modulo `r**2 == R(x)` to `A(x) + B(x)*r`
//! and the generator `atan(p)` or `log(p)` becomes the user's function again. The
//! change of variable is a decision procedure (Liouville's theorem: elementary
//! functions are closed under composition with algebraic functions).
//!
//! Behaviour decisions (also in `docs/conventions.md`): the answer is written
//! through `asin(v)` (`acos(v)` only when the integrand has no other function of
//! the circle, `asinh(v)`, `acosh(v)`), the node of the user's integrand when it
//! has one; a logarithm `c*log(n/d)` is split into `c*log(n) - c*log(d)` without
//! constant factors when that is shorter. With parameters, the answer is generic
//! in them, except that the values where `a*d - b*c` vanishes (the argument is
//! constant there) are a case of a `Piecewise` when `conds='piecewise'` and the
//! integral is elementary, and when `c` or `d` is a nonzero number (so that the
//! argument stays defined). In the square roots `sqrt(v - 1)` and `sqrt(v + 1)`
//! next to `acosh(v)` only the product `sqrt(v - 1)**k1*sqrt(v + 1)**k2` with
//! `k1`, `k2` odd is rational on the conic (`(v - 1)**((k1 - k2)/2)*r**k2`, an
//! identity of principal powers).
//!
//! Outside the conics (the general algebraic case of the Risch algorithm):
//! arguments which are not Moebius functions of `x` (`asin(x**2)`: an elliptic
//! curve), several conics in one integrand (`asin(x)*asinh(x)`,
//! `asin(x)*asin(2*x)`), and square roots other than the one of the conic (up to a
//! positive constant factor; for `acosh`, a lone `sqrt(v - 1)` or `sqrt(v**2 -
//! 1)`, which are not rational on the conic of `sqrt(v - 1)*sqrt(v + 1)`). When
//! the integrand is a polynomial in the functions with algebraic coefficients,
//! these go to [`super::algebraic_primitive`] (primitive monomials over the curve
//! of all the radicals, any genus), which decides them or raises
//! `NotImplementedError` (the functions in a denominator, dependent functions,
//! parameters, an undecided logarithmic part).
//!
//! M. Bronstein, *Symbolic Integration I*, 2nd edition, Springer, 2005 (Section
//! 5.1); B. M. Trager, *Integration of Algebraic Functions*, PhD thesis, MIT,
//! 1984; S. S. Abhyankar, C. L. Bajaj, *Automatic parameterization of rational
//! curves and surfaces III*, Computer Aided Geometric Design 5 (1988).

#![allow(clippy::type_complexity, clippy::too_many_arguments)]

use super::algebraic_primitive::integrate_primitive_over_curve;
use super::hyperbolic::{dependent_factor, independent_factors};
use super::risch::{
    add, atan, atoms, int, is_fn, is_rational_function, log, mul, non_elementary_integral, pw,
    risch_integrate_separate, small_rational, smaller_first, unsupported_constant, xrep,
};
use super::tower::{RationalFunction, TowerPoly};
use crate::core::assumptions::Predicate;
use crate::core::basic::{Basic, Function, Head};
use crate::core::expr::{as_independent, as_numer_denom, is_expr, polynomial_like, terms_of, PolynomialKind};
use crate::core::function::{count_ops, rebuild_evaluated};
use crate::core::printing::could_extract_minus_sign;
use crate::error::{PolyError, PolyResult, PolysErrorKind};
use crate::numbers::{denom, numer, Int, Rat};

type R = PolyResult<Basic>;

/// The functions whose derivatives have the square root of a conic (`ARCS`).
pub(crate) const ARCS: [Function; 8] = [
    Function::Asin,
    Function::Acos,
    Function::Asec,
    Function::Acsc,
    Function::Asinh,
    Function::Acsch,
    Function::Acosh,
    Function::Asech,
];

/// The conic of a function: the circle (asin, acos), `r**2 == v**2 + 1` (asinh),
/// `r**2 == v**2 - 1` (acosh) (`Family`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Family {
    Circle,
    Asinh,
    Acosh,
}

fn dummy(name: &str) -> Basic {
    crate::core::symbol::Dummy::new(name, &[]).0
}

fn sqrt(e: &Basic) -> R {
    pw(e, &small_rational(1, 2))
}

fn negated(e: &Basic) -> R {
    mul(&[int(-1), e.clone()])
}

fn not_implemented(message: String) -> PolyError {
    PolyError::NotImplemented(message)
}

/// Whether `f` has one of asin, acos, asec, acsc, asinh, acsch, acosh, asech of an
/// argument depending on `x` (`has_arcs`).
pub fn has_arcs(f: &Basic, x: &Basic) -> bool {
    f.preorder().iter().any(|a| is_fn(a, &ARCS) && a.has(x))
}

/// An arc of the integrand as `sign*base(v) + shift`, `base` one of asin, acos,
/// asinh, acosh (asec(u) is acos(1/u), ...) (`_Arc`).
pub(super) struct Arc {
    pub(super) node: Basic,
    pub(super) kind: Function,
    pub(super) family: Family,
    pub(super) v: Basic,
    pub(super) sign: Basic,
    pub(super) shift: Basic,
}

impl Arc {
    pub(super) fn new(node: &Basic) -> PolyResult<Arc> {
        let u: &Basic = &node.args()[0];
        let (kind, family, inverted) = match node.head() {
            Head::Function(Function::Asin) => (Function::Asin, Family::Circle, false),
            Head::Function(Function::Acsc) => (Function::Asin, Family::Circle, true),
            Head::Function(Function::Acos) => (Function::Acos, Family::Circle, false),
            Head::Function(Function::Asec) => (Function::Acos, Family::Circle, true),
            Head::Function(Function::Asinh) => (Function::Asinh, Family::Asinh, false),
            Head::Function(Function::Acsch) => (Function::Asinh, Family::Asinh, true),
            Head::Function(Function::Acosh) => (Function::Acosh, Family::Acosh, false),
            _ => (Function::Acosh, Family::Acosh, true),
        };
        Ok(Arc {
            node: node.clone(),
            kind,
            family,
            v: if inverted { pw(u, &int(-1))? } else { u.clone() },
            sign: Basic::one(),
            shift: Basic::zero(),
        })
    }

    /// `base(-v)` written through `base(v)`: asin, asinh odd, `acos(-v) == pi -
    /// acos(v)` (identities at every point) (`negate`).
    pub(super) fn negate(&mut self) -> PolyResult<()> {
        self.v = negated(&self.v)?;
        self.sign = negated(&self.sign)?;
        if self.kind == Function::Acos {
            self.shift = add(&[self.shift.clone(), pi()])?;
        }
        Ok(())
    }
}

fn pi() -> Basic {
    Basic::pi()
}

/// `_same`.
pub(super) fn same(a: &Basic, b: &Basic) -> PolyResult<bool> {
    let difference = || RationalFunction::from_expr(a)?.sub(&RationalFunction::from_expr(b)?);
    match difference() {
        Ok(d) => Ok(d.is_zero()),
        Err(e) if unsupported_constant(&e) => Ok(false),
        Err(e) => Err(e),
    }
}

/// `(a, b, c, d)` with `v == (a*x + b)/(c*x + d)`, `a*d - b*c != 0`, if `v` is a
/// Moebius function of `x` (`_moebius`).
pub(super) fn moebius(v: &Basic, x: &Basic) -> PolyResult<Option<[RationalFunction; 4]>> {
    let of_x: &[Basic] = std::slice::from_ref(x);
    if !is_rational_function(v, of_x) {
        return Ok(None);
    }
    let polys = || -> PolyResult<(TowerPoly, TowerPoly)> {
        let fv: RationalFunction = RationalFunction::from_expr(v)?;
        Ok((
            TowerPoly::from_expr(&fv.numerator()?.as_expr()?, x)?,
            TowerPoly::from_expr(&fv.denominator()?.as_expr()?, x)?,
        ))
    };
    let (num, den) = match polys() {
        Ok(found) => found,
        Err(e) if unsupported_constant(&e) || matches!(e, PolyError::Polys(PolysErrorKind::PolynomialError, _)) => {
            return Ok(None)
        }
        Err(e) => return Err(e),
    };
    if num.degree(None) > 1 || den.degree(None) > 1 || num.coefficients_have(of_x) || den.coefficients_have(of_x) {
        return Ok(None);
    }
    let (a, b, c, d) = (num.nth(1), num.nth(0), den.nth(1), den.nth(0));
    if a.mul(&d)?.sub(&b.mul(&c)?)?.is_zero() {
        return Ok(None);
    }
    Ok(Some([a, b, c, d]))
}

/// The rational parametrisation of the conic of a family: `p` the parameter,
/// `v_of_p`, `r_of_p` the functions `v` and `r` of `p`, `alpha + beta*r` the
/// parameter as a function of `x` and `r`, `radicand` the rational function `r**2`
/// of `x` and `generator` the function of `p` the base function is (asin(v) ==
/// 2*atan(p), asinh(v) == log(p), acosh(v) == log(p)) (`_Conic`).
pub(super) struct Conic {
    pub(super) family: Family,
    pub(super) p: Basic,
    pub(super) v_of_p: RationalFunction,
    pub(super) r_of_p: RationalFunction,
    pub(super) alpha: RationalFunction,
    pub(super) beta: RationalFunction,
    pub(super) radicand: RationalFunction,
    pub(super) generator: Basic,
    pub(super) r_expr: Basic,
}

impl Conic {
    pub(super) fn new(family: Family, v: &Basic, x: &Basic, p: &Basic) -> PolyResult<Conic> {
        let big_v: RationalFunction = RationalFunction::from_expr(v)?;
        let one: RationalFunction = RationalFunction::one();
        let two: RationalFunction = RationalFunction::from_int(&Int::from(2));
        let big_p: RationalFunction = RationalFunction::generator(p);
        let v2: RationalFunction = big_v.mul(&big_v)?;
        let sum: RationalFunction = big_p.add(&big_p.invert()?)?.div(&two)?;
        let difference: RationalFunction = big_p.sub(&big_p.invert()?)?.div(&two)?;
        let square: Basic = pw(v, &int(2))?;
        Ok(match family {
            Family::Circle => {
                let p2: RationalFunction = big_p.mul(&big_p)?;
                let below: RationalFunction = p2.add(&one)?;
                Conic {
                    family,
                    p: p.clone(),
                    v_of_p: big_p.mul(&two)?.div(&below)?,
                    r_of_p: one.sub(&p2)?.div(&below)?,
                    // p == v/(1 + r) == (1 - r)/v
                    alpha: big_v.invert()?,
                    beta: big_v.invert()?.neg(),
                    radicand: one.sub(&v2)?,
                    generator: atan(p)?,
                    r_expr: sqrt(&canonical(&add(&[Basic::one(), negated(&square)?])?, x)?)?,
                }
            }
            Family::Asinh => Conic {
                family,
                p: p.clone(),
                v_of_p: difference,
                r_of_p: sum,
                alpha: big_v,
                radicand: v2.add(&one)?,
                beta: one,
                generator: log(p)?,
                r_expr: sqrt(&canonical(&add(&[square, Basic::one()])?, x)?)?,
            },
            Family::Acosh => Conic {
                family,
                p: p.clone(),
                v_of_p: sum,
                r_of_p: difference,
                alpha: big_v,
                radicand: v2.sub(&one)?,
                beta: one,
                generator: log(p)?,
                r_expr: mul(&[
                    sqrt(&canonical(&add(&[v.clone(), int(-1)])?, x)?)?,
                    sqrt(&canonical(&add(&[v.clone(), Basic::one()])?, x)?)?,
                ])?,
            },
        })
    }

    /// The base function (asin, acos, asinh, acosh) of `v` as a function of `p`
    /// (`base_of_p`).
    pub(super) fn base_of_p(&self, kind: Function) -> R {
        match kind {
            Function::Asin => mul(&[int(2), self.generator.clone()]),
            Function::Acos => add(&[
                mul(&[small_rational(1, 2), pi()])?,
                mul(&[int(-2), self.generator.clone()])?,
            ]),
            _ => Ok(self.generator.clone()),
        }
    }
}

/// A polynomial radicand expanded; a rational one as written (`_canonical`).
fn canonical(e: &Basic, x: &Basic) -> R {
    if polynomial_like(e, std::slice::from_ref(x), PolynomialKind::Polynomial) == Some(true) {
        return RationalFunction::from_expr(e)?.as_expr();
    }
    Ok(e.clone())
}

/// `(B, k)` for a power `B**(k/2)` with a half-odd exponent and a base depending on
/// `x` (`_radical`).
fn radical(node: &Basic, x: &Basic) -> Option<(Basic, Int)> {
    if !node.is_pow() || !node.args()[0].has(x) {
        return None;
    }
    let e: &Rat = node.args()[1].as_rational()?;
    (denom(e) == Int::from(2)).then(|| (node.args()[0].clone(), numer(e)))
}

/// `k/2`.
fn half_of(k: &Int) -> Basic {
    Basic::from_rational(Rat::from(k.clone()) / Rat::from(Int::from(2)))
}

/// `B/target` if it is a positive rational number (`_positive_ratio`).
fn positive_ratio(b: &Basic, target: &RationalFunction) -> PolyResult<Option<Basic>> {
    let quotient = || RationalFunction::from_expr(b)?.div(target);
    match quotient() {
        Ok(q) => Ok(q.as_fraction().filter(|q| *q > Rat::ZERO).map(Basic::from_rational)),
        Err(e) if unsupported_constant(&e) || matches!(e, PolyError::ZeroDivision(_)) => Ok(None),
        Err(e) => Err(e),
    }
}

/// `e` with the products `(l1*(v - 1))**(k1/2)*(l2*(v + 1))**(k2/2)` (`k1`, `k2` odd,
/// `l1`, `l2` positive rationals) written as `l1**(k1/2)*l2**(k2/2)*(v - 1)**((k1 -
/// k2)/2)*rh**k2`, `rh` standing for `sqrt(v - 1)*sqrt(v + 1)`: the principal powers
/// satisfy `B**(k/2) == sqrt(B)**k` and `(l*B)**(k/2) == l**(k/2)*B**(k/2)` for `l >
/// 0`, so this is an identity. Unpaired square roots are left (the caller refuses
/// them) (`_paired`).
pub(super) fn paired(e: &Basic, x: &Basic, minus: &RationalFunction, plus: &RationalFunction, rh: &Basic) -> R {
    if !e.has(x) {
        return Ok(e.clone());
    }
    let inner = |i: &Basic| paired(i, x, minus, plus, rh);
    if e.is_mul() {
        let factors: Vec<Basic> = e.args().iter().map(inner).collect::<PolyResult<_>>()?;
        let mut k: [Int; 2] = [Int::ZERO, Int::ZERO];
        let mut lam: Basic = Basic::one();
        let mut rest: Vec<Basic> = Vec::new();
        'factors: for f in &factors {
            if let Some((b, n)) = radical(f, x) {
                for (side, target) in [minus, plus].into_iter().enumerate() {
                    if let Some(ratio) = positive_ratio(&b, target)? {
                        k[side] = &k[side] + &n;
                        lam = mul(&[lam, pw(&ratio, &half_of(&n))?])?;
                        continue 'factors;
                    }
                }
            }
            rest.push(f.clone());
        }
        let odd = |n: &Int| !(n % Int::from(2)).is_zero();
        if odd(&k[0]) && odd(&k[1]) {
            rest.push(lam);
            // (an even difference)
            let power: Basic = half_of(&(&k[0] - &k[1]));
            rest.push(pw(&minus.as_expr()?, &power)?);
            rest.push(pw(rh, &Basic::integer(k[1].clone()))?);
            return mul(&rest);
        }
        return mul(&factors);
    }
    if e.is_add() {
        return add(&e.args().iter().map(inner).collect::<PolyResult<Vec<_>>>()?);
    }
    if e.is_pow() {
        if super::logderivative::integer_of(&e.args()[1]).is_some() {
            return pw(&inner(&e.args()[0])?, &e.args()[1]);
        }
        return Ok(e.clone());
    }
    let mut args: Vec<Basic> = Vec::new();
    for i in e.args() {
        args.push(if is_expr(i) { inner(i)? } else { i.clone() });
    }
    rebuild_evaluated(e, args)
}

/// An element `A + B*r` of `C(x)(r)`, `r**2` the radicand (`_Pair`).
type Pair = (RationalFunction, RationalFunction);

/// The rewriting of a function of `p` as a function of `x` (`_Back`).
///
/// The generator (`atan(p)` or `log(p)`) becomes `value`, a function of the
/// placeholder of the user's function; every other function application in `p` (a
/// kernel) becomes a placeholder, after its arguments are rewritten; the rational
/// function of `p` left is reduced modulo `r**2 == radicand` to `A + B*r`, `A` and
/// `B` rational in `x` and the placeholders, and written as a polynomial in the
/// placeholders with coefficients `a(x) + b(x)*r`.
pub(super) struct Back<'a> {
    pub(super) conic: &'a Conic,
    pub(super) value: Basic,
    pub(super) placeholder: Basic,
}

impl Back<'_> {
    fn mul(&self, a: &Pair, b: &Pair) -> PolyResult<Pair> {
        Ok((
            a.0.mul(&b.0)?.add(&a.1.mul(&b.1)?.mul(&self.conic.radicand)?)?,
            a.0.mul(&b.1)?.add(&a.1.mul(&b.0)?)?,
        ))
    }

    fn horner(&self, q: &TowerPoly) -> PolyResult<Pair> {
        let mut acc: Pair = (RationalFunction::zero(), RationalFunction::zero());
        let at: Pair = (self.conic.alpha.clone(), self.conic.beta.clone());
        for c in q.all_coeffs() {
            acc = self.mul(&acc, &at)?;
            acc.0 = acc.0.add(&c)?;
        }
        Ok(acc)
    }

    /// `e`, rational in `p`, as `A + B*r` (`reduce`).
    fn reduce(&self, e: &Basic) -> PolyResult<Pair> {
        let p: &Basic = &self.conic.p;
        let fe: RationalFunction = RationalFunction::from_expr(e)?;
        let num: Pair = self.horner(&TowerPoly::from_expr(&fe.numerator()?.as_expr()?, p)?)?;
        let den: Pair = self.horner(&TowerPoly::from_expr(&fe.denominator()?.as_expr()?, p)?)?;
        // num*conj(den)/norm(den)
        let conjugate: Pair = (den.0.clone(), den.1.neg());
        let norm: RationalFunction = self.mul(&den, &conjugate)?.0;
        let top: Pair = self.mul(&num, &conjugate)?;
        Ok((top.0.div(&norm)?, top.1.div(&norm)?))
    }

    /// `e` with the generator replaced by its value and the other kernels in `p`
    /// by placeholders (`_kernels`).
    fn kernels(&self, e: &Basic, kernels: &mut Vec<(Basic, Basic)>) -> R {
        if !e.has(&self.conic.p) {
            return Ok(e.clone());
        }
        if *e == self.conic.generator {
            return Ok(self.value.clone());
        }
        if e.is_add() || e.is_mul() {
            let mut args: Vec<Basic> = Vec::new();
            for i in e.args() {
                args.push(self.kernels(i, kernels)?);
            }
            return if e.is_add() { add(&args) } else { mul(&args) };
        }
        if e.is_pow() && super::logderivative::integer_of(&e.args()[1]).is_some() {
            return pw(&self.kernels(&e.args()[0], kernels)?, &e.args()[1]);
        }
        if *e == self.conic.p {
            return Ok(e.clone());
        }
        let new: Basic = rebuild_evaluated(e, self.kernel_args(e)?)?;
        if let Some((_, found)) = kernels.iter().find(|(k, _)| *k == new) {
            return Ok(found.clone());
        }
        let found: Basic = dummy("k");
        kernels.push((new, found.clone()));
        Ok(found)
    }

    fn kernel_args(&self, e: &Basic) -> PolyResult<Vec<Basic>> {
        e.args().iter().map(|i| self.kernel_arg(i)).collect()
    }

    /// `_kernel_arg`.
    fn kernel_arg(&self, b: &Basic) -> R {
        if !b.has(&self.conic.p) {
            return Ok(b.clone());
        }
        if matches!(b.head(), Head::Lambda) {
            return crate::core::lambda::lambda(
                crate::core::lambda::variables(b),
                &self.to_x(crate::core::lambda::body(b))?,
            );
        }
        if is_expr(b) {
            return self.to_x(b);
        }
        // (the pairs of a Piecewise)
        rebuild_evaluated(b, self.kernel_args(b)?)
    }

    /// `e`, a function of `p`, as a function of `x` (with the placeholder of the
    /// user's function) (`to_x`).
    pub(super) fn to_x(&self, e: &Basic) -> R {
        let mut kernels: Vec<(Basic, Basic)> = Vec::new();
        let rational: Basic = self.kernels(e, &mut kernels)?;
        let (a, b) = self.reduce(&rational)?;
        let mut syms: Vec<Basic> = kernels.iter().map(|(_, k)| k.clone()).collect();
        syms.push(self.placeholder.clone());
        let mut coefficients: Vec<(Basic, Vec<Basic>)> = Vec::new();
        let mut push = |monomial: Basic, part: Basic| match coefficients.iter_mut().find(|(m, _)| *m == monomial) {
            Some((_, parts)) => parts.push(part),
            None => coefficients.push((monomial, vec![part])),
        };
        for (c, factor) in [(a, Basic::one()), (b, self.conic.r_expr.clone())] {
            let (n, d) = (c.numerator()?, c.denominator()?);
            if d.has(&syms) {
                push(Basic::one(), mul(&[c.as_expr()?, factor])?);
                continue;
            }
            for term in terms_of(&n.as_expr()?) {
                let (coeff, monomial) = independent_factors(&term, &syms)?;
                let part: Basic = RationalFunction::from_expr(&coeff)?.div(&d)?.as_expr()?;
                push(monomial, mul(&[part, factor.clone()])?);
            }
        }
        let mut terms: Vec<Basic> = Vec::new();
        for (monomial, parts) in &coefficients {
            terms.push(mul(&[add(parts)?, monomial.clone()])?);
        }
        let rule: Vec<(Basic, Basic)> = kernels.into_iter().map(|(k, v)| (v, k)).collect();
        xrep(&add(&terms)?, &rule)
    }
}

/// The user's function the generator is written back through (one of the functions
/// of `v` itself, not of `-v`), and the generator (`atan(p)` or `log(p)`) as a
/// function of it (`_display`).
pub(super) fn display(arcs: &[Arc], conic: &Conic, v: &Basic) -> PolyResult<(Basic, Basic)> {
    let node_of = |kind: Function| -> R {
        let found = arcs
            .iter()
            .find(|a| a.kind == kind && a.sign == Basic::one() && a.shift == Basic::zero());
        match found {
            Some(a) => Ok(a.node.clone()),
            None => crate::functions::apply_function(kind, std::slice::from_ref(v)),
        }
    };
    let half: Basic = small_rational(1, 2);
    Ok(match conic.family {
        Family::Circle if arcs.iter().all(|a| a.kind == Function::Acos) => {
            let node: Basic = node_of(Function::Acos)?;
            // atan(p) == (pi/2 - acos(v))/2
            let value: Basic = mul(&[half.clone(), add(&[mul(&[half, pi()])?, negated(&node)?])?])?;
            (node, value)
        }
        Family::Circle => {
            let node: Basic = node_of(Function::Asin)?;
            // atan(p) == asin(v)/2
            (node.clone(), mul(&[half, node])?)
        }
        Family::Asinh => {
            let node: Basic = node_of(Function::Asinh)?;
            (node.clone(), node)
        }
        Family::Acosh => {
            let node: Basic = node_of(Function::Acosh)?;
            (node.clone(), node)
        }
    })
}

/// `_without_constants`.
fn without_constants(e: &Basic, x: &Basic) -> R {
    let n: Basic = dependent_factor(e, x)?;
    if could_extract_minus_sign(&n) {
        return negated(&n);
    }
    Ok(n)
}

pub(super) fn depending_terms(e: &Basic, x: &Basic) -> R {
    add(&terms_of(e).into_iter().filter(|t| t.has(x)).collect::<Vec<_>>())
}

/// The antiderivative `ans` with its logarithms `c*log(n/d)` (`c` constant) written
/// `c*log(n) - c*log(d)` without the constant factors of `n` and `d`, if that is
/// shorter: a change by a locally constant function (`_split_logs`).
pub(super) fn split_logs(ans: &Basic, x: &Basic) -> R {
    let mut terms: Vec<Basic> = Vec::new();
    let mut changed: bool = false;
    for t in terms_of(ans) {
        let (c, lg) = as_independent(&t, x, false)?;
        if is_fn(&lg, &[Function::Log]) {
            let (n, d) = as_numer_denom(&lg.args()[0])?;
            let bare: Basic = without_constants(&n, x)?;
            if d.has(x) || n != bare {
                terms.push(mul(&[c.clone(), log(&bare)?])?);
                if d.has(x) {
                    terms.push(mul(&[int(-1), c, log(&without_constants(&d, x)?)?])?);
                }
                changed = true;
                continue;
            }
        }
        terms.push(t);
    }
    if !changed {
        return Ok(ans.clone());
    }
    let split: Basic = depending_terms(&add(&terms)?, x)?;
    Ok(if count_ops(&split)? < count_ops(ans)? {
        split
    } else {
        ans.clone()
    })
}

/// The integral of `f`, with asin, acos, asinh, acosh (asec, acsc, asech, acsch) of
/// algebraic functions of `x`, as `(ans, i)` ([`risch_integrate_separate`]): `ans`
/// elementary and `i` a proven nonelementary integral or 0 (`integrate_by_conic`).
///
/// With one Moebius function of `x` (up to sign, for asin, acos and asinh) and no
/// square root other than the one of the conic, the integrand is integrated in the
/// parameter of the conic of the functions (see the module documentation) and the
/// answer written back. Otherwise (other arguments, several conics, other
/// radicals), or when the transcendental algorithm in the parameter gives up, a
/// polynomial in the functions with algebraic coefficients is integrated by
/// [`integrate_primitive_over_curve`] (primitive monomials over the curve of the
/// radicals). `NotImplementedError` when neither decides.
pub fn integrate_by_conic(
    f: &Basic,
    x: &Basic,
    handle_first: &str,
    rewrite_complex: Option<bool>,
    conds: &str,
) -> PolyResult<(Basic, Basic)> {
    match by_conic(f, x, handle_first, rewrite_complex, conds) {
        Err(e) if unsupported_constant(&e) => integrate_primitive_over_curve(f, x, handle_first, conds)?.ok_or(e),
        found => found,
    }
}

/// [`integrate_by_conic`] in the parameter of the conic only (`_by_conic`).
fn by_conic(
    f: &Basic,
    x: &Basic,
    handle_first: &str,
    rewrite_complex: Option<bool>,
    conds: &str,
) -> PolyResult<(Basic, Basic)> {
    let mut arcs: Vec<Arc> = smaller_first(atoms(f, &|a| is_fn(a, &ARCS) && a.has(x)))
        .iter()
        .map(Arc::new)
        .collect::<PolyResult<_>>()?;
    let Some(first) = arcs.first() else {
        return Err(PolyError::Value(format!(
            "no inverse function with an algebraic derivative in {}",
            f
        )));
    };
    let (family, v): (Family, Basic) = (first.family, first.v.clone());
    if arcs.iter().any(|a| a.family != family) {
        return Err(not_implemented(format!(
            "Integrands with several conics ({}) are algebraic functions of genus > 0 or of several radicals.",
            f
        )));
    }
    let minus_v: Basic = negated(&v)?;
    for other in arcs.iter_mut().skip(1) {
        if same(&other.v, &v)? {
            continue;
        }
        if family != Family::Acosh && same(&other.v, &minus_v)? {
            other.negate()?;
            continue;
        }
        return Err(not_implemented(format!(
            "The arguments of the inverse functions of {} have different square roots.",
            f
        )));
    }
    let Some([a, b, c, d]) = moebius(&v, x)? else {
        return Err(not_implemented(format!(
            "The argument {} of the inverse functions is not a Moebius function of {}: its curve is not a conic.",
            v, x
        )));
    };
    let p: Basic = dummy("p");
    let conic: Conic = Conic::new(family, &v, x, &p)?;
    // x as a function of p: x == (d*v - b)/(a - c*v)
    let vp: &RationalFunction = &conic.v_of_p;
    let x_of_p: RationalFunction = d.mul(vp)?.sub(&b)?.div(&a.sub(&c.mul(vp)?)?)?;
    let dx: Basic = x_of_p.diff(&p)?.as_expr()?;

    // the arcs and the square roots of the conic as placeholders
    let mut reps: Vec<(Basic, Basic)> = Vec::new();
    let mut values: Vec<(Basic, Basic)> = Vec::new();
    for arc in &arcs {
        let h: Basic = dummy("h");
        reps.push((arc.node.clone(), h.clone()));
        let base: Basic = conic.base_of_p(arc.kind)?;
        values.push((h, add(&[mul(&[arc.sign.clone(), base])?, arc.shift.clone()])?));
    }
    let mut g: Basic = xrep(f, &reps)?;
    let rh: Basic = dummy("r");
    values.push((rh.clone(), conic.r_of_p.as_expr()?));
    if family == Family::Acosh {
        let big_v: RationalFunction = RationalFunction::from_expr(&v)?;
        let one: RationalFunction = RationalFunction::one();
        g = paired(&g, x, &big_v.sub(&one)?, &big_v.add(&one)?, &rh)?;
    }
    let mut radicals: Vec<(Basic, Basic)> = Vec::new();
    for node in atoms(&g, &|n| n.is_pow()) {
        let Some((base, k)) = radical(&node, x) else { continue };
        let ratio: Option<Basic> = if family != Family::Acosh {
            positive_ratio(&base, &conic.radicand)?
        } else {
            None
        };
        let Some(ratio) = ratio else {
            return Err(not_implemented(format!(
                "The square root {} is not the one of the conic of the inverse functions.",
                node
            )));
        };
        // (lam*R)**(k/2) == lam**(k/2)*(sqrt(R))**k for lam > 0
        let value: Basic = mul(&[pw(&ratio, &half_of(&k))?, pw(&rh, &Basic::integer(k))?])?;
        radicals.push((node, value));
    }
    g = xrep(&g, &radicals)?;
    g = crate::core::subs::subs(&g, x, &x_of_p.as_expr()?)?;
    g = xrep(&g, &values)?;
    g = mul(&[g, dx.clone()])?;
    if g.has(x) {
        return Err(not_implemented(format!(
            "The integrand {} is not a function of the conic.",
            f
        )));
    }

    let (ans_p, rest_p) = risch_integrate_separate(&g, &p, None, handle_first, rewrite_complex, conds)?;

    let (node, gen_value) = display(&arcs, &conic, &v)?;
    let placeholder: Basic = dummy("A");
    let back: Back = Back {
        conic: &conic,
        value: crate::core::subs::subs(&gen_value, &node, &placeholder)?,
        placeholder: placeholder.clone(),
    };
    let to_x = |e: &Basic| xrep(&back.to_x(e)?, &[(placeholder.clone(), node.clone())]);

    let mut ans: Basic = to_x(&ans_p)?;
    if ans.has(&p) {
        return Err(not_implemented(format!(
            "The answer {} could not be written back in {}.",
            ans_p, x
        )));
    }
    ans = split_logs(&depending_terms(&ans, x)?, x)?;
    let mut rest: Basic = Basic::zero();
    if matches!(rest_p.head(), Head::NonElementaryIntegral) {
        if ans == Basic::zero() {
            rest = non_elementary_integral(f, x)?;
        } else {
            let integrand: Basic = to_x(&mul(&[rest_p.args()[0].clone(), pw(&dx, &int(-1))?])?)?;
            if integrand.has(&p) {
                return Err(not_implemented(format!(
                    "The integrand {} could not be written back in {}.",
                    rest_p, x
                )));
            }
            rest = non_elementary_integral(&integrand, x)?;
        }
    }
    let det: Basic = a.mul(&d)?.sub(&b.mul(&c)?)?.as_expr()?;
    if conds == "piecewise"
        && rest == Basic::zero()
        && !det.free_symbols().is_empty()
        && (nonzero_number(&c)? || nonzero_number(&d)?)
    {
        // the isolated values of the parameters where v is constant (and
        // defined: its denominator c*x + d does not vanish identically)
        ans = degenerate_case(f, x, &ans, &det, handle_first, rewrite_complex)?;
    }
    Ok((ans, rest))
}

/// `_nonzero_number`.
fn nonzero_number(e: &RationalFunction) -> PolyResult<bool> {
    let n: Basic = e.as_expr()?;
    Ok(n.free_symbols().is_empty() && crate::core::expr::is(&n, Predicate::zero) == Some(false))
}

/// `ans` for `det != 0`, and for `det == 0` the integral of `f` with its inverse
/// functions and square roots constant (`v` is constant there, and so are the
/// square roots matched to its conic), when that is elementary; else `ans`
/// (`_degenerate_case`).
fn degenerate_case(
    f: &Basic,
    x: &Basic,
    ans: &Basic,
    det: &Basic,
    handle_first: &str,
    rewrite_complex: Option<bool>,
) -> R {
    let consts: Vec<(Basic, Basic)> =
        smaller_first(atoms(f, &|n| n.has(x) && (is_fn(n, &ARCS) || radical(n, x).is_some())))
            .into_iter()
            .map(|n| (n, dummy("c")))
            .collect();
    let constant: Basic = xrep(f, &consts)?;
    let g: Basic = match risch_integrate_separate(&constant, x, None, handle_first, rewrite_complex, "piecewise") {
        Ok((g, rest)) if rest == Basic::zero() => g,
        Ok(_) => return Ok(ans.clone()),
        Err(e) if unsupported_constant(&e) => return Ok(ans.clone()),
        Err(e) => return Err(e),
    };
    let rule: Vec<(Basic, Basic)> = consts.into_iter().map(|(k, v)| (v, k)).collect();
    let g: Basic = xrep(&g, &rule)?;
    let factored: Basic = crate::core::exprtools::factor_terms(det, false, false, false, true)?;
    let condition: Basic = crate::core::expr::as_coeff_mul(&factored).1;
    crate::functions::elementary::piecewise::piecewise(&[
        (ans.clone(), crate::core::relational::ne(&condition, &Basic::zero())?),
        (g, crate::core::logic::true_()),
    ])
}

#[cfg(test)]
mod tests {
    use super::*;

    fn arc_integral(f: Function) -> String {
        let x: Basic = crate::core::symbol::Symbol::new("x", &[]).0;
        let e: Basic = crate::functions::apply_function(f, std::slice::from_ref(&x)).unwrap();
        assert!(has_arcs(&e, &x));
        integrate_by_conic(&e, &x, "log", None, "piecewise")
            .unwrap()
            .0
            .to_string()
    }

    #[test]
    fn integrals_of_the_arcs() {
        assert_eq!(arc_integral(Function::Asin), "x*asin(x) + sqrt(1 - x**2)");
        assert_eq!(arc_integral(Function::Asinh), "x*asinh(x) - sqrt(x**2 + 1)");
    }
}
