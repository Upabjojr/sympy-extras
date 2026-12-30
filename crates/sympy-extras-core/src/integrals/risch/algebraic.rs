//! Port of `sympy_extras/integrals/risch/algebraic.py`: radicals inside a
//! transcendental tower, the integrands of the Risch algorithm which are
//! algebraic over a tower of exponentials, logarithms, tangents and
//! arc-tangents, when a change of the derivation makes the tower
//! transcendental again, and the purely algebraic integrands (Trager).
//!
//! The integrand `f` lies in `E = K(y)` with `K = C(x, t_1, ..., t_k)` the
//! transcendental tower and `y` a radical: every root `g**(p/q)` of one
//! radicand `g` is a power of `y = g**(1/N)` (`N` the least common multiple of
//! the `q`). When `g` is a rational function `R(theta)` of one function `theta`
//! of `x`, namely `x` itself, `exp(c*x)`, `log(alpha*x + beta)`, `atan(alpha*x +
//! beta)` or `tan(c*x + d)`, and the curve `y**N = R(theta)` has a rational
//! parametrisation `theta = s(u)`, `y = r(u)` whose parameter `u = w(theta, y)`
//! is a rational function on the curve, the field `C(theta, y)` is `C(u)` and
//! the radical disappears:
//!
//! - **Möbius radicands** `R = (a*theta + b)/(c*theta + d)` with `a*d - b*c !=
//!   0`, of any index `N`: `u = y`, `theta = (b - d*u**N)/(c*u**N - a)`, and
//!   `g**(p/q)` is `u**(p*N/q)` exactly, because `(z**(1/N))**k = z**(k/N)` for
//!   the principal roots and every integer `k`.
//! - **Square roots of quadratics** `R = A*theta**2 + B*theta + C` without a
//!   repeated root, by Euler's substitutions over the rationals: `u = y +
//!   alpha*theta` when `A = alpha**2`, `u = (y - gamma)/theta` when `C =
//!   gamma**2`, `u = y/(theta - r1)` when `R` has the rational root `r1`.
//!
//! **The change of the derivation.** `f` has an elementary integral over `(E,
//! D)` if and only if `f/Du` has one over `(E, D/Du)` (Liouville's theorem holds
//! over any differential field of characteristic zero), and the Risch
//! algorithm of [`super::risch`] decides the latter; a proof that it is not
//! elementary in `u` is therefore a proof for `x`.
//!
//! For `theta = exp(c*x)` and `theta = tan(c*x + d)`, `x` is not a rational
//! function of `u` but a primitive over `C(u)`. The integrand is written with
//! the *stand-in* `log(s(u))` for `c*x`, respectively `atan(s(u))` for `c*x + d`,
//! which has the right derivative; the generator of the tower built for the
//! stand-in is then mapped to `c*x` (`c*x + d`) and not to its own function, and
//! so are the stand-ins inside the branch constants recorded by the tower: the
//! antiderivative is a formal one in the tower, so it is an antiderivative
//! wherever `u(x)` is analytic, also off the strip where `log(exp(c*x)) = c*x`.
//!
//! When the radicand has no rational parametrisation but `x` appears only
//! through `theta` and the radicals, the algebraic integrands in `theta` go to
//! Trager's algorithm ([`crate::integrals::trager`]), which decides them or not
//! (`NotImplementedError`). Several radicands are removed one after the other,
//! the innermost first.
//!
//! One radicand which is not rational in one such `theta` but depends on the top
//! generator `t` of the tower (`sqrt(x + exp(x))`, `(x + log(x))**(1/3)`) goes to
//! [`super::radical_tower`]: the components of the integrand in the powers of the
//! radical, each one decided by a Risch differential equation and the residues
//! and units of the curve `w**N' = f(t)`.
//!
//! **Constant radicals.** A radical `alpha = c**(1/n)` of a positive rational `c`
//! with `n` odd and `X**n - c` irreducible (Capelli: `c` is no `p`-th power for a
//! prime `p` dividing `n`) next to the radical of the integrand
//! (`2**(1/3)*(x*tan(x))**(2/3)`) is not in the constant field of the tower. The
//! integrand, a polynomial in `alpha` over the tower, is written `f = sum_(i<n)
//! alpha**i f_i` with the `f_i` free of `alpha`. The embeddings `alpha -> zeta**k
//! alpha` extend to automorphisms commuting with `D` (`alpha` is a constant), so
//! if `f` has an elementary integral so have its conjugates `sum_i zeta**(i*k)
//! alpha**i f_i`, and the invertible Vandermonde matrix of the `zeta**(i*k)` gives
//! each `alpha**i f_i` back: **`f` has an elementary integral if and only if every
//! `f_i` has one**, and the integral is `sum_i alpha**i int f_i` (Risch). A radical
//! in a denominator, of even index or of several bases is left to the constant
//! field of the tower (refused there).
//!
//! **Isolated values of the parameters.** An elementary answer for a radicand with
//! parameters holds for their generic values; [`parameter_cases`] adds `(F_v,
//! Eq(p, v))` for each isolated zero `p = v` of the determinant of a Möbius
//! radicand (or of the leading coefficient of a radicand over the tower) where the
//! generic answer is undefined, `F_v` the integral of the integrand at `p = v`
//! (see `docs/conventions.md`).
//!
//! Not done (as in the Python): several radicands which mix the generators,
//! square roots of quadratics whose Euler substitution needs an irrational
//! number, the cases refused by [`super::radical_tower`], and radicals hidden in
//! exponentials or tangents (`exp(log(x)/2)` the tower builder cannot rewrite,
//! `tan(atan(x)/2)`): the general algorithm (Risch, Davenport, Bronstein:
//! integral bases over `K[t]` for the derivation, the residue criterion at the
//! places above `t`, the Risch differential equation on an algebraic curve over
//! `K`) is not implemented, and these raise `NotImplementedError`. Curves of
//! positive genus below the top of the tower (`log(x)/sqrt(x**3 + 1)`) are
//! decided by [`super::algebraic_primitive`] (a primitive monomial over a curve)
//! after this module.
//!
//! R. H. Risch, *The problem of integration in finite terms*, Trans. AMS 139
//! (1969); M. Bronstein, *Symbolic Integration I*, 2nd edition, Springer, 2005,
//! sections 3.1, 5.1 and 9.3; L. Euler, *Institutiones calculi integralis* I
//! (1768).

#![allow(clippy::type_complexity, clippy::too_many_arguments)]

use super::radical_tower::integrate_radical_tower;
use super::risch::{
    add, atan, atoms, exp, int, is_fn, is_rational_function, log, mul, non_elementary_integral, pw, ratio,
    risch_integrate_separate, tan, unique_dummy, unsupported_constant, xrep, DifferentialExtension, Extension, TFunc,
};
use super::tower::{RationalFunction, TowerPoly};
use crate::core::assumptions::Predicate;
use crate::core::basic::{Basic, Function, Head};
use crate::core::assumptions::is_number;
use crate::core::expr::{as_coeff_mul, factors_of, is, is_integer_class, polynomial_like, PolynomialKind};
use crate::core::function::expand_default as expand;
use crate::core::sorting::sort_key;
use crate::error::{PolyError, PolyResult};
use crate::integrals::curves::name_of;
use crate::numbers::{denom, div_mod_floor, gcd, isqrt, lcm, numer, Int, Rat};

type R = PolyResult<Basic>;
/// An elementary part and a part proved not elementary (or 0).
type Integral = (Basic, Basic);

/// The function of `x` the radicand is a rational function of (`Kind`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kind {
    X,
    Exp,
    Log,
    Atan,
    Tan,
}

fn sub(a: &Basic, b: &Basic) -> R {
    add(&[a.clone(), mul(&[int(-1), b.clone()])?])
}

fn div(a: &Basic, b: &Basic) -> R {
    mul(&[a.clone(), pw(b, &int(-1))?])
}

fn times(a: &Basic, b: &Basic) -> R {
    mul(&[a.clone(), b.clone()])
}

fn diff(e: &Basic, x: &Basic) -> R {
    crate::core::function::diff(e, &[(x.clone(), 1)])
}

/// The exponent `p/q`, `q > 1`, of a root of a function of `x` (`_is_radical`).
fn radical_exponent(p: &Basic, x: &Basic) -> Option<Rat> {
    if !p.is_pow() || !p.args()[0].has(x) {
        return None;
    }
    p.args()[1].as_rational().filter(|q| denom(q) != Int::ONE).cloned()
}

/// The roots `g**(p/q)` of `f` (`q > 1`, `g` depending on `x`), by radicand
/// (`_radicals`).
fn radicals(f: &Basic, x: &Basic) -> Vec<(Basic, Vec<Basic>)> {
    let mut found: Vec<(Basic, Vec<Basic>)> = Vec::new();
    for node in atoms(f, &|n| radical_exponent(n, x).is_some()) {
        let base: &Basic = &node.args()[0];
        match found.iter_mut().find(|(b, _)| b == base) {
            Some((_, nodes)) => nodes.push(node),
            None => found.push((base.clone(), vec![node])),
        }
    }
    found
}

/// The radicands of the roots of `f` which depend on `x`, the innermost (those
/// without a root of `x` inside) first (`radicands`).
pub fn radicands(f: &Basic, x: &Basic) -> Vec<Basic> {
    let (mut inner, mut outer): (Vec<Basic>, Vec<Basic>) = radicals(f, x)
        .into_iter()
        .map(|(b, _)| b)
        .partition(|b| radicals(b, x).is_empty());
    inner.sort_by_cached_key(sort_key);
    outer.sort_by_cached_key(sort_key);
    inner.extend(outer);
    inner
}

/// `(k, e0)` with `e == k*x + e0`, `k` nonzero and both free of `x` (`_linear`).
fn linear(e: &Basic, x: &Basic) -> PolyResult<Option<(Basic, Basic)>> {
    if !e.has(x) {
        return Ok(None);
    }
    let k: Basic = diff(e, x)?;
    if k.has(x) || k == Basic::zero() {
        return Ok(None);
    }
    let e0: Basic = expand(&sub(e, &times(&k, x)?)?)?;
    Ok(if e0.has(x) { None } else { Some((k, e0)) })
}

/// The function `theta` of `x` through which the radicand is rational
/// (`_Generator`): `x`; `exp(c*x)`; `log(c*x + d)`, `atan(c*x + d)`; `tan(c*x +
/// d)`. `atoms` maps the nodes of the integrand which are functions of `theta`
/// to their values in the placeholder `big_theta`.
struct Generator {
    kind: Kind,
    theta: Basic,
    c: Basic,
    d: Basic,
    big_theta: Basic,
    atoms: Vec<(Basic, Basic)>,
}

impl Generator {
    /// `x` as an expression of `theta = T` and the stand-in of the primitive
    /// cases (`log(T)` for `c*x`, `atan(T)` for `c*x + d`) (`inverse`).
    fn inverse(&self, t: &Basic) -> PolyResult<(Basic, Option<Basic>)> {
        let unshifted = |v: &Basic| div(&sub(v, &self.d)?, &self.c);
        Ok(match self.kind {
            Kind::X => (t.clone(), None),
            Kind::Log => (unshifted(&exp(t)?)?, None),
            Kind::Atan => (unshifted(&tan(t)?)?, None),
            Kind::Exp => {
                let stand: Basic = log(t)?;
                (div(&stand, &self.c)?, Some(stand))
            }
            Kind::Tan => {
                let stand: Basic = atan(t)?;
                (unshifted(&stand)?, Some(stand))
            }
        })
    }

    /// `dx/dtheta` at `theta = T` (`dx_dtheta`).
    fn dx_dtheta(&self, t: &Basic) -> R {
        let one: Basic = Basic::one();
        match self.kind {
            Kind::X => Ok(one),
            Kind::Log => div(&exp(t)?, &self.c),
            Kind::Atan => div(&add(&[one, pw(&tan(t)?, &int(2))?])?, &self.c),
            Kind::Exp => pw(&times(&self.c, t)?, &int(-1)),
            Kind::Tan => pw(&times(&self.c, &add(&[one, pw(t, &int(2))?])?)?, &int(-1)),
        }
    }

    /// What the stand-in stands for, in `X` for `x` (`target`).
    fn target(&self, x: &Basic) -> R {
        let linear: Basic = times(&self.c, x)?;
        if self.kind == Kind::Exp {
            Ok(linear)
        } else {
            add(&[linear, self.d.clone()])
        }
    }
}

/// The exponentials `exp(k*x + e0)` of `e` with `(k, e0)`, and the powers `b**(k*x
/// + e0)` of the positive numbers `b`, which are `exp(k*log(b)*x + e0*log(b))` by
/// the definition of the principal power, with `(k*log(b), e0*log(b))`
/// (`_exponentials`).
fn exponentials(e: &Basic, x: &Basic) -> PolyResult<Vec<(Basic, Basic, Basic)>> {
    let mut found: Vec<(Basic, Basic, Basic)> = Vec::new();
    for node in atoms(e, &|n| is_fn(n, &[Function::Exp])) {
        if let Some((k, e0)) = linear(&node.args()[0], x)? {
            found.push((node, k, e0));
        }
    }
    for node in atoms(e, &|n| n.is_pow()) {
        let (base, exponent) = (&node.args()[0], &node.args()[1]);
        if exponent.has(x) && base.free_symbols().is_empty() && is(base, Predicate::positive) == Some(true) {
            if let Some((k, e0)) = linear(exponent, x)? {
                let lb: Basic = log(base)?;
                found.push((node.clone(), times(&k, &lb)?, times(&e0, &lb)?));
            }
        }
    }
    Ok(found)
}

/// `theta = exp(c*x)` when the exponentials of `x` in the radicand have linear
/// arguments; `c` divides the coefficients of `x` of all the linear exponentials
/// of `f` commensurable with them (`_exponential_generator`).
fn exponential_generator(f: &Basic, base: &Basic, x: &Basic, big_theta: &Basic) -> PolyResult<Option<Generator>> {
    let inside: Vec<Basic> = atoms(base, &|e| {
        e.has(x) && (is_fn(e, &[Function::Exp]) || (e.is_pow() && e.args()[1].has(x)))
    });
    let Some(first) = inside.iter().min_by_key(|e| sort_key(e)) else {
        return Ok(None);
    };
    let found: Vec<(Basic, Basic, Basic)> = exponentials(f, x)?;
    if inside.iter().any(|e| !found.iter().any(|(node, _, _)| node == e)) {
        return Ok(None);
    }
    let Some((_, k0, _)) = found.iter().find(|(node, _, _)| node == first) else {
        return Ok(None);
    };
    let mut ratios: Vec<(Basic, Rat, Basic)> = Vec::new();
    for (e, k, e0) in &found {
        if let Some(q) = ratio(k, k0)? {
            ratios.push((e.clone(), q, e0.clone()));
        }
    }
    if inside.iter().any(|e| !ratios.iter().any(|(node, _, _)| node == e)) {
        return Ok(None);
    }
    let (mut numerator, mut denominator): (Int, Int) = (Int::ZERO, Int::ONE);
    for (_, q, _) in &ratios {
        numerator = gcd(&numerator, &numer(q));
        denominator = lcm(&denominator, &denom(q));
    }
    let g: Rat = Rat::from(numerator) / Rat::from(denominator);
    let c: Basic = expand(&times(k0, &Basic::from_rational(g.clone()))?)?;
    let mut rule: Vec<(Basic, Basic)> = Vec::new();
    let mut theta: Basic = exp(&times(&c, x)?)?;
    ratios.sort_by_cached_key(|(e, _, _)| sort_key(e));
    for (e, q, e0) in ratios {
        let m: Rat = &q / &g;
        rule.push((
            e.clone(),
            times(&exp(&e0)?, &pw(big_theta, &Basic::integer(numer(&m)))?)?,
        ));
        if m == Rat::ONE && e0 == Basic::zero() {
            // theta as the integrand writes it (2**x rather than exp(x*log(2)))
            theta = e;
        }
    }
    Ok(Some(Generator {
        kind: Kind::Exp,
        theta,
        c,
        d: Basic::zero(),
        big_theta: big_theta.clone(),
        atoms: rule,
    }))
}

/// `theta = log(c*x + d)`, `atan(c*x + d)` or `tan(c*x + d)`, the only function of
/// `x` in the radicand (`_single_generator`).
fn single_generator(base: &Basic, x: &Basic, big_theta: &Basic) -> PolyResult<Option<Generator>> {
    for (function, kind) in [
        (Function::Log, Kind::Log),
        (Function::Atan, Kind::Atan),
        (Function::Tan, Kind::Tan),
    ] {
        let nodes: Vec<Basic> = atoms(base, &|e| is_fn(e, &[function]) && e.has(x));
        let [node] = nodes.as_slice() else { continue };
        let Some((c, d)) = linear(&node.args()[0], x)? else {
            return Ok(None);
        };
        return Ok(Some(Generator {
            kind,
            theta: node.clone(),
            c,
            d,
            big_theta: big_theta.clone(),
            atoms: vec![(node.clone(), big_theta.clone())],
        }));
    }
    Ok(None)
}

/// The generator of the radicand `base` and the radicand as a rational function
/// of `Theta` (`_generator`).
fn generator(f: &Basic, base: &Basic, x: &Basic) -> PolyResult<Option<(Generator, Basic)>> {
    let big_theta: Basic = unique_dummy("theta");
    let (gen, r): (Generator, Basic) = if is_rational_function(base, std::slice::from_ref(x)) {
        let gen: Generator = Generator {
            kind: Kind::X,
            theta: x.clone(),
            c: Basic::one(),
            d: Basic::zero(),
            big_theta: big_theta.clone(),
            atoms: Vec::new(),
        };
        (gen, xrep(base, &[(x.clone(), big_theta.clone())])?)
    } else {
        let gen: Generator = match exponential_generator(f, base, x, &big_theta)? {
            Some(gen) => gen,
            None => match single_generator(base, x, &big_theta)? {
                Some(gen) => gen,
                None => return Ok(None),
            },
        };
        let r: Basic = xrep(base, &gen.atoms)?;
        (gen, r)
    };
    if r.has(x) || !r.has(&big_theta) || !is_rational_function(&r, std::slice::from_ref(&big_theta)) {
        return Ok(None);
    }
    Ok(Some((gen, r)))
}

/// The substitutions of [`parametrise`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Euler {
    Moebius,
    Leading,
    Constant,
    Root,
}

/// `theta = s(u)`; the root `base**q` is `r(u)**(q*N)` (`n` the index); `u` is
/// `w(theta, y)` with `y = base**(1/N)` (`_Parametrisation`).
struct Parametrisation {
    s: Basic,
    r: Basic,
    n: Int,
    euler: Euler,
    alpha: Basic,
    /// `a*d - b*c` of a Möbius radicand `(a*theta + b)/(c*theta + d)` (its zeros
    /// in the parameters make the radicand constant).
    determinant: Basic,
}

/// The coefficients in `Theta` of the numerator and the denominator of `R`,
/// highest first (`_coefficients`).
fn coefficients(r: &Basic, big_theta: &Basic) -> PolyResult<Option<(Vec<RationalFunction>, Vec<RationalFunction>)>> {
    let f: RationalFunction = match RationalFunction::from_expr(r) {
        Ok(f) => f,
        Err(e) if unsupported_constant(&e) || matches!(e, PolyError::ZeroDivision(_)) => return Ok(None),
        Err(e) => return Err(e),
    };
    let p: Option<TowerPoly> = TowerPoly::from_element(&f.numerator()?, big_theta)?;
    let q: Option<TowerPoly> = TowerPoly::from_element(&f.denominator()?, big_theta)?;
    Ok(match (p, q) {
        (Some(p), Some(q)) => Some((p.all_coeffs(), q.all_coeffs())),
        _ => None,
    })
}

/// The nonnegative square root of `q` when it is rational (`_rational_root`).
fn rational_root(q: &Rat) -> Option<Rat> {
    if *q < Rat::ZERO {
        return None;
    }
    let (n, d) = (numer(q), denom(q));
    let (a, b) = (isqrt(&n), isqrt(&d));
    if &a * &a == n && &b * &b == d {
        Some(Rat::from(a) / Rat::from(b))
    } else {
        None
    }
}

/// A rational parametrisation of `y**N == R(Theta)`: Möbius radicands of any
/// index, square roots of quadratics with a rational Euler substitution
/// (`_parametrise`).
fn parametrise(r: &Basic, big_theta: &Basic, n: &Int, u: &Basic) -> PolyResult<Option<Parametrisation>> {
    let Some((num, den)) = coefficients(r, big_theta)? else {
        return Ok(None);
    };
    let square = |e: &Basic| pw(e, &int(2));
    if num.len() <= 2 && den.len() <= 2 && num.len().max(den.len()) == 2 {
        let pair = |v: &[RationalFunction]| -> (RationalFunction, RationalFunction) {
            match v {
                [a, b] => (a.clone(), b.clone()),
                [b] => (RationalFunction::zero(), b.clone()),
                _ => (RationalFunction::zero(), RationalFunction::zero()),
            }
        };
        let ((a, b), (c, d)) = (pair(&num), pair(&den));
        let determinant: RationalFunction = a.mul(&d)?.sub(&b.mul(&c)?)?;
        if determinant.is_zero() {
            return Ok(None);
        }
        let (a, b, c, d) = (a.as_expr()?, b.as_expr()?, c.as_expr()?, d.as_expr()?);
        let un: Basic = pw(u, &Basic::integer(n.clone()))?;
        let s: Basic = div(&sub(&b, &times(&d, &un)?)?, &sub(&times(&c, &un)?, &a)?)?;
        return Ok(Some(Parametrisation {
            s,
            r: u.clone(),
            n: n.clone(),
            euler: Euler::Moebius,
            alpha: Basic::zero(),
            determinant: determinant.as_expr()?,
        }));
    }
    if *n != Int::from(2) || num.len() != 3 || den.len() != 1 {
        return Ok(None);
    }
    let mut values: Vec<Rat> = Vec::new();
    for k in &num {
        let Some(q) = k.div(&den[0])?.as_fraction() else {
            return Ok(None);
        };
        values.push(q);
    }
    let (qa, qb, qc) = (&values[0], &values[1], &values[2]);
    let four: Rat = Rat::from(Int::from(4));
    let discriminant: Rat = qb * qb - four * qa * qc;
    if qa.is_zero() || discriminant.is_zero() {
        return Ok(None);
    }
    let number = |q: &Rat| Basic::from_rational(q.clone());
    let (a, b, c) = (number(qa), number(qb), number(qc));
    let two: Rat = Rat::from(Int::from(2));
    if let Some(alpha) = rational_root(qa) {
        // y = u - alpha*theta
        let al: Basic = number(&alpha);
        let s: Basic = div(
            &sub(&square(u)?, &c)?,
            &add(&[mul(&[int(2), al.clone(), u.clone()])?, b])?,
        )?;
        let r: Basic = sub(u, &times(&al, &s)?)?;
        return Ok(Some(Parametrisation {
            s,
            r,
            n: n.clone(),
            euler: Euler::Leading,
            alpha: al,
            determinant: Basic::one(),
        }));
    }
    if let Some(gamma) = rational_root(qc).filter(|g| !g.is_zero()) {
        // y = u*theta + gamma
        let ga: Basic = number(&gamma);
        let s: Basic = div(
            &sub(&b, &mul(&[int(2), ga.clone(), u.clone()])?)?,
            &sub(&square(u)?, &a)?,
        )?;
        let r: Basic = add(&[times(u, &s)?, ga.clone()])?;
        return Ok(Some(Parametrisation {
            s,
            r,
            n: n.clone(),
            euler: Euler::Constant,
            alpha: ga,
            determinant: Basic::one(),
        }));
    }
    if let Some(disc) = rational_root(&discriminant) {
        // y = u*(theta - r1), r1 and r2 the rational roots
        let r1: Basic = number(&((&disc - qb) / (&two * qa)));
        let r2: Basic = number(&((-qb.clone() - &disc) / (&two * qa)));
        let u2: Basic = square(u)?;
        let s: Basic = div(&sub(&times(&a, &r2)?, &times(&r1, &u2)?)?, &sub(&a, &u2)?)?;
        let r: Basic = times(u, &sub(&s, &r1)?)?;
        return Ok(Some(Parametrisation {
            s,
            r,
            n: n.clone(),
            euler: Euler::Root,
            alpha: r1,
            determinant: Basic::one(),
        }));
    }
    Ok(None)
}

/// `u` as a function of `x` (`_parameter_of_x`).
fn parameter_of_x(gen: &Generator, param: &Parametrisation, base: &Basic) -> R {
    let y: Basic = pw(base, &Basic::from_rational(Rat::ONE / Rat::from(param.n.clone())))?;
    let theta: &Basic = &gen.theta;
    match param.euler {
        Euler::Moebius => Ok(y),
        Euler::Leading => add(&[y, times(&param.alpha, theta)?]),
        Euler::Constant => div(&sub(&y, &param.alpha)?, theta),
        Euler::Root => div(&y, &sub(theta, &param.alpha)?),
    }
}

/// Map the generator of the stand-in, and the stand-in inside the branch
/// constants, to `target`; false when the tower uses the stand-in in a way this
/// does not cover (then nothing is integrated with it) (`_patched`).
fn patched(de: &mut DifferentialExtension, stand: &Basic, target: &Basic, kind: Extension) -> PolyResult<bool> {
    if !de.sincos_args.is_empty() {
        // restore_sincos() drops the terms free of the variable u, which
        // would drop terms in x
        return Ok(false);
    }
    let arg: &Basic = &stand.args()[0];
    let i: Basic = unique_dummy("i");
    let mut accounted: bool = false;
    let count: usize = de.exts.len().min(de.extargs.len());
    for j in 0..count {
        if de.exts[j] == Some(kind) && de.extargs[j].as_ref() == Some(arg) {
            de.Tfuncs[j] = TFunc {
                var: i.clone(),
                body: target.clone(),
            };
            accounted = true;
        } else if de.Tfuncs[j].apply(&de.x)?.has(stand) {
            return Ok(false);
        }
    }
    let mut backsubs: Vec<(Basic, Basic)> = Vec::new();
    for (old, new) in &de.backsubs {
        if old.has(stand) {
            return Ok(false);
        }
        let mut new: Basic = new.clone();
        if new.has(stand) {
            // a branch constant log(w) - (the generators of log(w)), with
            // the stand-in inside w: in x
            accounted = true;
            new = xrep(&new, &[(stand.clone(), target.clone())])?;
        }
        backsubs.push((old.clone(), new));
    }
    de.backsubs = backsubs;
    // the stand-in went into the tower either as its own generator or
    // through a branch constant; anything else is not understood
    Ok(accounted)
}

/// `(node, sign)` with `stand == sign*node` and `node` the `log` or `atan` node the tower
/// sees: the core writes `atan(-u**2)` as `-atan(u**2)` (an odd function), so the node of
/// the stand-in is `atan(u**2)` with the sign -1; `None` for another form
/// (`_stand_node`).
fn stand_node(stand: &Basic) -> Option<(Basic, i64)> {
    if is_fn(stand, &[Function::Log, Function::Atan]) {
        return Some((stand.clone(), 1));
    }
    let (coeff, rest) = as_coeff_mul(stand);
    if coeff == int(-1) && is_fn(&rest, &[Function::Atan]) {
        return Some((rest, -1));
    }
    None
}

/// `e` with the parameters replaced by their functions of `x`; for `theta =
/// atan(L)`, `tan(atan(L))` written `L` (the core leaves it, where SymPy evaluates
/// it) (`_back`).
fn back(e: &Basic, rule: &[(Basic, Basic)], gen: &Generator) -> R {
    let e: Basic = xrep(e, rule)?;
    if gen.kind == Kind::Atan {
        return xrep(&e, &[(tan(&gen.theta)?, gen.theta.args()[0].clone())]);
    }
    Ok(e)
}

fn is_non_elementary_integral(e: &Basic) -> bool {
    matches!(e.head(), Head::NonElementaryIntegral)
}

/// The integral `(A, I)` in the parameter `u` as an integral in `x`: `u = U(x)` and
/// the nonelementary part `i(u) du = i(U(x)) U'(x) dx` (`_mapped`).
fn mapped(
    f: &Basic,
    x: &Basic,
    found: &Integral,
    rule: &[(Basic, Basic)],
    big_u: &Basic,
    gen: &Generator,
) -> PolyResult<Integral> {
    let (a, i) = found;
    let elementary: Basic = back(a, rule, gen)?;
    if is_non_elementary_integral(i) {
        if elementary == Basic::zero() {
            return Ok((Basic::zero(), non_elementary_integral(f, x)?));
        }
        let integrand: Basic = times(&back(&i.args()[0], rule, gen)?, &diff(big_u, x)?)?;
        return Ok((elementary, non_elementary_integral(&integrand, x)?));
    }
    Ok((elementary, Basic::zero()))
}

/// The change of variable which removes the radicand `base`: its roots
/// `radicals`, its generator and the parametrisation of the curve (`None` when
/// there is none) (`_Plan`).
struct Plan {
    base: Basic,
    radicals: Vec<Basic>,
    gen: Generator,
    param: Option<Parametrisation>,
    u: Basic,
}

/// `_plan`.
fn plan(f: &Basic, x: &Basic, base: &Basic, roots: &[Basic]) -> PolyResult<Option<Plan>> {
    let Some((gen, r)) = generator(f, base, x)? else {
        return Ok(None);
    };
    let mut n: Int = Int::ONE;
    for q in roots.iter().filter_map(|p| p.args()[1].as_rational()) {
        n = lcm(&n, &denom(q));
    }
    let u: Basic = unique_dummy("u");
    let param: Option<Parametrisation> = parametrise(&r, &gen.big_theta, &n, &u)?;
    Ok(Some(Plan {
        base: base.clone(),
        radicals: roots.to_vec(),
        gen,
        param,
        u,
    }))
}

/// The integral of `f` by the change of variable `theta = s(u)` which removes the
/// radicand of `plan`; `None` when the integrand in `u` is not a transcendental
/// one (or one with fewer radicands) (`_substituted`).
fn substituted(
    f: &Basic,
    x: &Basic,
    plan: &Plan,
    param: &Parametrisation,
    handle_first: &str,
    rewrite_complex: Option<bool>,
    conds: &str,
) -> PolyResult<Option<Integral>> {
    let (gen, u) = (&plan.gen, &plan.u);
    let s: &Basic = &param.s;
    let mut rule: Vec<(Basic, Basic)> = gen.atoms.clone();
    for p in &plan.radicals {
        if let Some(q) = p.args()[1].as_rational() {
            let k: Rat = q * Rat::from(param.n.clone());
            let value: Basic = pw(&param.r, &Basic::integer(numer(&k)))?;
            match rule.iter_mut().find(|(old, _)| old == p) {
                Some(entry) => entry.1 = value,
                None => rule.push((p.clone(), value)),
            }
        }
    }
    let at_s: [(Basic, Basic); 1] = [(gen.big_theta.clone(), s.clone())];
    for (_, new) in rule.iter_mut() {
        *new = xrep(new, &at_s)?;
    }
    let f1: Basic = xrep(f, &rule)?;
    let (xs, stand) = gen.inverse(s)?;
    let mut node: Option<(Basic, i64)> = None;
    if let Some(stand) = &stand {
        node = stand_node(stand).filter(|(node, _)| !f1.has(node));
        if node.is_none() {
            // the stand-in is not a node of its own, or it would be ambiguous
            return Ok(None);
        }
    }
    let h: Basic = times(
        &times(&xrep(&f1, &[(x.clone(), xs)])?, &gen.dx_dtheta(s)?)?,
        &diff(s, u)?,
    )?;
    if h.has(x) || radicals(&h, u).len() >= radicals(f, x).len() {
        return Ok(None);
    }
    let big_u: Basic = parameter_of_x(gen, param, &plan.base)?;
    let mut rule: Vec<(Basic, Basic)> = vec![(u.clone(), big_u.clone())];
    let found: Integral = match node.filter(|(node, _)| h.has(node)) {
        Some((node, sign)) => {
            let kind: Extension = if gen.kind == Kind::Exp {
                Extension::Log
            } else {
                Extension::Atan
            };
            let big_x: Basic = unique_dummy("x");
            let mut de: DifferentialExtension = DifferentialExtension::new(&h, u, handle_first, true, rewrite_complex)?;
            // node == sign*stand, and the stand-in stands for the target
            if !patched(&mut de, &node, &times(&int(sign), &gen.target(&big_x)?)?, kind)? {
                return Ok(None);
            }
            rule.push((big_x, x.clone()));
            risch_integrate_separate(&h, u, Some(de), handle_first, rewrite_complex, conds)?
        }
        None => risch_integrate_separate(&h, u, None, handle_first, rewrite_complex, conds)?,
    };
    let (mut elementary, rest) = mapped(f, x, &found, &rule, &big_u, gen)?;
    if rest == Basic::zero() {
        // the radicand is constant where the determinant vanishes
        let parts: &[Basic] = std::slice::from_ref(&param.determinant);
        elementary = parameter_cases(f, x, &elementary, parts, handle_first, rewrite_complex, conds)?;
    }
    Ok(Some((elementary, rest)))
}

fn is_algebraic_expr(e: &Basic, x: &Basic) -> bool {
    polynomial_like(e, std::slice::from_ref(x), PolynomialKind::Algebraic) == Some(true)
}

/// Trager's algorithm on `f dx/dtheta` when it is an algebraic function of `theta`
/// (`x` only through `theta` and the radicals); `None` when it is not or the
/// integral is not decided (`_algebraic_in_theta`).
fn algebraic_in_theta(f: &Basic, x: &Basic, gen: &Generator) -> PolyResult<Option<Integral>> {
    if matches!(gen.kind, Kind::Tan | Kind::Atan) {
        // dx/dtheta is not algebraic in theta
        return Ok(None);
    }
    let t: &Basic = &gen.big_theta;
    let (xs, stand) = gen.inverse(t)?;
    let g: Basic = times(&xrep(&xrep(f, &gen.atoms)?, &[(x.clone(), xs)])?, &gen.dx_dtheta(t)?)?;
    if g.has(x) || stand.is_some_and(|stand| g.has(&stand)) || !is_algebraic_expr(&g, t) {
        return Ok(None);
    }
    let Some(found) = trager(&g, t)? else {
        return Ok(None);
    };
    let rule: [(Basic, Basic); 1] = [(t.clone(), gen.theta.clone())];
    Ok(Some(mapped(f, x, &found, &rule, &gen.theta, gen)?))
}

/// Trager's algorithm on the algebraic function `f`: `(F, 0)`, `(F,
/// NonElementaryIntegral(h, x))` when the remainder `h` is proved nonelementary,
/// `None` when the integral is not decided (`_trager`).
fn trager(f: &Basic, x: &Basic) -> PolyResult<Option<Integral>> {
    use crate::integrals::trager::{is_nonelementary_algebraic, trager_reduce};
    let Some((big_f, h)) = trager_reduce(f, x)? else {
        return Ok(None);
    };
    if h == Basic::zero() {
        return Ok(Some((big_f, h)));
    }
    if is_nonelementary_algebraic(f, x)? != Some(true) {
        return Ok(None);
    }
    if big_f == Basic::zero() {
        return Ok(Some((Basic::zero(), non_elementary_integral(f, x)?)));
    }
    Ok(Some((big_f, non_elementary_integral(&h, x)?)))
}

/// The isolated values `(p, v)` of the parameters at which a factor of one of
/// `parts` free of `x` vanishes: for each irreducible factor linear in a parameter
/// `p` with a numerical coefficient, `p` as a function of the others
/// (`_parameter_points`).
fn parameter_points(parts: &[Basic], x: &Basic) -> PolyResult<Vec<(Basic, Basic)>> {
    let mut points: Vec<(Basic, Basic)> = Vec::new();
    for part in parts {
        if part.free_symbols().iter().all(|s| s == x) {
            continue;
        }
        for mut g in factors_of(&crate::polys::polytools::factor(part, &[], false, true)?) {
            while g.is_pow() && is(&g.args()[1], Predicate::positive) == Some(true) {
                let base: Basic = g.args()[0].clone();
                g = base;
            }
            if g.has(x) {
                continue;
            }
            let mut symbols: Vec<Basic> = g.free_symbols().into_iter().collect();
            symbols.sort_by_key(name_of);
            for p in symbols {
                if polynomial_like(&g, std::slice::from_ref(&p), PolynomialKind::Polynomial) != Some(true) {
                    continue;
                }
                let c1: Basic = diff(&g, &p)?;
                if c1.has(&p) || !is_number(&c1) || c1 == Basic::zero() {
                    continue;
                }
                let value: Basic = expand(&div(&times(&int(-1), &sub(&g, &times(&c1, &p)?)?)?, &c1)?)?;
                let point: (Basic, Basic) = (p, value);
                if !points.contains(&point) {
                    points.push(point);
                }
                break;
            }
        }
    }
    Ok(points)
}

/// The antiderivative `generic` of `f` (for generic values of the parameters) with a
/// case for each isolated value of a parameter at which one of `parts` (expressions
/// in the parameters whose zeros change the structure of the radicals: the
/// determinant of a Möbius radicand, the leading coefficient of a radicand in the
/// top generator of the tower) vanishes and `generic` is undefined (`zoo` or `nan`
/// after the substitution) while `f` is defined and has an elementary integral
/// there: `Piecewise((value, Eq(p, v)), ..., (generic, True))`. Only with `conds ==
/// "piecewise"`; the other isolated values are left to `indefinite_integral`
/// (`parameter_cases`).
pub fn parameter_cases(
    f: &Basic,
    x: &Basic,
    generic: &Basic,
    parts: &[Basic],
    handle_first: &str,
    rewrite_complex: Option<bool>,
    conds: &str,
) -> R {
    if conds != "piecewise" || f.free_symbols().iter().all(|s| s == x) {
        return Ok(generic.clone());
    }
    let undefined = |e: &Basic| e.has(&Basic::zoo()) || e.has(&Basic::nan());
    let mut cases: Vec<(Basic, Basic)> = Vec::new();
    for (p, v) in parameter_points(parts, x)? {
        crate::timeout::check()?;
        if !undefined(&crate::core::subs::subs(generic, &p, &v)?) {
            continue;
        }
        let f_at: Basic = crate::core::subs::subs(f, &p, &v)?;
        if undefined(&f_at) {
            // the integrand is not defined there
            continue;
        }
        // the radicals of the parameters alone (sqrt(b)) as new constants:
        // an antiderivative for every value of them is one for theirs
        let mut constants: Vec<(Basic, Basic)> = Vec::new();
        for node in atoms(&f_at, &|n| {
            n.is_pow()
                && !n.has(x)
                && !n.free_symbols().is_empty()
                && n.args()[1].as_rational().is_some()
                && !is_integer_class(&n.args()[1])
        }) {
            constants.push((node, unique_dummy("c")));
        }
        let at: Basic = xrep(&f_at, &constants)?;
        let (a, rest) = match risch_integrate_separate(&at, x, None, handle_first, rewrite_complex, conds) {
            Ok(found) => found,
            Err(e) if unsupported_constant(&e) => continue,
            Err(e) => return Err(e),
        };
        if rest != Basic::zero() {
            continue;
        }
        let restore: Vec<(Basic, Basic)> = constants.into_iter().map(|(node, c)| (c, node)).collect();
        let a: Basic = xrep(&a, &restore)?;
        if undefined(&a) {
            continue;
        }
        cases.push((a, crate::core::relational::eq(&p, &v)?));
    }
    if cases.is_empty() {
        return Ok(generic.clone());
    }
    cases.push((generic.clone(), crate::core::logic::true_()));
    crate::functions::elementary::piecewise::piecewise(&cases)
}

/// The primes dividing `n` (`_prime_factors`).
fn prime_factors(mut n: i64) -> Vec<i64> {
    let mut found: Vec<i64> = Vec::new();
    let mut p: i64 = 2;
    while p * p <= n {
        if n % p == 0 {
            found.push(p);
            while n % p == 0 {
                n /= p;
            }
        }
        p += 1;
    }
    if n > 1 {
        found.push(n);
    }
    found
}

/// Whether the positive rational `q` is the `n`-th power of a rational number
/// (`_is_power`, which finds the root in floating point; the root is exact here).
fn is_power(q: &Rat, n: i64) -> bool {
    let root = |m: &Int| -> bool {
        // the smallest c with c**n >= m, by bisection
        let power = |c: &Int| c.pow(n as usize);
        let (mut low, mut high): (Int, Int) = (Int::ONE, Int::ONE);
        while power(&high) < *m {
            high *= Int::from(2);
        }
        while low < high {
            let middle: Int = (&low + &high) / Int::from(2);
            if power(&middle) < *m {
                low = middle + Int::ONE;
            } else {
                high = middle;
            }
        }
        power(&low) == *m
    };
    root(&numer(q)) && root(&denom(q))
}

/// The constant radicals `c**(p/q)` of an integrand as the powers `A**k` of `alpha =
/// c**(1/n)` (`n` odd, `A**n - c` irreducible over the rationals)
/// (`_ConstantRadical`).
struct ConstantRadical {
    c: Rat,
    n: i64,
    a: Basic,
    rule: Vec<(Basic, Basic)>,
}

impl ConstantRadical {
    /// The coefficients of `A**k = c**(k//n)*A**(k % n)` (`monomial` in
    /// `_in_powers`).
    fn monomial(&self, k: &Int) -> PolyResult<Vec<Basic>> {
        let (whole, part) = div_mod_floor(k, &Int::from(self.n));
        let value: Basic = pw(&Basic::from_rational(self.c.clone()), &Basic::integer(whole))?;
        let part: Basic = Basic::integer(part);
        Ok((0..self.n)
            .map(|i| if int(i) == part { value.clone() } else { Basic::zero() })
            .collect())
    }

    /// The product modulo `A**n - c` (`times` in `_in_powers`).
    fn times(&self, a: &[Basic], b: &[Basic]) -> PolyResult<Vec<Basic>> {
        let zero: Basic = Basic::zero();
        let c: Basic = Basic::from_rational(self.c.clone());
        let n: usize = a.len();
        let mut found: Vec<Basic> = vec![zero.clone(); n];
        for (i, ai) in a.iter().enumerate().filter(|(_, ai)| **ai != zero) {
            for (j, bj) in b.iter().enumerate().filter(|(_, bj)| **bj != zero) {
                let k: usize = i + j;
                let term: Basic = if k < n {
                    times(ai, bj)?
                } else {
                    mul(&[c.clone(), ai.clone(), bj.clone()])?
                };
                found[k % n] = add(&[found[k % n].clone(), term])?;
            }
        }
        Ok(found)
    }
}

/// The radicals of one positive rational number with odd indices in `f` (`2**(1/3)`,
/// `3**(2/5)`), which the field of the tower does not have (it has `I` and the square
/// roots of integers); `None` when there are none, several bases, or `c**(1/n)` has a
/// smaller degree than `n` (`_constant_radical`).
fn constant_radical(f: &Basic) -> PolyResult<Option<ConstantRadical>> {
    let nodes: Vec<Basic> = atoms(f, &|node| {
        node.is_pow()
            && node.args()[0].as_rational().is_some_and(|c| *c > Rat::ZERO)
            && node.args()[1]
                .as_rational()
                .map(denom)
                .is_some_and(|q| q != Int::ONE && &q % Int::from(2) == Int::ONE)
    });
    let Some(c) = nodes.first().and_then(|node| node.args()[0].as_rational()).cloned() else {
        return Ok(None);
    };
    if nodes.iter().any(|node| node.args()[0].as_rational() != Some(&c)) {
        return Ok(None);
    }
    let mut index: Int = Int::ONE;
    for q in nodes.iter().filter_map(|node| node.args()[1].as_rational()) {
        index = lcm(&index, &denom(q));
    }
    let n: i64 =
        i64::try_from(&index).map_err(|_| PolyError::NotImplemented(format!("the index {} is too large", index)))?;
    // Capelli: A**n - c is irreducible over QQ when c is no l-th power for
    // the primes l dividing n (n odd)
    if prime_factors(n).into_iter().any(|l| is_power(&c, l)) {
        return Ok(None);
    }
    let a: Basic = unique_dummy("alpha");
    let mut rule: Vec<(Basic, Basic)> = Vec::new();
    for node in &nodes {
        if let Some(q) = node.args()[1].as_rational() {
            let k: Rat = q * Rat::from(index.clone());
            rule.push((node.clone(), pw(&a, &Basic::integer(numer(&k)))?));
        }
    }
    Ok(Some(ConstantRadical { c, n, a, rule }))
}

/// The coefficients `[e_0, ..., e_(n-1)]`, free of `A`, with `e == sum e_i*A**i` modulo
/// `A**n - c`; `None` when `A` is in `e` other than in sums, products and integer powers
/// of `A` and of polynomials in it (inside a function, a radical or a denominator)
/// (`_in_powers`).
fn in_powers(e: &Basic, radical: &ConstantRadical) -> PolyResult<Option<Vec<Basic>>> {
    let zero: Vec<Basic> = vec![Basic::zero(); radical.n as usize];
    if !e.has(&radical.a) {
        let mut found: Vec<Basic> = zero;
        found[0] = e.clone();
        return Ok(Some(found));
    }
    if *e == radical.a {
        return Ok(Some(radical.monomial(&Int::ONE)?));
    }
    if e.is_pow() && is_integer_class(&e.args()[1]) {
        let base: &Basic = &e.args()[0];
        let k: Int = e.args()[1].as_rational().map_or(Int::ZERO, numer);
        if *base == radical.a {
            return Ok(Some(radical.monomial(&k)?));
        }
        if k < Int::ZERO {
            return Ok(None);
        }
        let Some(inner) = in_powers(base, radical)? else {
            return Ok(None);
        };
        let mut found: Vec<Basic> = radical.monomial(&Int::ZERO)?;
        let mut done: Int = Int::ZERO;
        while done < k {
            crate::timeout::check()?;
            found = radical.times(&found, &inner)?;
            done += Int::ONE;
        }
        return Ok(Some(found));
    }
    if e.is_add() {
        let mut found: Vec<Basic> = zero;
        for a in e.args() {
            let Some(part) = in_powers(a, radical)? else {
                return Ok(None);
            };
            for (u, v) in found.iter_mut().zip(part) {
                *u = add(&[u.clone(), v])?;
            }
        }
        return Ok(Some(found));
    }
    if e.is_mul() {
        let mut found: Vec<Basic> = radical.monomial(&Int::ZERO)?;
        for a in e.args() {
            let Some(part) = in_powers(a, radical)? else {
                return Ok(None);
            };
            found = radical.times(&found, &part)?;
        }
        return Ok(Some(found));
    }
    Ok(None)
}

/// The integral of `f` with a constant radical `alpha = c**(1/n)` (`n` odd) which the
/// field of the tower does not have, from those of the parts `f_i` of `f = sum_i
/// alpha**i f_i` (`i < n`, the `f_i` free of `alpha`) (`_by_constant_radical`).
///
/// Theorem: `f` has an elementary integral if and only if every `f_i` has one. The
/// constant field `C_0` of the other parts (the rationals, `I`, square roots,
/// parameters) has degree a power of two over the rationals (times a purely
/// transcendental extension), so `alpha`, of odd degree `n` over the rationals
/// (Capelli), has degree `n` over `C_0` and over the field `L` of the `f_i` (algebraic
/// over the constants means constant). The embeddings `tau_k: alpha -> zeta**k alpha`
/// over `L` commute with the derivation and map an elementary integral of `f` to one
/// of `tau_k(f) = sum_i (zeta**k alpha)**i f_i`; the Vandermonde matrix of the `n`
/// distinct conjugates gives back each `f_i` as a constant combination of the
/// `tau_k(f)` (Liouville's theorem: the constants enter linearly). Hence the
/// nonelementary parts, summed with their powers of `alpha`, are not elementary.
fn by_constant_radical(
    f: &Basic,
    x: &Basic,
    handle_first: &str,
    rewrite_complex: Option<bool>,
    conds: &str,
) -> PolyResult<Option<Integral>> {
    let Some(radical) = constant_radical(f)? else {
        return Ok(None);
    };
    let Some(parts) = in_powers(&xrep(f, &radical.rule)?, &radical)? else {
        return Ok(None);
    };
    if parts.iter().any(|p| p.has(&radical.a)) {
        return Ok(None);
    }
    let zero: Basic = Basic::zero();
    let mut elementary: Vec<Basic> = Vec::new();
    let mut rest: Vec<Basic> = Vec::new();
    for (i, part) in parts.iter().enumerate() {
        if *part == zero {
            continue;
        }
        let exponent: Rat = Rat::from(Int::from(i)) / Rat::from(Int::from(radical.n));
        let alpha: Basic = pw(
            &Basic::from_rational(radical.c.clone()),
            &Basic::from_rational(exponent),
        )?;
        let (a, n) = risch_integrate_separate(part, x, None, handle_first, rewrite_complex, conds)?;
        if a != zero {
            elementary.push(times(&alpha, &a)?);
        }
        if is_non_elementary_integral(&n) {
            rest.push(times(&alpha, &n.args()[0])?);
        }
    }
    let result: Basic = add(&elementary)?;
    if rest.is_empty() {
        return Ok(Some((result, zero)));
    }
    if result == zero {
        return Ok(Some((zero, non_elementary_integral(f, x)?)));
    }
    Ok(Some((result, non_elementary_integral(&add(&rest)?, x)?)))
}

/// The integral of `f`, which has roots of functions of `x`, as
/// [`risch_integrate_separate`] returns it: `(ans, i)` with `ans` elementary and
/// `i` a `NonElementaryIntegral` (proved) or 0; `None` when no change of variable
/// removes the roots and the integrand is not algebraic, or the integral is not
/// decided (`integrate_algebraic`).
///
/// The roots are removed one radicand at a time, the innermost first, by the
/// rational parametrisations of the module documentation; a radicand without
/// one goes to Trager's algorithm when `f` is algebraic in its generator. `None`
/// also when the Risch algorithm on every transformed integrand raises
/// `NotImplementedError` or Trager's algorithm does not decide:
/// [`risch_integrate_separate`] then raises its own `NotImplementedError` about
/// `f`.
pub fn integrate_algebraic(
    f: &Basic,
    x: &Basic,
    handle_first: &str,
    rewrite_complex: Option<bool>,
    conds: &str,
) -> PolyResult<Option<Integral>> {
    if let Some(found) = by_constant_radical(f, x, handle_first, rewrite_complex, conds)? {
        return Ok(Some(found));
    }
    let roots: Vec<(Basic, Vec<Basic>)> = radicals(f, x);
    if roots.is_empty() {
        return Ok(None);
    }
    let mut plans: Vec<Plan> = Vec::new();
    for base in radicands(f, x) {
        if let Some((_, nodes)) = roots.iter().find(|(b, _)| *b == base) {
            plans.extend(plan(f, x, &base, nodes)?);
        }
    }
    // the Möbius radicands first: the substitution is fast, and the answer
    // is written in powers of the root; then the others by Trager's
    // algorithm when the integrand is algebraic in their generator (its
    // answers are written with the roots themselves), else by Euler's
    // substitutions
    let is_moebius = |plan: &Plan| plan.param.as_ref().is_some_and(|p| p.euler == Euler::Moebius);
    let mut steps: Vec<(&Plan, bool)> = plans.iter().filter(|p| is_moebius(p)).map(|p| (p, false)).collect();
    let mut algebraic_tried: bool = false;
    for plan in plans.iter().filter(|p| !is_moebius(p)) {
        if plan.gen.kind != Kind::X || !algebraic_tried {
            algebraic_tried = algebraic_tried || plan.gen.kind == Kind::X;
            steps.push((plan, true));
        }
        if plan.param.is_some() {
            steps.push((plan, false));
        }
    }
    for (plan, by_trager) in steps {
        crate::timeout::check()?;
        let found: PolyResult<Option<Integral>> = match &plan.param {
            _ if by_trager => algebraic_in_theta(f, x, &plan.gen),
            Some(param) => substituted(f, x, plan, param, handle_first, rewrite_complex, conds),
            None => Ok(None),
        };
        match found {
            Ok(Some(found)) => return Ok(Some(found)),
            Ok(None) => {}
            // the integrand in u is not one the Risch algorithm handles;
            // another radicand may still do (every change of variable is
            // valid), else the caller's error about f is raised
            Err(e) if unsupported_constant(&e) => {}
            Err(e) => return Err(e),
        }
    }
    if !algebraic_tried && is_algebraic_expr(f, x) {
        return trager(f, x);
    }
    // one radicand which mixes the generators of the tower (sqrt(x +
    // exp(x))): the components in the powers of the radical
    integrate_radical_tower(f, x, handle_first, rewrite_complex, conds)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn half() -> Basic {
        crate::integrals::risch::risch::small_rational(1, 2)
    }

    #[test]
    fn innermost_radicands_first() {
        let x: Basic = crate::core::symbol::Symbol::new("x", &[]).0;
        let root: Basic = pw(&x, &half()).unwrap();
        let outer: Basic = add(&[Basic::one(), root]).unwrap();
        let f: Basic = times(&pw(&outer, &half()).unwrap(), &exp(&x).unwrap()).unwrap();
        assert_eq!(radicands(&f, &x), vec![x, outer]);
    }

    #[test]
    fn square_roots_of_rationals() {
        let q: Rat = Rat::from(Int::from(9)) / Rat::from(Int::from(4));
        assert_eq!(
            rational_root(&q),
            Some(Rat::from(Int::from(3)) / Rat::from(Int::from(2)))
        );
        assert_eq!(rational_root(&-q), None);
        assert_eq!(rational_root(&Rat::from(Int::from(2))), None);
    }

    #[test]
    fn powers_of_rationals() {
        let q: Rat = Rat::from(Int::from(8)) / Rat::from(Int::from(27));
        assert!(is_power(&q, 3));
        assert!(!is_power(&q, 5));
        assert!(!is_power(&Rat::from(Int::from(2)), 3));
        assert_eq!(prime_factors(45), vec![3, 5]);
    }

    #[test]
    fn coefficients_of_a_constant_radical() {
        let x: Basic = crate::core::symbol::Symbol::new("x", &[]).0;
        let third = |k: i64| pw(&int(2), &crate::integrals::risch::risch::small_rational(k, 3)).unwrap();
        // (x + 2**(1/3))**2 + 2**(2/3) == x**2 + 2*x*2**(1/3) + 2*2**(2/3)
        let square: Basic = pw(&add(&[x.clone(), third(1)]).unwrap(), &int(2)).unwrap();
        let f: Basic = add(&[square, third(2)]).unwrap();
        let radical: ConstantRadical = constant_radical(&f).unwrap().unwrap();
        let parts: Vec<Basic> = in_powers(&xrep(&f, &radical.rule).unwrap(), &radical).unwrap().unwrap();
        let expected: Vec<Basic> = vec![pw(&x, &int(2)).unwrap(), times(&int(2), &x).unwrap(), int(2)];
        assert_eq!(parts, expected);
        assert!(constant_radical(&x).unwrap().is_none());
    }
}
