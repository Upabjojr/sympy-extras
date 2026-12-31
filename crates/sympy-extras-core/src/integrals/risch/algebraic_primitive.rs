//! Port of `sympy_extras/integrals/risch/algebraic_primitive.py`.
//!
//! Primitive monomials over an algebraic function field: the integrands
//! which are polynomials in logarithms, arc-tangents and inverse trigonometric
//! or hyperbolic functions of algebraic functions of `x`, with algebraic
//! coefficients, on a curve of any genus.
//!
//! Let `E = \mathbb{Q}(x, y_1, \ldots, y_r)` be the field of the radicals of
//! the integrand (an algebraic function field, the field of a plane curve of
//! any genus), and `\theta_1, \ldots, \theta_k` functions with derivatives
//! `\eta_j = D\theta_j \in E`: `\log v`, `\operatorname{atan} v`,
//! `\operatorname{atanh} v`, `\operatorname{asin} v`, `\operatorname{acos}
//! v`, `\operatorname{asinh} v`, `\operatorname{acosh} v` and their
//! reciprocal forms (`acot`, `acoth`, `asec`, `acsc`, `asech`,
//! `acsch`) of algebraic functions `v` of `x`. Each `\eta_j` is a
//! logarithmic derivative over `E(i)`, so `\int \eta_j` is elementary. The
//! integrand is `f = \sum_e a_e \theta^e`, a polynomial in the `\theta_j`
//! with coefficients `a_e \in E`.
//!
//! **The third-kind part.** The Hermite reduction on the curve with
//! Trager's criterion at infinity (`sympy_extras.integrals.curves.integrate_on_curve`
//! with `logarithms=False`; Horowitz–Ostrogradsky for a rational `g`)
//! writes `g \in E` as `g = DG + r` with `r\,dx` a differential with at most
//! simple poles at every place of the curve (a differential of the first or
//! third kind), or proves `\int g` not elementary \[Trager\]. This `r` is
//! unique: if `r_1 - r_2 = Dw`, a pole of order `k \ge 1` of `w` would give
//! `dw` a pole of order `k + 1 \ge 2`, so `w` is constant and `r_1 = r_2`. The
//! same argument gives the lemma used throughout:
//!
//! > **Lemma.** If `\omega, \omega_1, \ldots, \omega_s` have at most simple
//! > poles and `\omega - \sum_j c_j \omega_j = dw` with constants `c_j` and
//! > `w \in E`, then `\omega = \sum_j c_j \omega_j`.
//!
//! (The pull-back to a covering curve keeps the poles simple, so the
//! differentials may be computed on the curves of different subfields of
//! `E`.)
//!
//! **The limited integration problem** \[Bronstein\] (chapter 7): given `g \in
//! E` and `\eta_{j_1}, \ldots, \eta_{j_s}`, find `b \in E` and constants
//! `c_j` with `g = Db + \sum_j c_j \eta_j`. A solution makes `\int g`
//! elementary, so when Trager's criterion proves `\int g` not elementary
//! there is none. Otherwise, with `g = DG + r` and `\eta_j = DG_j + r_j`,
//! the lemma says that a solution exists exactly when `r = \sum_j c_j r_j`,
//! a linear system over `\mathbb{Q}` (the coordinates of the `r` in a basis
//! of a common function field `\mathbb{Q}(x)[y]/(F)`, their numerators over
//! a common denominator, coefficient by coefficient), and then `b = G -
//! \sum_j c_j G_j`. The `\theta_j` are algebraically independent over `E`
//! exactly when no nontrivial combination `\sum_j c_j \eta_j` is a
//! derivative in `E` (Ostrowski's theorem \[Rosenlicht\]), that is, when the
//! `r_j` are linearly independent over `\mathbb{Q}` (the lemma again): this
//! is checked first, and the solutions `c_j` are then unique.
//!
//! **The polynomial reduction** in a primitive monomial `\theta` (`\eta =
//! D\theta \in E`) over `K = E(\theta_1, \ldots, \theta_{l-1})`
//! \[Bronstein\] (section 5.8, the primitive case): if `\int f` is
//! elementary for `f = \sum_{i \le m} f_i \theta^i \in K[\theta]`, then by
//! Liouville's theorem `f = Dq + \sum c \, Du/u` with `q = \sum_{i \le m + 1}
//! b_i \theta^i \in K[\theta]`, `b_{m+1}` constant and the `u` in `K` (an
//! irreducible factor of `\theta` in `q` or in a `u` would leave a pole: the
//! primitive monomials have no special polynomials). Comparing the
//! coefficients of `\theta^i`, for `i = m, \ldots, 1`: `f_i - (i + 1)
//! \beta_{i+1} \eta = D b_i + (i + 1) k_{i+1} \eta`, with `b_{i+1} =
//! \beta_{i+1} + k_{i+1}` and `k_{i+1}` constant: a limited integration
//! problem over `K`, solved recursively in the `\theta_j` of the lower
//! levels (each a polynomial with coefficients in `E`, the parameters `\eta`
//! entering only the coefficient of `\theta_j^0`); no solution proves `\int
//! f` not elementary. The last coefficient, `f_0 - \beta_1 \eta`, is
//! integrated with logarithms (the constant `k_1` is absorbed by them since
//! `\eta` is a logarithmic derivative) by the same recursion, and over `E` by
//! `risch.risch_integrate_separate` (Trager's algorithm on the
//! curve): its antiderivative, or a remainder proved not elementary, which
//! is then one of `f`.
//!
//! **Dependent radicals and irrational constants.** The curve algorithm
//! needs independent radicals over `\mathbb{Q}`. The class of a radical
//! `B^{1/q}` is the vector `e/q` of the exponents `e` of the irreducible
//! factors of `B`, modulo the integers (Kummer theory over
//! `\overline{\mathbb{Q}}(x)`); a radical whose class is a combination
//! `\sum m_i e_i/q_i` of those of the others (`sqrt(x**2 - 1)` next to the
//! `sqrt(x - 1)*sqrt(x + 1)` of the derivative of `acosh(x)`;
//! `cbrt(2*x**2 - 2)` next to `cbrt(x**2 - 1)`) is written
//! `sigma*R*prod(B_i**(m_i/q_i))` with `R` rational and `sigma**q` a
//! rational number, so that `sigma` is locally constant (`1` for `x >
//! 1` and `-1` for `x < -1` in the first example, `cbrt(2)` in the
//! second). The irrational constants of the integrand (`sqrt(2)`,
//! `2**(1/3)`, `I`) are symbols of the same kind, `tau**L` rational.
//! The integrand is `sum_S s**S f_S` with the `f_S` over the independent
//! radicals and the rationals, and `sum_S s**S F_S` is an antiderivative
//! when the `F_S` are (`D s == 0` wherever the radicals are analytic). A
//! remainder is proved nonelementary when it has one component only
//! (`s**S h_S` on each region where the symbols are constant), or when the
//! monomials in the symbols are linearly independent over `\mathbb{Q}` for
//! every value they take (the characteristic polynomial of a combination of
//! them in the algebra `\mathbb{Q}[s]/(s_j^{q_j} - c_j)` irreducible): the
//! traces from `K(s)` to `K` then isolate each component, so `sum_S s**S
//! h_S` has an elementary integral only when every `h_S` has one
//! \[Bronstein\] (Liouville's theorem). Symbols whose values are rational
//! multiples of roots of unity of order dividing 8 or 12 (`+-1` for
//! `sqrt(x**2 - 1)/(sqrt(x - 1)*sqrt(x + 1))`, the cube roots of unity for
//! `cbrt((x - 1)**3)/(x - 1)`) are given each value in turn and the
//! integrand, split over `\mathbb{Q}(\sqrt{2}, \sqrt{3}, i)`, integrated
//! again; `(1 + sigma)*h`, zero where `sigma == -1`, is not decided.
//!
//! **Dependent radicals in the derivatives** (`sqrt(1 - x**2)` of
//! `asin(x)` next to the `sqrt(x**2 - 1)` of `acosh(x**2)`): the
//! radicals of the derivatives are sorted into classes like those of the
//! integrand, and a derivative `\eta_j = s^{S_j} e_j`, a monomial in the
//! locally constant symbols times `e_j \in E`, is that of `\theta_j` while
//! `\theta_j' = \theta_j/s^{S_j}` has the derivative `e_j` (the symbols are
//! constant wherever the radicals are analytic): the tower is built on the
//! `\theta_j'`, the integrand rewritten with `\theta_j = s^{S_j}\theta_j'`
//! and the answer written back through `\theta_j' = \theta_j\,
//! v^{-S_j}`, `v` the values of the symbols (`sqrt(x**2 - 1)/sqrt(1 -
//! x**2)`, of square `-1`: `acosh(x**2)` divided by it has the
//! derivative of `-asin(x**2)`). A derivative with several components in
//! the symbols is refused (round 32, task RTL).
//!
//! **Isotypic components.** The integral bases of the field of all the
//! radicals take minutes from degree 8 on (`sqrt(x)*acosh(x**2)`, over
//! `sqrt(x)`, `sqrt(x**2 - 1)` and `sqrt(x**2 + 1)`). When the radicals
//! `y_i = B_i^{1/q_i}` are independent and their field regular, the Galois
//! group `\prod \mathbb{Z}/q_i` of the field over
//! `\overline{\mathbb{Q}}(x)` acts on the monomials `y^K` by characters, and
//! the Hermite reduction commutes with it: the third-kind part of `\sum_K
//! c_K y^K` is the sum of those of the `c_K y^K`, each a rational multiple
//! of `y^K`, computed on the cyclic curve `u^L = R`, `L` the order of `K`
//! and `y^K` a constant multiple of `u` (`x**(3/2)/(sqrt(x**2 -
//! 1)*sqrt(x**2 + 1))` on a curve of degree 2 instead of 8). The last
//! step, the integral of an algebraic function, works the same way
//! (`_Tower.algebraic`): the integral of `c_K y^K` is `y^K/u` (locally
//! constant) times that of `c_K u`, and a component without an elementary
//! integral leaves the sum without one. A sum over independent irrational
//! constants (`sqrt(2)*f + g`) is split by them first, in both steps
//! (`_constant_parts`). The linear
//! algebra over `\mathbb{Q}` uses the coordinates in the monomial basis,
//! all multiplied by the product of the denominators (no inverse in the
//! field). The fields of radicals are refused only above degree
//! `MAX_DEGREE` (256), a guard.
//!
//! So `asin(x**2)` integrates to `x*asin(x**2)` plus the integral of
//! `-2*x**2/sqrt(1 - x**4)`, an elliptic integral of the second kind
//! which Trager's criterion proves not elementary, and `log(x)/sqrt(x**3 +
//! 1)` is not elementary because `1/sqrt(x**3 + 1)` (the coefficient of
//! `log(x)`) is not the derivative of a function of the curve plus a
//! constant times `1/x`.
//!
//! **A function in a denominator** with rational coefficients
//! (`sqrt(x**3 + 1)/log(x)`, `1/(x*sqrt(x**3 + 1)*(log(x)**2 + 1))`):
//! the Hermite reduction in that function and the residue criterion over the
//! others and `E`, then the polynomial reduction above for the polynomial
//! part ([`super::primitive_fractions`], round 32, task RTL).
//!
//! **Radicands which mix** `x` with the inverse functions of one conic
//! (`sqrt(x + asin(x))`) and square roots dependent on the conic's through
//! a locally constant sign (`sqrt(x**2 - 1)` next to `acosh(x)`): the
//! integrands which are not polynomials in the functions go to
//! [`super::mixed_primitive`] (the conic's parametrisation and
//! [`super::radical_tower`]).
//!
//! What is not done (`None`, so that the caller raises
//! `NotImplementedError`): integrands with `log(x)` or an arc in a
//! denominator whose coefficients are not rational numbers (`1/(x +
//! log(x))` over a curve: the gcds and the normal and special parts in
//! `E[\theta]`), or with two functions in denominators, exponentials or
//! tangents (task of `algebraic_exponential`), symbolic parameters, irrational
//! constants other than radicals of rational numbers (`pi` as a factor of
//! the whole integrand only), and constants in the arguments of the
//! functions or inside the radicands (the curves of
//! `sympy_extras.integrals.curves` are over `\mathbb{Q}`), arguments
//! which are not algebraic functions of `x` (`log(log(x))`), algebraically
//! dependent functions (`asin(x**2)` with `acos(x**2)`, `log(x)` with
//! `log(2*x)`, `asin(x)` with `acosh(x)`), radicals whose class has an order `d` over the others with `d` and
//! the index over `d` not coprime (`(x**2)**(1/4)` alone, `(x**2 -
//! 1)**(1/4)` next to `sqrt(x - 1)*sqrt(x + 1)`: nested radicals over the
//! field of the others), remainders in several components of
//! dependent symbols other than those of `_values` (`sigma**6 ==
//! 8`), and
//! the curves on which the logarithmic part of the last step is not
//! decided.
//!
//! Behaviour decisions (also in `docs/conventions.md`): the antiderivative
//! is written as a polynomial in the user's functions with the algebraic
//! coefficients of the curve algorithm, and a proved nonelementary part is
//! the remainder of the last step (`x*asin(x**2)` and the integral of
//! `-2*x**2/sqrt(1 - x**4)` for `asin(x**2)`), or the whole integrand
//! when a coefficient of a positive power has no solution.
//!
//! # References
//!
//! - \[Bronstein\] M. Bronstein, *Symbolic Integration I: Transcendental
//!   Functions*, 2nd edition, Springer, 2005: section 5.8 (the polynomial
//!   part in a primitive monomial, by limited integration problems),
//!   chapter 7 (the limited integration problem), section 5.1 (Liouville's
//!   theorem); the field of constants is any differential field, here an
//!   algebraic function field. Also *Integration of elementary functions*,
//!   J. Symb. Comp. 9 (1990), for the mixed algebraic-transcendental case.
//! - \[Trager\] B. M. Trager, *Integration of Algebraic Functions*, PhD
//!   thesis, MIT, 1984: the Hermite reduction in an integral basis normal at
//!   infinity and the criterion which proves an integral not elementary.
//! - \[Davenport\] J. H. Davenport, *On the Integration of Algebraic
//!   Functions*, LNCS 102, Springer, 1981.
//! - \[Rosenlicht\] M. Rosenlicht, *Integration in finite terms*, Amer. Math.
//!   Monthly 79 (1972): Liouville's theorem and the independence of
//!   primitives (Ostrowski).

#![allow(non_snake_case, clippy::type_complexity, clippy::mutable_key_type)]

use std::cell::RefCell;
use std::collections::{BTreeMap, HashMap, HashSet};

use super::risch::{
    add, atoms, int, is_fn, is_non_elementary, mul, non_elementary_integral, pw, risch_integrate_separate,
    small_rational, smaller_first, unsupported_constant, xrep,
};
use crate::core::basic::{Basic, Function, Head};
use crate::core::expr::{as_independent, is_integer_class, polynomial_like, terms_of, PolynomialKind};
use crate::error::{PolyError, PolyResult};
use crate::integrals::curves::{integrate_on_curve, AlgebraicIntegrand, Fraction};
use crate::matrices::domainmatrix::DomainMatrix;
use crate::numbers::{
    abs, denom, div_mod_floor, gcd, is_negative, lcm, numer, rat, rat_floor, rat_is_negative, Int, Rat,
};
use crate::polys::densearith::{dup_exquo, dup_mul, dup_quo};
use crate::polys::domains::domain::Domain;
use crate::polys::domains::fractionfield::{FracElement, FractionField};
use crate::polys::domains::integerring::ZZ;
use crate::polys::domains::polynomialring::PolynomialRing;
use crate::polys::domains::rationalfield::{RationalField, QQ};
use crate::polys::euclidtools::dup_lcm;
use crate::polys::factortools::dup_zz_irreducible_p;
use crate::polys::polytools::{cancel, factor_list_fraction, FactorMethod};
use crate::polys::polyutils::dict_from_expr;
use crate::polys::rings::Monomial;
use crate::polys::rootoftools::polynomial_coefficients;
use crate::polys::sqfreetools::dup_sqf_p;
use crate::simplify::radsimp::fraction;

type R = PolyResult<Basic>;

/// The functions whose derivatives are algebraic functions of an algebraic argument
/// (`PRIMITIVES`).
pub const PRIMITIVES: [Function; 13] = [
    Function::Log,
    Function::Atan,
    Function::Acot,
    Function::Atanh,
    Function::Acoth,
    Function::Asin,
    Function::Acos,
    Function::Asec,
    Function::Acsc,
    Function::Asinh,
    Function::Acosh,
    Function::Asech,
    Function::Acsch,
];

/// The largest degree over `Q(x)` of the field of the radicals: a guard only (round 29
/// refused fields above degree 4, whose integral bases took minutes; the isotypic
/// components work on cyclic curves of the order of one monomial, and
/// `sqrt(x)*sqrt(x + 1)*...*sqrt(x + 5)*asinh(x)`, of degree 128, takes a second)
/// (`MAX_DEGREE`).
pub const MAX_DEGREE: i64 = 256;

/// The exponents of a monomial in the functions `theta_j`.
pub(super) type Exponents = Vec<i64>;
/// A polynomial in the functions `theta_j` with coefficients in `E`.
pub(super) type Polynomial = BTreeMap<Exponents, Basic>;
/// A rational function of `x` over the rationals: numerator and denominator, highest
/// degree first.
pub type RationalPair = (Vec<Rat>, Vec<Rat>);
/// An element of a function field by its coordinates over `Q(x)`.
pub type Coordinates = Vec<RationalPair>;
/// `(G, r)` of [`third_kind_part`], `None` when the integral is proved not elementary.
type Part = Option<(Basic, Basic)>;

/// A step the module does not decide (unsupported field, parameters, an undecided
/// logarithmic part): `_Refused`, which every caller treats as a
/// `NotImplementedError`.
pub(super) fn refused(message: String) -> PolyError {
    PolyError::NotImplemented(message)
}

/// Whether Python's `except (ValueError, BasePolynomialError, ArithmeticError)`
/// catches the error.
fn is_algebra_error(e: &PolyError) -> bool {
    matches!(
        e,
        PolyError::Value(_)
            | PolyError::Polys(..)
            | PolyError::HeuristicGCDFailed(_)
            | PolyError::Arithmetic(_)
            | PolyError::ZeroDivision(_)
    ) && !is_non_elementary(e)
}

fn small(n: &Int) -> PolyResult<i64> {
    i64::try_from(n).map_err(|_| refused(format!("the exponent {} is too large", n)))
}

fn negated(e: &Basic) -> R {
    mul(&[int(-1), e.clone()])
}

fn is_algebraic(e: &Basic, x: &Basic) -> bool {
    polynomial_like(e, std::slice::from_ref(x), PolynomialKind::Algebraic) == Some(true)
}

fn is_rational(e: &Basic, symbols: &[Basic]) -> bool {
    polynomial_like(e, symbols, PolynomialKind::Rational) == Some(true)
}

// The third-kind part and the coordinates

/// The radicals of `e` (powers with a fractional exponent of a base depending on
/// `x`) (`_radicals`).
fn radicals(e: &Basic, x: &Basic) -> Vec<Basic> {
    atoms(e, &|node| {
        node.is_pow()
            && node.args()[1].as_rational().is_some()
            && !is_integer_class(&node.args()[1])
            && node.args()[0].has(x)
    })
}

/// `(G, r)` with `g == G' + r` for a rational function `g` of `x`: the polynomial part
/// and the Horowitz–Ostrogradsky reduction, `r` proper with a squarefree denominator
/// (`_rational_third_kind`).
fn rational_third_kind(g: &Basic, x: &Basic) -> PolyResult<(Basic, Basic)> {
    use super::rationaltools::{polynomial_part, ratint_ratpart};
    let (n, d) = fraction(&cancel(g, &[])?)?;
    let (p, remainder) = polynomial_part(&n, &d, x)?;
    if remainder == Basic::zero() {
        return Ok((p, Basic::zero()));
    }
    let (a, b) = ratint_ratpart(&remainder, &d, x)?;
    Ok((add(&[p, a])?, b))
}

/// The third-kind part and what follows from it, `None` for `(False, None)` of the
/// Python: the parts are not of the expected form.
type ComponentsPart = Option<Part>;

/// `(G, r)` with `g == G' + r` and `r dx` a differential with at most simple poles on
/// the curve of the radicals of `g` (unique: see the module documentation), or `None`
/// when Trager's criterion proves the integral of `g` not elementary.
/// `NotImplementedError` when `g` is not an algebraic function of `x` over the
/// rationals which the curve algorithm handles (parameters, dependent radicals)
/// (`third_kind_part`).
pub fn third_kind_part(g: &Basic, x: &Basic) -> PolyResult<Part> {
    if *g == Basic::zero() {
        return Ok(Some((Basic::zero(), Basic::zero())));
    }
    if g.free_symbols().iter().any(|s| s != x) {
        return Err(refused(format!("parameters in {}", g)));
    }
    if radicals(g, x).is_empty() {
        if !is_rational(g, std::slice::from_ref(x)) {
            return Err(refused(format!("{} is not an algebraic function of {}", g, x)));
        }
        return match rational_third_kind(g, x) {
            Ok(found) => Ok(Some(found)),
            Err(e) if is_algebra_error(&e) => Err(refused(format!("the rational reduction of {} failed: {}", g, e))),
            Err(e) => Err(e),
        };
    }
    if let Some(parts) = constant_parts(g, x)? {
        // g == sum_m c**m*g_m: the parts are those of the g_m (the
        // decomposition is unique and linear over the constants), and one
        // g_m without an elementary integral leaves g without one (the
        // monomials c**m are independent: see independent)
        let mut big_g: Basic = Basic::zero();
        let mut r: Basic = Basic::zero();
        for (value, part) in &parts {
            crate::timeout::check()?;
            let Some(found) = third_kind_part(part, x)? else {
                return Ok(None);
            };
            big_g = add(&[big_g, mul(&[value.clone(), found.0])?])?;
            r = add(&[r, mul(&[value.clone(), found.1])?])?;
        }
        return Ok(Some((big_g, r)));
    }
    let components: Option<Vec<Component>> = match isotypic_components(g, x) {
        Err(e) if is_algebra_error(&e) => None,
        found => found?,
    };
    if let Some(components) = components {
        if let Some(found) = third_kind_by_components(&components, x)? {
            return Ok(found);
        }
    }
    whole_third_kind_part(g, x)
}

/// `g` as `sum_m c**m*g_m`, the `c**m` monomials in its irrational constants
/// (`sqrt(2)`, `2**(1/3)`, `I`) linearly independent over the rationals for all their
/// values ([`independent`]) and the `g_m` free of constants with independent radicals
/// of a field regular over the rationals ([`radical_degree`]), as the pairs `(c**m,
/// g_m)`; `None` when `g` is not of this kind or has no such constant
/// (`_constant_parts`).
fn constant_parts(g: &Basic, x: &Basic) -> PolyResult<Option<Vec<(Basic, Basic)>>> {
    if irrational_constants(g).is_empty() {
        return Ok(None);
    }
    let mut rule: Vec<(Basic, Basic)> = Vec::new();
    let mut classes: Vec<RadicalClass> = Vec::new();
    constant_classes(g, &mut rule, &mut classes)?;
    if classes.is_empty() || !independent(&classes)? {
        return Ok(None);
    }
    let symbols: Vec<Basic> = classes.iter().map(|c| c.symbol.clone()).collect();
    let Some(polynomial) = polynomial_in(&xrep(g, &rule)?, &symbols, x)? else {
        return Ok(None);
    };
    let mut found: Vec<(Basic, Basic)> = Vec::new();
    for (powers, part) in components(&polynomial, 0, &classes)? {
        let coefficient: Basic = part.get(&Vec::new()).cloned().unwrap_or_else(Basic::zero);
        if !irrational_constants(&coefficient).is_empty() {
            return Ok(None);
        }
        found.push((class_monomial(&classes, &powers)?, coefficient));
    }
    let coefficients: Vec<Basic> = found.iter().map(|(_, part)| part.clone()).collect();
    if radical_degree(&coefficients, x)?.is_none() {
        return Ok(None);
    }
    Ok(Some(found))
}

/// The product of the values of the classes to the `powers`.
fn class_monomial(classes: &[RadicalClass], powers: &[i64]) -> R {
    let mut factors: Vec<Basic> = Vec::new();
    for (c, k) in classes.iter().zip(powers) {
        if *k != 0 {
            factors.push(pw(&c.value, &int(*k))?);
        }
    }
    mul(&factors)
}

/// A component `c*monomial` of an algebraic function, `c` rational, with `monomial` a
/// locally constant multiple of `cyclic == base**(1/index)` (`_Component`; `base` and
/// `index` are its last entry, `back`).
#[derive(Clone, Debug)]
pub struct Component {
    pub c: Basic,
    pub monomial: Basic,
    pub cyclic: Basic,
    pub base: Basic,
    pub index: u32,
}

/// The [`third_kind_part`] of the sum of the components, each on the cyclic curve
/// `u**L == base` of its monomial; `None` when a part is not of the expected form (the
/// caller works on the whole curve) (`_third_kind_by_components`).
fn third_kind_by_components(components: &[Component], x: &Basic) -> PolyResult<ComponentsPart> {
    let mut big_g: Basic = Basic::zero();
    let mut r: Basic = Basic::zero();
    for component in components {
        crate::timeout::check()?;
        let rational: bool = component.monomial == Basic::one();
        let part: Part = if rational {
            third_kind_part(&component.c, x)?
        } else {
            whole_third_kind_part(&mul(&[component.c.clone(), component.cyclic.clone()])?, x)?
        };
        let Some(part) = part else {
            // an isotypic component without an elementary integral: the
            // sum has none either (the component is a combination of the
            // conjugates of the sum)
            return Ok(Some(None));
        };
        if rational {
            big_g = add(&[big_g, part.0])?;
            r = add(&[r, part.1])?;
            continue;
        }
        // the parts of c*cyclic are rational multiples of cyclic (they are
        // in the same isotypic component): those of c*monomial are the
        // same multiples of monomial
        let a: Option<Basic> = cyclic_multiple(&part.0, component, x)?;
        let b: Option<Basic> = cyclic_multiple(&part.1, component, x)?;
        let (Some(a), Some(b)) = (a, b) else {
            return Ok(None);
        };
        big_g = add(&[big_g, mul(&[a, component.monomial.clone()])?])?;
        r = add(&[r, mul(&[b, component.monomial.clone()])?])?;
    }
    Ok(Some(Some((big_g, r))))
}

/// [`third_kind_part`] on the curve of all the radicals of `g`
/// (`_whole_third_kind_part`).
pub fn whole_third_kind_part(g: &Basic, x: &Basic) -> PolyResult<Part> {
    let reduced = || -> PolyResult<Part> {
        let integrand: AlgebraicIntegrand = AlgebraicIntegrand::new(g, x)?;
        let result = integrate_on_curve(&integrand, false)?;
        if result.nonelementary == Some(true) {
            // a pole at infinity after the Hermite reduction in a basis
            // normal there: not elementary [Trager]
            return Ok(None);
        }
        Ok(Some((result.elementary_part(None)?, result.remainder_expr(None)?)))
    };
    match reduced() {
        Err(e) if is_algebra_error(&e) => Err(refused(format!("the curve of {} is not handled: {}", g, e))),
        found => found,
    }
}

/// `(c, q)` with `p == c*q`, `q` with coprime integer coefficients and a positive
/// leading one (`_integer_primitive`).
fn integer_primitive(p: &[Rat]) -> (Rat, Vec<Rat>) {
    let mut denominator: Int = Int::ONE;
    for c in p {
        denominator = lcm(&denominator, &denom(c));
    }
    let scale: Rat = Rat::from(denominator.clone());
    let integers: Vec<Int> = p.iter().map(|c| numer(&(c * &scale))).collect();
    let mut content: Int = Int::ZERO;
    for i in &integers {
        content = gcd(&content, i);
    }
    if is_negative(&integers[0]) {
        content = -content;
    }
    let content: Rat = Rat::from(content);
    let primitive: Vec<Rat> = integers.into_iter().map(|i| Rat::from(i) / &content).collect();
    (content / scale, primitive)
}

/// The bases of the `radicals` with the least common multiples of their indices, in the
/// order of [`smaller_first`]; `None` when a radicand is nested, not rational in `x` or
/// has irrational constants.
fn rational_radicands(roots: Vec<Basic>, x: &Basic) -> PolyResult<Option<Vec<(Basic, u32)>>> {
    let mut bases: Vec<(Basic, u32)> = Vec::new();
    for radical in smaller_first(roots) {
        let base: &Basic = &radical.args()[0];
        if !radicals(base, x).is_empty()
            || !is_rational(base, std::slice::from_ref(x))
            || !irrational_constants(base).is_empty()
        {
            return Ok(None);
        }
        join_index(&mut bases, base, exponent_denominator(&radical)?);
    }
    Ok(Some(bases))
}

/// The denominator of the exponent of a radical.
fn exponent_denominator(radical: &Basic) -> PolyResult<u32> {
    let q: Int = radical.args()[1].as_rational().map_or(Int::ONE, denom);
    u32::try_from(&q).map_err(|_| refused(format!("the index {} is too large", q)))
}

/// `indices[base] = lcm(indices.get(base, 1), q)`.
fn join_index(indices: &mut Vec<(Basic, u32)>, base: &Basic, q: u32) {
    match indices.iter_mut().find(|(b, _)| b == base) {
        Some(entry) => entry.1 = small_lcm(entry.1, q),
        None => indices.push((base.clone(), q)),
    }
}

fn small_gcd(a: u32, b: u32) -> u32 {
    let (mut a, mut b): (u32, u32) = (a, b);
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a
}

fn small_lcm(a: u32, b: u32) -> u32 {
    a / small_gcd(a, b) * b
}

/// `g` as `sum_K c_K*y**K` over its radicals `y_i == B_i**(1/q_i)` (two radicands at
/// least, independent, the field regular: the monomials are the isotypic components of
/// the action of the Galois group `(Z/q_1) x ... x (Z/q_m)` of the field over the closure
/// of `Q` with `x`), each monomial with its cyclic radical `u == R**(1/L)`, `L` the order
/// of `K`, `R` with integer coefficients and `y**K == s*|C|**(1/L)*u`, `s` locally
/// constant (`s**L == 1`) and `C` the rational content of `prod(B_i**(K_i*L/q_i))`: the
/// Hermite reduction commutes with the Galois group, so it works on each component on
/// the curve `u**L == R`, of degree `L` instead of `prod(q_i)`. `None` when `g` is not of
/// this kind or a denominator is singular (`_isotypic_components`).
pub fn isotypic_components(g: &Basic, x: &Basic) -> PolyResult<Option<Vec<Component>>> {
    let Some(bases) = rational_radicands(radicals(g, x), x)? else {
        return Ok(None);
    };
    if bases.len() < 2 {
        return Ok(None);
    }
    let product: i64 = bases.iter().map(|(_, q)| i64::from(*q)).product();
    if radical_degree(std::slice::from_ref(g), x)? != Some(product) {
        return Ok(None);
    }
    let algebra: RadicalAlgebra = RadicalAlgebra::new(&bases, x)?;
    let mut rewritten: Basic = g.clone();
    for ((base, q), y) in bases.iter().zip(&algebra.symbols) {
        let Some(next) = rewrite_radical(&rewritten, base, y, *q)? else {
            return Ok(None);
        };
        rewritten = next;
    }
    let Some(element) = algebra.quotient(&rewritten, x)? else {
        return Ok(None);
    };
    let k = &algebra.K;
    let mut components: Vec<Component> = Vec::new();
    for (monomial, c) in &element {
        let coefficient: Basic = k.to_expr(c)?;
        if monomial.iter().all(|e| *e == 0) {
            components.push(Component {
                c: coefficient,
                monomial: Basic::one(),
                cyclic: Basic::one(),
                base: Basic::one(),
                index: 1,
            });
            continue;
        }
        let mut order: u32 = 1;
        for (e, q) in monomial.iter().zip(&algebra.indices) {
            order = small_lcm(order, q / small_gcd(*e, *q));
        }
        let mut radicand: FracElement<Rat> = k.one();
        for (i, (e, q)) in monomial.iter().zip(&algebra.indices).enumerate() {
            radicand = k.mul(&radicand, &algebra.power(i, e * order / q)?);
        }
        let (c_numerator, numerator) = integer_primitive(&radicand.numer);
        let (c_denominator, denominator) = integer_primitive(&radicand.denom);
        let sign: Basic = int(if rat_is_negative(&(c_numerator / c_denominator)) {
            -1
        } else {
            1
        });
        let base: Basic = mul(&[
            sign,
            k.ring.to_expr(&numerator)?,
            pw(&k.ring.to_expr(&denominator)?, &int(-1))?,
        ])?;
        let cyclic: Basic = pw(&base, &small_rational(1, i64::from(order)))?;
        if !cyclic.is_pow() || cyclic.args()[0] != base {
            return Ok(None);
        }
        let mut factors: Vec<Basic> = Vec::new();
        for ((b, _), (e, q)) in bases.iter().zip(monomial.iter().zip(&algebra.indices)) {
            if *e != 0 {
                factors.push(pw(b, &small_rational(i64::from(*e), i64::from(*q)))?);
            }
        }
        components.push(Component {
            c: coefficient,
            monomial: mul(&factors)?,
            cyclic,
            base,
            index: order,
        });
    }
    Ok(Some(components))
}

/// The rational function `a` with `e == a*base**(1/L)`, `base` and `L` of the
/// component, or `None` (`_cyclic_multiple`).
fn cyclic_multiple(e: &Basic, back: &Component, x: &Basic) -> PolyResult<Option<Basic>> {
    if *e == Basic::zero() {
        return Ok(Some(Basic::zero()));
    }
    let coordinates = || -> PolyResult<Option<(RadicalAlgebra, AlgebraElement)>> {
        let algebra: RadicalAlgebra = RadicalAlgebra::new(&[(back.base.clone(), back.index)], x)?;
        let Some(rewritten) = rewrite_radical(e, &back.base, &algebra.symbols[0], back.index)? else {
            return Ok(None);
        };
        let element: Option<AlgebraElement> = algebra.quotient(&rewritten, x)?;
        Ok(element.map(|element| (algebra, element)))
    };
    let (algebra, element) = match coordinates() {
        Ok(Some(found)) => found,
        Ok(None) => return Ok(None),
        Err(e) if is_algebra_error(&e) => return Ok(None),
        Err(e) => return Err(e),
    };
    let generator: Monomial = vec![1];
    if element.keys().any(|m| *m != generator) {
        return Ok(None);
    }
    Ok(Some(match element.get(&generator) {
        Some(c) => algebra.K.to_expr(c)?,
        None => Basic::zero(),
    }))
}

/// `e`, a function on the cyclic curve of an isotypic component, times the locally
/// constant `monomial/cyclic`: `a*monomial` when `e == a*cyclic`, `a` rational
/// (`_back_to_monomial`).
fn back_to_monomial(e: &Basic, component: &Component, x: &Basic) -> R {
    if let Some(multiple) = cyclic_multiple(e, component, x)? {
        return mul(&[multiple, component.monomial.clone()]);
    }
    mul(&[component.monomial.clone(), pw(&component.cyclic, &int(-1))?, e.clone()])
}

/// `e` with the powers `base**(p/s)` as `symbol**(p*q/s)`: only those with a fractional
/// exponent (an integer power of the radicand is a rational function, and the `x**2` of
/// `sqrt(x**2 - 1)` is not to become `symbol**4` when `base` is `x`) (`_rewrite_radical`);
/// `None` where the Python raises `_Refused`: a radical is not a power of
/// `base**(1/q)`.
pub fn rewrite_radical(e: &Basic, base: &Basic, symbol: &Basic, q: u32) -> PolyResult<Option<Basic>> {
    let mut rule: Vec<(Basic, Basic)> = Vec::new();
    for node in atoms(e, &|n| {
        n.is_pow() && n.args()[0] == *base && !is_integer_class(&n.args()[1])
    }) {
        let Some(r) = node.args()[1].as_rational() else {
            continue;
        };
        let exponent: Rat = r * Rat::from(Int::from(q));
        if denom(&exponent) != Int::ONE {
            return Ok(None);
        }
        rule.push((node.clone(), pw(symbol, &Basic::integer(numer(&exponent)))?));
    }
    if rule.is_empty() {
        return Ok(Some(e.clone()));
    }
    Ok(Some(xrep(e, &rule)?))
}

/// [`rewrite_radical`], refused when a radical is not a power of `base**(1/q)`.
fn rewrite_radical_strict(e: &Basic, base: &Basic, symbol: &Basic, q: u32) -> R {
    rewrite_radical(e, base, symbol, q)?
        .ok_or_else(|| refused(format!("a radical of {} is not a power of {}**(1/{})", e, base, q)))
}

/// `_fraction_pair`.
fn fraction_pair(c: &Fraction) -> RationalPair {
    let plain = |p: &[Vec<Rat>]| -> Vec<Rat> { p.iter().map(|n| n.first().cloned().unwrap_or(Rat::ZERO)).collect() };
    (plain(&c.numer), plain(&c.denom))
}

/// `_rational_coordinates`.
fn rational_coordinates(e: &Basic, x: &Basic) -> PolyResult<RationalPair> {
    let (n, d) = fraction(&cancel(e, &[])?)?;
    let plain = |p: &Basic| -> PolyResult<Vec<Rat>> {
        let mut coefficients: Vec<Rat> = Vec::new();
        for c in polynomial_coefficients(p, x)? {
            let Some(q) = c.as_rational() else {
                return Err(refused(format!("the coefficient {} is not rational", c)));
            };
            coefficients.push(q.clone());
        }
        Ok(coefficients.into_iter().skip_while(|c| c.is_zero()).collect())
    };
    Ok((plain(&n)?, plain(&d)?))
}

/// The coordinates over `Q(x)` of the algebraic functions `exprs`, all multiplied by one
/// nonzero element of their field (which keeps the linear relations over the
/// rationals between them): in the basis of the monomials in the radicals when these
/// are independent and their field is regular ([`RadicalAlgebra`]), else in the powers
/// of a primitive element of the field of all the radicals ([`AlgebraicIntegrand`])
/// (`_coordinates`).
pub fn coordinates(exprs: &[Basic], x: &Basic) -> PolyResult<Vec<Coordinates>> {
    let mut roots: Vec<Basic> = Vec::new();
    for e in exprs {
        for r in radicals(e, x) {
            if !roots.contains(&r) {
                roots.push(r);
            }
        }
    }
    if roots.is_empty() {
        return exprs.iter().map(|e| Ok(vec![rational_coordinates(e, x)?])).collect();
    }
    if let Some(fast) = monomial_coordinates(exprs, &roots, x)? {
        return Ok(fast);
    }
    let shown: String = crate::core::printing::sstr(&Basic::new(Head::Tuple, roots.clone()));
    let field: AlgebraicIntegrand = match AlgebraicIntegrand::new(&add(&smaller_first(roots))?, x) {
        Ok(field) => field,
        Err(e) if is_algebra_error(&e) => return Err(refused(format!("no common field for {}: {}", shown, e))),
        Err(e) => return Err(e),
    };
    let mut symbols: Vec<Basic> = vec![x.clone()];
    symbols.extend(field.generators.iter().map(|g| g.symbol.clone()));
    let mut result: Vec<Coordinates> = Vec::new();
    for e in exprs {
        let mut rewritten: Basic = e.clone();
        for g in &field.generators {
            rewritten = rewrite_radical_strict(&rewritten, &g.base, &g.symbol, g.q)?;
        }
        if !is_rational(&rewritten, &symbols) {
            return Err(refused(format!("{} is not in the field of {}", e, shown)));
        }
        let element = match field.to_field(&rewritten) {
            Ok(element) => element,
            Err(error) if is_algebra_error(&error) => {
                return Err(refused(format!("{} is not in the field of {}: {}", e, shown, error)))
            }
            Err(error) => return Err(error),
        };
        result.push(element.coefficients.iter().map(fraction_pair).collect());
    }
    Ok(result)
}

/// An element of [`RadicalAlgebra`]: its coordinates by monomial (`_AlgebraElement`).
type AlgebraElement = BTreeMap<Monomial, FracElement<Rat>>;

/// The algebra `Q(x)[y_1, ..., y_m]/(y_i^{q_i} - B_i)`, the `B_i` rational functions of
/// `x`, with the basis of the monomials `prod y_i^{k_i}`, `k_i < q_i`: the field of the
/// radicals `B_i^{1/q_i}` when its degree over `Q(x)` is the product of the `q_i`
/// ([`radical_degree`]). No inverse is needed for the linear relations: the elements
/// are multiplied by the product of the denominators (`_RadicalAlgebra`).
struct RadicalAlgebra {
    K: FractionField<RationalField>,
    indices: Vec<u32>,
    bases: Vec<FracElement<Rat>>,
    symbols: Vec<Basic>,
    names: Vec<String>,
    monomials: Vec<Monomial>,
}

impl RadicalAlgebra {
    fn new(radicands: &[(Basic, u32)], x: &Basic) -> PolyResult<RadicalAlgebra> {
        let variable: &str = match x.head() {
            Head::Symbol(s) | Head::Dummy(s, _) => &s.name,
            _ => return Err(refused(format!("the variable {} is not a symbol", x))),
        };
        let k: FractionField<RationalField> = FractionField::new(PolynomialRing::new(QQ, variable));
        let bases: Vec<FracElement<Rat>> = radicands
            .iter()
            .map(|(b, _)| k.from_expr(b))
            .collect::<PolyResult<_>>()?;
        let names: Vec<String> = (0..radicands.len())
            .map(|i| format!("_radical_{}_{}", i, variable))
            .collect();
        let symbols: Vec<Basic> = names
            .iter()
            .map(|name| crate::core::symbol::Dummy::new(name, &[]).0)
            .collect();
        let indices: Vec<u32> = radicands.iter().map(|(_, q)| *q).collect();
        let monomials: Vec<Monomial> = exponent_vectors(&indices);
        Ok(RadicalAlgebra {
            K: k,
            indices,
            bases,
            symbols,
            names,
            monomials,
        })
    }

    /// `B_i**k` (`power`).
    fn power(&self, i: usize, k: u32) -> PolyResult<FracElement<Rat>> {
        let mut result: FracElement<Rat> = self.K.one();
        for _ in 0..k {
            crate::timeout::check()?;
            result = self.K.mul(&result, &self.bases[i]);
        }
        Ok(result)
    }

    /// Adds `c*prod(y_i**e_i)` with `y_i**q_i == B_i` (`_term`).
    fn term(&self, monomial: &[u32], c: FracElement<Rat>, result: &mut AlgebraElement) -> PolyResult<()> {
        let mut c: FracElement<Rat> = c;
        let mut key: Monomial = Vec::with_capacity(monomial.len());
        for (i, (e, q)) in monomial.iter().zip(&self.indices).enumerate() {
            if e >= q {
                c = self.K.mul(&c, &self.power(i, e / q)?);
            }
            key.push(e % q);
        }
        let total: FracElement<Rat> = match result.get(&key) {
            Some(old) => self.K.add(old, &c),
            None => c,
        };
        if self.K.is_zero(&total) {
            result.remove(&key);
        } else {
            result.insert(key, total);
        }
        Ok(())
    }

    /// A polynomial in the symbols with coefficients rational in `x`
    /// (`from_polynomial`).
    fn from_polynomial(&self, p: &Basic) -> PolyResult<AlgebraElement> {
        let mut result: AlgebraElement = AlgebraElement::new();
        for (monomial, c) in dict_from_expr(p, &self.names, &self.K)? {
            self.term(&monomial, c, &mut result)?;
        }
        Ok(result)
    }

    /// The element of a rational function of `x` and the symbols; `None` when `e` is not
    /// one or its denominator has no inverse (the common part of
    /// `_isotypic_components` and `_cyclic_multiple`).
    fn quotient(&self, e: &Basic, x: &Basic) -> PolyResult<Option<AlgebraElement>> {
        if !is_rational(e, &self.variables(x)) {
            return Ok(None);
        }
        let (n, d) = fraction(&cancel(e, &[])?)?;
        let Some(inverse) = self.inverse(&self.from_polynomial(&d)?)? else {
            return Ok(None);
        };
        Ok(Some(self.multiply(&self.from_polynomial(&n)?, &inverse)?))
    }

    /// `x` and the symbols.
    fn variables(&self, x: &Basic) -> Vec<Basic> {
        std::iter::once(x.clone()).chain(self.symbols.iter().cloned()).collect()
    }

    fn multiply(&self, a: &AlgebraElement, b: &AlgebraElement) -> PolyResult<AlgebraElement> {
        let mut result: AlgebraElement = AlgebraElement::new();
        for (m1, c1) in a {
            crate::timeout::check()?;
            for (m2, c2) in b {
                let m: Monomial = m1.iter().zip(m2).map(|(u, v)| u + v).collect();
                self.term(&m, self.K.mul(c1, c2), &mut result)?;
            }
        }
        Ok(result)
    }

    /// The inverse of `c*prod(y_i**k_i)`: `prod(y_i**(q_i - k_i))` over `c*prod(B_i)` (the
    /// `i` with `k_i > 0`); `None` for a sum of monomials (`monomial_inverse`).
    fn monomial_inverse(&self, a: &AlgebraElement) -> PolyResult<Option<AlgebraElement>> {
        let mut entries = a.iter();
        let (Some((monomial, c)), None) = (entries.next(), entries.next()) else {
            return Ok(None);
        };
        let mut scale: FracElement<Rat> = c.clone();
        let mut inverse: Monomial = Vec::with_capacity(monomial.len());
        for (i, (k, q)) in monomial.iter().zip(&self.indices).enumerate() {
            if *k != 0 {
                scale = self.K.mul(&scale, &self.bases[i]);
                inverse.push(q - k);
            } else {
                inverse.push(0);
            }
        }
        Ok(Some(AlgebraElement::from([(inverse, self.K.invert(&scale)?)])))
    }

    /// The inverse of `a`: at once for a monomial, else by the linear system of the
    /// multiplication by `a` in the monomial basis (Gauss-Jordan over `Q(x)`); `None`
    /// when it is singular (the algebra is not a field, or `a` is zero) (`inverse`).
    fn inverse(&self, a: &AlgebraElement) -> PolyResult<Option<AlgebraElement>> {
        let found: Option<AlgebraElement> = self.monomial_inverse(a)?;
        if found.is_some() || a.is_empty() {
            return Ok(found);
        }
        let k = &self.K;
        let n: usize = self.monomials.len();
        let index: HashMap<&Monomial, usize> = self.monomials.iter().enumerate().map(|(i, m)| (m, i)).collect();
        // column j: a times the j-th monomial; the right-hand side: 1
        let mut rows: Vec<Vec<FracElement<Rat>>> = vec![vec![k.zero(); n + 1]; n];
        for (j, m) in self.monomials.iter().enumerate() {
            let unit: AlgebraElement = AlgebraElement::from([(m.clone(), k.one())]);
            for (monomial, c) in self.multiply(a, &unit)? {
                rows[index[&monomial]][j] = c;
            }
        }
        rows[index[&vec![0; self.indices.len()]]][n] = k.one();
        for column in 0..n {
            let Some(pivot) = (column..n).find(|i| !k.is_zero(&rows[*i][column])) else {
                return Ok(None);
            };
            rows.swap(column, pivot);
            let scale: FracElement<Rat> = k.invert(&rows[column][column])?;
            let row: Vec<FracElement<Rat>> = rows[column].iter().map(|c| k.mul(&scale, c)).collect();
            for (i, other) in rows.iter_mut().enumerate() {
                if i != column && !k.is_zero(&other[column]) {
                    crate::timeout::check()?;
                    let factor: FracElement<Rat> = other[column].clone();
                    *other = other
                        .iter()
                        .zip(&row)
                        .map(|(c, d)| k.sub(c, &k.mul(&factor, d)))
                        .collect();
                }
            }
            rows[column] = row;
        }
        let mut inverse: AlgebraElement = AlgebraElement::new();
        for (m, row) in self.monomials.iter().zip(rows) {
            if !k.is_zero(&row[n]) {
                inverse.insert(m.clone(), row[n].clone());
            }
        }
        Ok(Some(inverse))
    }

    fn coordinates(&self, a: &AlgebraElement) -> Coordinates {
        self.monomials
            .iter()
            .map(|m| match a.get(m) {
                Some(c) => (c.numer.clone(), c.denom.clone()),
                None => (Vec::new(), vec![Rat::ONE]),
            })
            .collect()
    }
}

/// The vectors of exponents `0 <= k_i < q_i`, the last one running first.
fn exponent_vectors(sizes: &[u32]) -> Vec<Monomial> {
    let mut monomials: Vec<Monomial> = vec![Vec::new()];
    for q in sizes {
        monomials = monomials
            .iter()
            .flat_map(|m| {
                (0..*q).map(move |k| {
                    let mut next: Monomial = m.clone();
                    next.push(k);
                    next
                })
            })
            .collect();
    }
    monomials
}

/// [`coordinates`] in [`RadicalAlgebra`], `None` when the radicals are not independent
/// radicals of rational functions over the rationals (nested, dependent). Radicals of
/// rational numbers and `I` (the curve algorithm writes `(2*x**2 - 2)**(1/3)` as
/// `2**(1/3)*(x**2 - 1)**(1/3)`) are generators too, when the algebra of the constants is
/// a field ([`independent`]): with the field of the radicals regular, the whole
/// algebra is then a field (`_monomial_coordinates`).
fn monomial_coordinates(exprs: &[Basic], roots: &[Basic], x: &Basic) -> PolyResult<Option<Vec<Coordinates>>> {
    let Some(mut generators) = rational_radicands(roots.to_vec(), x)? else {
        return Ok(None);
    };
    let product: i64 = generators.iter().map(|(_, q)| i64::from(*q)).product();
    if radical_degree(exprs, x)? != Some(product) {
        return Ok(None);
    }
    // the constants: their bases (-1 for I) and indices
    let mut constants: Vec<(Basic, u32)> = Vec::new();
    let mut unit: bool = false;
    for e in exprs {
        for node in irrational_constants(e) {
            if node.is_pow() {
                join_index(&mut constants, &node.args()[0], exponent_denominator(&node)?);
            } else {
                unit = true;
            }
        }
    }
    let mut constant_bases: Vec<Basic> = smaller_first(constants.iter().map(|(c, _)| c.clone()).collect());
    if unit {
        constant_bases.push(int(-1));
        join_index(&mut constants, &int(-1), 2);
    }
    let mut classes: Vec<RadicalClass> = Vec::new();
    for c in constant_bases {
        let Some(power) = c.as_rational().cloned() else {
            return Ok(None);
        };
        let index: u32 = constants.iter().find(|(b, _)| *b == c).map_or(1, |(_, q)| *q);
        generators.push((c.clone(), index));
        classes.push(RadicalClass::new("tau", c, i64::from(index), power));
    }
    if !classes.is_empty() && !independent(&classes)? {
        return Ok(None);
    }
    match algebra_coordinates(exprs, &generators, unit, x) {
        Err(e) if is_algebra_error(&e) => Ok(None),
        found => found,
    }
}

/// The guarded part of `_monomial_coordinates`: `exprs` in the algebra of the
/// `generators`, the last of which is `-1` when `unit` says that `I` occurs.
fn algebra_coordinates(
    exprs: &[Basic],
    generators: &[(Basic, u32)],
    unit: bool,
    x: &Basic,
) -> PolyResult<Option<Vec<Coordinates>>> {
    let algebra: RadicalAlgebra = RadicalAlgebra::new(generators, x)?;
    let variables: Vec<Basic> = algebra.variables(x);
    let mut numerators: Vec<AlgebraElement> = Vec::new();
    let mut denominators: Vec<AlgebraElement> = Vec::new();
    for e in exprs {
        crate::timeout::check()?;
        let mut rewritten: Basic = e.clone();
        for ((base, q), y) in generators.iter().zip(&algebra.symbols) {
            rewritten = rewrite_radical_strict(&rewritten, base, y, *q)?;
        }
        if let (true, Some(tau), Some((_, q))) = (unit, algebra.symbols.last(), generators.last()) {
            // I == (-1)**(1/2)
            rewritten = xrep(
                &rewritten,
                &[(Basic::imaginary_unit(), pw(tau, &int(i64::from(q / 2)))?)],
            )?;
        }
        if !is_rational(&rewritten, &variables) {
            return Ok(None);
        }
        let (n, d) = fraction(&cancel(&rewritten, &[])?)?;
        let numerator: AlgebraElement = algebra.from_polynomial(&n)?;
        let denominator: AlgebraElement = algebra.from_polynomial(&d)?;
        if denominator.is_empty() {
            return Ok(None);
        }
        numerators.push(numerator);
        denominators.push(denominator);
    }
    // the monomial denominators inverted, the others multiplied through
    // (their product is nonzero: the algebra is a field)
    let inverses: Vec<Option<AlgebraElement>> = denominators
        .iter()
        .map(|d| algebra.monomial_inverse(d))
        .collect::<PolyResult<_>>()?;
    let mut result: Vec<Coordinates> = Vec::new();
    for (k, numerator) in numerators.into_iter().enumerate() {
        let mut element: AlgebraElement = numerator;
        if let Some(inverse) = &inverses[k] {
            element = algebra.multiply(&element, inverse)?;
        }
        for (l, (other, inverse)) in denominators.iter().zip(&inverses).enumerate() {
            if inverse.is_none() && l != k {
                element = algebra.multiply(&element, other)?;
            }
        }
        result.push(algebra.coordinates(&element));
    }
    Ok(Some(result))
}

/// The coefficient of `x^k` of a dense polynomial (`_coefficient`).
fn coefficient(p: &[Rat], k: usize) -> Rat {
    if k < p.len() {
        p[p.len() - 1 - k].clone()
    } else {
        Rat::ZERO
    }
}

/// The linear equations over the rationals of `target == sum_j c_j vectors[j]`: each
/// coordinate over the least common multiple of the denominators, coefficient by
/// coefficient (`_equations`).
pub(super) fn equations(target: &Coordinates, vectors: &[Coordinates]) -> PolyResult<(Vec<Vec<Rat>>, Vec<Rat>)> {
    let mut rows: Vec<Vec<Rat>> = Vec::new();
    let mut rhs: Vec<Rat> = Vec::new();
    for t in 0..target.len() {
        let mut pairs: Vec<&RationalPair> = vectors.iter().map(|v| &v[t]).collect();
        pairs.push(&target[t]);
        let mut common: Vec<Rat> = vec![Rat::ONE];
        for (numerator, denominator) in &pairs {
            if !numerator.is_empty() {
                common = dup_lcm(&common, denominator, &QQ);
            }
        }
        let mut polynomials: Vec<Vec<Rat>> = Vec::new();
        for (numerator, denominator) in &pairs {
            polynomials.push(if numerator.is_empty() {
                Vec::new()
            } else {
                dup_mul(numerator, &dup_exquo(&common, denominator, &QQ)?, &QQ)
            });
        }
        let size: usize = polynomials.iter().map(Vec::len).max().unwrap_or(0);
        for k in 0..size {
            let mut row: Vec<Rat> = polynomials.iter().map(|p| coefficient(p, k)).collect();
            rhs.push(row.pop().expect("the target"));
            rows.push(row);
        }
    }
    Ok((rows, rhs))
}

/// A solution of the linear system over the rationals (the free unknowns zero),
/// `None` when it is inconsistent, and the rank (`_solve`).
pub(super) fn solve(rows: &[Vec<Rat>], rhs: &[Rat], n: usize) -> (Option<Vec<Rat>>, usize) {
    let mut matrix: Vec<Vec<Rat>> = rows
        .iter()
        .zip(rhs)
        .map(|(row, b)| row.iter().cloned().chain(std::iter::once(b.clone())).collect())
        .collect();
    let mut pivots: Vec<usize> = Vec::new();
    let mut r: usize = 0;
    for column in 0..n {
        let Some(pivot) = (r..matrix.len()).find(|i| !matrix[*i][column].is_zero()) else {
            continue;
        };
        matrix.swap(r, pivot);
        let inverse: Rat = Rat::ONE / &matrix[r][column];
        let row: Vec<Rat> = matrix[r].iter().map(|a| a * &inverse).collect();
        for (i, other) in matrix.iter_mut().enumerate() {
            if i != r && !other[column].is_zero() {
                let factor: Rat = other[column].clone();
                *other = other.iter().zip(&row).map(|(a, b)| a - &factor * b).collect();
            }
        }
        matrix[r] = row;
        pivots.push(column);
        r += 1;
    }
    if matrix[r..].iter().any(|row| !row[n].is_zero()) {
        return (None, r);
    }
    let mut solution: Vec<Rat> = vec![Rat::ZERO; n];
    for (i, column) in pivots.iter().enumerate() {
        solution[*column] = matrix[i][n].clone();
    }
    (Some(solution), r)
}

/// `(b, [c_1, ..., c_s])` with `g == b' + sum_j c_j*etas[j]`, `b` an algebraic function
/// and the `c_j` rational numbers, or `None` when there is none (proved: see the module
/// documentation). The integrals of the `etas` must be elementary, and the solution is
/// unique (up to a constant in `b`) when the `etas` are independent modulo the
/// derivatives; `NotImplementedError` when undecided (`limited_integrate_on_curve`).
pub fn limited_integrate_on_curve(g: &Basic, etas: &[Basic], x: &Basic) -> PolyResult<Option<(Basic, Vec<Basic>)>> {
    let parts: Vec<Part> = etas
        .iter()
        .map(|eta| third_kind_part(eta, x))
        .collect::<PolyResult<_>>()?;
    let references: Vec<Option<&(Basic, Basic)>> = parts.iter().map(Option::as_ref).collect();
    limited(g, &references, x, &RefCell::new(HashMap::new()))
}

/// The limited integration problem with the third-kind parts of the parameters given
/// (those of `g` kept in `cache`: the recursion asks for some twice, and the integral
/// bases are the expensive part) (`_limited`).
fn limited(
    g: &Basic,
    parts: &[Option<&(Basic, Basic)>],
    x: &Basic,
    cache: &RefCell<HashMap<Basic, Part>>,
) -> PolyResult<Option<(Basic, Vec<Basic>)>> {
    let known: Option<Part> = cache.borrow().get(g).cloned();
    let own: Part = match known {
        Some(own) => own,
        None => {
            let own: Part = third_kind_part(g, x)?;
            cache.borrow_mut().insert(g.clone(), own.clone());
            own
        }
    };
    let Some((big_g, r)) = own else {
        // the integral of g is not elementary, and a solution would make it so
        return Ok(None);
    };
    if r == Basic::zero() {
        return Ok(Some((big_g, vec![Basic::zero(); parts.len()])));
    }
    if parts.is_empty() {
        // r is not the derivative of a function (lemma)
        return Ok(None);
    }
    let mut known: Vec<&(Basic, Basic)> = Vec::new();
    for part in parts {
        let Some(part) = part else {
            return Err(refused("a parameter without an elementary integral".to_string()));
        };
        known.push(part);
    }
    let mut exprs: Vec<Basic> = vec![r];
    exprs.extend(known.iter().map(|part| part.1.clone()));
    let found: Vec<Coordinates> = coordinates(&exprs, x)?;
    let (rows, rhs) = equations(&found[0], &found[1..])?;
    let Some(solution) = solve(&rows, &rhs, known.len()).0 else {
        // r is not a combination of the r_j over the constants (lemma)
        return Ok(None);
    };
    let constants: Vec<Basic> = solution.into_iter().map(Basic::from_rational).collect();
    let mut terms: Vec<Basic> = vec![big_g];
    for (c, part) in constants.iter().zip(&known) {
        if *c != Basic::zero() {
            terms.push(mul(&[int(-1), c.clone(), part.0.clone()])?);
        }
    }
    Ok(Some((add(&terms)?, constants)))
}

// The polynomials in the functions

/// `p + c*theta**e` in place (one step of `_add`).
fn accumulate(p: &mut Polynomial, e: Exponents, c: &Basic) -> PolyResult<()> {
    let s: Basic = match p.get(&e) {
        Some(old) => add(&[old.clone(), c.clone()])?,
        None => c.clone(),
    };
    if s == Basic::zero() {
        p.remove(&e);
    } else {
        p.insert(e, s);
    }
    Ok(())
}

/// `_add`.
pub(super) fn sum(p: &Polynomial, q: &Polynomial) -> PolyResult<Polynomial> {
    let mut result: Polynomial = p.clone();
    for (e, c) in q {
        accumulate(&mut result, e.clone(), c)?;
    }
    Ok(result)
}

/// `_scaled`.
pub(super) fn scaled(p: &Polynomial, c: &Basic) -> PolyResult<Polynomial> {
    if *c == Basic::zero() {
        return Ok(Polynomial::new());
    }
    p.iter()
        .map(|(e, a)| Ok((e.clone(), mul(&[c.clone(), a.clone()])?)))
        .collect()
}

/// `_product`.
pub(super) fn product(p: &Polynomial, q: &Polynomial) -> PolyResult<Polynomial> {
    let mut result: Polynomial = Polynomial::new();
    for (e1, c1) in p {
        for (e2, c2) in q {
            let e: Exponents = e1.iter().zip(e2).map(|(a, b)| a + b).collect();
            accumulate(&mut result, e, &mul(&[c1.clone(), c2.clone()])?)?;
        }
    }
    Ok(result)
}

/// `p` times `theta_j**k` (`_shifted`).
pub(super) fn shifted(p: &Polynomial, j: usize, k: i64) -> Polynomial {
    p.iter()
        .map(|(e, c)| {
            let mut e: Exponents = e.clone();
            e[j] += k;
            (e, c.clone())
        })
        .collect()
}

/// The coefficients of the powers of `theta_j` (`_split`).
pub(super) fn split(p: &Polynomial, j: usize) -> BTreeMap<i64, Polynomial> {
    let mut parts: BTreeMap<i64, Polynomial> = BTreeMap::new();
    for (e, c) in p {
        let mut rest: Exponents = e.clone();
        rest[j] = 0;
        parts.entry(e[j]).or_default().insert(rest, c.clone());
    }
    parts
}

/// The polynomial `c` of degree zero (empty for zero).
fn constant(size: usize, c: &Basic) -> Polynomial {
    let mut p: Polynomial = Polynomial::new();
    if *c != Basic::zero() {
        p.insert(vec![0; size], c.clone());
    }
    p
}

/// `e` as a polynomial in the `symbols` with coefficients algebraic functions of `x`,
/// `None` when it is not one (`_polynomial_in`).
fn polynomial_in(e: &Basic, symbols: &[Basic], x: &Basic) -> PolyResult<Option<Polynomial>> {
    let size: usize = symbols.len();
    if !symbols.iter().any(|s| e.has(s)) {
        return Ok(if is_algebraic(e, x) {
            Some(constant(size, e))
        } else {
            None
        });
    }
    if let Some(i) = symbols.iter().position(|s| s == e) {
        let exponents: Exponents = (0..size).map(|j| i64::from(j == i)).collect();
        return Ok(Some(Polynomial::from([(exponents, Basic::one())])));
    }
    if e.is_add() {
        let mut total: Polynomial = Polynomial::new();
        for a in e.args() {
            let Some(part) = polynomial_in(a, symbols, x)? else {
                return Ok(None);
            };
            total = sum(&total, &part)?;
        }
        return Ok(Some(total));
    }
    if e.is_mul() {
        let mut result: Polynomial = constant(size, &Basic::one());
        for a in e.args() {
            let Some(part) = polynomial_in(a, symbols, x)? else {
                return Ok(None);
            };
            result = product(&result, &part)?;
        }
        return Ok(Some(result));
    }
    if e.is_pow() && is_integer_class(&e.args()[1]) {
        let Some(k) = e.args()[1].as_rational().map(numer).filter(|k| *k > Int::ZERO) else {
            return Ok(None);
        };
        let Some(base) = polynomial_in(&e.args()[0], symbols, x)? else {
            return Ok(None);
        };
        let mut power: Polynomial = constant(size, &Basic::one());
        for _ in 0..small(&k)? {
            crate::timeout::check()?;
            power = product(&power, &base)?;
        }
        return Ok(Some(power));
    }
    Ok(None)
}

/// A polynomial over the rationals in one function, highest degree first (`_Dense`).
pub(super) type Dense = Vec<Rat>;

/// A fraction with a denominator in one function: the numerator, the denominator and the
/// index of its function (`None` for a denominator 1) (`_Fraction`).
type FractionOfFunctions = (Polynomial, Dense, Option<usize>);

/// `(k, N, V)` with `e == N/V(theta_k)`, `N` a polynomial in the `symbols` (the first
/// `count` the functions, the others the symbols of the classes) with algebraic
/// coefficients and `V` a polynomial with rational coefficients in the function `k`; `None`
/// when `e` is not of this form (two functions in denominators, coefficients which are not
/// rational numbers) (`_fraction_in`).
fn fraction_in(
    e: &Basic,
    symbols: &[Basic],
    count: usize,
    x: &Basic,
) -> PolyResult<Option<(usize, Polynomial, Dense)>> {
    Ok(match as_fraction(e, symbols, count, x)? {
        Some((numerator, denominator, Some(k))) => Some((k, numerator, denominator)),
        _ => None,
    })
}

/// The common function of two denominators, `None` when they have different ones
/// (`_merged`).
fn merged(a: Option<usize>, b: Option<usize>) -> Option<Option<usize>> {
    if a.is_none() || b.is_none() || a == b {
        Some(a.or(b))
    } else {
        None
    }
}

/// `q(theta_k)` as a polynomial in the `n` functions (`_dense_theta`, and `_theta` of
/// `primitive_fractions`).
pub(super) fn dense_theta(q: &[Rat], k: usize, n: usize) -> Polynomial {
    q.iter()
        .rev()
        .enumerate()
        .filter(|(_, c)| !c.is_zero())
        .map(|(degree, c)| {
            let mut exponents: Exponents = vec![0; n];
            exponents[k] = degree as i64;
            (exponents, Basic::from_rational(c.clone()))
        })
        .collect()
}

/// `e` as a fraction with a denominator in one of the functions (`_as_fraction`).
fn as_fraction(e: &Basic, symbols: &[Basic], count: usize, x: &Basic) -> PolyResult<Option<FractionOfFunctions>> {
    let n: usize = symbols.len();
    let one: Dense = vec![Rat::ONE];
    if symbols.contains(e) || !symbols.iter().any(|s| e.has(s)) {
        return Ok(polynomial_in(e, symbols, x)?.map(|polynomial| (polynomial, one, None)));
    }
    if e.is_add() {
        let mut parts: Vec<FractionOfFunctions> = Vec::new();
        let mut k: Option<usize> = None;
        for a in e.args() {
            let Some(part) = as_fraction(a, symbols, count, x)? else {
                return Ok(None);
            };
            let Some(together) = merged(k, part.2) else {
                return Ok(None);
            };
            k = together;
            parts.push(part);
        }
        let mut common: Dense = one;
        for (_, d, _) in &parts {
            common = dup_lcm(&common, d, &QQ);
        }
        let mut total: Polynomial = Polynomial::new();
        for (top, d, _) in &parts {
            total = match k {
                None => sum(&total, top)?,
                Some(k) => {
                    let factor: Dense = dup_quo(&common, d, &QQ)?;
                    sum(&total, &product(top, &dense_theta(&factor, k, n))?)?
                }
            };
        }
        return Ok(Some((total, common, k)));
    }
    if e.is_mul() {
        let mut numerator: Polynomial = constant(n, &Basic::one());
        let mut denominator: Dense = one;
        let mut k: Option<usize> = None;
        for a in e.args() {
            let Some(part) = as_fraction(a, symbols, count, x)? else {
                return Ok(None);
            };
            let Some(together) = merged(k, part.2) else {
                return Ok(None);
            };
            k = together;
            numerator = product(&numerator, &part.0)?;
            denominator = dup_mul(&denominator, &part.1, &QQ);
        }
        return Ok(Some((numerator, denominator, k)));
    }
    if !e.is_pow() || !is_integer_class(&e.args()[1]) {
        return Ok(None);
    }
    let Some(exponent) = e.args()[1].as_rational().map(numer).filter(|k| *k != Int::ZERO) else {
        return Ok(None);
    };
    let Some((mut numerator, mut denominator, mut k)) = as_fraction(&e.args()[0], symbols, count, x)? else {
        return Ok(None);
    };
    if is_negative(&exponent) {
        // the base N/d with N == c*P(theta_j), c in E and P over the
        // rationals: its inverse is (d/c)/P
        let Some((j, c, p)) = rational_in_one(&numerator, count)? else {
            return Ok(None);
        };
        let top: Polynomial = match k {
            Some(k) => dense_theta(&denominator, k, n),
            None => constant(n, &Basic::one()),
        };
        numerator = scaled(&top, &pw(&c, &int(-1))?)?;
        denominator = p;
        k = Some(j);
    }
    let mut power_n: Polynomial = constant(n, &Basic::one());
    let mut power_d: Dense = one;
    for _ in 0..small(&abs(&exponent))? {
        crate::timeout::check()?;
        power_n = product(&power_n, &numerator)?;
        power_d = dup_mul(&power_d, &denominator, &QQ);
    }
    Ok(Some((power_n, power_d, k)))
}

/// `(j, c, P)` with `p == c*P(theta_j)`, `c` free of the symbols and `P` of a positive degree
/// with rational coefficients, or `None` (`_rational_in_one`).
fn rational_in_one(p: &Polynomial, count: usize) -> PolyResult<Option<(usize, Basic, Dense)>> {
    let used: HashSet<usize> = p
        .keys()
        .flat_map(|e| e.iter().enumerate().filter(|(_, a)| **a != 0).map(|(i, _)| i))
        .collect();
    let mut functions = used.into_iter();
    let (Some(j), None) = (functions.next(), functions.next()) else {
        return Ok(None);
    };
    if j >= count {
        return Ok(None);
    }
    // (the exponents of the other functions are 0: the largest key has the degree)
    let Some((top, c)) = p.iter().next_back() else {
        return Ok(None);
    };
    let degree: usize = top[j] as usize;
    let mut dense: Dense = vec![Rat::ZERO; degree + 1];
    for (e, a) in p {
        let ratio: Basic = cancel(&mul(&[a.clone(), pw(c, &int(-1))?])?, &[])?;
        let Some(q) = ratio.as_rational() else {
            return Ok(None);
        };
        dense[degree - e[j] as usize] = q.clone();
    }
    Ok(Some((j, c.clone(), dense)))
}

/// The functions `theta_j` (as the placeholders `symbols`), their derivatives and the
/// third-kind parts of the derivatives (`_Tower`).
pub(super) struct Tower<'a> {
    pub(super) x: Basic,
    pub(super) nodes: Vec<Basic>,
    pub(super) symbols: Vec<Basic>,
    pub(super) etas: Vec<Basic>,
    parts: Vec<(Basic, Basic)>,
    cache: RefCell<HashMap<Basic, Part>>,
    handle_first: &'a str,
    conds: &'a str,
}

impl Tower<'_> {
    /// The constant polynomial `c`, or its zero.
    fn constant(&self, c: &Basic) -> Polynomial {
        constant(self.nodes.len(), c)
    }

    /// The coefficient of degree zero.
    fn ground(&self, p: &Polynomial) -> Basic {
        p.get(&vec![0; self.nodes.len()]).cloned().unwrap_or_else(Basic::zero)
    }

    /// The polynomial with the user's functions (`expr`).
    pub(super) fn expr(&self, p: &Polynomial) -> R {
        let mut terms: Vec<Basic> = Vec::new();
        for (e, c) in p.iter().rev() {
            let mut factors: Vec<Basic> = vec![c.clone()];
            for (node, k) in self.nodes.iter().zip(e) {
                if *k != 0 {
                    factors.push(pw(node, &int(*k))?);
                }
            }
            terms.push(mul(&factors)?);
        }
        add(&terms)
    }

    /// The part of the positive powers of `theta_j`, common to [`Tower::solve`] and
    /// [`Tower::integrate`]: `(q, beta_1, h)` with `h == f_0 - beta_1 eta` the last
    /// coefficient, `None` when one of the limited integration problems has no
    /// solution.
    fn positive_powers(
        &self,
        level: usize,
        f: &Polynomial,
    ) -> PolyResult<Option<(Polynomial, Polynomial, Polynomial)>> {
        let j: usize = level - 1;
        let eta: &Basic = &self.etas[j];
        let mut parts: BTreeMap<i64, Polynomial> = split(f, j);
        let m: i64 = parts.keys().next_back().copied().unwrap_or(0);
        let mut result: Polynomial = Polynomial::new();
        let mut beta: Polynomial = Polynomial::new();
        for i in (1..=m).rev() {
            crate::timeout::check()?;
            // f_i - (i + 1) beta_{i+1} eta == D b_i + (i + 1) k_{i+1} eta
            let correction: Polynomial = scaled(&beta, &mul(&[int(-i - 1), eta.clone()])?)?;
            let h: Polynomial = sum(&parts.remove(&i).unwrap_or_default(), &correction)?;
            let Some((beta_i, constants)) = self.solve(level - 1, &h, &[j])? else {
                return Ok(None);
            };
            let c: Basic = mul(&[constants[0].clone(), small_rational(1, i + 1)])?;
            result = sum(&result, &shifted(&sum(&beta, &self.constant(&c))?, j, i + 1))?;
            beta = beta_i;
        }
        let correction: Polynomial = scaled(&beta, &negated(eta)?)?;
        let h: Polynomial = sum(&parts.remove(&0).unwrap_or_default(), &correction)?;
        Ok(Some((result, beta, h)))
    }

    /// `(b, c)` with `g == Db + sum_j c_j eta_{parameters[j]}`, `b` and `g` polynomials in
    /// the first `level` functions, or `None` when there is none (proved) (`solve`).
    fn solve(
        &self,
        level: usize,
        g: &Polynomial,
        parameters: &[usize],
    ) -> PolyResult<Option<(Polynomial, Vec<Basic>)>> {
        if level == 0 {
            let parts: Vec<Option<&(Basic, Basic)>> = parameters.iter().map(|j| Some(&self.parts[*j])).collect();
            let found = limited(&self.ground(g), &parts, &self.x, &self.cache)?;
            return Ok(found.map(|(b, numbers)| (self.constant(&b), numbers)));
        }
        let j: usize = level - 1;
        let Some((result, beta, h)) = self.positive_powers(level, g)? else {
            return Ok(None);
        };
        let mut below: Vec<usize> = vec![j];
        below.extend_from_slice(parameters);
        let Some((beta_0, constants)) = self.solve(level - 1, &h, &below)? else {
            return Ok(None);
        };
        let last: Polynomial = sum(&beta, &self.constant(&constants[0]))?;
        let result: Polynomial = sum(&result, &shifted(&last, j, 1))?;
        Ok(Some((sum(&result, &beta_0)?, constants[1..].to_vec())))
    }

    /// `(A, h)` with `f == A' + h`, `f` an algebraic function of `x` and `h` zero or proved
    /// to have no elementary integral. A sum over independent constants
    /// ([`constant_parts`]) or of several isotypic components ([`isotypic_components`],
    /// also a single one with two radicals or more) is integrated part by part, each
    /// component `c*y**K` as `c*u` on the cyclic curve `u**L == R` of its monomial (of
    /// degree `L` instead of `prod(q_i)`): its integral is `kappa` times that of `c*u`,
    /// `kappa == y**K/u` locally constant, and a part without an elementary integral
    /// leaves the sum without one (the parts are combinations of the conjugates of
    /// the sum, see [`independent`] and [`isotypic_components`]) (`algebraic`).
    fn algebraic(&self, f: &Basic) -> PolyResult<(Basic, Basic)> {
        let x: &Basic = &self.x;
        if let Some(parts) = constant_parts(f, x)?.filter(|parts| parts.len() > 1) {
            let mut answer: Basic = Basic::zero();
            let mut h: Basic = Basic::zero();
            for (value, part) in &parts {
                crate::timeout::check()?;
                let (a, b) = self.algebraic(part)?;
                answer = add(&[answer, mul(&[value.clone(), a])?])?;
                h = add(&[h, mul(&[value.clone(), b])?])?;
            }
            return Ok((answer, h));
        }
        let components: Option<Vec<Component>> = match isotypic_components(f, x) {
            Err(e) if is_algebra_error(&e) => None,
            found => found?,
        };
        let components: Vec<Component> = match components {
            Some(found) if found.len() != 1 || found[0].monomial != Basic::one() => found,
            _ => {
                let (ans, rest) = risch_integrate_separate(f, x, None, self.handle_first, None, self.conds)?;
                if matches!(rest.head(), Head::NonElementaryIntegral) {
                    return Ok((ans, rest.args()[0].clone()));
                }
                return Ok((ans, Basic::zero()));
            }
        };
        let mut answer: Basic = Basic::zero();
        let mut h: Basic = Basic::zero();
        for component in &components {
            crate::timeout::check()?;
            let monomial: &Basic = &component.monomial;
            let (a, b) = self.algebraic(&mul(&[component.c.clone(), component.cyclic.clone()])?)?;
            if *monomial == Basic::one() {
                answer = add(&[answer, a])?;
                h = add(&[h, b])?;
                continue;
            }
            if b == Basic::zero() {
                answer = add(&[answer, back_to_monomial(&a, component, x)?])?;
                continue;
            }
            let multiples = (cyclic_multiple(&a, component, x)?, cyclic_multiple(&b, component, x)?);
            if let (Some(a), Some(b)) = multiples {
                answer = add(&[answer, mul(&[a, monomial.clone()])?])?;
                h = add(&[h, mul(&[b, monomial.clone()])?])?;
            } else {
                // the reduction on the cyclic curve left other powers of u
                // (its integral basis is not made of powers of u): the
                // component stays whole in the remainder
                h = add(&[h, mul(&[component.c.clone(), monomial.clone()])?])?;
            }
        }
        if answer == Basic::zero() {
            // (nothing integrated: the remainder as the user wrote it)
            return Ok((Basic::zero(), f.clone()));
        }
        Ok((answer, h))
    }

    /// `(q, h)` with `f == Dq + h`, `h` zero or proved to have no elementary integral;
    /// `f` is a polynomial in the first `level` functions, `q` one in all of them, with
    /// constant coefficients for the `outer` ones (`integrate`).
    pub(super) fn integrate(
        &self,
        level: usize,
        f: &Polynomial,
        outer: &[usize],
    ) -> PolyResult<(Polynomial, Polynomial)> {
        if level == 0 {
            let f0: Basic = self.ground(f);
            if f0 == Basic::zero() {
                return Ok((Polynomial::new(), Polynomial::new()));
            }
            let (ans, rest) = self.algebraic(&f0)?;
            return Ok((self.constant(&ans), self.constant(&rest)));
        }
        let j: usize = level - 1;
        let Some((result, beta, h)) = self.positive_powers(level, f)? else {
            // no b_i: the integral of f is not elementary [Bronstein, 5.8]
            return Ok((Polynomial::new(), f.clone()));
        };
        // f_0 - beta_1 eta == D b_0 + k_1 eta + (logarithms): the functions
        // themselves when no other logarithm is needed (asin(x), not
        // I*log(sqrt(1 - x**2) - I*x)), else k_1 is a logarithm of the
        // integral of the last coefficient
        let mut below: Vec<usize> = vec![j];
        below.extend_from_slice(outer);
        let found = match self.solve(level - 1, &h, &below) {
            Ok(found) => found,
            Err(e) if unsupported_constant(&e) => None,
            Err(e) => return Err(e),
        };
        if let Some((beta_0, constants)) = found {
            let last: Polynomial = sum(&beta, &self.constant(&constants[0]))?;
            let mut result: Polynomial = sum(&result, &shifted(&last, j, 1))?;
            for (e, c) in outer.iter().zip(&constants[1..]) {
                result = sum(&result, &shifted(&self.constant(c), *e, 1))?;
            }
            return Ok((sum(&result, &beta_0)?, Polynomial::new()));
        }
        let result: Polynomial = sum(&result, &shifted(&beta, j, 1))?;
        let (q0, rest) = self.integrate(level - 1, &h, &below)?;
        Ok((sum(&result, &q0)?, rest))
    }
}

/// The functions of `f`, `f` with placeholders and its radicals dependent on the others and
/// its irrational constants as the symbols of the classes ([`classes_of`], [`rescaled`]), or
/// `None` when `f` is not of the kind of the module (`_tower`).
fn tower_of<'a>(
    f: &Basic,
    x: &Basic,
    handle_first: &'a str,
    conds: &'a str,
) -> PolyResult<Option<(Tower<'a>, Basic, Vec<RadicalClass>)>> {
    let nodes: Vec<Basic> = smaller_first(atoms(f, &|a| is_fn(a, &PRIMITIVES) && a.has(x)));
    if nodes.is_empty() {
        return Ok(None);
    }
    let mut symbols: Vec<Basic> = Vec::new();
    let mut etas: Vec<Basic> = Vec::new();
    for node in &nodes {
        if !is_algebraic(&node.args()[0], x) {
            return Ok(None);
        }
        let eta: Basic = crate::core::function::diff(node, &[(x.clone(), 1)])?;
        if !is_algebraic(&eta, x) {
            return Ok(None);
        }
        symbols.push(crate::core::symbol::Dummy::new("theta", &[]).0);
        etas.push(eta);
    }
    let rule: Vec<(Basic, Basic)> = nodes.iter().cloned().zip(symbols.iter().cloned()).collect();
    let mut expressions: Vec<Basic> = etas.clone();
    expressions.push(xrep(f, &rule)?);
    let (rewritten, classes) = classes_of(&expressions, etas.len(), x, false)?;
    let (g, etas) = rewritten.split_last().expect("the integrand is the last expression");
    let (nodes, etas, g) = rescaled(nodes, &symbols, etas, g, &classes, x)?;
    if dependent_radicals(&etas, x)? {
        // radicals of the derivatives which no class rewrote (radicands
        // which are not rational functions over the rationals, nested
        // radicals): refused before the curves of the derivatives, whose
        // common field does not exist
        return Err(refused(format!(
            "the radicals of the derivatives {} are dependent",
            Basic::new(Head::Tuple, etas)
        )));
    }
    let mut parts: Vec<(Basic, Basic)> = Vec::new();
    for eta in &etas {
        match third_kind_part(eta, x)? {
            Some(part) if part.1 != Basic::zero() => parts.push(part),
            // (not possible for these functions: their integrals are
            // elementary and they are not algebraic)
            _ => return Err(refused(format!("the derivative {} has no logarithmic part", eta))),
        }
    }
    if parts.len() > 1 {
        let remainders: Vec<Basic> = parts.iter().map(|part| part.1.clone()).collect();
        let found: Vec<Coordinates> = coordinates(&remainders, x)?;
        let zero: Coordinates = found[0].iter().map(|_| (Vec::new(), vec![Rat::ONE])).collect();
        let (rows, rhs) = equations(&zero, &found)?;
        let (_, rank) = solve(&rows, &rhs, parts.len());
        if rank < parts.len() {
            // a combination of the derivatives is a derivative in E: the
            // functions are algebraically dependent (Ostrowski)
            return Err(refused(format!(
                "the functions {} are algebraically dependent",
                Basic::new(Head::Tuple, nodes)
            )));
        }
    }
    let tower: Tower = Tower {
        x: x.clone(),
        nodes,
        symbols,
        etas,
        parts,
        cache: RefCell::new(HashMap::new()),
        handle_first,
        conds,
    };
    Ok(Some((tower, g, classes)))
}

/// The functions, their derivatives and the integrand `g` (with the placeholders
/// `symbols`) when the derivatives, written by [`classes_of`], have symbols of the classes:
/// each derivative must be a monomial `s**S_j*e_j` in them with `e_j` in `E` (else refused),
/// and `theta_j` is replaced by `theta_j' == theta_j/s**S_j`, whose derivative `e_j` is in
/// `E` since the symbols are locally constant: in `g` the placeholder of `theta_j` becomes
/// `s**S_j` times that of `theta_j'`. The derivative of `acosh(x**2)`, `2*x/(sqrt(x**2 -
/// 1)*sqrt(x**2 + 1))`, is `-sigma*2*x/(sqrt(1 - x**2)*sqrt(x**2 + 1))` next to `asin(x)`
/// (`sigma == sqrt(x**2 - 1)/sqrt(1 - x**2)`, `sigma**2 == -1`), and `acosh(x**2)/(-sigma)`
/// has the derivative of `asin(x**2)`. The functions of the answer are written back as
/// `theta_j*value**(-S_j)`, the values of the symbols (`_rescaled`).
fn rescaled(
    nodes: Vec<Basic>,
    symbols: &[Basic],
    etas: &[Basic],
    g: &Basic,
    classes: &[RadicalClass],
    x: &Basic,
) -> PolyResult<(Vec<Basic>, Vec<Basic>, Basic)> {
    let sigmas: Vec<Basic> = classes.iter().map(|c| c.symbol.clone()).collect();
    let has_sigma = |eta: &Basic| sigmas.iter().any(|s| eta.has(s));
    if !etas.iter().any(has_sigma) {
        return Ok((nodes, etas.to_vec(), g.clone()));
    }
    let mut new_nodes: Vec<Basic> = Vec::new();
    let mut new_etas: Vec<Basic> = Vec::new();
    let mut rule: Vec<(Basic, Basic)> = Vec::new();
    for ((node, symbol), eta) in nodes.into_iter().zip(symbols).zip(etas) {
        if !has_sigma(eta) {
            new_nodes.push(node);
            new_etas.push(eta.clone());
            continue;
        }
        let Some(polynomial) = polynomial_in(eta, &sigmas, x)? else {
            return Err(refused(format!(
                "the derivative {} is not a polynomial in the symbols of the radicals",
                eta
            )));
        };
        let monomials: BTreeMap<Vec<i64>, Polynomial> = components(&polynomial, 0, classes)?;
        let mut found = monomials.iter();
        let (Some((powers, part)), None) = (found.next(), found.next()) else {
            return Err(refused(format!("the derivative {} has several components", eta)));
        };
        new_etas.push(part.get(&Vec::new()).cloned().unwrap_or_else(Basic::zero));
        let mut image: Vec<Basic> = vec![symbol.clone()];
        let mut back: Vec<Basic> = vec![node];
        for (c, k) in classes.iter().zip(powers) {
            if *k != 0 {
                image.push(pw(&c.symbol, &int(*k))?);
                back.push(pw(&c.value, &int(-*k))?);
            }
        }
        rule.push((symbol.clone(), mul(&image)?));
        new_nodes.push(mul(&back)?);
    }
    Ok((new_nodes, new_etas, xrep(g, &rule)?))
}

/// Whether the radicals of `exprs`, not nested, of rational functions over the
/// rationals, are dependent ([`radical_degree`] below the product of the indices);
/// `false` when they are not of that kind (`_dependent_radicals`).
fn dependent_radicals(exprs: &[Basic], x: &Basic) -> PolyResult<bool> {
    for e in exprs {
        for radical in radicals(e, x) {
            let base: &Basic = &radical.args()[0];
            if !radicals(base, x).is_empty()
                || !irrational_constants(base).is_empty()
                || !is_rational(base, std::slice::from_ref(x))
            {
                return Ok(false);
            }
        }
    }
    Ok(radical_degree(exprs, x)?.is_none())
}

/// The integral of `f`, a polynomial in logarithms, arc-tangents and inverse
/// trigonometric or hyperbolic functions of algebraic functions of `x` with algebraic
/// coefficients, as [`risch_integrate_separate`] returns it: `(ans, i)`, `ans`
/// elementary and `i` a proved `NonElementaryIntegral` or 0; `None` when `f` is not such
/// a polynomial or the integral is not decided (see the module documentation)
/// (`integrate_primitive_over_curve`).
///
/// An integrand with the inverse functions of one conic which is not such a polynomial (a
/// radicand which mixes them with `x`, a square root dependent on the conic's through a
/// locally constant sign) goes to [`super::mixed_primitive::integrate_mixed_arcs`] (round
/// 32, task RTL): `sqrt(x + asinh(x))` has no elementary integral.
pub fn integrate_primitive_over_curve(
    f: &Basic,
    x: &Basic,
    handle_first: &str,
    conds: &str,
) -> PolyResult<Option<(Basic, Basic)>> {
    let found: Option<(Basic, Basic)> = polynomial_integral(f, x, handle_first, conds)?;
    if found.is_none() && super::arcs::has_arcs(f, x) {
        return super::mixed_primitive::integrate_mixed_arcs(f, x, handle_first, None, conds);
    }
    Ok(found)
}

/// [`integrate_primitive_over_curve`] of a polynomial in the functions, a constant factor
/// taken out (`_polynomial_integral`).
fn polynomial_integral(f: &Basic, x: &Basic, handle_first: &str, conds: &str) -> PolyResult<Option<(Basic, Basic)>> {
    let factored: Basic = crate::core::exprtools::factor_terms(f, false, false, false, true)?;
    let (constant, g0) = as_independent(&factored, x, false)?;
    if constant == Basic::one() || constant == Basic::zero() || !constant.free_symbols().is_empty() {
        return integrate(f, x, handle_first, conds);
    }
    // a constant factor (I, pi, sqrt(2)) out of the curves over QQ
    let Some((ans, rest)) = integrate(&g0, x, handle_first, conds)? else {
        return Ok(None);
    };
    let scaled_answer: Basic = mul(&[constant.clone(), ans.clone()])?;
    if matches!(rest.head(), Head::NonElementaryIntegral) {
        let left: Basic = if ans == Basic::zero() {
            f.clone()
        } else {
            mul(&[constant, rest.args()[0].clone()])?
        };
        return Ok(Some((scaled_answer, non_elementary_integral(&left, x)?)));
    }
    Ok(Some((scaled_answer, Basic::zero())))
}

/// What the guarded part of `_integrate` finds: the tower, the components of the
/// integrand in the monomials of the locally constant symbols of the `classes`, whether
/// they have a function in a denominator, and the elementary parts and the parts proved not
/// elementary of these components.
struct Integrated<'a> {
    tower: Tower<'a>,
    classes: Vec<RadicalClass>,
    components: BTreeMap<Vec<i64>, Polynomial>,
    fraction: bool,
    answers: Vec<Basic>,
    rests: Vec<Basic>,
}

/// [`integrate_primitive_over_curve`] without a constant factor (`_integrate`).
fn integrate(f: &Basic, x: &Basic, handle_first: &str, conds: &str) -> PolyResult<Option<(Basic, Basic)>> {
    let found: Integrated = match integrate_components(f, x, handle_first, conds) {
        Ok(Some(found)) => found,
        Ok(None) => return Ok(None),
        Err(e) if unsupported_constant(&e) => return Ok(None),
        Err(e) => return Err(e),
    };
    let ans: Basic = add(&found.answers)?;
    if found.rests.is_empty() {
        return Ok(Some((ans, Basic::zero())));
    }
    if found.rests.len() > 1 && found.fraction && !independent(&found.classes)? {
        // (the regions of nonelementary_on_every_region integrate
        // polynomials only)
        return Ok(None);
    }
    if found.rests.len() > 1
        && !independent(&found.classes)?
        && !nonelementary_on_every_region(&found.tower, &found.components, &found.classes)?
    {
        // s_1*h_1 + s_2*h_2 may be elementary where the locally constant
        // symbols take some of their values (sigma == -1 in (1 + sigma)*h):
        // not decided
        return Ok(None);
    }
    if ans == Basic::zero() {
        return Ok(Some((ans, non_elementary_integral(f, x)?)));
    }
    // one component, s**K*h with h nonelementary, or independent monomials
    // in the constants: nonelementary on every region where they are
    // constant (see independent)
    Ok(Some((ans, non_elementary_integral(&add(&found.rests)?, x)?)))
}

/// The guarded part of `_integrate`.
fn integrate_components<'a>(
    f: &Basic,
    x: &Basic,
    handle_first: &'a str,
    conds: &'a str,
) -> PolyResult<Option<Integrated<'a>>> {
    let Some((tower, g, classes)) = tower_of(f, x, handle_first, conds)? else {
        return Ok(None);
    };
    let mut exprs: Vec<Basic> = tower.etas.clone();
    exprs.push(g.clone());
    let Some(degree) = radical_degree(&exprs, x)? else {
        return Err(refused(format!(
            "the field of the radicals of {} may have constants other than the rationals",
            f
        )));
    };
    if degree > MAX_DEGREE {
        return Err(refused(format!(
            "the field of the radicals of {} has degree {}",
            f, degree
        )));
    }
    let mut symbols: Vec<Basic> = tower.symbols.clone();
    symbols.extend(classes.iter().map(|c| c.symbol.clone()));
    let (polynomial, fraction_of): (Polynomial, Option<(usize, Dense)>) = match polynomial_in(&g, &symbols, x)? {
        Some(polynomial) => (polynomial, None),
        None => {
            // a function in a denominator with rational coefficients
            // (primitive_fractions, round 32, task RTL)
            let Some((k, numerator, denominator)) = fraction_in(&g, &symbols, tower.symbols.len(), x)? else {
                return Ok(None);
            };
            (numerator, Some((k, denominator)))
        }
    };
    let components: BTreeMap<Vec<i64>, Polynomial> = components(&polynomial, tower.symbols.len(), &classes)?;
    let mut answers: Vec<Basic> = Vec::new();
    let mut rests: Vec<Basic> = Vec::new();
    for (powers, component) in &components {
        let factor: Basic = class_monomial(&classes, powers)?;
        if let Some((k, denominator)) = &fraction_of {
            let (a, h) = super::primitive_fractions::integrate_fraction(&tower, *k, component, denominator)?;
            answers.push(distributed(&factor, &a)?);
            if h != Basic::zero() {
                rests.push(distributed(&factor, &h)?);
            }
            continue;
        }
        let (q, h) = tower.integrate(tower.nodes.len(), component, &[])?;
        answers.push(distributed(&factor, &tower.expr(&q)?)?);
        if !h.is_empty() {
            rests.push(distributed(&factor, &tower.expr(&h)?)?);
        }
    }
    Ok(Some(Integrated {
        tower,
        classes,
        components,
        fraction: fraction_of.is_some(),
        answers,
        rests,
    }))
}

/// `factor*e` with the factor multiplied into the terms of `e`, where the values of the
/// symbols of [`rescaled`] cancel (`_distributed`).
pub(super) fn distributed(factor: &Basic, e: &Basic) -> R {
    if *factor == Basic::one() {
        return Ok(e.clone());
    }
    let terms: Vec<Basic> = terms_of(e)
        .into_iter()
        .map(|t| mul(&[factor.clone(), t]))
        .collect::<PolyResult<_>>()?;
    add(&terms)
}

/// The positive `r` with `r**q == abs(c)` when it is rational (`_rational_root`, with
/// `_integer_root`).
fn rational_root(c: &Rat, q: i64) -> PolyResult<Option<Rat>> {
    if c.is_zero() {
        return Ok(None);
    }
    let index: Int = Int::from(q);
    let (p, exact_p) = crate::core::intfunc::integer_nthroot(&abs(&numer(c)), &index)?;
    let (d, exact_d) = crate::core::intfunc::integer_nthroot(&denom(c), &index)?;
    Ok(if exact_p && exact_d {
        Some(Rat::from(p) / Rat::from(d))
    } else {
        None
    })
}

/// An element of `Q(sqrt(2), sqrt(3), I)`: the rational coefficients of the monomials
/// `sqrt(2)**a*sqrt(3)**b*I**c`, `a`, `b`, `c` in `{0, 1}` (`_Cyclotomic`).
pub type Cyclotomic = BTreeMap<[i64; 3], Rat>;

/// The cosine of a multiple of 30 or 45 degrees (`_cosine`, with the table
/// `_COSINES`).
fn cosine(degrees: i64) -> Cyclotomic {
    let angle: i64 = degrees.rem_euclid(360);
    let (monomial, value): ([i64; 3], Rat) = match if angle > 180 { 360 - angle } else { angle } {
        0 => ([0, 0, 0], rat(1, 1)),
        30 => ([0, 1, 0], rat(1, 2)),
        45 => ([1, 0, 0], rat(1, 2)),
        60 => ([0, 0, 0], rat(1, 2)),
        90 => return Cyclotomic::new(),
        120 => ([0, 0, 0], rat(-1, 2)),
        135 => ([1, 0, 0], rat(-1, 2)),
        150 => ([0, 1, 0], rat(-1, 2)),
        180 => ([0, 0, 0], rat(-1, 1)),
        other => unreachable!("the cosine of {} degrees", other),
    };
    Cyclotomic::from([(monomial, value)])
}

/// `exp(I*pi*degrees/180)`, `degrees` a multiple of 30 or 45 (`_unit_root`).
fn unit_root(degrees: i64) -> Cyclotomic {
    let mut found: Cyclotomic = cosine(degrees);
    for ([a, b, _], c) in cosine(degrees - 90) {
        found.insert([a, b, 1], c);
    }
    found
}

/// `_cyclotomic_product`.
fn cyclotomic_product(u: &Cyclotomic, v: &Cyclotomic) -> Cyclotomic {
    let mut found: Cyclotomic = Cyclotomic::new();
    for ([a, b, c], p) in u {
        for ([d, e, f], q) in v {
            let factor: i64 =
                (if a * d != 0 { 2 } else { 1 }) * (if b * e != 0 { 3 } else { 1 }) * (if c * f != 0 { -1 } else { 1 });
            let value: Rat = p * q * rat(factor, 1);
            let entry: &mut Rat = found
                .entry([(a + d) % 2, (b + e) % 2, (c + f) % 2])
                .or_insert(Rat::ZERO);
            *entry = &*entry + value;
        }
    }
    found.retain(|_, c| !c.is_zero());
    found
}

/// The roots of `s**index == power` in `Q(sqrt(2), sqrt(3), I)` when `power` is
/// `+-r**index`, `r` rational, the index 2, 3, 4 or 6 and the polynomial is reducible
/// (`s**2 + 1`, `s**4 + 1` are irreducible: [`independent`] takes those), otherwise `None`
/// (`_values`).
pub fn values(c: &RadicalClass) -> PolyResult<Option<Vec<Cyclotomic>>> {
    let q: i64 = c.index;
    let negative: bool = rat_is_negative(&c.power);
    let Some(r) = rational_root(&c.power, q)? else {
        return Ok(None);
    };
    if !matches!(q, 2 | 3 | 4 | 6) || (negative && matches!(q, 2 | 4)) {
        return Ok(None);
    }
    let shift: i64 = if negative { 180 } else { 0 };
    Ok(Some(
        (0..q)
            .map(|k| {
                unit_root((shift + 360 * k) / q)
                    .into_iter()
                    .map(|(m, v)| (m, &r * v))
                    .collect()
            })
            .collect(),
    ))
}

/// With remainders in two components or more and dependent symbols: whether the
/// integral is proved nonelementary wherever the symbols are constant. The symbols
/// whose equation `s**q == power` is reducible with roots `r*zeta`, `r` rational and
/// `zeta` a root of unity of order dividing 12 or 8 (`sigma == +-1` for `sqrt(x**2 -
/// 1)/(sqrt(x - 1)*sqrt(x + 1))`, the cube roots of unity for `cbrt((x - 1)**3)/(x - 1)`)
/// take each of their values in turn (a superset of those they take on the regions):
/// the integrand is then a sum over the other symbols and over the monomials in
/// `sqrt(2)`, `sqrt(3)`, `I`, integrated again; it must leave a remainder for every
/// choice, in one component or in components of independent symbols
/// ([`independent`]). `false` otherwise (`(1 + sigma)*h` is zero where `sigma == -1`)
/// (`_nonelementary_on_every_region`).
fn nonelementary_on_every_region(
    tower: &Tower,
    components: &BTreeMap<Vec<i64>, Polynomial>,
    classes: &[RadicalClass],
) -> PolyResult<bool> {
    let mut regions: Vec<usize> = Vec::new();
    let mut choices: Vec<Vec<Cyclotomic>> = Vec::new();
    for (j, c) in classes.iter().enumerate() {
        if let Some(found) = values(c)? {
            regions.push(j);
            choices.push(found);
        }
    }
    let mut count: usize = 1;
    for v in &choices {
        count = count.saturating_mul(v.len());
    }
    if regions.is_empty() || count > 36 {
        return Ok(false);
    }
    let sizes: Vec<u32> = choices.iter().map(|v| v.len() as u32).collect();
    for choice in exponent_vectors(&sizes) {
        crate::timeout::check()?;
        let mut specialized: BTreeMap<Vec<i64>, Polynomial> = BTreeMap::new();
        for (powers, component) in components {
            let mut factor: Cyclotomic = Cyclotomic::from([([0, 0, 0], Rat::ONE)]);
            for ((j, options), chosen) in regions.iter().zip(&choices).zip(&choice) {
                for _ in 0..powers[*j] {
                    factor = cyclotomic_product(&factor, &options[*chosen as usize]);
                }
            }
            let key: Vec<i64> = powers
                .iter()
                .enumerate()
                .filter(|(j, _)| !regions.contains(j))
                .map(|(_, k)| *k)
                .collect();
            for (monomial, coefficient) in &factor {
                let full: Vec<i64> = key.iter().chain(monomial).copied().collect();
                let part: Polynomial = scaled(component, &Basic::from_rational(coefficient.clone()))?;
                let entry: &mut Polynomial = specialized.entry(full).or_default();
                *entry = sum(entry, &part)?;
            }
        }
        let mut left: usize = 0;
        let mut used: [bool; 3] = [false; 3];
        for (key, part) in &specialized {
            if part.is_empty() {
                continue;
            }
            let (_, h) = match tower.integrate(tower.nodes.len(), part, &[]) {
                Ok(found) => found,
                Err(e) if unsupported_constant(&e) => return Ok(false),
                Err(e) => return Err(e),
            };
            if !h.is_empty() {
                left += 1;
                for (flag, k) in used.iter_mut().zip(&key[key.len() - 3..]) {
                    *flag = *flag || *k != 0;
                }
            }
        }
        let mut generators: Vec<RadicalClass> = classes
            .iter()
            .enumerate()
            .filter(|(j, _)| !regions.contains(j))
            .map(|(_, c)| c.clone())
            .collect();
        // the generators sqrt(2), sqrt(3), I of Q(sqrt(2), sqrt(3), I) as
        // classes of independent (_CYCLOTOMIC_GENERATORS)
        for (power, u) in [2, 3, -1].into_iter().zip(used) {
            if u {
                generators.push(RadicalClass::new("tau", Basic::one(), 2, rat(power, 1)));
            }
        }
        if left == 0 || (left > 1 && (generators.is_empty() || !independent(&generators)?)) {
            // elementary there, or not decided
            return Ok(false);
        }
    }
    Ok(true)
}

/// The degree over `Q(x)` of the field of the radicals of `exprs` (not nested,
/// rational radicands) when they are independent and the field has the rationals for
/// constants, otherwise `None` (`_degree`).
///
/// By Kummer theory over the closure of `Q` with `x`, which has the roots of unity, the
/// degree there is the order of the group generated by the exponent vectors of the
/// radicands (in their irreducible factors over the rationals, which have distinct
/// roots) in `(Z/N)^P`; it is at most the degree over `Q(x)`, itself at most the product
/// of the indices, and the three are equal exactly when the radicals are independent
/// and the field is regular. A constant such as `cbrt(2)`, the quotient of
/// `cbrt(2*x**2 - 2)` and `cbrt(x**2 - 1)`, would make the linear algebra over the rationals miss
/// solutions.
pub fn radical_degree(exprs: &[Basic], x: &Basic) -> PolyResult<Option<i64>> {
    let mut indices: Vec<(Basic, Int)> = Vec::new();
    for e in exprs {
        for radical in radicals(e, x) {
            let base: &Basic = &radical.args()[0];
            let Some(exponent) = radical.args()[1].as_rational() else {
                return Ok(None);
            };
            if !radicals(base, x).is_empty() || !is_rational(base, std::slice::from_ref(x)) {
                return Ok(None);
            }
            let q: Int = denom(exponent);
            match indices.iter_mut().find(|(b, _)| b == base) {
                Some(entry) => entry.1 = lcm(&entry.1, &q),
                None => indices.push((base.clone(), q)),
            }
        }
    }
    if indices.is_empty() {
        return Ok(Some(1));
    }
    let mut common: Int = Int::ONE;
    for (_, q) in &indices {
        common = lcm(&common, q);
    }
    let n: i64 = small(&common)?;
    let mut generators: Vec<(HashMap<Basic, i64>, i64)> = Vec::new();
    let mut factors: Vec<Basic> = Vec::new();
    for (base, q) in &indices {
        let Some((_, exponents)) = odd_factors(base, x)? else {
            return Ok(None);
        };
        let q: i64 = small(q)?;
        let mut vector: HashMap<Basic, i64> = HashMap::new();
        for (p, e) in exponents {
            vector.insert(p.clone(), (e * (n / q)).rem_euclid(n));
            if !factors.contains(&p) {
                factors.push(p);
            }
        }
        generators.push((vector, q));
    }
    let mut elements: HashSet<Vec<i64>> = HashSet::from([vec![0; factors.len()]]);
    let mut degree: i64 = 1;
    for (vector, q) in &generators {
        crate::timeout::check()?;
        let step: Vec<i64> = factors.iter().map(|p| vector.get(p).copied().unwrap_or(0)).collect();
        elements = elements
            .iter()
            .flat_map(|v| {
                let step: &Vec<i64> = &step;
                (0..*q).map(move |k| v.iter().zip(step).map(|(a, b)| (a + k * b).rem_euclid(n)).collect())
            })
            .collect();
        degree *= q;
    }
    Ok(if elements.len() as i64 == degree {
        Some(degree)
    } else {
        None
    })
}

/// A locally constant `symbol` standing for `value`, with `value**index == power` a
/// nonzero rational number: an irrational constant of the integrand (`2**(1/3)`, `I`),
/// or the ratio `sigma` of a radical which is, up to a rational function, a product of
/// powers of the others, to that product (`sqrt(x**2 - 1)/(sqrt(x - 1)*sqrt(x + 1))`,
/// which is `1` for `x > 1` and `-1` for `x < -1`) (`_RadicalClass`).
#[derive(Clone, Debug)]
pub struct RadicalClass {
    pub symbol: Basic,
    pub value: Basic,
    pub index: i64,
    pub power: Rat,
}

impl RadicalClass {
    /// A class with a new dummy of the given name.
    pub fn new(name: &str, value: Basic, index: i64, power: Rat) -> RadicalClass {
        RadicalClass {
            symbol: crate::core::symbol::Dummy::new(name, &[]).0,
            value,
            index,
            power,
        }
    }
}

/// `(c, {p: e})` with `base == c*prod(p**e)`, `c` rational and the `p` irreducible over
/// the rationals, or `None` (`_odd_factors`).
fn odd_factors(base: &Basic, x: &Basic) -> PolyResult<Option<(Basic, Vec<(Basic, i64)>)>> {
    let (c, numerator, denominator) = match factor_list_fraction(base, std::slice::from_ref(x), FactorMethod::Factor) {
        Ok(found) => found,
        Err(e) if is_algebra_error(&e) => return Ok(None),
        Err(e) => return Err(e),
    };
    if c.as_rational().is_none() {
        return Ok(None);
    }
    let mut exponents: Vec<(Basic, i64)> = Vec::new();
    for (factors, sign) in [(numerator, 1i64), (denominator, -1i64)] {
        for (p, k) in factors {
            let Some(k) = k.as_rational().filter(|k| k.is_int()) else {
                return Ok(None);
            };
            if !p.has(x) {
                return Ok(None);
            }
            let k: i64 = sign * small(&numer(k))?;
            match exponents.iter_mut().find(|(q, _)| *q == p) {
                Some(entry) => entry.1 += k,
                None => exponents.push((p, k)),
            }
        }
    }
    Ok(Some((c, exponents)))
}

/// The powers of rational numbers with a fractional exponent (`sqrt(2)`,
/// `(-3)**(1/3)`) and the imaginary unit of `e` (`_irrational_constants`).
pub(super) fn irrational_constants(e: &Basic) -> Vec<Basic> {
    atoms(e, &|node| {
        matches!(node.head(), Head::ImaginaryUnit)
            || (node.is_pow()
                && node.args()[0].as_rational().is_some()
                && node.args()[1].as_rational().is_some()
                && !is_integer_class(&node.args()[1]))
    })
}

/// The largest order of the group of the classes of the radicals (the degree of their
/// field), beyond which the radicals are not sorted into classes (`_MAX_GROUP`).
const MAX_GROUP: usize = 64;

/// `q % 1`.
fn modulo_one(q: &Rat) -> Rat {
    q - Rat::from(rat_floor(q))
}

/// The multiplicity of the factor `p`.
fn multiplicity(exponents: &[(Basic, i64)], p: &Basic) -> i64 {
    exponents.iter().find(|(q, _)| q == p).map_or(0, |(_, e)| *e)
}

/// `g` with the radicals dependent on the others written through them and its irrational
/// constants as symbols, the radicals of the derivatives `etas` independent (refused
/// otherwise): [`classes_of`] (`_radical_classes`).
pub fn radical_classes(etas: &[Basic], g: &Basic, x: &Basic) -> PolyResult<(Basic, Vec<RadicalClass>)> {
    let mut expressions: Vec<Basic> = etas.to_vec();
    expressions.push(g.clone());
    let (mut rewritten, classes) = classes_of(&expressions, etas.len(), x, true)?;
    Ok((rewritten.pop().expect("the integrand is the last expression"), classes))
}

/// The `expressions` (the first `count` of them the derivatives of the functions, the last
/// the integrand `g`) with every radical which is, up to a rational function, a product of
/// powers of the others written `sigma*R*prod(B_i**(m_i/q_i))`, `sigma` a locally constant
/// symbol, and every irrational constant (`2**(1/3)`, `I`) as a symbol: the curve algorithm
/// needs independent radicals over `Q` (`sqrt(x**2 - 1)` next to the `sqrt(x - 1)` and
/// `sqrt(x + 1)` of the derivative of `acosh(x)`; `cbrt(2*x**2 - 2)` next to `cbrt(x**2 -
/// 1)`, whose ratio is the constant `cbrt(2)`) (`_classes`).
///
/// The classes of the radicals `B**(1/q)` are the vectors `e/q` of the exponents `e` of
/// the irreducible factors of `B` modulo the integers (Kummer theory over the closure
/// of `Q` with `x`): a radical whose class is a combination `sum m_i e_i/q_i` of those of
/// the independent ones is `sigma*R*prod(B_i**(m_i/q_i))`, `R` the rational function of
/// the integer exponents `e/q - sum m_i e_i/q_i`; then `m_i*q/q_i` is an integer (the
/// independent classes generate a direct sum) and `sigma**q == c/prod(c_i**(m_i*q/q_i))`,
/// the `c` the rational constants of the radicands, so `sigma` is locally constant.
/// Only the powers with a fractional exponent are rewritten: an integer power of a
/// radicand is a rational function. The radicals of the derivatives come first, so
/// that these are not rewritten (refused when they depend on each other). A radical
/// whose class has an order `d` with `1 < d < q` over the others, `d` and `e == q/d`
/// coprime, is `B**(a/d)*(B**(1/e))**b` with `a*e + b*d == 1`: `B**(1/d)` is independent of
/// the others and `B**(1/e)` a product of them (`(x**2 - 1)**(1/6)` next to `sqrt(x - 1)`
/// and `sqrt(x + 1)`). Unchanged when a radicand is not a rational function over the
/// rationals, or `d` and `e` are not coprime (then `B**(1/q)` is a nested radical over
/// the field of the others: `(x**2 - 1)**(1/4)` next to `sqrt(x - 1)` and `sqrt(x + 1)`,
/// refused by [`radical_degree`]). With `protect` the radicals of the derivatives are kept
/// (refused when they depend on each other); otherwise those which depend on the earlier
/// ones are rewritten too (`sqrt(x**2 - 1)`, `sigma*sqrt(1 - x**2)` with `sigma**2 == -1`, in
/// the derivative of `acosh(x**2)` next to `asin(x)`: see [`rescaled`]).
fn classes_of(
    expressions: &[Basic],
    count: usize,
    x: &Basic,
    protect: bool,
) -> PolyResult<(Vec<Basic>, Vec<RadicalClass>)> {
    let etas: &[Basic] = &expressions[..count];
    let unchanged = || Ok((expressions.to_vec(), Vec::new()));
    let mut radicands: Vec<(Basic, u32)> = Vec::new();
    for expression in expressions {
        for radical in smaller_first(radicals(expression, x)) {
            let base: &Basic = &radical.args()[0];
            if !is_rational(base, std::slice::from_ref(x)) || !irrational_constants(base).is_empty() {
                return unchanged();
            }
            join_index(&mut radicands, base, exponent_denominator(&radical)?);
        }
    }
    let eta_bases: Vec<Basic> = etas
        .iter()
        .flat_map(|eta| radicals(eta, x))
        .map(|radical| radical.args()[0].clone())
        .collect();
    let dependent_etas = || {
        refused(format!(
            "the radicals of the derivatives {} are dependent",
            Basic::new(Head::Tuple, etas.to_vec())
        ))
    };
    let mut data: Vec<(Rat, Vec<(Basic, i64)>)> = Vec::new();
    let mut factors: Vec<Basic> = Vec::new();
    for (base, _) in &radicands {
        let Some((c, exponents)) = odd_factors(base, x)? else {
            return unchanged();
        };
        let Some(content) = c.as_rational().cloned() else {
            return unchanged();
        };
        for (p, _) in &exponents {
            if !factors.contains(p) {
                factors.push(p.clone());
            }
        }
        data.push((content, exponents));
    }
    let mut rule: Vec<(Basic, Basic)> = Vec::new();
    let mut classes: Vec<RadicalClass> = Vec::new();
    // the independent radicals, each with the index of the radical of its base
    // which generates the group (the index of the base, or the part d of the
    // split below), and the group generated by their classes, each element with
    // its coordinates m_i (0 <= m_i < q_i) over them
    let mut independent: Vec<(usize, i64)> = Vec::new();
    let mut group: BTreeMap<Vec<Rat>, Vec<i64>> = BTreeMap::from([(vec![Rat::ZERO; factors.len()], Vec::new())]);
    for (index, ((base, q), (c, exponents))) in radicands.iter().zip(&data).enumerate() {
        crate::timeout::check()?;
        let q: i64 = i64::from(*q);
        let vector: Vec<Rat> = factors
            .iter()
            .map(|p| modulo_one(&rat(multiplicity(exponents, p), q)))
            .collect();
        let times = |k: i64| -> Vec<Rat> { vector.iter().map(|v| modulo_one(&(v * rat(k, 1)))).collect() };
        // the order d of the class over the group: q for an independent radical
        let mut order: i64 = 1;
        while !group.contains_key(&times(order)) {
            order += 1;
        }
        // base**(1/q) == base**(a/d)*base**(b/e), q == d*e, a*e + b*d == 1
        // (principal powers: both sides are exp(log(base)/q)); base**(1/d) is
        // independent, base**(1/e) a product of the others when d and e are
        // coprime ((x**2 - 1)**(1/6) next to sqrt(x - 1) and sqrt(x + 1))
        let dependent: i64 = q / order;
        let mut a: i64 = 0;
        if order > 1 {
            if small_gcd(order as u32, dependent as u32) != 1 || group.len() * order as usize > MAX_GROUP {
                return unchanged();
            }
            a = (0..order)
                .find(|j| j * dependent % order == 1)
                .expect("an inverse modulo a coprime number");
            let step: Vec<Rat> = times(dependent);
            let mut larger: BTreeMap<Vec<Rat>, Vec<i64>> = BTreeMap::new();
            for (element, m) in &group {
                for k in 0..order {
                    let shifted: Vec<Rat> = element
                        .iter()
                        .zip(&step)
                        .map(|(u, w)| modulo_one(&(u + rat(k, 1) * w)))
                        .collect();
                    let mut coordinates: Vec<i64> = m.clone();
                    coordinates.push(k);
                    larger.insert(shifted, coordinates);
                }
            }
            group = larger;
            independent.push((index, order));
            if dependent == 1 {
                continue;
            }
        }
        if protect && eta_bases.contains(base) {
            return Err(dependent_etas());
        }
        let Some(coordinates) = group.get(&times(order)) else {
            return Err(PolyError::Value(format!("the class of {} is not in its group", base)));
        };
        let not_a_product = || {
            refused(format!(
                "the radical {}**(1/{}) is not a product of the others",
                base, dependent
            ))
        };
        // base**(1/e) == sigma*R*prod(B_i**(m_i/q_i)), sigma**e == power,
        // e == dependent
        let mut power: Rat = c.clone();
        let mut others: Vec<(usize, Rat)> = Vec::new();
        for ((i, generator), m) in independent.iter().zip(coordinates) {
            if *m == 0 || *i == index {
                continue;
            }
            let ratio: Rat = rat(m * dependent, *generator);
            if !ratio.is_int() {
                return Err(not_a_product());
            }
            power /= QQ.pow_signed(&data[*i].0, small(&numer(&ratio))?)?;
            others.push((*i, rat(*m, *generator)));
        }
        let mut rational: Vec<Basic> = Vec::new();
        for p in &factors {
            let mut total: Rat = rat(multiplicity(exponents, p), dependent);
            for (i, e) in &others {
                total -= e * rat(multiplicity(&data[*i].1, p), 1);
            }
            if !total.is_int() {
                return Err(not_a_product());
            }
            if !total.is_zero() {
                rational.push(pw(p, &Basic::from_rational(total))?);
            }
        }
        let multiple: Basic = mul(&rational)?;
        let value: Basic =
            if rational.is_empty() && others.len() == 1 && others[0].1 == rat(1, dependent) && !rat_is_negative(&power)
            {
                // base == power*B_1 with power > 0: (power*B_1)**(1/e) ==
                // power**(1/e)*B_1**(1/e) for the principal branches
                pw(&Basic::from_rational(power.clone()), &small_rational(1, dependent))?
            } else {
                let mut quotient: Vec<Basic> = vec![pw(base, &small_rational(1, dependent))?, pw(&multiple, &int(-1))?];
                for (i, e) in &others {
                    quotient.push(pw(&radicands[*i].0, &Basic::from_rational(-e.clone()))?);
                }
                mul(&quotient)?
            };
        let class: RadicalClass = RadicalClass::new("sigma", value, dependent, power.clone());
        let mut powers: Vec<Basic> = Vec::new();
        for expression in expressions {
            for atom in atoms(expression, &|n| {
                // only the powers base**(k/q) with a fractional exponent: an
                // integer power of the radicand (the (x**2 - 1)**(-2) next to
                // sqrt(x**2 - 1)) is a rational function and stays as it is
                n.is_pow() && n.args()[0] == *base && !is_integer_class(&n.args()[1])
            }) {
                if !powers.contains(&atom) {
                    powers.push(atom);
                }
            }
        }
        for atom in powers {
            let Some(exponent) = atom.args()[1].as_rational() else {
                continue;
            };
            // base**(k/q) == base**(j/d)*(base**(1/e))**n with k == j*e
            // + n*d, 0 <= j < d (j == k*a mod d, as a*e == 1 mod d), and
            // sigma**n == sigma**(n % e)*power**(n // e): no negative
            // powers of sigma
            let k: i64 = small(&numer(&(exponent * rat(q, 1))))?;
            let j: i64 = (k % order * a).rem_euclid(order);
            let n: i64 = (k - j * dependent).div_euclid(order);
            let mut image: Vec<Basic> = vec![
                pw(base, &small_rational(j, order))?,
                pw(&class.symbol, &int(n.rem_euclid(dependent)))?,
                pw(&Basic::from_rational(power.clone()), &int(n.div_euclid(dependent)))?,
                pw(&multiple, &int(n))?,
            ];
            for (i, e) in &others {
                image.push(pw(&radicands[*i].0, &Basic::from_rational(e * rat(n, 1)))?);
            }
            rule.push((atom.clone(), mul(&image)?));
        }
        classes.push(class);
    }
    if etas.iter().all(|eta| irrational_constants(eta).is_empty()) {
        if let Some(g) = expressions.last() {
            constant_classes(g, &mut rule, &mut classes)?;
        }
    }
    if rule.is_empty() {
        return unchanged();
    }
    let rewritten: Vec<Basic> = expressions.iter().map(|e| xrep(e, &rule)).collect::<PolyResult<_>>()?;
    Ok((rewritten, classes))
}

/// The irrational constants of `g` (outside its radicals of the variable, whose
/// radicands are over the rationals) as symbols: `c**(p/q)` as `tau**(k % L)*c**(k // L)`,
/// `tau == c**(1/L)`, `L` the least common multiple of the indices of `c` and `k == p*L/q`
/// (the principal powers satisfy `c**(k/L) == (c**(1/L))**k`), and `I` as a `tau` with
/// `tau**2 == -1` (`_constant_classes`).
fn constant_classes(g: &Basic, rule: &mut Vec<(Basic, Basic)>, classes: &mut Vec<RadicalClass>) -> PolyResult<()> {
    let constants: Vec<Basic> = smaller_first(irrational_constants(g));
    let mut indices: Vec<(Basic, u32)> = Vec::new();
    let mut unit: bool = false;
    for node in &constants {
        if node.is_pow() {
            join_index(&mut indices, &node.args()[0], exponent_denominator(node)?);
        } else {
            unit = true;
        }
    }
    for (base, index) in &indices {
        let Some(power) = base.as_rational() else {
            continue;
        };
        let common: Int = Int::from(*index);
        let value: Basic = pw(base, &small_rational(1, i64::from(*index)))?;
        let class: RadicalClass = RadicalClass::new("tau", value, i64::from(*index), power.clone());
        for node in constants.iter().filter(|n| n.is_pow() && n.args()[0] == *base) {
            let Some(exponent) = node.args()[1].as_rational() else {
                continue;
            };
            let (whole, rest) = div_mod_floor(&numer(&(exponent * Rat::from(common.clone()))), &common);
            let image: Basic = mul(&[
                pw(&class.symbol, &Basic::integer(rest))?,
                pw(base, &Basic::integer(whole))?,
            ])?;
            rule.push((node.clone(), image));
        }
        classes.push(class);
    }
    if unit {
        let class: RadicalClass = RadicalClass::new("tau", Basic::imaginary_unit(), 2, rat(-1, 1));
        rule.push((Basic::imaginary_unit(), class.symbol.clone()));
        classes.push(class);
    }
    Ok(())
}

/// Whether the monomials `prod(s_j**k_j)`, `0 <= k_j < index_j`, are linearly independent
/// over the rationals for every choice of the roots `s_j` of `s**index_j == power_j` (the
/// values the locally constant symbols take). Then a combination `sum_K s**K f_K` with
/// the `f_K` in a field `K` regular over `Q` has an elementary integral only when every
/// `f_K` has one: the traces from `K(s, ...)` to `K` of `s**(-J)` times a Liouville form of
/// the integral are Liouville forms (the conjugations fix `K` and commute with the
/// derivation), and they isolate `f_J` because the monomials are a basis of `Q(s)`
/// \[Bronstein\] (section 5.1, Liouville's theorem) (`_independent`).
///
/// The algebra `A = Q[s]/(s_j^{q_j} - c_j)` has dimension `D = prod q_j`; every choice of
/// the roots is a homomorphism `phi` to the complex numbers. When the characteristic
/// polynomial of the multiplication by `alpha = sum t_j s_j` is irreducible over the
/// rationals, `phi(alpha)` has degree `D`, so `Q(phi(s))`, spanned by the `D` monomials,
/// has degree `D` and they are a basis. `false` when it is not (for the first few `t`) or
/// `D` is above 32.
pub fn independent(classes: &[RadicalClass]) -> PolyResult<bool> {
    let mut sizes: Vec<u32> = Vec::new();
    let mut dimension: i64 = 1;
    for c in classes {
        dimension = dimension.saturating_mul(c.index);
        if dimension > 32 {
            return Ok(false);
        }
        sizes.push(c.index as u32);
    }
    let size: usize = dimension as usize;
    // s_j*b_j, b_j the denominator of the power: an integer power a_j*b_j**(q_j - 1)
    let powers: Vec<Int> = classes
        .iter()
        .map(|c| numer(&c.power) * denom(&c.power).pow(c.index as usize - 1))
        .collect();
    let monomials: Vec<Monomial> = exponent_vectors(&sizes);
    let position: HashMap<&Monomial, usize> = monomials.iter().enumerate().map(|(i, m)| (m, i)).collect();
    for attempt in 0..3u32 {
        crate::timeout::check()?;
        let mut rows: Vec<Vec<Int>> = vec![vec![Int::ZERO; size]; size];
        for (column, m) in monomials.iter().enumerate() {
            for (j, (q, a)) in sizes.iter().zip(&powers).enumerate() {
                let weight: Int = Int::from(j + 1).pow(attempt as usize + 1) + Int::from(attempt);
                let mut image: Monomial = m.clone();
                image[j] += 1;
                let factor: Int = if image[j] == *q {
                    image[j] = 0;
                    weight * a
                } else {
                    weight
                };
                rows[position[&image]][column] += factor;
            }
        }
        let chi: Vec<Int> = DomainMatrix::new(rows, ZZ, None)?.charpoly()?;
        if dup_zz_irreducible_p(&chi, &ZZ)? {
            return Ok(true);
        }
        if dup_sqf_p(&chi, &ZZ) {
            // reducible and squarefree: some choice of the roots gives a
            // combination of degree below D
            return Ok(false);
        }
    }
    Ok(false)
}

/// The polynomial in the functions (the first `k` exponents) and the class symbols as
/// its components `prod(s_j**K_j)`, `0 <= K_j < index_j` (`s_j**index_j == power_j`)
/// (`_components`).
fn components(p: &Polynomial, k: usize, classes: &[RadicalClass]) -> PolyResult<BTreeMap<Vec<i64>, Polynomial>> {
    let mut components: BTreeMap<Vec<i64>, Polynomial> = BTreeMap::new();
    for (exponents, c) in p {
        let mut powers: Vec<i64> = Vec::new();
        let mut factors: Vec<Basic> = vec![c.clone()];
        for (class, e) in classes.iter().zip(&exponents[k..]) {
            powers.push(e.rem_euclid(class.index));
            factors.push(pw(
                &Basic::from_rational(class.power.clone()),
                &int(e.div_euclid(class.index)),
            )?);
        }
        let part: &mut Polynomial = components.entry(powers).or_default();
        accumulate(part, exponents[..k].to_vec(), &mul(&factors)?)?;
    }
    components.retain(|_, part| !part.is_empty());
    Ok(components)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::parsing::parse;

    fn x() -> Basic {
        crate::core::symbol::Symbol::new("x", &[]).0
    }

    #[test]
    fn linear_systems() {
        let q = |v: &[i64]| -> Vec<Rat> { v.iter().map(|n| rat(*n, 1)).collect() };
        let rows: Vec<Vec<Rat>> = vec![q(&[1, 2]), q(&[2, 4]), q(&[0, 1])];
        assert_eq!(solve(&rows, &q(&[5, 10, 2]), 2), (Some(q(&[1, 2])), 2));
        assert_eq!(solve(&rows, &q(&[5, 11, 2]), 2), (None, 2));
        assert_eq!(solve(&rows[..2], &q(&[5, 10]), 2), (Some(q(&[5, 0])), 1));
    }

    #[test]
    fn degrees_of_the_fields_of_radicals() {
        let degree = |e: &str| radical_degree(&[parse(e, true).unwrap()], &x()).unwrap();
        assert_eq!(degree("x*(x**2 - 1)**(1/3)"), Some(3));
        assert_eq!(degree("(x**2 - 1)**(1/3)*(2*x**2 - 2)**(1/3)"), None);
        assert_eq!(degree("sqrt(x)/(sqrt(x**2 - 1)*sqrt(x**2 + 1))"), Some(8));
    }

    #[test]
    fn third_kind_parts() {
        let part = third_kind_part(&parse("1/x + 3*x**2/(2*sqrt(x**3 + 1))", true).unwrap(), &x()).unwrap();
        let (g, r) = part.unwrap();
        assert_eq!(
            (g.to_string(), r.to_string()),
            ("sqrt(x**3 + 1)".to_string(), "1/x".to_string())
        );
        assert!(third_kind_part(&parse("x**2/sqrt(1 - x**4)", true).unwrap(), &x())
            .unwrap()
            .is_none());
    }

    #[test]
    fn integer_powers_of_a_radicand_stay() {
        let e = |t: &str| parse(t, true).unwrap();
        // the (x**2 - 1)**(-2) next to sqrt(x**2 - 1) was rewritten too, as if
        // it were (x**2 - 1)**(-2/2)
        let eta: Basic = e("1/(sqrt(x - 1)*sqrt(x + 1))");
        let (g, classes) = radical_classes(&[eta], &e("sqrt(x**2 - 1)*y + y/(x**2 - 1)**2"), &x()).unwrap();
        assert_eq!(classes.len(), 1);
        assert_eq!((classes[0].index, classes[0].power.clone()), (2, Rat::ONE));
        assert!(g.has(&e("(x**2 - 1)**(-2)")) && !g.has(&e("sqrt(x**2 - 1)")));
        let y: Basic = crate::core::symbol::Symbol::new("y", &[]).0;
        let rewritten = rewrite_radical(&e("sqrt(x**2 - 1)*sqrt(x) + x**2"), &x(), &y, 2).unwrap();
        assert_eq!(rewritten, Some(e("sqrt(x**2 - 1)*y + x**2")));
    }

    #[test]
    fn independent_constants() {
        let decide = |pairs: &[(i64, i64)]| {
            let classes: Vec<RadicalClass> = pairs
                .iter()
                .map(|(q, c)| RadicalClass::new("s", int(*c), *q, rat(*c, 1)))
                .collect();
            independent(&classes).unwrap()
        };
        for pairs in [
            &[(2, 2)][..],
            &[(3, 2)],
            &[(2, -1)],
            &[(2, 2), (2, 3)],
            &[(2, 2), (3, 3)],
        ] {
            assert!(decide(pairs), "{:?}", pairs);
        }
        for pairs in [
            &[(2, 1)][..],
            &[(3, 8)],
            &[(2, 2), (2, 8)],
            &[(2, 2), (2, 3), (2, 6)],
            &[(3, -1)],
        ] {
            assert!(!decide(pairs), "{:?}", pairs);
        }
    }

    #[test]
    fn values_of_the_symbols() {
        let found = |q: i64, power: Rat| values(&RadicalClass::new("s", x(), q, power)).unwrap();
        let third = |n: i64| rat(n, 3);
        assert_eq!(
            found(3, rat(-8, 27)),
            Some(vec![
                Cyclotomic::from([([0, 0, 0], third(1)), ([0, 1, 1], third(1))]),
                Cyclotomic::from([([0, 0, 0], third(-2))]),
                Cyclotomic::from([([0, 0, 0], third(1)), ([0, 1, 1], third(-1))]),
            ])
        );
        assert_eq!(found(4, rat(-1, 1)), None);
        assert_eq!(found(2, rat(2, 1)), None);
    }

    #[test]
    fn isotypic_components_of_a_sum() {
        let g: Basic = parse("1/x + x**2/(sqrt(x)*sqrt(x**2 + 1))", true).unwrap();
        let found = isotypic_components(&g, &x()).unwrap().unwrap();
        assert_eq!(found.len(), 2);
        assert_eq!((found[0].c.to_string(), found[1].index), ("1/x".to_string(), 2));
    }

    // (the remainder of the first one came out acosh(x)/((x - 1)*(x + 1)): the integer
    // power of the rewritten radicand was taken for a square root)
    #[test]
    fn answers_of_the_python() {
        let cases: Vec<(&str, Option<(&str, &str)>)> = vec![
            ("sqrt(x**2 - 1)*acosh(x) + acosh(x)/(x**2 - 1)**2", Some(("-x**2*sqrt(x**2 - 1)/(4*sqrt(x - 1)*sqrt(x + 1)) + x*sqrt(x**2 - 1)*acosh(x)/2 - sqrt(x**2 - 1)*acosh(x)**2/(4*sqrt(x - 1)*sqrt(x + 1))", "Integral(acosh(x)/(x**2 - 1)**2, x)"))),
            ("sqrt(x)*acosh(x**2)", Some(("2*x**(3/2)*acosh(x**2)/3", "Integral(-4*x**(5/2)/(3*sqrt(x**2 - 1)*sqrt(x**2 + 1)), x)"))),
            ("x**(1/3)*acosh(x)", Some(("3*x**(4/3)*acosh(x)/4 - 9*x**(1/3)*sqrt(x - 1)*sqrt(x + 1)/16", "Integral(-3*x**(1/3)*sqrt(x - 1)*sqrt(x + 1)/(16*(x**3 - x)), x)"))),
            ("sqrt(2)*log(x)/sqrt(x**3 + 1) + x*log(x)/sqrt(x**3 + 1)", Some(("0", "Integral(x*log(x)/sqrt(x**3 + 1) + sqrt(2)*log(x)/sqrt(x**3 + 1), x)"))),
            ("log(x)*((x**2 - 1)**(1/3)*(2*x**2 - 2)**(1/3) + 1)", Some(("x*log(x) - x", "Integral(2**(1/3)*(x**2 - 1)**(2/3)*log(x), x)"))),
            ("(sqrt(x**2 - 1) + 2*sqrt(x - 1)*sqrt(x + 1))*acosh(x)/x", Some(("0", "Integral((2*sqrt(x - 1)*sqrt(x + 1) + sqrt(x**2 - 1))*acosh(x)/x, x)"))),
            ("(sqrt(x**2 - 1) + sqrt(x - 1)*sqrt(x + 1))*acosh(x)/x", None),
            ("(1 - x**2)**(1/3)*acosh(x) + sqrt(1 - x**2)*acosh(x)", Some(("-x**2*sqrt(1 - x**2)/(4*sqrt(x - 1)*sqrt(x + 1)) + x*sqrt(1 - x**2)*acosh(x)/2 - sqrt(1 - x**2)*acosh(x)**2/(4*sqrt(x - 1)*sqrt(x + 1))", "Integral((1 - x**2)**(1/3)*acosh(x), x)"))),
            ("sqrt(x - 1)*sqrt(x + 1)*log(x) + ((x - 1)**3)**(1/3)*acosh(x)/(x + 1)", Some(("0", "Integral(sqrt(x - 1)*sqrt(x + 1)*log(x) + ((x - 1)**3)**(1/3)*acosh(x)/(x + 1), x)"))),
            ("asin(x)/(sqrt(x) + sqrt(x + 2))", Some(("-2*sqrt(x)*sqrt(1 - x**2)/9 + 2*sqrt(1 - x**2)*sqrt(x + 2)/9 + (-x**(3/2)/3 + (x/3 + 2/3)*sqrt(x + 2))*asin(x)", "Integral(-sqrt(x)*sqrt(1 - x**2)/(9*(x**3 - x)) + sqrt(1 - x**2)*(8*x/9 + 13/9)*sqrt(x + 2)/(x**3 + 2*x**2 - x - 2), x)"))),
        ];
        for (text, expected) in cases {
            let f: Basic = parse(text, true).unwrap();
            let found = integrate_primitive_over_curve(&f, &x(), "log", "piecewise")
                .unwrap()
                .map(|(a, rest)| (a.to_string(), rest.to_string()));
            let expected = expected.map(|(a, rest)| (a.to_string(), rest.to_string()));
            assert_eq!(found, expected, "{}", text);
        }
    }
}
