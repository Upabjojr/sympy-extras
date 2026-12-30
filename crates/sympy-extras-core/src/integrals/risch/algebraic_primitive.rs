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
//! **Dependent square roots.** The curve algorithm needs independent
//! radicals; a square root of a rational function which is, up to a
//! rational function and a constant, a product of the others
//! (`sqrt(x**2 - 1)` next to the `sqrt(x - 1)*sqrt(x + 1)` of the
//! derivative of `acosh(x)`) is written `sigma*r*prod(sqrt(B_i))` with
//! `sigma = sqrt(B)/(r*prod(sqrt(B_i)))`: `sigma**2` is a rational
//! number, so `sigma` is locally constant (it takes the values `+-sqrt(
//! sigma**2)`, `1` for `x > 1` and `-1` for `x < -1` in the
//! example), and the integrand is `sum_S sigma**S f_S` with the `f_S`
//! over the independent square roots (the dependencies found by Gaussian
//! elimination over GF(2) on the irreducible factors of odd multiplicity).
//! Since `D sigma = 0` wherever the radicals are analytic, `sum_S
//! sigma**S F_S` is an antiderivative when the `F_S` are; a remainder is
//! proved nonelementary when it has one component only (`sigma**S h_S` on
//! each region where `sigma` is constant), and two components or more are
//! not decided (`(1 + sigma)*h` vanishes where `sigma == -1`).
//!
//! So `asin(x**2)` integrates to `x*asin(x**2)` plus the integral of
//! `-2*x**2/sqrt(1 - x**4)`, an elliptic integral of the second kind
//! which Trager's criterion proves not elementary, and `log(x)/sqrt(x**3 +
//! 1)` is not elementary because `1/sqrt(x**3 + 1)` (the coefficient of
//! `log(x)`) is not the derivative of a function of the curve plus a
//! constant times `1/x`.
//!
//! What is not done (`None`, so that the caller raises
//! `NotImplementedError`): integrands with `log(x)` or an arc in a
//! denominator (the Hermite reduction and the residue criterion in
//! `\theta` over an algebraic base), exponentials or tangents (task of
//! `algebraic_exponential`), symbolic parameters and irrational
//! constants (the curves of `sympy_extras.integrals.curves` are over
//! `\mathbb{Q}`), arguments which are not algebraic functions of `x`
//! (`log(log(x))`), algebraically dependent functions (`asin(x**2)`
//! with `acos(x**2)`, `log(x)` with `log(2*x)`), dependent radicals
//! other than square roots of rational functions (`cbrt(2*x**2 - 2)` next
//! to `cbrt(x**2 - 1)`: their field has the constant `cbrt(2)`, and the
//! linear algebra over the rationals could miss solutions; such fields are
//! recognised by Kummer theory and refused), fields of radicals of degree
//! above `MAX_DEGREE` (4) over `\mathbb{Q}(x)`, whose integral bases
//! take minutes, dependent square roots in the derivatives themselves, remainders with two components or more, and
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
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

use super::risch::{
    add, atoms, int, is_fn, is_non_elementary, mul, non_elementary_integral, pw, risch_integrate_separate,
    small_rational, smaller_first, unsupported_constant, xrep,
};
use crate::core::basic::{Basic, Function, Head};
use crate::core::expr::{as_independent, is_integer_class, polynomial_like, PolynomialKind};
use crate::error::{PolyError, PolyResult};
use crate::integrals::curves::{integrate_on_curve, AlgebraicIntegrand, Fraction};
use crate::numbers::{denom, div_mod_floor, lcm, numer, Int, Rat};
use crate::polys::densearith::{dup_exquo, dup_mul};
use crate::polys::domains::rationalfield::QQ;
use crate::polys::euclidtools::dup_lcm;
use crate::polys::polytools::{cancel, factor_list_fraction, FactorMethod};
use crate::polys::rootoftools::polynomial_coefficients;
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

/// The largest degree over `Q(x)` of the field of the radicals: the integral bases of
/// [`crate::integrals::curves`] take minutes on fields of degree 8
/// (`sqrt(x)*acosh(x**2)`, over `sqrt(x)`, `sqrt(x**2 - 1)` and `sqrt(x**2 + 1)`), which
/// `risch_integrate` refused at once before (`MAX_DEGREE`).
pub const MAX_DEGREE: i64 = 4;

/// The exponents of a monomial in the functions `theta_j`.
type Exponents = Vec<i64>;
/// A polynomial in the functions `theta_j` with coefficients in `E`.
type Polynomial = BTreeMap<Exponents, Basic>;
/// A rational function of `x` over the rationals: numerator and denominator, highest
/// degree first.
type RationalPair = (Vec<Rat>, Vec<Rat>);
/// An element of a function field by its coordinates over `Q(x)`.
type Coordinates = Vec<RationalPair>;
/// `(G, r)` of [`third_kind_part`], `None` when the integral is proved not elementary.
type Part = Option<(Basic, Basic)>;

/// A step the module does not decide (unsupported field, parameters, an undecided
/// logarithmic part): `_Refused`, which every caller treats as a
/// `NotImplementedError`.
fn refused(message: String) -> PolyError {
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

/// `e` with the powers `base**(p/s)` as `symbol**(p*q/s)` (`_rewrite_radical`).
fn rewrite_radical(e: &Basic, base: &Basic, symbol: &Basic, q: u32) -> R {
    let mut rule: Vec<(Basic, Basic)> = Vec::new();
    for node in atoms(e, &|n| n.is_pow() && n.args()[0] == *base) {
        let Some(r) = node.args()[1].as_rational() else {
            continue;
        };
        let exponent: Rat = r * Rat::from(Int::from(q));
        if denom(&exponent) != Int::ONE {
            return Err(refused(format!(
                "the radical {} is not a power of {}**(1/{})",
                node, base, q
            )));
        }
        rule.push((node.clone(), pw(symbol, &Basic::integer(numer(&exponent)))?));
    }
    if rule.is_empty() {
        return Ok(e.clone());
    }
    xrep(e, &rule)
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

/// The coordinates of the algebraic functions `exprs` over `Q(x)` in the basis of the
/// powers of a primitive element of the field of all their radicals
/// ([`AlgebraicIntegrand`]) (`_coordinates`).
fn coordinates(exprs: &[Basic], x: &Basic) -> PolyResult<Vec<Coordinates>> {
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
            rewritten = rewrite_radical(&rewritten, &g.base, &g.symbol, g.q)?;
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
fn equations(target: &Coordinates, vectors: &[Coordinates]) -> PolyResult<(Vec<Vec<Rat>>, Vec<Rat>)> {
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
fn solve(rows: &[Vec<Rat>], rhs: &[Rat], n: usize) -> (Option<Vec<Rat>>, usize) {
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
fn sum(p: &Polynomial, q: &Polynomial) -> PolyResult<Polynomial> {
    let mut result: Polynomial = p.clone();
    for (e, c) in q {
        accumulate(&mut result, e.clone(), c)?;
    }
    Ok(result)
}

/// `_scaled`.
fn scaled(p: &Polynomial, c: &Basic) -> PolyResult<Polynomial> {
    if *c == Basic::zero() {
        return Ok(Polynomial::new());
    }
    p.iter()
        .map(|(e, a)| Ok((e.clone(), mul(&[c.clone(), a.clone()])?)))
        .collect()
}

/// `_product`.
fn product(p: &Polynomial, q: &Polynomial) -> PolyResult<Polynomial> {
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
fn shifted(p: &Polynomial, j: usize, k: i64) -> Polynomial {
    p.iter()
        .map(|(e, c)| {
            let mut e: Exponents = e.clone();
            e[j] += k;
            (e, c.clone())
        })
        .collect()
}

/// The coefficients of the powers of `theta_j` (`_split`).
fn split(p: &Polynomial, j: usize) -> BTreeMap<i64, Polynomial> {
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

/// The functions `theta_j` (as the placeholders `symbols`), their derivatives and the
/// third-kind parts of the derivatives (`_Tower`).
struct Tower<'a> {
    x: Basic,
    nodes: Vec<Basic>,
    symbols: Vec<Basic>,
    etas: Vec<Basic>,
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
    fn expr(&self, p: &Polynomial) -> R {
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

    /// `(q, h)` with `f == Dq + h`, `h` zero or proved to have no elementary integral;
    /// `f` is a polynomial in the first `level` functions, `q` one in all of them, with
    /// constant coefficients for the `outer` ones (`integrate`).
    fn integrate(&self, level: usize, f: &Polynomial, outer: &[usize]) -> PolyResult<(Polynomial, Polynomial)> {
        if level == 0 {
            let f0: Basic = self.ground(f);
            if f0 == Basic::zero() {
                return Ok((Polynomial::new(), Polynomial::new()));
            }
            let (ans, rest) = risch_integrate_separate(&f0, &self.x, None, self.handle_first, None, self.conds)?;
            let q: Polynomial = self.constant(&ans);
            if matches!(rest.head(), Head::NonElementaryIntegral) {
                let mut h: Polynomial = Polynomial::new();
                h.insert(vec![0; self.nodes.len()], rest.args()[0].clone());
                return Ok((q, h));
            }
            return Ok((q, Polynomial::new()));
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

/// The functions of `f` and `f` with placeholders, or `None` when `f` is not of the
/// kind of the module (`_tower`).
fn tower_of<'a>(f: &Basic, x: &Basic, handle_first: &'a str, conds: &'a str) -> PolyResult<Option<(Tower<'a>, Basic)>> {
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
    let g: Basic = xrep(f, &rule)?;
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
    Ok(Some((tower, g)))
}

/// The integral of `f`, a polynomial in logarithms, arc-tangents and inverse
/// trigonometric or hyperbolic functions of algebraic functions of `x` with algebraic
/// coefficients, as [`risch_integrate_separate`] returns it: `(ans, i)`, `ans`
/// elementary and `i` a proved `NonElementaryIntegral` or 0; `None` when `f` is not such
/// a polynomial or the integral is not decided (see the module documentation)
/// (`integrate_primitive_over_curve`).
pub fn integrate_primitive_over_curve(
    f: &Basic,
    x: &Basic,
    handle_first: &str,
    conds: &str,
) -> PolyResult<Option<(Basic, Basic)>> {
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

/// [`integrate_primitive_over_curve`] without a constant factor (`_integrate`).
fn integrate(f: &Basic, x: &Basic, handle_first: &str, conds: &str) -> PolyResult<Option<(Basic, Basic)>> {
    let (answers, rests) = match integrate_components(f, x, handle_first, conds) {
        Ok(Some(found)) => found,
        Ok(None) => return Ok(None),
        Err(e) if unsupported_constant(&e) => return Ok(None),
        Err(e) => return Err(e),
    };
    let ans: Basic = add(&answers)?;
    let Some(rest) = rests.first() else {
        return Ok(Some((ans, Basic::zero())));
    };
    if rests.len() > 1 {
        // sigma_1*h_1 + sigma_2*h_2 may be elementary where the locally
        // constant sigmas take some of their values: not decided
        return Ok(None);
    }
    if ans == Basic::zero() {
        return Ok(Some((ans, non_elementary_integral(f, x)?)));
    }
    Ok(Some((ans, non_elementary_integral(rest, x)?)))
}

/// The guarded part of `_integrate`: the elementary parts and the parts proved not
/// elementary of the components in the locally constant functions `sigma`.
fn integrate_components(
    f: &Basic,
    x: &Basic,
    handle_first: &str,
    conds: &str,
) -> PolyResult<Option<(Vec<Basic>, Vec<Basic>)>> {
    let Some((tower, g)) = tower_of(f, x, handle_first, conds)? else {
        return Ok(None);
    };
    let (g, classes) = square_root_classes(&tower.etas, &g, x)?;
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
    let Some(polynomial) = polynomial_in(&g, &symbols, x)? else {
        return Ok(None);
    };
    let mut answers: Vec<Basic> = Vec::new();
    let mut rests: Vec<Basic> = Vec::new();
    for (signs, component) in components(&polynomial, tower.symbols.len(), &classes)? {
        let (q, h) = tower.integrate(tower.nodes.len(), &component, &[])?;
        let values: Vec<Basic> = classes
            .iter()
            .zip(&signs)
            .filter(|(_, k)| **k != 0)
            .map(|(c, _)| c.value.clone())
            .collect();
        let factor: Basic = mul(&values)?;
        answers.push(mul(&[factor.clone(), tower.expr(&q)?])?);
        if !h.is_empty() {
            rests.push(mul(&[factor, tower.expr(&h)?])?);
        }
    }
    Ok(Some((answers, rests)))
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

/// A square root `sqrt(B)` of the integrand which is a product of others: `sqrt(B) ==
/// sigma*r*prod(sqrt(B_i))` with `r` rational and `sigma` (the `symbol`, the expression
/// `value`) locally constant, `sigma**2 == square` a rational number
/// (`_SquareRootClass`).
struct SquareRootClass {
    symbol: Basic,
    value: Basic,
    square: Basic,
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

/// One vector of the basis over GF(2) of the square roots: its pivot, its factors and
/// the indices of the square roots it is the product of.
struct BasisVector {
    pivot: Basic,
    vector: BTreeSet<Basic>,
    used: BTreeSet<usize>,
}

/// `g` with every square root of a rational function which is a product of the others
/// (up to a rational function and a constant) written `sigma*r*prod(sqrt(B_i))`,
/// `sigma` a locally constant symbol (`sqrt(x**2 - 1)` next to `sqrt(x - 1)` and `sqrt(x +
/// 1)`: the curve algorithm needs independent radicals). The square roots of the
/// derivatives come first, so that these are not rewritten (refused when they depend
/// on each other). Unchanged when the radicals are not all square roots of rational
/// functions (`_square_root_classes`).
fn square_root_classes(etas: &[Basic], g: &Basic, x: &Basic) -> PolyResult<(Basic, Vec<SquareRootClass>)> {
    let unchanged = || Ok((g.clone(), Vec::new()));
    let two: Int = Int::from(2);
    let mut bases: Vec<Basic> = Vec::new();
    for expression in etas.iter().chain(std::iter::once(g)) {
        for radical in smaller_first(radicals(expression, x)) {
            let base: &Basic = &radical.args()[0];
            if radical.args()[1].as_rational().map(denom) != Some(two.clone())
                || !is_rational(base, std::slice::from_ref(x))
            {
                return unchanged();
            }
            if !bases.contains(base) {
                bases.push(base.clone());
            }
        }
    }
    let eta_bases: Vec<Basic> = etas
        .iter()
        .flat_map(|eta| radicals(eta, x))
        .map(|radical| radical.args()[0].clone())
        .collect();
    let mut data: Vec<(Basic, Vec<(Basic, i64)>)> = Vec::new();
    for base in &bases {
        let Some(found) = odd_factors(base, x)? else {
            return unchanged();
        };
        data.push(found);
    }
    // Gaussian elimination over GF(2) on the sets of the factors of odd
    // multiplicity, each pivot in its own vector only
    let mut basis: Vec<BasisVector> = Vec::new();
    let mut rule: Vec<(Basic, Basic)> = Vec::new();
    let mut classes: Vec<SquareRootClass> = Vec::new();
    for (index, (base, (c, exponents))) in bases.iter().zip(&data).enumerate() {
        let mut odd: BTreeSet<Basic> = exponents
            .iter()
            .filter(|(_, e)| e % 2 != 0)
            .map(|(p, _)| p.clone())
            .collect();
        let mut combination: BTreeSet<usize> = BTreeSet::new();
        for row in &basis {
            if odd.contains(&row.pivot) {
                odd = &odd ^ &row.vector;
                combination = &combination ^ &row.used;
            }
        }
        if !odd.is_empty() {
            let pivot: Basic = smaller_first(odd.iter().cloned().collect()).swap_remove(0);
            combination.insert(index);
            for row in basis.iter_mut() {
                if row.vector.contains(&pivot) {
                    row.vector = &row.vector ^ &odd;
                    row.used = &row.used ^ &combination;
                }
            }
            basis.push(BasisVector {
                pivot,
                vector: odd,
                used: combination,
            });
            continue;
        }
        if eta_bases.contains(base) {
            return Err(refused(format!(
                "the square roots of the derivatives {} are dependent",
                Basic::new(Head::Tuple, etas.to_vec())
            )));
        }
        // base == square*r**2*prod(bases[i] for i in combination)
        let mut square: Basic = c.clone();
        let mut rest: Vec<(Basic, i64)> = exponents.clone();
        for i in &combination {
            square = mul(&[square, pw(&data[*i].0, &int(-1))?])?;
            for (factor, multiplicity) in &data[*i].1 {
                match rest.iter_mut().find(|(p, _)| p == factor) {
                    Some(entry) => entry.1 -= multiplicity,
                    None => rest.push((factor.clone(), -multiplicity)),
                }
            }
        }
        let mut factors: Vec<Basic> = Vec::new();
        for (factor, multiplicity) in &rest {
            if *multiplicity != 0 {
                factors.push(pw(factor, &int(multiplicity.div_euclid(2)))?);
            }
        }
        let r: Basic = mul(&factors)?;
        let sigma: Basic = crate::core::symbol::Dummy::new("sigma", &[]).0;
        let others: Vec<&Basic> = combination.iter().map(|i| &bases[*i]).collect();
        let mut value: Vec<Basic> = vec![pw(base, &small_rational(1, 2))?, pw(&r, &int(-1))?];
        for b in &others {
            value.push(pw(b, &small_rational(-1, 2))?);
        }
        classes.push(SquareRootClass {
            symbol: sigma.clone(),
            value: mul(&value)?,
            square: square.clone(),
        });
        for atom in atoms(g, &|n| n.is_pow() && n.args()[0] == *base) {
            let Some(exponent) = atom.args()[1].as_rational() else {
                continue;
            };
            // sigma**k == sigma**(k % 2)*square**((k - k % 2)/2): no
            // negative powers of sigma
            let k: Int = numer(exponent);
            let (half, parity) = div_mod_floor(&k, &two);
            let power: Basic = Basic::integer(k.clone());
            let mut factors: Vec<Basic> = vec![
                pw(&sigma, &Basic::integer(parity))?,
                pw(&square, &Basic::integer(half))?,
                pw(&r, &power)?,
            ];
            for b in &others {
                factors.push(pw(b, &Basic::rational(k.clone(), two.clone())?)?);
            }
            let image: Basic = mul(&factors)?;
            rule.push((atom.clone(), image));
        }
    }
    if rule.is_empty() {
        return unchanged();
    }
    Ok((xrep(g, &rule)?, classes))
}

/// The polynomial in the functions (the first `k` exponents) and the sigmas as its
/// components `sigma**S`, `S` a vector of zeros and ones (`sigma**2 == square`)
/// (`_components`).
fn components(p: &Polynomial, k: usize, classes: &[SquareRootClass]) -> PolyResult<BTreeMap<Vec<i64>, Polynomial>> {
    let mut components: BTreeMap<Vec<i64>, Polynomial> = BTreeMap::new();
    for (exponents, c) in p {
        let signs: Vec<i64> = exponents[k..].iter().map(|e| e.rem_euclid(2)).collect();
        let mut factors: Vec<Basic> = vec![c.clone()];
        for (class, e) in classes.iter().zip(&exponents[k..]) {
            factors.push(pw(&class.square, &int(e.div_euclid(2)))?);
        }
        let part: &mut Polynomial = components.entry(signs).or_default();
        accumulate(part, exponents[..k].to_vec(), &mul(&factors)?)?;
    }
    components.retain(|_, part| !part.is_empty());
    Ok(components)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::parsing::parse;
    use crate::numbers::rat;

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
}
