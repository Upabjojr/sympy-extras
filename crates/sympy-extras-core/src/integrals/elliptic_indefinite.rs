//! Port of `sympy_extras/integrals/elliptic_indefinite.py`.
//!
//! Indefinite integrals of rational functions of `x` and of the square
//! root of a cubic or a quartic, in Legendre's elliptic integrals.
//!
//! An integrand `f = A(x) + B(x) \sqrt{P(x)}` with `A`, `B` rational and `P`
//! a squarefree polynomial of degree three or four with real coefficients
//! (or several square roots of rational functions whose product is such a
//! root up to a sign, `1/(\sqrt{x}\sqrt{x^2 - 1})`, `\sqrt{(1 - x^2)/(4 -
//! x^2)}`) is integrated in four steps:
//!
//! 1. **The elementary part.** `A` is integrated by the rational algorithms
//!    and `B \sqrt P` goes through Trager's algorithm
//!    ([`crate::integrals::trager::trager_reduce`], within a quarter
//!    of the time limit): the Hermite reduction on the curve `y^2 = P` and
//!    the logarithms of the residue divisors which are torsion. What is
//!    left, `h = R(x)/\sqrt{P}`, has simple poles, and its integral is not
//!    elementary unless it vanishes.
//!
//! 2. **The roots of** `P`. Its irreducible factors over the constants of
//!    degree two give real roots or a complex pair; a cubic `y^3 + q` (after
//!    the shift) its real cube root; a quartic is split by Ferrari's method
//!    when its resolvent cubic has a positive rational root (Cox), the
//!    biquadratic `y^4 + p y^2 + r` always (with parameters too). Nested
//!    radicals are denested when they can be (Borodin). Other cubics and
//!    quartics (`x^3 - 3 x + 1`, whose real roots have no real expression in
//!    radicals, `x^4 + x + 1`) are refused.
//!
//! 3. **A real substitution to Legendre's normal form on each cell.** The
//!    integrand is real where `P > 0`: on the *cells* of the real
//!    projective line between consecutive real branch points (the real
//!    roots of `P` and, for a cubic, the point at infinity). On a cell a
//!    real Möbius map, chosen by the configuration of the roots Byrd
//!    (chapter 2), DLMF (19.29), takes the differential to Legendre's
//!    form:
//!
//!    * **an even quartic with four real roots** `\pm r_1`, `\pm r_2`, `0 <
//!      r_1 < r_2`, positive between `-r_1` and `r_1`: Jacobi's `x = r_1
//!      \sin\theta` on that cell and `x = r_2/\sin\theta` on the cell
//!      through infinity, `m = r_1^2/r_2^2` (Byrd–Friedman 213, 219), which
//!      give the classical `F(\arcsin x \mid k^2)` of `1/\sqrt{(1 - x^2)(1 -
//!      k^2 x^2)}`;
//!    * **four real branch points** otherwise (a quartic with four real
//!      roots, a cubic with three): the cross ratio `s = S(x)` sends the
//!      ends `a`, `b` of the cell to `0` and `1`, the branch point after `b`
//!      to `1/m` and the last one to infinity, so that `0 < m < 1`, and
//!      `dx/\sqrt{P} = ds/\sqrt{C s (1 - s)(1 - m s)}` with `C = S'^2 P/(S
//!      (1 - S)(1 - m S))` a constant (`S` increases on the cell); with `s =
//!      \sin^2\varphi`, `\varphi = \arcsin\sqrt{S(x)} \in (0, \pi/2)`, this
//!      is `(2/\sqrt C)\, d\varphi/\sqrt{1 - m \sin^2\varphi}`
//!      (Byrd–Friedman 230–259);
//!    * **two real branch points and a complex pair** `Q_2` (a cubic with
//!      one real root `r`, the other branch point being infinity, or a
//!      quartic with two real roots `r_1 < r_2`): the map `T = (B (x - r_1)
//!      \pm A (x - r_2))/(B (x - r_1) \mp A (x - r_2))`, `A =
//!      \sqrt{Q_2(r_1)}`, `B = \sqrt{Q_2(r_2)}` (for the cubic `T = (x - r
//!      \mp A)/(x - r \pm A)`), sends the ends of the cell to `\pm 1` and the
//!      complex roots to `\pm i \gamma` on the imaginary axis, so that `P\,
//!      dx^2 = K T'^2 (1 - T^2)(1 - m + m T^2)` with a constant `K`,
//!      `m = 1/(1 + \gamma^2)`, and `T = \cos\theta`, `\theta = \arccos T(x) \in (0,
//!      \pi)` increasing on the cell (Byrd–Friedman 239–241, 259–260);
//!    * **two complex pairs** `Q_1`, `Q_2` (a quartic without real roots,
//!      positive on the line): the two degenerate members `(x - \xi_1)^2`,
//!      `(x - \xi_2)^2` of the pencil `Q_1 + \mu Q_2` give `T = (x -
//!      \xi_1)/(x - \xi_2)` (`T = x - p` for a common centre `p`), which
//!      sends the roots of `Q_j` to `\pm i \gamma_j`, `\gamma_1 < \gamma_2`;
//!      `T = \gamma_1 \tan\theta` with `m = 1 - \gamma_1^2/\gamma_2^2`
//!      (Byrd–Friedman 267). The amplitude is `\arctan(T/\gamma_1)` when `T`
//!      has no pole, the continuous `\theta = 2 \arctan(N/(\gamma_1 D +
//!      \sqrt{N^2 + \gamma_1^2 D^2}))` for `T = N/D` otherwise, which passes
//!      `\pm\pi/2` at the pole of `T` without a jump.
//!
//!    The rational function `G(t) = R(X(t))` (`X` the inverse map) splits
//!    into its even and its odd part in `t`. The even part is a rational
//!    function `Q(u)` of `u = \sin^2\theta`, the odd part `t G_o(t^2)` a
//!    rational function of `v = t^2` times `dv/\sqrt{W(v)}` with `W`
//!    quadratic: its integral is elementary.
//!
//! 4. **Hermite reduction on the Legendre curve** `w^2 = W(u) = u (1 - u)(1
//!    - m u)`, `w = \sin\theta \cos\theta \sqrt{1 - m \sin^2\theta}`, with
//!    `d\theta/\sqrt{1 - m\sin^2\theta} = du/(2 w)`: the derivatives of
//!    `g(u) w`,
//!
//!    ```text
//!    2 w \frac{d}{du}\left(g\, w\right) = 2 g' W + g W',
//!    ```
//!
//!    remove the poles of `Q` of order two or more, its poles at the branch
//!    points `0`, `1`, `1/m` and its polynomial part beyond degree one
//!    (Byrd–Friedman 310–336, DLMF 19.7, Bronstein 1.7); what is left
//!    integrates to
//!
//!    ```text
//!    a_0 F(\theta \mid m) + a_1 \frac{F(\theta \mid m) - E(\theta \mid m)}{m}
//!    - \sum_p \frac{c_p}{p} \Pi(1/p; \theta \mid m)
//!    ```
//!
//!    for the simple poles `c_p/(u - p)`. The same reduction with a
//!    quadratic `W` and its elementary integrals `\int dv/\sqrt W` (a
//!    logarithm or an arcsine) and `\int dv/((v - p)\sqrt W)` (a logarithm,
//!    or an arctangent for `W(p) < 0`, Gradshteyn–Ryzhik 2.261, 2.266) integrates the
//!    odd part.
//!
//! The amplitudes and `w` are written in `x`: `w` and `\sqrt{W(v)}` are
//! rational functions of `x` times the square root of the integrand, with
//! the sign they have on the cell. The constants of a reduction (the roots,
//! the radicals `A`, `B` of the maps, the modulus) are elements of the
//! typed fields of [`constant_field`],
//! the radicals adjoined as symbols with their squares; the signs of
//! constants with one parameter are decided on the interval which the
//! assumptions give it ([`region_sign`]),
//! with several by `ask` on their factors. Every piece is checked by
//! differentiation, numerically at points of its cell and at complex points
//! next to it (for one sample of the parameters), and nothing is returned
//! when a check fails.
//!
//! **Domain of validity** (see `docs/conventions.md`). The antiderivative
//! of a cell is an antiderivative on that cell, real there for a real
//! integrand, and on a complex neighbourhood of it, where the principal
//! branches continue it analytically (for several square roots: of the
//! integrand written with `\sqrt P` times the sign of the cell; the roots
//! themselves may have their cuts along the cell). It is continuous on the
//! cell except at the poles of the integrand inside it. A third kind
//! `\Pi(n; \theta \mid m)` with `n > 1` passes its pole where `n
//! \sin^2\theta = 1`: on the cross ratio this is a pole of the integrand,
//! beyond which `\Pi` takes the value of its continuation (a real part plus
//! an imaginary constant, as `log(x)` for `x < 0`); on the other maps,
//! where it may be a removable point of the integrand (the singularity
//! cancels with one of the odd part), `\Pi(n)` is written in its real form
//! `F - \Pi(m/n) + \log(\rho^2)/(4 p)` (DLMF 19.7.9) and the logarithms
//! of the odd part as logarithms of squares, so that the sum is real and
//! continuous there. When `P > 0` on several cells (a cubic with three real
//! roots, a quartic with four) the answer is a `Piecewise` by cell, the
//! last cell with the condition `True`; for several square roots, whose
//! product may change its sign at infinity, the cell through infinity is cut
//! there into two pieces. The variable is replaced by one without
//! assumptions for the computation (the answer holds where the assumptions
//! put it). The modulus is the one of the
//! Möbius map: `x^4 + 1` gives `m = 12\sqrt 2 - 16`, not the `1/2` of the
//! quadratic substitution `x = \tan(\theta/2)`.
//!
//! **Parameters** (integration round 32, task EL; see `docs/conventions.md`).
//! The signs which choose the substitution depend on the parameters, which
//! are taken for real ones (a plain symbol too). With one parameter, its
//! interval (the whole line, or that of the assumptions) is cut at the points
//! where such a sign changes or the constant vanishes or is not defined: the
//! real roots of the critical polynomials of the constant in the parameter
//! (the norms down the tower of radicals, [`region_sign`], Basu, Pollack and
//! Roy 2.2), exact algebraic numbers, and each region is integrated and
//! checked by itself. With several, a polynomial in the parameters whose sign
//! `ask` does not decide under the conditions of the region splits it into two
//! (`g > 0`, `g < 0`, kept when satisfiable), the signs of constants with
//! radicals reduced to those of polynomials by `sign(u + v A) = sign(u)
//! sign(u**2 - v**2 A**2)` when `u` and `v` differ in sign. The cut points (the
//! zero sets solved for a parameter) are cases of their own, computed there. A
//! cubic whose real root is the cube root of a linear function `alpha*c +
//! beta` of the parameter is integrated in that cube root (rational in it),
//! the regions mapped back.
//!
//! The module is native: it uses the core's expressions and the typed
//! fields of constants of [`crate::integrals::ellipticfractions`],
//! and imports no SymPy.
//!
//! References
//! ==========
//!
//! 1. P. F. Byrd, M. D. Friedman, *Handbook of Elliptic Integrals for
//!    Engineers and Scientists*, 2nd ed., Springer, 1971: chapter 2 (the
//!    substitutions 230–267) and 310–336 (the recurrences).
//! 2. NIST Digital Library of Mathematical Functions (DLMF), chapter 19,
//!    sections 19.2, 19.7 and 19.29, <https://dlmf.nist.gov/19>.
//! 3. M. Bronstein, *Symbolic Integration I*, 2nd ed., Springer, 2005,
//!    section 1.7 (Hermite reduction); B. M. Trager, *Integration of
//!    Algebraic Functions*, PhD thesis, MIT, 1984.
//! 4. I. S. Gradshteyn, I. M. Ryzhik, *Table of Integrals, Series, and
//!    Products*, 7th ed., sections 2.26 and 3.13–3.17.
//! 5. D. A. Cox, *Galois Theory*, 2nd ed., Wiley, 2012, section 13.4
//!    (Ferrari's method and the resolvent cubic).
//! 6. A. Borodin, R. Fagin, J. E. Hopcroft, M. Tompa, Decreasing the nesting
//!    depth of expressions involving square roots, *J. Symbolic Computation*
//!    1 (1985), 169–188.
//! 7. S. Basu, R. Pollack, M.-F. Roy, *Algorithms in Real Algebraic
//!    Geometry*, 2nd ed., Springer, 2006, section 2.2 (signs and real roots).

#![allow(clippy::mutable_key_type)]

use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet, HashMap, VecDeque};
use std::rc::Rc;

use crate::core::assumptions::Predicate;
use crate::core::basic::{Basic, Function, Head, RelOp};
use crate::core::expr::{factors_of, is, polynomial_like, terms_of, PolynomialKind};
use crate::core::logic::{and_, false_, or_, true_};
use crate::core::relational::{eq, gt, lt};
use crate::error::{value_error, PolyError, PolyResult};
use crate::functions::apply_function;
use crate::integrals::ellipticfractions::{
    coefficients, constant_field, factor_list_, fresh, get, increasing, is_between, rational_between, region_sign, top,
    Bound, Coefficients, Fractions, PartialFractions,
};
use crate::integrals::expression::{ex, E};
use crate::numbers::{denom, gcd, numer, Int, Rat};
use crate::numeric::reliable_complex;
use crate::polys::numberfields::qqbar::Algebraic;
use crate::random::PyRandom;
use crate::simplify::radsimp::fraction;

type R = PolyResult<Basic>;
type OptR = PolyResult<Option<Basic>>;

/// The digits of the numerical checks (`_DIGITS`).
const DIGITS: usize = 30;
/// The relative tolerance of the numerical checks (`_TOLERANCE`).
const TOLERANCE: f64 = 1e-12;

fn int(n: i64) -> Basic {
    Basic::int(n)
}
fn zero() -> Basic {
    int(0)
}
fn one() -> Basic {
    int(1)
}
fn half() -> Basic {
    rational_number(1, 2)
}
fn rational_number(p: i64, q: i64) -> Basic {
    Basic::from_rational(crate::numbers::rat(p, q))
}
fn sqrt(e: impl Into<E>) -> E {
    ex(e).pow(half())
}
fn expand(e: &Basic) -> R {
    crate::core::function::expand_default(e)
}
fn cancel(e: &Basic) -> R {
    crate::polys::polytools::cancel(e, &[])
}
fn add_all(v: &[Basic]) -> R {
    crate::core::add::add(v)
}
fn log(e: &Basic) -> R {
    crate::functions::elementary::exponential::log(e)
}
fn function(f: Function, e: E) -> E {
    E::from(e.get().and_then(|v| apply_function(f, &[v])))
}
fn elliptic_f(theta: &Basic, m: &Basic) -> R {
    apply_function(Function::EllipticF, &[theta.clone(), m.clone()])
}
fn elliptic_e(theta: &Basic, m: &Basic) -> R {
    apply_function(Function::EllipticE, &[theta.clone(), m.clone()])
}
fn elliptic_pi(n: &Basic, theta: &Basic, m: &Basic) -> R {
    apply_function(Function::EllipticPi, &[n.clone(), theta.clone(), m.clone()])
}
fn is_rational_function(e: &Basic, symbols: &[Basic]) -> bool {
    polynomial_like(e, symbols, PolynomialKind::Rational) == Some(true)
}
/// The integer exponent of a power.
fn integer_exponent(node: &Basic) -> Option<Int> {
    let exponent: &Basic = &node.args()[1];
    exponent
        .is_integer_value()
        .then(|| numer(exponent.as_rational().expect("an integer")))
}
fn is_even(k: &Int) -> bool {
    crate::numbers::mod_floor(k, &Int::from(2)) == Int::ZERO
}
/// The powers in `e` (`e.atoms(Pow)`).
fn powers_in(e: &Basic) -> Vec<Basic> {
    e.atoms(Some(&|n: &Basic| n.is_pow()))
}

fn budget() -> Option<f64> {
    crate::settings::settings().timeout
}

fn attempt<T>(seconds: Option<f64>, f: impl FnOnce() -> PolyResult<T>) -> PolyResult<Option<T>> {
    crate::timeout::attempt_within(seconds, f)
}

fn replaced(e: &Basic, rule: &[(Basic, Basic)]) -> R {
    if rule.is_empty() {
        return Ok(e.clone());
    }
    let map: HashMap<Basic, Basic> = rule.iter().cloned().collect();
    crate::core::function::xreplace_evaluated(e, &map)
}

/// `e` with the symbol `x` replaced by `value`.
fn at(e: &Basic, x: &Basic, value: &Basic) -> R {
    replaced(e, &[(x.clone(), value.clone())])
}

/// The product from the left (`_product`).
fn product(factors: &[Basic]) -> R {
    let mut result: E = ex(1);
    for factor in factors {
        result = result * factor;
    }
    result.get()
}

// ---------------------------------------------------------------------------
// The integrand

/// `f == A + B*root` with `A`, `B` rational in `x` and `P == root**2` a
/// polynomial in `x`, expanded: `root` is the product of the square roots of
/// `f` times the denominators of their radicands (`sqrt(N/D)*D`), which is
/// `sqrt(P)` up to a sign constant on each interval where `P > 0`
/// (`_Integrand`).
struct Integrand {
    a: Basic,
    b: Basic,
    p: Basic,
    root: Basic,
    /// one square root of a polynomial (`root == sqrt(P)` everywhere)
    single: bool,
}

/// The numerator of the exponent of a power to a half integer
/// (`_half_integer`).
fn half_integer(node: &Basic) -> Option<Int> {
    if !node.is_pow() {
        return None;
    }
    let exponent: &Rat = node.args()[1].as_rational()?;
    (denom(exponent) == Int::from(2)).then(|| numer(exponent))
}

/// `f` as `A + B*root` (see [`Integrand`]); `None` when `f` is not rational
/// in `x` and in square roots of rational functions of `x` whose monomials
/// hold either all the roots or none (each root to an odd power, or each to
/// an even one) (`_parse`).
fn parse(f: &Basic, x: &Basic) -> PolyResult<Option<Integrand>> {
    let mut radicands: Vec<Basic> = Vec::new();
    for node in powers_in(f) {
        let base: &Basic = &node.args()[0];
        if half_integer(&node).is_some() && base.has(x) {
            if !is_rational_function(base, std::slice::from_ref(x)) {
                return Ok(None);
            }
            if !radicands.contains(base) {
                radicands.push(base.clone());
            }
        }
    }
    if radicands.is_empty() {
        return Ok(None);
    }
    radicands.sort_by_key(|r| r.to_string());
    // sqrt(N/D) = sqrt(N*D)/D up to a sign: Y stands for sqrt(N*D)
    let mut bases: Vec<Basic> = Vec::new();
    let mut denominators: Vec<Basic> = Vec::new();
    for radicand in &radicands {
        let (n, d) = fraction(&cancel(radicand)?)?;
        bases.push(expand(&(ex(&n) * &d).get()?)?);
        denominators.push(d);
    }
    let y: Vec<Basic> = radicands.iter().map(|_| fresh("Y", &[])).collect();
    let mut rule: Vec<(Basic, Basic)> = Vec::new();
    for node in powers_in(f) {
        let Some(k) = half_integer(&node) else {
            continue;
        };
        let base: &Basic = &node.args()[0];
        let Some(i) = radicands.iter().position(|r| r == base) else {
            continue;
        };
        // (k is odd)
        let whole: Basic = Basic::integer(crate::numbers::div_floor(&(k - Int::ONE), &Int::from(2)));
        let value: Basic = (ex(base).pow(whole) * (ex(&y[i]) / &denominators[i])).get()?;
        rule.push((node.clone(), value));
    }
    let g: Basic = replaced(f, &rule)?;
    let mut generators: Vec<Basic> = vec![x.clone()];
    generators.extend(y.iter().cloned());
    if !is_rational_function(&g, &generators) {
        return Ok(None);
    }
    let (numerator, denominator) = fraction(&cancel(&g)?)?;
    let Some((n0, n1)) = parity_split(&numerator, &y, &bases)? else {
        return Ok(None);
    };
    let Some((d0, d1)) = parity_split(&denominator, &y, &bases)? else {
        return Ok(None);
    };
    let p: Basic = expand(&product(&bases)?)?;
    let norm: Basic = expand(&(ex(&d0).pow(2) - ex(&d1).pow(2) * &p).get()?)?;
    if norm == zero() {
        return Ok(None);
    }
    let a: Basic = cancel(&((ex(&n0) * &d0 - ex(&n1) * &d1 * &p) / &norm).get()?)?;
    let b: Basic = cancel(&((ex(&n1) * &d0 - ex(&n0) * &d1) / &norm).get()?)?;
    let single: bool = radicands.len() == 1 && denominators[0] == one();
    let root: Basic = if single {
        sqrt(&radicands[0]).get()?
    } else {
        let roots: Vec<Basic> = radicands
            .iter()
            .zip(&denominators)
            .map(|(r, d)| (sqrt(r) * d).get())
            .collect::<PolyResult<_>>()?;
        product(&roots)?
    };
    Ok(Some(Integrand { a, b, p, root, single }))
}

/// The parts of the polynomial `side` without the roots `y` and with all of
/// them, their squares replaced by the `bases`; `None` for a monomial with
/// some of the roots only (the loop over the terms of `_parse`).
fn parity_split(side: &Basic, y: &[Basic], bases: &[Basic]) -> PolyResult<Option<(Basic, Basic)>> {
    let mut even: Vec<Basic> = Vec::new();
    let mut odd: Vec<Basic> = Vec::new();
    for term in terms_of(&expand(side)?) {
        let mut powers: Vec<Int> = vec![Int::ZERO; y.len()];
        let mut rest: Vec<Basic> = Vec::new();
        for factor in factors_of(&term) {
            if let Some(i) = y.iter().position(|s| *s == factor) {
                powers[i] += Int::ONE;
                continue;
            }
            if factor.is_pow() {
                let position: Option<usize> = y.iter().position(|s| *s == factor.args()[0]);
                let exponent: Option<Int> = integer_exponent(&factor).filter(|e| *e > Int::ZERO);
                if let (Some(i), Some(e)) = (position, exponent) {
                    powers[i] += e;
                    continue;
                }
            }
            if y.iter().any(|s| factor.has(s)) {
                return Ok(None);
            }
            rest.push(factor);
        }
        let mut coefficient: E = ex(product(&rest)?);
        for (base, e) in bases.iter().zip(&powers) {
            let whole: Int = crate::numbers::div_floor(e, &Int::from(2));
            coefficient = coefficient * ex(base).pow(Basic::integer(whole));
        }
        let coefficient: Basic = coefficient.get()?;
        if powers.iter().all(|e| !is_even(e)) {
            odd.push(coefficient);
        } else if powers.iter().all(is_even) {
            even.push(coefficient);
        } else {
            return Ok(None);
        }
    }
    Ok(Some((add_all(&even)?, add_all(&odd)?)))
}

// ---------------------------------------------------------------------------
// The constants: radicals as symbols with their squares

/// The positive square root of the positive number `square` written with
/// radicals of rational numbers (`sqrt(3 - 2*sqrt(2)) = sqrt(2) - 1`,
/// Borodin et al.), checked numerically; `None` when it is not
/// (`_denested_root`).
fn denested_root(square: &Basic) -> OptR {
    if !square.free_symbols().is_empty() {
        return Ok(None);
    }
    let nested: Basic = sqrt(square).get()?;
    let Some(denested) = attempt(budget(), || crate::simplify::sqrtdenest::sqrtdenest(&nested, 3))? else {
        return Ok(None);
    };
    let root: Basic = expand(&denested)?;
    if powers_in(&root).iter().any(|node| !node.args()[0].is_rational_class()) {
        return Ok(None);
    }
    let (Some(expected), Some(got)) = (reliable_complex(&nested, 40, &[]), reliable_complex(&root, 40, &[])) else {
        return Ok(None);
    };
    if distance(expected, got) > 1e-30 * size(expected).max(1.0) {
        return Ok(None);
    }
    Ok(Some(root))
}

/// `|z|`.
fn size(z: (f64, f64)) -> f64 {
    z.0.hypot(z.1)
}

/// `|a - b|`.
fn distance(a: (f64, f64), b: (f64, f64)) -> f64 {
    size((a.0 - b.0, a.1 - b.1))
}

/// An open interval of the one parameter, its ends real algebraic numbers
/// (`None` at infinity) (`Region`).
#[derive(Debug, Clone)]
struct Region {
    lower: Bound,
    upper: Bound,
}

impl Region {
    /// Whether the point is inside (`_inside`).
    fn contains(&self, point: &Algebraic) -> PolyResult<bool> {
        is_between(point, &self.lower, &self.upper)
    }

    /// The regions into which the increasing `points` inside cut this one.
    fn cut(&self, points: &[Algebraic]) -> Vec<Region> {
        let mut marks: Vec<Bound> = vec![self.lower.clone()];
        marks.extend(points.iter().cloned().map(Some));
        marks.push(self.upper.clone());
        marks
            .windows(2)
            .map(|ends| Region {
                lower: ends[0].clone(),
                upper: ends[1].clone(),
            })
            .collect()
    }
}

/// Why a sign is not constant on the region of the parameters: Python's
/// exceptions `_Split` and `_SplitOn`.
#[derive(Debug, Clone)]
enum Split {
    /// The sign of a constant changes on the region of the parameter, or the
    /// constant vanishes or is not defined at isolated points of it: the
    /// region is cut at these points (exact real algebraic numbers)
    /// (`_Split`).
    Points(Vec<Algebraic>),
    /// With several parameters: the sign of the polynomial in them is not
    /// decided under the conditions of the region; the region is split by it
    /// (`_SplitOn`).
    Factor(Basic),
}

/// The (evaluated) replacement in every statement which holds parameters.
fn mentions(statements: &[Basic], parameter: &Basic) -> bool {
    statements.iter().any(|s| s.free_symbols().contains(parameter))
}

/// The open interval with rational ends to which the assumptions (and the
/// flags of the symbol) restrict the real `parameter`; with `plain`, the whole
/// line for a parameter about which nothing is assumed (a plain symbol, taken
/// for a real one: the cases are written for real values, see
/// [`elliptic_antiderivative`]); `None` when the assumptions are not of this
/// kind (`_assumed_region`).
fn assumed_region(parameter: &Basic, assumptions: &[Basic], plain: bool) -> PolyResult<Option<Region>> {
    if let Some(found) = crate::integrals::elliptic::interval_of(parameter, assumptions)? {
        if !found.squares.is_empty() {
            return Ok(None);
        }
        return Ok(Some(Region {
            lower: found.lower.as_ref().map(Algebraic::from_rational),
            upper: found.upper.as_ref().map(Algebraic::from_rational),
        }));
    }
    if !plain || is(parameter, Predicate::extended_real).is_some() || mentions(assumptions, parameter) {
        return Ok(None);
    }
    Ok(Some(Region {
        lower: None,
        upper: None,
    }))
}

/// The square roots which the maps introduce, as dummies with their squares
/// (in the earlier dummies), and the decisions on the signs of constants:
/// numerically at sixty digits without parameters, by `ask` under the
/// assumptions with them (`_Constants`).
struct Constants<'a> {
    parameters: Vec<Basic>,
    assumptions: &'a [Basic],
    squares: Vec<(Basic, Basic)>,
    /// the open interval of the one parameter (its ends real algebraic
    /// numbers) on which the signs are decided
    region: Option<Region>,
    /// whether a sign which changes on the region is an error with
    /// [`Constants::split`] set (rather than being undecided)
    splitting: bool,
    /// the split which the last error of [`Constants::sign`] stands for
    split: RefCell<Option<Split>>,
}

impl Constants<'_> {
    fn new(
        parameters: Vec<Basic>,
        assumptions: &[Basic],
        region: Option<Region>,
        splitting: bool,
    ) -> PolyResult<Constants<'_>> {
        let region: Option<Region> = match (region, parameters.as_slice()) {
            (None, [parameter]) => assumed_region(parameter, assumptions, false)?,
            (region, _) => region,
        };
        Ok(Constants {
            parameters,
            assumptions,
            squares: Vec::new(),
            region,
            splitting,
            split: RefCell::new(None),
        })
    }

    /// The error which stands for Python's `raise split` (an error which no
    /// `attempt` takes for giving up), caught by [`by_conditions`],
    /// [`regions`] and [`end_relation`].
    fn raise(&self, split: Split) -> PolyError {
        *self.split.borrow_mut() = Some(split);
        PolyError::Index("the region of the parameters is split".to_string())
    }

    /// `e` with the dummies written as square roots (`restore`).
    fn restore(&self, e: &Basic) -> R {
        let mut e: Basic = e.clone();
        for (symbol, square) in self.squares.iter().rev() {
            if e.has(symbol) {
                let root: Basic = sqrt(self.restore(square)?).get()?;
                e = at(&e, symbol, &root)?;
            }
        }
        Ok(e)
    }

    /// The positive square root of the positive constant `square`: the
    /// number `sqrt(square)` for a rational one (the number fields of the
    /// constants know the relations between such roots), a rational multiple
    /// of a dummy already made when the ratio of the squares is the square
    /// of a rational number, a new dummy otherwise (`radical`).
    fn radical(&mut self, square: &Basic, name: &str) -> R {
        if square.is_rational_class() {
            let root: Basic = sqrt(square).get()?;
            if root.is_rational_class() || self.parameters.is_empty() {
                return Ok(root);
            }
        } else {
            if let Some(denested) = denested_root(&self.restore(square)?)? {
                return Ok(denested);
            }
            if let Some(exact) = self.square_root(square)? {
                return Ok(exact);
            }
        }
        for (symbol, known) in &self.squares {
            let field: Box<dyn Fractions> = self.field(&[square.clone(), known.clone()], &[fresh("u", &[])])?;
            let ratio: Basic = field.normal(&(ex(square) / known).get()?)?;
            if ratio.as_rational().is_some_and(|r| *r > Rat::ZERO) {
                let root: Basic = sqrt(&ratio).get()?;
                if root.is_rational_class() {
                    return (ex(root) * symbol).get();
                }
            }
        }
        let symbol: Basic = fresh(name, &[]);
        self.squares.push((symbol.clone(), square.clone()));
        Ok(symbol)
    }

    /// The positive square root of `square` when it is a square of a
    /// rational function of the parameters (`k**2 + 2*k + 1`)
    /// (`_square_root`).
    fn square_root(&self, square: &Basic) -> OptR {
        if square.free_symbols().is_empty() {
            return Ok(None);
        }
        let Some(factored) = attempt(budget(), || factor(square))? else {
            return Ok(None);
        };
        let mut parts: Vec<Basic> = Vec::new();
        for part in factors_of(&factored) {
            if part.is_pow() {
                if let Some(k) = integer_exponent(&part).filter(is_even) {
                    let whole: Int = crate::numbers::div_floor(&k, &Int::from(2));
                    parts.push(ex(&part.args()[0]).pow(Basic::integer(whole)).get()?);
                    continue;
                }
            }
            if part.as_rational().is_some_and(|r| *r > Rat::ZERO) {
                let root: Basic = sqrt(&part).get()?;
                if root.is_rational_class() {
                    parts.push(root);
                    continue;
                }
            }
            return Ok(None);
        }
        let root: Basic = product(&parts)?;
        match self.sign(&root)? {
            None | Some(0) => Ok(None),
            Some(sign) if sign > 0 => Ok(Some(root)),
            Some(_) => (-ex(root)).get().map(Some),
        }
    }

    /// The sign of the real constant `e` (`None` when it is not decided)
    /// (`sign`).
    fn sign(&self, e: &Basic) -> PolyResult<Option<i64>> {
        let value: Basic = self.restore(e)?;
        if value.free_symbols().is_empty() {
            return Ok(numeric_sign(&value));
        }
        if value.has(&Basic::imaginary_unit()) {
            // (a constant which is not real, the image of a complex pole: no
            // sign; the factorisation over QQ(I) with parameters took minutes
            // to tell nothing)
            return Ok(None);
        }
        if let Some(region) = &self.region {
            let found = region_sign(e, &self.parameters[0], &region.lower, &region.upper, &self.needed(e))?;
            if !found.points.is_empty() {
                if self.splitting {
                    return Err(self.raise(Split::Points(found.points)));
                }
            } else if matches!(found.sign, Some(-1..=1)) {
                return Ok(found.sign);
            }
        } else if self.parameters.len() > 1 && self.squares.iter().any(|(symbol, _)| e.has(symbol)) {
            let towered: Option<i64> = self.tower_sign(e, self.squares.len() + 1)?;
            if towered.is_some() {
                return Ok(towered);
            }
        }
        self.plain_sign(&value)
    }

    /// The sign of `e`, a rational function of the parameters and of the
    /// radicals, by the last radical `A` (square `N`) in it: the numerator and
    /// the denominator written `u + v A` with `u`, `v` free of `A`, whose sign
    /// is that of `u` and `v` when they agree (or one is zero), that of `u`
    /// times that of `u**2 - v**2 N` otherwise (`A > 0`) (Basu, Pollack and
    /// Roy, 2.2), in turn down to the parameters, whose signs are asked (and
    /// split on) (`_tower_sign`).
    fn tower_sign(&self, e: &Basic, depth: usize) -> PolyResult<Option<i64>> {
        let Some((big_a, n)) = self.squares.iter().rev().find(|(symbol, _)| e.has(symbol)) else {
            return self.plain_sign(&self.restore(e)?);
        };
        if depth == 0 {
            return Ok(None);
        }
        let (numerator, denominator) = fraction(&cancel(e)?)?;
        let mut total: i64 = 1;
        for (part, below) in [(&numerator, false), (&denominator, true)] {
            let Some(c) = coefficients(&expand(part)?, big_a)? else {
                return Ok(None);
            };
            // (u for the even powers of A, v for the odd ones)
            let mut halves: [Vec<Basic>; 2] = [Vec::new(), Vec::new()];
            for (k, coefficient) in &c {
                halves[(k % 2) as usize].push((ex(coefficient) * ex(n).pow(k / 2)).get()?);
            }
            let (u, v): (Basic, Basic) = (add_all(&halves[0])?, add_all(&halves[1])?);
            let below_sign = |w: &Basic| -> PolyResult<Option<i64>> {
                if *w == zero() {
                    Ok(Some(0))
                } else {
                    self.tower_sign(w, depth - 1)
                }
            };
            let (su, sv) = (below_sign(&u)?, below_sign(&v)?);
            let (Some(su), Some(sv)) = (su, sv) else {
                return Ok(None);
            };
            let sign: i64 = if sv == 0 || su == sv {
                su
            } else if su == 0 {
                sv
            } else {
                let norm: Basic = expand(&(ex(&u).pow(2) - ex(&v).pow(2) * n).get()?)?;
                match self.tower_sign(&norm, depth - 1)? {
                    None => return Ok(None),
                    Some(norm) => su * norm,
                }
            };
            if sign == 0 && below {
                return Ok(None);
            }
            total *= sign;
        }
        Ok(Some(total))
    }

    /// The sign of `value` (without radicals of the maps) by `ask`, whole or
    /// factor by factor; with several parameters and `splitting`, the split
    /// [`Split::Factor`] by a polynomial factor whose sign is not decided
    /// (`_plain_sign`).
    fn plain_sign(&self, value: &Basic) -> PolyResult<Option<i64>> {
        if value.free_symbols().is_empty() {
            return Ok(numeric_sign(value));
        }
        if let Some(found) = self.asked(value)? {
            return Ok(Some(found));
        }
        // the product of the signs of the factors (a**2 - b**2 under a < b is
        // not decided whole)
        let Some(factored) = attempt(budget(), || factor(value))? else {
            return Ok(None);
        };
        let mut total: i64 = 1;
        for part in factors_of(&factored) {
            let base: Basic = if part.is_pow() {
                part.args()[0].clone()
            } else {
                part.clone()
            };
            if part.is_pow() && integer_exponent(&part).as_ref().is_some_and(is_even) {
                let sign: Option<i64> = self.asked(&base)?;
                if sign.is_none() {
                    self.split_on(&base)?;
                }
                if matches!(sign, None | Some(0)) {
                    return Ok(None);
                }
                continue;
            }
            let Some(sign) = self.asked(&part)? else {
                self.split_on(&base)?;
                return Ok(None);
            };
            total *= sign;
        }
        Ok(Some(total))
    }

    /// With several parameters and `splitting`: the split by the polynomial
    /// `factor_` in the parameters whose sign the conditions do not decide
    /// (`_split_on`).
    fn split_on(&self, factor_: &Basic) -> PolyResult<()> {
        if !self.splitting || self.region.is_some() || self.parameters.len() < 2 {
            return Ok(());
        }
        let symbols: BTreeSet<Basic> = factor_.free_symbols();
        if symbols.is_empty()
            || !symbols.iter().all(|s| self.parameters.contains(s))
            || polynomial_like(factor_, &self.parameters, PolynomialKind::Polynomial) != Some(true)
        {
            return Ok(());
        }
        Err(self.raise(Split::Factor(factor_.clone())))
    }

    /// The sign of `value` by `ask` (`_asked`).
    fn asked(&self, value: &Basic) -> PolyResult<Option<i64>> {
        if let Some(r) = value.as_rational() {
            return Ok(Some(match r.cmp(&Rat::ZERO) {
                std::cmp::Ordering::Greater => 1,
                std::cmp::Ordering::Less => -1,
                std::cmp::Ordering::Equal => 0,
            }));
        }
        let ask = crate::assumptions::ask::ask;
        let positive: Option<bool> = attempt(budget(), || ask(&gt(value, &zero())?, self.assumptions, None))?.flatten();
        if positive == Some(true) {
            return Ok(Some(1));
        }
        let negative: Option<bool> = attempt(budget(), || ask(&lt(value, &zero())?, self.assumptions, None))?.flatten();
        Ok((negative == Some(true)).then_some(-1))
    }

    /// The radicals of `e` with their squares, and those of their squares, in
    /// the order made (each square holds earlier radicals only): each radical
    /// adjoined to the field of the signs raises the degree of its critical
    /// polynomials, and those which `e` does not hold took minutes for nothing
    /// (`1/((x**2 + p)*sqrt(x**3 + 1))`) (`needed`).
    fn needed(&self, e: &Basic) -> Vec<(Basic, Basic)> {
        let mut wanted: BTreeSet<Basic> = e.free_symbols();
        for (symbol, square) in self.squares.iter().rev() {
            if wanted.contains(symbol) {
                wanted.extend(square.free_symbols());
            }
        }
        self.squares
            .iter()
            .filter(|(symbol, _)| wanted.contains(symbol))
            .cloned()
            .collect()
    }

    /// Values of the parameters on the region (a simple rational point inside
    /// it), or under the assumptions (`None` when none is found) (`sample`).
    fn sample(&self, seed: &str) -> PolyResult<Option<Vec<(Basic, Basic)>>> {
        if self.parameters.is_empty() {
            return Ok(Some(Vec::new()));
        }
        if let Some(region) = &self.region {
            let point: Rat = rational_between(&region.lower, &region.upper)?;
            return Ok(Some(vec![(self.parameters[0].clone(), Basic::from_rational(point))]));
        }
        let mut rng: PyRandom = PyRandom::from_string(seed);
        crate::integrals::conditions::sample_values(&self.parameters, self.assumptions, &mut rng)
    }

    /// The field of the constants of `exprs` with the radicals of the maps,
    /// and with the square roots of the products of two square roots of
    /// rational numbers among them: the core writes `sqrt(2)*sqrt(65)` as
    /// `sqrt(130)`, which the results of the field may then hold (`field`).
    fn field(&self, exprs: &[Basic], variables: &[Basic]) -> PolyResult<Box<dyn Fractions>> {
        let mut given: Vec<Basic> = exprs.to_vec();
        let mut roots: Vec<Basic> = Vec::new();
        for e in exprs {
            for node in powers_in(e) {
                let base: &Basic = &node.args()[0];
                if base.is_rational_class() && node.args()[1] == half() && !roots.contains(base) {
                    roots.push(base.clone());
                }
            }
        }
        for (i, first) in roots.iter().enumerate() {
            for second in &roots[i + 1..] {
                given.push(sqrt(ex(first) * second).get()?);
            }
        }
        constant_field(&given, variables, &self.squares, None, self.parameters.len() > 1)
    }

    /// `e` in the reduced form of the field of the constants
    /// (`_field_normal`).
    fn normal(&self, e: &Basic) -> R {
        self.field(std::slice::from_ref(e), &[fresh("u", &[])])?.normal(e)
    }
}

/// The sign of the number `value` at sixty digits (`None` when it is not
/// real or not known).
fn numeric_sign(value: &Basic) -> Option<i64> {
    let (re, im) = reliable_complex(value, 60, &[])?;
    if im.abs() > 1e-40 * re.abs().max(1.0) {
        return None;
    }
    if re.abs() < 1e-45 {
        return (*value == zero()).then_some(0);
    }
    Some(if re > 0.0 { 1 } else { -1 })
}

fn factor(e: &Basic) -> R {
    crate::polys::polytools::factor(e, &[], false, true)
}

// ---------------------------------------------------------------------------
// The radicand: its roots and the cells

/// `P == lam * prod(x - r for r in reals) * prod(pairs)` with the real roots
/// sorted and the monic quadratic factors without real roots (`_Radicand`).
struct Radicand {
    lam: Basic,
    degree: i64,
    reals: Vec<Basic>,
    pairs: Vec<Basic>,
}

/// The roots of the squarefree cubic or quartic `P`, when its irreducible
/// factors are of degree one or two; `None` otherwise or when a sign is not
/// decided (`_radicand`).
fn radicand(p: &Basic, x: &Basic, constants: &mut Constants) -> PolyResult<Option<Radicand>> {
    let Some(found) = coefficients(p, x)? else {
        return Ok(None);
    };
    let degree: i64 = top(&found);
    if degree != 3 && degree != 4 {
        return Ok(None);
    }
    let lam: Basic = get(&found, degree);
    let Some((_, list)) = factor_list_(p, x)? else {
        return Ok(None);
    };
    let mut reals: Vec<Basic> = Vec::new();
    let mut pairs: Vec<Basic> = Vec::new();
    let mut factors: Vec<Basic> = Vec::new();
    for (factor_, multiplicity) in &list {
        if *multiplicity != 1 {
            return Ok(None);
        }
        let Some(split) = split(factor_, x, constants)? else {
            return Ok(None);
        };
        factors.extend(split);
    }
    for factor_ in &factors {
        let Some(c) = coefficients(factor_, x)?.filter(|c| !c.is_empty()) else {
            return Ok(None);
        };
        match top(&c) {
            0 => {}
            1 => reals.push(cancel(&(-ex(get(&c, 0)) / &c[&1]).get()?)?),
            2 => {
                let (a, b, e) = (get(&c, 2), get(&c, 1), get(&c, 0));
                let discriminant: Basic = cancel(&(ex(&b).pow(2) - ex(4) * &a * &e).get()?)?;
                match constants.sign(&discriminant)? {
                    None | Some(0) => return Ok(None),
                    Some(sign) if sign > 0 => {
                        let root: Basic = constants.radical(&discriminant, "R")?;
                        reals.push(cancel(&((-ex(&b) - &root) / (ex(2) * &a)).get()?)?);
                        reals.push(cancel(&((-ex(&b) + &root) / (ex(2) * &a)).get()?)?);
                    }
                    Some(_) => {
                        let (b_, e_) = (cancel(&(ex(&b) / &a).get()?)?, cancel(&(ex(&e) / &a).get()?)?);
                        pairs.push(expand(&(ex(x).pow(2) + ex(b_) * x + e_).get()?)?);
                    }
                }
            }
            _ => return Ok(None),
        }
    }
    Ok(sorted(&reals, constants)?.map(|reals| Radicand {
        lam,
        degree,
        reals,
        pairs,
    }))
}

/// The irreducible `factor_` as a product of factors of degree one or two
/// (up to a constant) with real coefficients written with radicals: itself
/// when it is of degree two at most; a cubic `y**3 + q` after the shift (its
/// real root a cube root); a quartic by Ferrari's method when its resolvent
/// cubic has a positive rational root (Cox, 13.4, the cubic in `z` with
/// `y**4 + p y**2 + q y + r = (y**2 + p/2 + z)**2 - (2 z y**2 - q y + z**2 +
/// p z + p**2/4 - r)`, the second a square); `None` otherwise (with
/// parameters, or the roots of a cubic with three real roots, which have no
/// real expression with radicals) (`_split`).
fn split(factor_: &Basic, x: &Basic, constants: &mut Constants) -> PolyResult<Option<Vec<Basic>>> {
    let Some(c) = coefficients(factor_, x)?.filter(|c| !c.is_empty()) else {
        return Ok(None);
    };
    let degree: i64 = top(&c);
    if degree <= 2 {
        return Ok(Some(vec![factor_.clone()]));
    }
    if degree > 4 {
        return Ok(None);
    }
    let lead: Basic = get(&c, degree);
    let a: Vec<Basic> = (0..=degree)
        .map(|j| cancel(&(ex(get(&c, j)) / &lead).get()?))
        .collect::<PolyResult<_>>()?;
    let shift: Basic = cancel(&(ex(&a[degree as usize - 1]) / degree).get()?)?;
    let y: Basic = (ex(x) + &shift).get()?;
    if degree == 3 {
        // y**3 + p y + q with x = y - shift
        let q3: Basic = cancel(&(ex(&a[0]) - ex(&a[2]) * &a[1] / 3 + ex(2) * ex(&a[2]).pow(3) / 27).get()?)?;
        if cancel(&(ex(&a[1]) - ex(&a[2]).pow(2) / 3).get()?)? != zero() {
            return Ok(None);
        }
        let Some(root) = cube_root(&q3)? else {
            return Ok(None);
        };
        let rho: Basic = (-ex(root)).get()?;
        return Ok(Some(vec![
            (ex(&y) - &rho).get()?,
            expand(&(ex(&y).pow(2) + ex(&rho) * &y + ex(&rho).pow(2)).get()?)?,
        ]));
    }
    // y**4 + p y**2 + q y + r with x = y - shift
    let p: Basic = cancel(&(ex(&a[2]) - ex(6) * ex(&shift).pow(2)).get()?)?;
    let q: Basic = cancel(&(ex(&a[1]) - ex(2) * &a[2] * &shift + ex(8) * ex(&shift).pow(3)).get()?)?;
    let r: Basic =
        cancel(&(ex(&a[0]) - ex(&a[1]) * &shift + ex(&a[2]) * ex(&shift).pow(2) - ex(3) * ex(&shift).pow(4)).get()?)?;
    let half_p: Basic = cancel(&(ex(&p) / 2).get()?)?;
    if q == zero() {
        // (y**2 + p/2)**2 - (p**2/4 - r)
        let difference: Basic = cancel(&(ex(&p).pow(2) / 4 - &r).get()?)?;
        let sign: Option<i64> = constants.sign(&difference)?;
        if sign == Some(1) {
            let e: Basic = constants.radical(&difference, "E")?;
            return Ok(Some(vec![
                expand(&(ex(&y).pow(2) + &half_p - &e).get()?)?,
                expand(&(ex(&y).pow(2) + &half_p + &e).get()?)?,
            ]));
        }
        if sign != Some(-1) || constants.sign(&r)? != Some(1) {
            return Ok(None);
        }
        // (y**2 + sqrt(r))**2 - (2 sqrt(r) - p) y**2, with 2 sqrt(r) > |p|
        let root_r: Basic = constants.radical(&r, "E")?;
        let square: Basic = constants.normal(&(ex(2) * &root_r - &p).get()?)?;
        let k: Basic = constants.radical(&square, "k")?;
        return Ok(Some(vec![
            expand(&(ex(&y).pow(2) - ex(&k) * &y + &root_r).get()?)?,
            expand(&(ex(&y).pow(2) + ex(&k) * &y + &root_r).get()?)?,
        ]));
    }
    let (Some(pf), Some(qf), Some(rf)) = (p.as_rational(), q.as_rational(), r.as_rational()) else {
        return Ok(None);
    };
    // a positive rational root of the resolvent cubic
    // 8 z**3 + 8 p z**2 + (2 p**2 - 8 r) z - q**2
    let whole = |n: i64| -> Rat { crate::numbers::rat(n, 1) };
    let lower: [Rat; 3] = [whole(8) * pf, whole(2) * pf * pf - whole(8) * rf, -(qf * qf)];
    let roots: Vec<Rat> = positive_rational_roots(&lower, &whole(8));
    let Some(z0) = roots.first() else {
        return Ok(None);
    };
    let k: Basic = constants.radical(&Basic::from_rational(whole(2) * z0), "k")?;
    let offset: Basic = Basic::from_rational(qf / (whole(4) * z0));
    let z0: Basic = Basic::from_rational(z0.clone());
    Ok(Some(vec![
        expand(&(ex(&y).pow(2) - ex(&k) * &y + &half_p + &z0 + ex(&k) * &offset).get()?)?,
        expand(&(ex(&y).pow(2) + ex(&k) * &y + &half_p + &z0 - ex(&k) * &offset).get()?)?,
    ]))
}

/// The positive rational roots of `lead z**3 + lower[0] z**2 + lower[1] z +
/// lower[2]` (by the rational root theorem on the polynomial with integer
/// coefficients), in increasing order (`_positive_rational_roots`).
fn positive_rational_roots(lower: &[Rat], lead: &Rat) -> Vec<Rat> {
    let mut coefficients: Vec<Rat> = vec![lead.clone()];
    coefficients.extend(lower.iter().cloned());
    let mut denominator: Int = Int::ONE;
    for value in &coefficients {
        let d: Int = denom(value);
        denominator = &denominator * &d / gcd(&denominator, &d);
    }
    let scale: Rat = Rat::from(denominator);
    let integers: Vec<Int> = coefficients.iter().map(|value| numer(&(value * &scale))).collect();
    let (first, last) = (&integers[0], &integers[integers.len() - 1]);
    if *last == Int::ZERO {
        return Vec::new();
    }
    let mut found: Vec<Rat> = Vec::new();
    for numerator in divisors(last) {
        for below in divisors(first) {
            let candidate: Rat = crate::numbers::rat_from_parts(Int::from(numerator), Int::from(below));
            let mut total: Rat = Rat::ZERO;
            for integer in &integers {
                total = total * &candidate + Rat::from(integer.clone());
            }
            if total == Rat::ZERO && !found.contains(&candidate) {
                found.push(candidate);
            }
        }
    }
    found.sort();
    found
}

/// The positive divisors of `|n|`, `n` nonzero (small enough to try them
/// all: beyond `10**12` none, the quartic is left alone) (`_divisors`).
fn divisors(n: &Int) -> Vec<u64> {
    let Some(n) = u64::try_from(crate::numbers::abs(n))
        .ok()
        .filter(|n| *n <= 1_000_000_000_000)
    else {
        return Vec::new();
    };
    let mut result: Vec<u64> = Vec::new();
    let mut d: u64 = 1;
    while d * d <= n {
        if n % d == 0 {
            result.push(d);
            if d * d != n {
                result.push(n / d);
            }
        }
        d += 1;
    }
    result
}

/// The real cube root of the real constant `q`: of a rational number, or of
/// `k*g**3` with `k` rational and `g` a rational function of the parameters
/// (`cbrt(k)*g`: the real cube root is multiplicative); `None` otherwise
/// (`_cube_root`).
fn cube_root(q: &Basic) -> OptR {
    if let Some(number) = q.as_rational() {
        return real_cube_root(number).map(Some);
    }
    let Some(factored) = attempt(budget(), || factor(q))? else {
        return Ok(None);
    };
    let mut number: Rat = Rat::ONE;
    let mut parts: Vec<Basic> = Vec::new();
    let three: Int = Int::from(3);
    for part in factors_of(&factored) {
        if let Some(value) = part.as_rational() {
            number *= value;
            continue;
        }
        // (a factor which is not a power has the exponent one)
        let exponent: Option<Int> = if part.is_pow() { integer_exponent(&part) } else { None };
        let Some(exponent) = exponent.filter(|k| crate::numbers::mod_floor(k, &three) == Int::ZERO) else {
            return Ok(None);
        };
        let base: &Basic = &part.args()[0];
        if base.is_rational_class() {
            return Ok(None);
        }
        let third: Int = crate::numbers::div_floor(&exponent, &three);
        parts.push(ex(base).pow(Basic::integer(third)).get()?);
    }
    (ex(real_cube_root(&number)?) * product(&parts)?).get().map(Some)
}

/// The real cube root of the rational `q` (`_real_cube_root`).
fn real_cube_root(q: &Rat) -> R {
    let third: Basic = rational_number(1, 3);
    if *q < Rat::ZERO {
        return (-ex(Basic::from_rational(-q.clone())).pow(third)).get();
    }
    ex(Basic::from_rational(q.clone())).pow(third).get()
}

/// The real constants in increasing order (`None` when an order is not
/// decided) (`_sorted`).
fn sorted(values: &[Basic], constants: &Constants) -> PolyResult<Option<Vec<Basic>>> {
    let mut result: Vec<Basic> = Vec::new();
    for value in values {
        let mut position: usize = 0;
        for other in &result {
            match constants.sign(&(ex(value) - other).get()?)? {
                None | Some(0) => return Ok(None),
                Some(sign) if sign > 0 => position += 1,
                Some(_) => {}
            }
        }
        result.insert(position, value.clone());
    }
    Ok(Some(result))
}

/// The arc of the real projective line from the branch point `a` to the
/// branch point `b` in the increasing direction (`None` is the point at
/// infinity; `a == b == None` is the whole line, without real branch points),
/// the branch points after `b` in that order, and whether the arc passes
/// through infinity between two finite ends (`_Cell`).
struct Cell {
    a: Option<Basic>,
    b: Option<Basic>,
    rest: Vec<Option<Basic>>,
    wraps: bool,
}

/// The cells where `P > 0`, with the branch points in cyclic order from
/// each; `None` when the sign of the leading coefficient is not decided
/// (`_cells`).
fn cells(radicand: &Radicand, constants: &Constants) -> PolyResult<Option<Vec<Cell>>> {
    let sign: i64 = match constants.sign(&radicand.lam)? {
        None | Some(0) => return Ok(None),
        Some(sign) => sign,
    };
    let mut points: Vec<Option<Basic>> = radicand.reals.iter().cloned().map(Some).collect();
    if radicand.degree == 3 {
        points.push(None);
    }
    if points.is_empty() {
        let line: Cell = Cell {
            a: None,
            b: None,
            rest: Vec::new(),
            wraps: false,
        };
        return Ok(Some(if sign < 0 { Vec::new() } else { vec![line] }));
    }
    let n: usize = points.len();
    let mut cells: Vec<Cell> = Vec::new();
    for i in 0..n {
        let (a, b) = (points[i].clone(), points[(i + 1) % n].clone());
        // the sign of P on the arc: that of lam times (-1) to the number of the
        // real roots above a point of the arc
        let above: usize = if a.is_none() {
            radicand.reals.len()
        } else if b.is_none() || i == n - 1 {
            0
        } else {
            radicand.reals.len() - i - 1
        };
        let sign_on_arc: i64 = if above % 2 == 0 { sign } else { -sign };
        if sign_on_arc < 0 {
            continue;
        }
        let rest: Vec<Option<Basic>> = (2..n).map(|j| points[(i + j) % n].clone()).collect();
        let wraps: bool = a.is_some() && b.is_some() && i == n - 1;
        cells.push(Cell { a, b, rest, wraps });
    }
    Ok(Some(cells))
}

// ---------------------------------------------------------------------------
// The maps of a cell to Legendre's form

/// The kinds of maps.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Kind {
    Square,
    Cosine,
    Tangent,
    Jacobi,
}

/// A real Möbius map `t = T(x) = N/D` of a cell to Legendre's form, with the
/// inverse `X(t)`, the modulus `m`, the amplitude `theta(x)`, `u(x) =
/// sin(theta)**2`, the rational `w_r(x)` with `w = sin(theta) cos(theta)
/// sqrt(1 - m sin(theta)**2) = w_r(x)*root`, the factor `kappa` of the even
/// part (`R dx/root = kappa Q(u) dtheta/sqrt(1 - m u)` plus the odd part), and
/// for the odd part (maps `cosine` and `tangent`) its factor `odd`, `v(x) =
/// T(x)**2`, `y_r` with `sqrt(W(v)) = y_r(x)*root` and the coefficients of the
/// quadratic `W` by increasing degree. `gamma` is `gamma_1**2` of the tangent
/// map (0 otherwise) (`_Map`).
struct Map {
    kind: Kind,
    n: Basic,
    d: Basic,
    m: Basic,
    theta: Basic,
    u: Basic,
    w_r: Basic,
    kappa: Basic,
    odd: Basic,
    y_r: Basic,
    w: Vec<Basic>,
    gamma: Basic,
}

/// `(e1, e0)` with `e == e1*x + e0` (`_linear`).
fn linear(e: &Basic, x: &Basic) -> PolyResult<(Basic, Basic)> {
    let found: Option<Coefficients> = coefficients(e, x)?.filter(|c| top(c) <= 1);
    let Some(c) = found else {
        return Err(value_error(format!("not linear: {}", e)));
    };
    Ok((get(&c, 1), get(&c, 0)))
}

/// `X(t)` with `T(X(t)) == t` for `T = N/D` (`_inverse`).
fn inverse(n: &Basic, d: &Basic, x: &Basic, t: &Basic) -> R {
    let (n1, n0) = linear(n, x)?;
    let (d1, d0) = linear(d, x)?;
    ((ex(n0) - ex(t) * &d0) / (ex(t) * &d1 - &n1)).get()
}

/// `N' D - N D'`, the numerator of `T'` (`_determinant`).
fn determinant_of(n: &Basic, d: &Basic, x: &Basic) -> R {
    let (n1, n0) = linear(n, x)?;
    let (d1, d0) = linear(d, x)?;
    expand(&(ex(n1) * &d0 - ex(n0) * &d1).get()?)
}

/// `L(z) L(conjugate(z))` for the linear `L` and the roots `z`,
/// `conjugate(z)` of the monic quadratic `Q = x**2 + b x + c`
/// (`_norm_at_pair`).
fn norm_at_pair(l: &Basic, q: &Basic, x: &Basic) -> R {
    let (l1, l0) = linear(l, x)?;
    let Some(c) = coefficients(q, x)? else {
        return Err(value_error(format!("not a polynomial: {}", q)));
    };
    let (b, e) = (get(&c, 1), get(&c, 0));
    expand(&(ex(&l0).pow(2) - ex(b) * &l0 * &l1 + ex(e) * ex(&l1).pow(2)).get()?)
}

const SAMPLE_POINTS: [(i64, i64); 10] = [
    (0, 1),
    (1, 1),
    (-1, 1),
    (2, 1),
    (-2, 1),
    (1, 2),
    (3, 1),
    (-1, 3),
    (5, 1),
    (7, 3),
];

/// The ratio of the rational functions `numerator/denominator` of `x`, which
/// is a constant, read at two points of `x` in the field (`None` when they
/// differ or no point is found) (`_constant_ratio`).
fn constant_ratio(numerator: &Basic, denominator: &Basic, x: &Basic, field: &dyn Fractions) -> OptR {
    let mut values: Vec<Basic> = Vec::new();
    for (p, q) in SAMPLE_POINTS {
        let point: Basic = rational_number(p, q);
        let below: Basic = field.normal(&at(denominator, x, &point)?)?;
        if field.is_zero(&below)? != Some(false) {
            continue;
        }
        let above: Basic = field.normal(&at(numerator, x, &point)?)?;
        if field.is_zero(&above)? != Some(false) {
            continue;
        }
        values.push(field.normal(&(ex(above) / &below).get()?)?);
        if values.len() == 2 {
            break;
        }
    }
    if values.len() < 2 || field.is_zero(&(ex(&values[0]) - &values[1]).get()?)? != Some(true) {
        return Ok(None);
    }
    Ok(Some(values.swap_remove(0)))
}

/// `(N, D, m)` with `S = N/D` the cross ratio sending `a, b, d` to `0, 1, oo`
/// and `c` to `1/m` (`None` is the point at infinity, at most one of them)
/// (`_cross_ratio`).
fn cross_ratio(
    a: Option<&Basic>,
    b: Option<&Basic>,
    c: Option<&Basic>,
    d: Option<&Basic>,
    x: &Basic,
) -> PolyResult<(Basic, Basic, Basic)> {
    let (n, dd, m): (E, E, E) = match (a, b, c, d) {
        (None, Some(b), Some(c), Some(d)) => (ex(b) - d, ex(x) - d, (ex(c) - d) / (ex(b) - d)),
        (Some(a), None, Some(c), Some(d)) => (ex(x) - a, ex(x) - d, (ex(c) - d) / (ex(c) - a)),
        (Some(a), Some(b), Some(c), None) => (ex(x) - a, ex(b) - a, (ex(b) - a) / (ex(c) - a)),
        (Some(a), Some(b), None, Some(d)) => (
            (ex(x) - a) * (ex(b) - d),
            (ex(x) - d) * (ex(b) - a),
            (ex(b) - a) / (ex(b) - d),
        ),
        (Some(a), Some(b), Some(c), Some(d)) => (
            (ex(x) - a) * (ex(b) - d),
            (ex(x) - d) * (ex(b) - a),
            ((ex(c) - d) * (ex(b) - a)) / ((ex(c) - a) * (ex(b) - d)),
        ),
        _ => {
            return Err(value_error(
                "two of the branch points of the cross ratio are at infinity".to_string(),
            ))
        }
    };
    // (Python expands the first two in the last case only; its caller expands them always)
    Ok((expand(&n.get()?)?, expand(&dd.get()?)?, m.get()?))
}

/// The cross ratio of a cell between real branch points, all four of them
/// real (`_square_map`).
fn square_map(cell: &Cell, p: &Basic, x: &Basic, constants: &mut Constants) -> PolyResult<Option<Map>> {
    let [c, d] = cell.rest.as_slice() else {
        return Ok(None);
    };
    let (n, d, m) = cross_ratio(cell.a.as_ref(), cell.b.as_ref(), c.as_ref(), d.as_ref(), x)?;
    let determinant: Basic = determinant_of(&n, &d, x)?;
    let field: Box<dyn Fractions> = constants.field(
        &[n.clone(), d.clone(), m.clone(), p.clone(), determinant.clone()],
        &[x.clone(), fresh("u", &[])],
    )?;
    let m: Basic = field.normal(&m)?;
    let determinant: Basic = field.normal(&determinant)?;
    let sigma: i64 = match constants.sign(&determinant)? {
        None | Some(0) => return Ok(None),
        Some(sigma) => sigma,
    };
    let s: Basic = cancel(&(ex(&n) / &d).get()?)?;
    // C = S'**2 P/(S (1 - S)(1 - m S)) = det**2 P/(N (D - N)(D - m N) D)
    let big_c: Option<Basic> = constant_ratio(
        &expand(&(ex(&determinant).pow(2) * p).get()?)?,
        &expand(&(ex(&n) * (ex(&d) - &n) * (ex(&d) - ex(&m) * &n) * &d).get()?)?,
        x,
        field.as_ref(),
    )?;
    let Some(big_c) = big_c else {
        return Ok(None);
    };
    if constants.sign(&big_c)? != Some(1) {
        return Ok(None);
    }
    let root_c: Basic = constants.radical(&big_c, "C")?;
    let theta: Basic = function(Function::Asin, sqrt(&s)).get()?;
    // w = sqrt(S (1 - S)(1 - m S)) = |S'| sqrt(P)/sqrt(C)
    let w_r: Basic = (ex(sigma) * &determinant / (ex(&d).pow(2) * &root_c)).get()?;
    Ok(Some(Map {
        kind: Kind::Square,
        n,
        d,
        m,
        theta,
        u: s,
        w_r,
        kappa: (ex(2 * sigma) / &root_c).get()?,
        odd: zero(),
        y_r: zero(),
        w: Vec::new(),
        gamma: zero(),
    }))
}

/// The map of a cell between two real branch points with a pair of complex
/// roots: the ends to `-1`, `1` and the complex roots onto the imaginary axis
/// (`_cosine_map`).
fn cosine_map(
    cell: &Cell,
    radicand: &Radicand,
    p: &Basic,
    x: &Basic,
    constants: &mut Constants,
) -> PolyResult<Option<Map>> {
    let q: &Basic = &radicand.pairs[0];
    let (n, d): (E, E) = match (&cell.a, &cell.b) {
        (None, None) => return Ok(None),
        // a cubic: (r, oo) or (-oo, r)
        (Some(r), None) => {
            let big_a: Basic = radical_at(q, x, r, "A", constants)?;
            (ex(x) - r - &big_a, ex(x) - r + &big_a)
        }
        (None, Some(r)) => {
            let big_a: Basic = radical_at(q, x, r, "A", constants)?;
            (ex(x) - r + &big_a, ex(x) - r - &big_a)
        }
        (Some(a), Some(b)) => {
            let (r1, r2) = if cell.wraps { (b, a) } else { (a, b) };
            let big_a: Basic = radical_at(q, x, r1, "A", constants)?;
            let big_b: Basic = radical_at(q, x, r2, "B", constants)?;
            let (first, second) = ((ex(&big_b) * (ex(x) - r1)).get()?, (ex(&big_a) * (ex(x) - r2)).get()?);
            if cell.wraps {
                (ex(&first) - &second, ex(&first) + &second)
            } else {
                (ex(&first) + &second, ex(&first) - &second)
            }
        }
    };
    let (mut n, d) = (expand(&n.get()?)?, expand(&d.get()?)?);
    // (the products of the radicals, sqrt(5)*sqrt(10) = 5*sqrt(2), are
    // constants of the field too)
    let norms: [Basic; 2] = [norm_at_pair(&n, q, x)?, norm_at_pair(&d, q, x)?];
    let determinant: Basic = determinant_of(&n, &d, x)?;
    let mut exprs: Vec<Basic> = vec![n.clone(), d.clone(), p.clone(), q.clone(), determinant.clone()];
    exprs.extend(norms.iter().cloned());
    let field: Box<dyn Fractions> = constants.field(&exprs, &[x.clone(), fresh("u", &[])])?;
    let gamma: Basic = field.normal(&(ex(&norms[0]) / &norms[1]).get()?)?;
    if constants.sign(&gamma)? != Some(1) {
        return Ok(None);
    }
    let m: Basic = field.normal(&(ex(1) / (ex(1) + &gamma)).get()?)?;
    let mut determinant: Basic = field.normal(&determinant)?;
    let mut sigma: i64 = match constants.sign(&determinant)? {
        None | Some(0) => return Ok(None),
        Some(sigma) => sigma,
    };
    if sigma > 0 {
        // T decreasing, the amplitude acos(T) increasing along the cell
        n = expand(&(-ex(&n)).get()?)?;
        determinant = field.normal(&(-ex(&determinant)).get()?)?;
        sigma = -1;
    }
    // K = T'**2 P/((1 - T**2)(1 - m + m T**2)) = det**2 P/((D**2 - N**2)((1 - m) D**2 + m N**2))
    let (n2, d2) = ((ex(&n).pow(2)).get()?, (ex(&d).pow(2)).get()?);
    let k: Option<Basic> = constant_ratio(
        &expand(&(ex(&determinant).pow(2) * p).get()?)?,
        &expand(&((ex(&d2) - &n2) * ((ex(1) - &m) * &d2 + ex(&m) * &n2)).get()?)?,
        x,
        field.as_ref(),
    )?;
    let Some(k) = k else {
        return Ok(None);
    };
    if constants.sign(&k)? != Some(1) {
        return Ok(None);
    }
    let root_k: Basic = constants.radical(&k, "K")?;
    let t: Basic = cancel(&(ex(&n) / &d).get()?)?;
    let y_r: Basic = (ex(sigma) * &determinant / (ex(&d).pow(2) * &root_k)).get()?;
    let w: Vec<Basic> = vec![
        field.normal(&(ex(1) - &m).get()?)?,
        field.normal(&(ex(2) * &m - 1).get()?)?,
        field.normal(&(-ex(&m)).get()?)?,
    ];
    Ok(Some(Map {
        kind: Kind::Cosine,
        theta: function(Function::Acos, ex(&t)).get()?,
        u: (ex(1) - ex(&t).pow(2)).get()?,
        w_r: (ex(&t) * &y_r).get()?,
        kappa: (ex(-sigma) / &root_k).get()?,
        odd: (ex(sigma) / &root_k).get()?,
        n,
        d,
        m,
        y_r,
        w,
        gamma: zero(),
    }))
}

/// The radical `sqrt(Q(r))` (`A` and `B` of the cosine map).
fn radical_at(q: &Basic, x: &Basic, r: &Basic, name: &str, constants: &mut Constants) -> R {
    let square: Basic = constants.normal(&at(q, x, r)?)?;
    constants.radical(&square, name)
}

/// Jacobi's substitution for an even quartic `lam (x**2 - r1**2)(x**2 -
/// r2**2)`, `0 < r1 < r2`, `lam > 0`, on its cell `(-r1, r1)`: `x = r1
/// sin(theta)`, `m = r1**2/r2**2`; on the cell through infinity `|x| > r2`: `x
/// = r2/sin(theta)` (Byrd–Friedman 213, 219). `None` for another cell or
/// radicand (the cross ratio takes them) (`_jacobi_map`).
fn jacobi_map(
    cell: &Cell,
    radicand: &Radicand,
    p: &Basic,
    x: &Basic,
    constants: &mut Constants,
) -> PolyResult<Option<Map>> {
    let reals: &[Basic] = &radicand.reals;
    if reals.len() != 4 || !radicand.pairs.is_empty() {
        return Ok(None);
    }
    let Some(c) = coefficients(p, x)? else {
        return Ok(None);
    };
    if c.keys().any(|k| k % 2 != 0) || constants.sign(&radicand.lam)? != Some(1) {
        return Ok(None);
    }
    let (r1, r2) = (&reals[2], &reals[3]);
    let field: Box<dyn Fractions> =
        constants.field(&[p.clone(), r1.clone(), r2.clone()], &[x.clone(), fresh("u", &[])])?;
    if field.is_zero(&(ex(&reals[0]) + r2).get()?)? != Some(true)
        || field.is_zero(&(ex(&reals[1]) + r1).get()?)? != Some(true)
    {
        return Ok(None);
    }
    let m: Basic = field.normal(&(ex(r1).pow(2) / ex(r2).pow(2)).get()?)?;
    let root_lam: Basic = constants.radical(&radicand.lam, "L")?;
    let w: Vec<Basic> = vec![one(), field.normal(&(ex(-1) - &m).get()?)?, m.clone()];
    let inside: bool = cell.a.as_ref() == Some(&reals[1]) && cell.b.as_ref() == Some(r1);
    let outside: bool = cell.a.as_ref() == Some(r2) && cell.b.as_ref() == Some(&reals[0]) && cell.wraps;
    let (n, d, y_r, factor_): (&Basic, &Basic, Basic, Basic) = if inside {
        // dx/sqrt(P) = d(theta)/(sqrt(lam) r2 sqrt(1 - m sin(theta)**2))
        (
            x,
            r1,
            (ex(1) / (ex(&root_lam) * r1 * r2)).get()?,
            (ex(1) / (ex(&root_lam) * r2)).get()?,
        )
    } else if outside {
        (
            r2,
            x,
            (ex(1) / (ex(&root_lam) * ex(x).pow(2))).get()?,
            (ex(-1) / (ex(&root_lam) * r2)).get()?,
        )
    } else {
        return Ok(None);
    };
    let t: Basic = (ex(n) / d).get()?;
    Ok(Some(Map {
        kind: Kind::Jacobi,
        n: n.clone(),
        d: d.clone(),
        m,
        theta: function(Function::Asin, ex(&t)).get()?,
        u: ex(&t).pow(2).get()?,
        w_r: (ex(&t) * &y_r).get()?,
        kappa: factor_.clone(),
        odd: factor_,
        y_r,
        w,
        gamma: zero(),
    }))
}

/// The map of the line for a quartic without real roots, positive: the roots
/// of the two quadratic factors onto the imaginary axis (`_tangent_map`).
fn tangent_map(radicand: &Radicand, p: &Basic, x: &Basic, constants: &mut Constants) -> PolyResult<Option<Map>> {
    let [q1, q2] = radicand.pairs.as_slice() else {
        return Ok(None);
    };
    let (Some(c1), Some(c2)) = (coefficients(q1, x)?, coefficients(q2, x)?) else {
        return Ok(None);
    };
    let (b1, e1) = (get(&c1, 1), get(&c1, 0));
    let (b2, e2) = (get(&c2, 1), get(&c2, 0));
    let variables = || -> [Basic; 2] { [x.clone(), fresh("u", &[])] };
    let field: Box<dyn Fractions> = constants.field(&[p.clone(), q1.clone(), q2.clone()], &variables())?;
    let (n, d): (E, E) = if field.is_zero(&(ex(&b1) - &b2).get()?)? == Some(true) {
        (ex(x) + ex(&b1) / 2, ex(1))
    } else {
        // the degenerate members Q1 + mu Q2 of the pencil
        let a_mu: Basic = field.normal(&(ex(&b2).pow(2) - ex(4) * &e2).get()?)?;
        let b_mu: Basic = field.normal(&(ex(2) * &b1 * &b2 - ex(4) * &e1 - ex(4) * &e2).get()?)?;
        let c_mu: Basic = field.normal(&(ex(&b1).pow(2) - ex(4) * &e1).get()?)?;
        let discriminant: Basic = field.normal(&(ex(&b_mu).pow(2) - ex(4) * &a_mu * &c_mu).get()?)?;
        if constants.sign(&discriminant)? != Some(1) {
            return Ok(None);
        }
        let r: Basic = constants.radical(&discriminant, "M")?;
        let field: Box<dyn Fractions> =
            constants.field(&[p.clone(), q1.clone(), q2.clone(), r.clone()], &variables())?;
        let mut xis: Vec<Basic> = Vec::new();
        for root in [r.clone(), (-ex(&r)).get()?] {
            let mu: Basic = field.normal(&((-ex(&b_mu) + &root) / (ex(2) * &a_mu)).get()?)?;
            xis.push(field.normal(&(-(ex(&b1) + ex(&mu) * &b2) / (ex(2) * (ex(1) + &mu))).get()?)?);
        }
        let (n, d) = (ex(x) - &xis[0], ex(x) - &xis[1]);
        if constants.sign(&(ex(&xis[0]) - &xis[1]).get()?)? == Some(-1) {
            (-n, -d)
        } else {
            (n, d)
        }
    };
    let (mut n, d) = (expand(&n.get()?)?, expand(&d.get()?)?);
    let mut norms: Vec<Basic> = Vec::new();
    for q in [q1, q2] {
        for l in [&n, &d] {
            norms.push(norm_at_pair(l, q, x)?);
        }
    }
    let determinant: Basic = determinant_of(&n, &d, x)?;
    let mut exprs: Vec<Basic> = vec![
        p.clone(),
        q1.clone(),
        q2.clone(),
        n.clone(),
        d.clone(),
        determinant.clone(),
    ];
    exprs.extend(norms.iter().cloned());
    let field: Box<dyn Fractions> = constants.field(&exprs, &variables())?;
    let mut g1: Basic = field.normal(&(ex(&norms[0]) / &norms[1]).get()?)?;
    let mut g2: Basic = field.normal(&(ex(&norms[2]) / &norms[3]).get()?)?;
    if constants.sign(&g1)? != Some(1) || constants.sign(&g2)? != Some(1) {
        return Ok(None);
    }
    // (the factor whose roots go to +-I*gamma_1)
    let mut nearest: &Basic = q1;
    match constants.sign(&(ex(&g2) - &g1).get()?)? {
        None | Some(0) => return Ok(None),
        Some(order) if order < 0 => {
            std::mem::swap(&mut g1, &mut g2);
            nearest = q2;
        }
        Some(_) => {}
    }
    let m: Basic = field.normal(&(ex(1) - ex(&g1) / &g2).get()?)?;
    let mut determinant: Basic = field.normal(&determinant)?;
    let mut sigma: i64 = match constants.sign(&determinant)? {
        None | Some(0) => return Ok(None),
        Some(sigma) => sigma,
    };
    if sigma < 0 {
        // T increasing, and the amplitude with it
        n = expand(&(-ex(&n)).get()?)?;
        determinant = field.normal(&(-ex(&determinant)).get()?)?;
        sigma = 1;
    }
    // K = T'**2 P/((T**2 + g1)(T**2 + g2)) = det**2 P/((N**2 + g1 D**2)(N**2 + g2 D**2))
    let (n2, d2) = (ex(&n).pow(2).get()?, ex(&d).pow(2).get()?);
    let k: Option<Basic> = constant_ratio(
        &expand(&(ex(&determinant).pow(2) * p).get()?)?,
        &expand(&((ex(&n2) + ex(&g1) * &d2) * (ex(&n2) + ex(&g2) * &d2)).get()?)?,
        x,
        field.as_ref(),
    )?;
    let Some(k) = k else {
        return Ok(None);
    };
    if constants.sign(&k)? != Some(1) {
        return Ok(None);
    }
    let root_k: Basic = constants.radical(&k, "K")?;
    let gamma1: Basic = constants.radical(&g1, "G")?;
    let gamma2: Basic = constants.radical(&g2, "G")?;
    let t: Basic = (ex(&n) / &d).get()?;
    let theta: Basic = if !d.has(x) {
        // T = x - p has no pole: the arctangent is continuous
        function(Function::Atan, ex(&n) / (ex(&gamma1) * &d)).get()?
    } else {
        // N**2 + g1 D**2 vanishes at the roots of Q1: a constant times Q1
        let square: Basic = expand(&(ex(&n2) + ex(&g1) * &d2).get()?)?;
        let Some(scale) = constant_ratio(&square, nearest, x, field.as_ref())? else {
            return Ok(None);
        };
        if constants.sign(&scale)? != Some(1) {
            return Ok(None);
        }
        let root_scale: Basic = constants.radical(&scale, "S")?;
        let below: E = ex(&gamma1) * &d + ex(&root_scale) * sqrt(nearest);
        (ex(2) * function(Function::Atan, ex(&n) / below)).get()?
    };
    let y_r: Basic = (ex(sigma) * &determinant / (ex(&d).pow(2) * &root_k)).get()?;
    let t2: Basic = ex(&t).pow(2).get()?;
    let w_r: Basic = (ex(&g1) / &gamma2 * &t * &y_r / (ex(&t2) + &g1).pow(2)).get()?;
    let w: Vec<Basic> = vec![
        field.normal(&(ex(&g1) * &g2).get()?)?,
        field.normal(&(ex(&g1) + &g2).get()?)?,
        one(),
    ];
    Ok(Some(Map {
        kind: Kind::Tangent,
        n,
        d,
        m,
        theta,
        u: (ex(&t2) / (ex(&t2) + &g1)).get()?,
        w_r,
        kappa: (ex(sigma) / (ex(&gamma2) * &root_k)).get()?,
        odd: (ex(sigma) / &root_k).get()?,
        y_r,
        w,
        gamma: g1,
    }))
}

// ---------------------------------------------------------------------------
// Hermite reduction on y**2 = W(v)

/// A simple pole `p` with the coefficient `c` of `c/(v - p)`.
struct SimplePole {
    point: Basic,
    coefficient: Basic,
}

/// `Integral(Q(v)/(2*sqrt(W(v))), v) == algebraic*sqrt(W) +
/// sum(c*Integral(v**j/(2*sqrt(W)), v) for j, c in polynomial.items()) +
/// sum(c*Integral(1/((v - p)*2*sqrt(W)), v) for p, c in poles)`, the polynomial
/// of degree below `deg(W) - 1` and the poles simple and not at the roots of
/// `W` (`_Reduction`).
struct Reduction {
    algebraic: Basic,
    polynomial: Coefficients,
    poles: Vec<SimplePole>,
}

/// The coefficients of `W(v)` in the powers of `v - p` (`_taylor`).
fn taylor(w: &[Basic], p: &Basic, field: &dyn Fractions) -> PolyResult<Vec<Basic>> {
    let mut result: Vec<Basic> = Vec::new();
    for i in 0..w.len() {
        let mut total: E = ex(0);
        for (j, coefficient) in w.iter().enumerate().skip(i) {
            total = total + ex(binomial(j as i64, i as i64)) * coefficient * ex(p).pow((j - i) as i64);
        }
        result.push(field.normal(&total.get()?)?);
    }
    Ok(result)
}

/// (`_binomial`)
fn binomial(n: i64, k: i64) -> Basic {
    let mut result: Int = Int::ONE;
    for i in 0..k {
        result = result * Int::from(n - i) / Int::from(i + 1);
    }
    Basic::integer(result)
}

/// `polynomial[k] += c` in the field.
fn accumulate(polynomial: &mut Coefficients, k: i64, c: &Basic, field: &dyn Fractions) -> PolyResult<()> {
    let total: Basic = field.normal(&(ex(get(polynomial, k)) + c).get()?)?;
    polynomial.insert(k, total);
    Ok(())
}

/// `polynomial += c*(v - p)**e` (`_add_to`).
fn add_to(polynomial: &mut Coefficients, c: &Basic, p: &Basic, e: i64, field: &dyn Fractions) -> PolyResult<()> {
    for r in 0..=e {
        let term: Basic = field.normal(&(ex(c) * binomial(e, r) * (-ex(p)).pow(e - r)).get()?)?;
        accumulate(polynomial, r, &term, field)?;
    }
    Ok(())
}

/// The Hermite reduction of `Integral(Q(v)/(2*sqrt(W(v))), v)` for the
/// partial fractions of `Q`: with `2 sqrt(W) d(g sqrt(W))/dv = 2 g' W + g W'`,
/// `g = (v - p)**-j` lowers the order of a pole `p` (`sum_i (i - 2 j) W_i (v -
/// p)**(i - j - 1)` with `W_i` the coefficients of `W` at `p`: the lowest term
/// is `-2 j W_0 (v - p)**(-j - 1)` at an ordinary point, `(1 - 2 j) W_1 (v -
/// p)**-j` at a root of `W`), and `g = v**l` the degree of the polynomial part
/// (`sum_i (2 l + i) w_i v**(l + i - 1)`) (`_hermite`).
fn hermite(parts: &PartialFractions, w: &[Basic], v: &Basic, field: &dyn Fractions) -> PolyResult<Option<Reduction>> {
    let d: i64 = w.len() as i64 - 1;
    let mut polynomial: Coefficients = Coefficients::new();
    for (j, c) in &parts.polynomial {
        polynomial.insert(*j, field.normal(c)?);
    }
    let mut algebraic: Vec<Basic> = Vec::new();
    let mut simple: Vec<SimplePole> = Vec::new();
    for pole in &parts.poles {
        let p: Basic = field.normal(&(-ex(&pole.beta) / &pole.alpha).get()?)?;
        let mut laurent: BTreeMap<i64, Basic> = BTreeMap::new();
        for (k, c) in &pole.powers {
            laurent.insert(*k, field.normal(&(ex(c) / ex(&pole.alpha).pow(*k)).get()?)?);
        }
        let at_pole: Vec<Basic> = taylor(w, &p, field)?;
        let Some(branch) = field.is_zero(&at_pole[0])? else {
            return Ok(None);
        };
        let lowest: i64 = if branch { 1 } else { 2 };
        let highest: i64 = laurent.keys().next_back().copied().unwrap_or(0);
        for k in (lowest..=highest).rev() {
            crate::timeout::check()?;
            let c: Basic = laurent.remove(&k).unwrap_or_else(zero);
            if field.is_zero(&c)? != Some(false) {
                continue;
            }
            let (j, lead, start): (i64, E, i64) = if branch {
                (k, ex(1 - 2 * k) * &at_pole[1], 1)
            } else {
                (k - 1, ex(-2 * (k - 1)) * &at_pole[0], 0)
            };
            let g: Basic = field.normal(&(ex(c) / lead).get()?)?;
            algebraic.push((ex(&g) * (ex(v) - &p).pow(-j)).get()?);
            for i in start + 1..=d {
                let e: i64 = i - j - 1;
                let coefficient: Basic = field.normal(&(-ex(&g) * (i - 2 * j) * &at_pole[i as usize]).get()?)?;
                if field.is_zero(&coefficient)? != Some(false) {
                    continue;
                }
                if e < 0 {
                    accumulate(&mut laurent, -e, &coefficient, field)?;
                } else {
                    add_to(&mut polynomial, &coefficient, &p, e, field)?;
                }
            }
        }
        if !branch {
            if let Some(c) = laurent.get(&1) {
                if field.is_zero(c)? == Some(false) {
                    simple.push(SimplePole {
                        point: p,
                        coefficient: c.clone(),
                    });
                }
            }
        }
    }
    for n in (d - 1..=top(&polynomial)).rev() {
        crate::timeout::check()?;
        let c: Basic = polynomial.remove(&n).unwrap_or_else(zero);
        if field.is_zero(&c)? != Some(false) {
            continue;
        }
        let l: i64 = n - d + 1;
        let g: Basic = field.normal(&(ex(c) / (ex(2 * l + d) * &w[d as usize])).get()?)?;
        algebraic.push((ex(&g) * ex(v).pow(l)).get()?);
        for i in 0..d {
            let e: i64 = l + i - 1;
            let coefficient: Basic = field.normal(&(-ex(&g) * (2 * l + i) * &w[i as usize]).get()?)?;
            if e < 0 || field.is_zero(&coefficient)? != Some(false) {
                continue;
            }
            accumulate(&mut polynomial, e, &coefficient, field)?;
        }
    }
    let mut rest: Coefficients = Coefficients::new();
    for (j, c) in polynomial {
        if field.is_zero(&c)? == Some(false) {
            rest.insert(j, c);
        }
    }
    Ok(Some(Reduction {
        algebraic: add_all(&algebraic)?,
        polynomial: rest,
        poles: simple,
    }))
}

// ---------------------------------------------------------------------------
// The integrals left after the reduction

/// `a_0 F + a_1 (F - E)/m - sum(c/p Pi(1/p))` at the amplitude of the map
/// (`_legendre_terms`).
fn legendre_terms(
    reduction: &Reduction,
    mapping: &Map,
    root: &Basic,
    constants: &mut Constants,
    field: &dyn Fractions,
) -> OptR {
    let (m, theta) = (&mapping.m, &mapping.theta);
    let a0: Basic = get(&reduction.polynomial, 0);
    let a1: Basic = get(&reduction.polynomial, 1);
    if reduction.polynomial.keys().any(|j| *j > 1) {
        return Ok(None);
    }
    let mut terms: Vec<Basic> = Vec::new();
    let first: Basic = field.normal(&(ex(a0) + ex(&a1) / m).get()?)?;
    let second: Basic = field.normal(&(-ex(&a1) / m).get()?)?;
    if field.is_zero(&first)? == Some(false) {
        terms.push((ex(first) * elliptic_f(theta, m)).get()?);
    }
    if field.is_zero(&second)? == Some(false) {
        terms.push((ex(second) * elliptic_e(theta, m)).get()?);
    }
    for pole in &reduction.poles {
        let n: Basic = field.normal(&(ex(1) / &pole.point).get()?)?;
        let factor_: Basic = field.normal(&(-ex(&pole.coefficient) / &pole.point).get()?)?;
        terms.push((ex(factor_) * third_kind(&n, mapping, root, constants, field)).get()?);
    }
    add_all(&terms).map(Some)
}

/// `Pi(n; theta | m)`; for a real `n > 1` on the maps where `n sin(theta)**2 =
/// 1` may be a removable point of the integrand (where the logarithmic
/// singularity cancels with one of the elementary part), its real form
/// (DLMF 19.7.9 with `n` and `m/n` exchanged, the logarithm of a square):
///
/// ```text
/// Pi(n) = F - Pi(m/n) + log(rho**2)/(4 p),    p = sqrt((n - 1)(n - m)/n),
/// rho = ((1 - u)(1 - m u) + p**2 u + 2 p w)/((1 - n u)(1 - m u/n)),
/// ```
///
/// `u = sin(theta)**2`, `w = sin(theta) cos(theta) sqrt(1 - m u)`. Beyond its
/// pole `Pi` is continued with a constant imaginary part, which would jump at
/// such a point inside an interval (`_third_kind`).
fn third_kind(n: &Basic, mapping: &Map, root: &Basic, constants: &mut Constants, field: &dyn Fractions) -> R {
    let (m, theta) = (&mapping.m, &mapping.theta);
    if mapping.kind == Kind::Square || constants.sign(&(ex(n) - 1).get()?)? != Some(1) {
        return elliptic_pi(n, theta, m);
    }
    let square: Basic = field.normal(&((ex(n) - 1) * (ex(n) - m) / n).get()?)?;
    let p: Basic = constants.radical(&square, "p")?;
    let u: &Basic = &mapping.u;
    let denominator: Basic = ((ex(1) - ex(n) * u) * (ex(1) - ex(m) * u / n)).get()?;
    let few: bool = !constants.parameters.is_empty();
    let whole: Basic = (((ex(1) - u) * (ex(1) - ex(m) * u) + ex(&square) * u) / &denominator).get()?;
    let rational: Basic = tidy(&whole, few)?;
    let radical: Basic = tidy(&(ex(2) * &p * &mapping.w_r / &denominator).get()?, few)?;
    let rho2: Basic = (ex(rational) + ex(radical) * root).pow(2).get()?;
    let other: Basic = field.normal(&(ex(m) / n).get()?)?;
    (ex(elliptic_f(theta, m)) - elliptic_pi(&other, theta, m) + ex(log(&rho2)) / (ex(4) * &p)).get()
}

/// The integrals of `1/(2 sqrt(W))` and `1/((v - p) 2 sqrt(W))` for the
/// quadratic `W` of the odd part at `v = T(x)**2`, `sqrt(W(v)) = Y`
/// (Gradshteyn–Ryzhik 2.261, 2.266):
///
/// ```text
/// Integral(1/sqrt(W)) = log(2 sqrt(w_2) Y + W'(v))/sqrt(w_2)        (w_2 > 0)
///                     = -asin(W'(v)/sqrt(w_1**2 - 4 w_2 w_0))/sqrt(-w_2)    (w_2 < 0)
/// Integral(1/((v - p) sqrt(W))) = -log((2 W(p) + W'(p)(v - p) + 2 sqrt(W(p)) Y)/(v - p))/sqrt(W(p))
///                     = atan((2 W(p) + W'(p)(v - p))/(2 sqrt(-W(p)) Y))/sqrt(-W(p))   (W(p) < 0)
/// ```
///
/// The argument of the logarithm of a pole changes its sign where `v` passes
/// `p`; when `p` is in the range of `v` on the cell (`[0, 1]` for the cosine
/// map, `[0, oo)` for the tangent map) the logarithm is that of its square,
/// real on the whole cell (`_elementary_terms`).
fn elementary_terms(
    reduction: &Reduction,
    mapping: &Map,
    root: &Basic,
    constants: &Constants,
    field: &dyn Fractions,
) -> OptR {
    if reduction.polynomial.keys().any(|j| *j > 0) {
        return Ok(None);
    }
    let [w0, w1, w2] = mapping.w.as_slice() else {
        return Err(value_error("the odd part has no quadratic".to_string()));
    };
    let v: Basic = (ex(&mapping.n) / &mapping.d).pow(2).get()?;
    let y: Basic = (ex(&mapping.y_r) * root).get()?;
    let derivative: Basic = (ex(2) * w2 * &v + w1).get()?;
    let mut terms: Vec<Basic> = Vec::new();
    let a0: Basic = get(&reduction.polynomial, 0);
    if field.is_zero(&a0)? == Some(false) {
        match constants.sign(w2)? {
            None | Some(0) => return Ok(None),
            Some(sign) if sign > 0 => {
                let r: Basic = sqrt(w2).get()?;
                let argument: Basic = (ex(2) * &r * &y + &derivative).get()?;
                terms.push((ex(&a0) * log(&argument) / (ex(2) * &r)).get()?);
            }
            Some(_) => {
                let discriminant: Basic = field.normal(&(ex(w1).pow(2) - ex(4) * w2 * w0).get()?)?;
                let arcsine: E = function(Function::Asin, ex(&derivative) / sqrt(&discriminant));
                terms.push((-ex(&a0) * arcsine / (ex(2) * sqrt(-ex(w2)))).get()?);
            }
        }
    }
    for pole in &reduction.poles {
        let (p, c) = (&pole.point, &pole.coefficient);
        let w_p: Basic = field.normal(&(ex(w0) + ex(w1) * p + ex(w2) * ex(p).pow(2)).get()?)?;
        let dw_p: Basic = field.normal(&(ex(w1) + ex(2) * w2 * p).get()?)?;
        let shifted: Basic = (ex(&v) - p).get()?;
        let numerator: Basic = (ex(2) * &w_p + ex(&dw_p) * &shifted).get()?;
        if constants.sign(&w_p)?.is_some_and(|sign| sign < 0) {
            let r: Basic = sqrt(-ex(&w_p)).get()?;
            let arctangent: E = function(Function::Atan, ex(&numerator) / (ex(2) * &r * &y));
            terms.push((ex(c) * arctangent / (ex(2) * &r)).get()?);
            continue;
        }
        let r: Basic = sqrt(&w_p).get()?;
        let few: bool = !constants.parameters.is_empty();
        let argument: Basic = (ex(tidy(&(ex(&numerator) / &shifted).get()?, few)?)
            + ex(tidy(&(ex(2) * &r * &mapping.y_r / &shifted).get()?, few)?) * root)
            .get()?;
        let inside: bool = constants.sign(p)? == Some(1)
            && (mapping.kind == Kind::Tangent || constants.sign(&(ex(1) - p).get()?)? == Some(1));
        if inside {
            let square: Basic = ex(&argument).pow(2).get()?;
            terms.push((-ex(c) * log(&square) / (ex(4) * &r)).get()?);
        } else {
            terms.push((-ex(c) * log(&argument) / (ex(2) * &r)).get()?);
        }
    }
    add_all(&terms).map(Some)
}

// ---------------------------------------------------------------------------
// A cell

/// The poles of the rational function `R` in closed form (the roots of the
/// linear and quadratic factors of its denominator, the square root of a
/// discriminant with parameters a radical of the constants, times `I` when it
/// is negative); `None` when a factor is of a higher degree or the sign of
/// such a discriminant is not decided (`_poles`).
fn poles(r: &Basic, x: &Basic, constants: &mut Constants) -> PolyResult<Option<Vec<Basic>>> {
    let (_, denominator) = fraction(&cancel(r)?)?;
    if !denominator.has(x) {
        return Ok(Some(Vec::new()));
    }
    let Some((_, list)) = factor_list_(&denominator, x)? else {
        return Ok(None);
    };
    let mut result: Vec<Basic> = Vec::new();
    for (factor_, _) in &list {
        let Some(c) = coefficients(factor_, x)?.filter(|c| !c.is_empty()) else {
            return Ok(None);
        };
        match top(&c) {
            0 => {}
            1 => result.push(cancel(&(-ex(get(&c, 0)) / &c[&1]).get()?)?),
            2 => {
                let (a, b, e) = (get(&c, 2), get(&c, 1), get(&c, 0));
                let discriminant: Basic = cancel(&(ex(&b).pow(2) - ex(4) * &a * &e).get()?)?;
                let root: Basic = if discriminant.free_symbols().is_empty() {
                    sqrt(expand(&discriminant)?).get()?
                } else {
                    // (integration round 32, task EL: sqrt(-p) of the poles of
                    // 1/(x**2 + p) was a constant outside the field)
                    match constants.sign(&discriminant)? {
                        None | Some(0) => return Ok(None),
                        Some(sign) if sign > 0 => constants.radical(&discriminant, "R")?,
                        Some(_) => {
                            let opposite: Basic = cancel(&(-ex(&discriminant)).get()?)?;
                            (ex(Basic::imaginary_unit()) * constants.radical(&opposite, "R")).get()?
                        }
                    }
                };
                result.push(((-ex(&b) - &root) / (ex(2) * &a)).get()?);
                result.push(((-ex(&b) + &root) / (ex(2) * &a)).get()?);
            }
            _ => return Ok(None),
        }
    }
    Ok(Some(result))
}

/// The two parts of an antiderivative on a cell, `transcendental +
/// algebraic*root`.
struct CellAntiderivative {
    transcendental: Basic,
    algebraic: Basic,
}

/// An antiderivative of `R/root` on the cell, `root**2 == P`, as `(F, S)` for
/// `F + S*root` with `S` rational in `x` (with the dummies of the constants)
/// (`_cell_antiderivative`).
fn cell_antiderivative(
    r: &Basic,
    p: &Basic,
    root: &Basic,
    cell: &Cell,
    radicand: &Radicand,
    x: &Basic,
    constants: &mut Constants,
) -> PolyResult<Option<CellAntiderivative>> {
    let found: Option<Map> = match radicand.pairs.len() {
        2 => tangent_map(radicand, p, x, constants)?,
        0 => match jacobi_map(cell, radicand, p, x, constants)? {
            Some(mapping) => Some(mapping),
            None => square_map(cell, p, x, constants)?,
        },
        _ => cosine_map(cell, radicand, p, x, constants)?,
    };
    let Some(mapping) = found else {
        return Ok(None);
    };
    let Some(poles_) = poles(r, x, constants)? else {
        return Ok(None);
    };
    let (t, u) = (fresh("t", &[]), fresh("u", &[]));
    let (n, d) = (&mapping.n, &mapping.d);
    let big_x: Basic = inverse(n, d, x, &t)?;
    let g: Basic = cancel(&at(r, x, &big_x)?)?;
    let big_t: Basic = (ex(n) / d).get()?;
    let mut images: Vec<Basic> = Vec::new();
    for pole in &poles_ {
        images.push(cancel(&at(&big_t, x, pole)?)?);
    }
    let (d1, _) = linear(d, x)?;
    if d1 != zero() {
        let (n1, _) = linear(n, x)?;
        images.push(cancel(&(ex(n1) / &d1).get()?)?);
    }
    let m: &Basic = &mapping.m;
    let mut exprs: Vec<Basic> = vec![g.clone(), m.clone(), mapping.gamma.clone()];
    exprs.extend(images.iter().cloned());
    exprs.extend(mapping.w.iter().cloned());
    let field: Box<dyn Fractions> = constants.field(&exprs, &[t.clone(), u.clone()])?;
    let field: &dyn Fractions = field.as_ref();
    let inverse_m: Basic = field.normal(&(ex(1) / m).get()?)?;
    let even: Basic;
    let mut odd: Basic = zero();
    if mapping.kind == Kind::Square {
        even = at(&g, &t, &u)?;
        images.push(inverse_m);
        field.add_candidates(&images)?;
    } else {
        let Some(parts) = field.cosine_parts(&g, &t, &images)? else {
            return Ok(None);
        };
        let mirrored: Basic = (ex(1) - &u).get()?;
        even = match mapping.kind {
            Kind::Cosine => (ex(2) * &parts.even).get()?,
            Kind::Jacobi => (ex(2) * at(&parts.even, &u, &mirrored)).get()?,
            Kind::Tangent | Kind::Square => {
                let g1: &Basic = &mapping.gamma;
                let place: Basic = (ex(1) - ex(g1) * &u / (ex(1) - &u)).get()?;
                let candidates: Vec<Basic> = images
                    .iter()
                    .map(|tau| field.normal(&(ex(tau).pow(2) / (ex(tau).pow(2) + g1)).get()?))
                    .collect::<PolyResult<_>>()?;
                field.add_candidates(&candidates)?;
                (ex(2) * at(&parts.even, &u, &place)).get()?
            }
        };
        odd = (ex(2) * at(&parts.odd, &u, &mirrored)).get()?;
        let mut candidates: Vec<Basic> = images
            .iter()
            .map(|tau| field.normal(&ex(tau).pow(2).get()?))
            .collect::<PolyResult<_>>()?;
        candidates.push(inverse_m);
        field.add_candidates(&candidates)?;
    }
    let w_legendre: [Basic; 4] = [zero(), one(), field.normal(&(ex(-1) - m).get()?)?, m.clone()];
    let Some(found) = field.partial_fractions(&even)? else {
        return Ok(None);
    };
    let Some(reduced) = hermite(&found, &w_legendre, &u, field)? else {
        return Ok(None);
    };
    let Some(transcendental) = legendre_terms(&reduced, &mapping, root, constants, field)? else {
        return Ok(None);
    };
    let mut algebraic: Basic = (ex(&mapping.kappa) * at(&reduced.algebraic, &u, &mapping.u) * &mapping.w_r).get()?;
    let mut total: Basic = (ex(&mapping.kappa) * &transcendental).get()?;
    if odd != zero() {
        let found: Option<Rc<PartialFractions>> = field.partial_fractions(&odd)?;
        let Some(found) = found else {
            return Ok(None);
        };
        let Some(reduced_odd) = hermite(&found, &mapping.w, &u, field)? else {
            return Ok(None);
        };
        let v: Basic = ex(&big_t).pow(2).get()?;
        let Some(elementary) = elementary_terms(&reduced_odd, &mapping, root, constants, field)? else {
            return Ok(None);
        };
        algebraic = (ex(&algebraic) + ex(&mapping.odd) * at(&reduced_odd.algebraic, &u, &v) * &mapping.y_r).get()?;
        total = (ex(&total) + ex(&mapping.odd) * &elementary).get()?;
    }
    Ok(Some(CellAntiderivative {
        transcendental: total,
        algebraic,
    }))
}

// ---------------------------------------------------------------------------
// The checks

/// Real points inside the cell (the parameters at `values`) and complex
/// points next to them (`_points`).
fn points(cell: &Cell, values: &[(Basic, Basic)], constants: &Constants) -> PolyResult<Option<Vec<Basic>>> {
    let mut ends: Vec<Option<f64>> = Vec::new();
    for end in [&cell.a, &cell.b] {
        let Some(end) = end else {
            ends.push(None);
            continue;
        };
        let Some(z) = reliable_complex(&replaced(&constants.restore(end)?, values)?, 20, &[]) else {
            return Ok(None);
        };
        ends.push(Some(z.0));
    }
    let reals: Vec<f64> = match (ends[0], ends[1]) {
        (None, None) => vec![-2.3, 0.4, 3.1],
        (None, Some(b)) => vec![b - 0.3, b - 1.7, b - 5.2],
        (Some(a), None) => vec![a + 0.3, a + 1.7, a + 5.2],
        (Some(a), Some(b)) if cell.wraps => vec![a + 0.4, a + 3.3, b - 0.4, b - 3.3],
        (Some(a), Some(b)) => [0.21, 0.5, 0.83].iter().map(|f| a + (b - a) * f).collect(),
    };
    let mut points: Vec<Basic> = Vec::new();
    for value in reals {
        let exact: Rat = crate::simplify::nsimplify::f64_to_rat(value)?;
        points.push(Basic::from_rational(crate::simplify::nsimplify::limit_denominator(
            &exact,
            &Int::from(1000),
        )));
    }
    let i: Basic = Basic::atom(Head::ImaginaryUnit);
    let first: Basic = (ex(&points[0]) + ex(&i) / 7).get()?;
    let last: Basic = (ex(&points[points.len() - 1]) - ex(&i) / 5).get()?;
    points.extend([first, last]);
    Ok(Some(points))
}

/// Whether `F' == f` numerically at real points of the cell and `F' == g` at
/// complex points next to them (`g` is `f` for one square root; for several,
/// whose product is `sqrt(P)` times a sign on the cell only, `g` is that sign
/// times the form in `sqrt(P)`), for one sample of the parameters
/// (`_checked`).
fn checked(big_f: &Basic, f: &Basic, g: &Basic, x: &Basic, cell: &Cell, constants: &Constants) -> PolyResult<bool> {
    let Some(values) = constants.sample(&f.to_string())? else {
        return Ok(false);
    };
    let Some(points) = points(cell, &values, constants)? else {
        return Ok(false);
    };
    // (the parameters replaced before the derivative, whose size with them
    // took most of the time of a region: 1/((x**2 + p)*sqrt(x**3 + 1)))
    let derivative: Basic = crate::core::function::diff(&replaced(big_f, &values)?, &[(x.clone(), 1)])?;
    let (f_, g_) = (replaced(f, &values)?, replaced(g, &values)?);
    let mut tested: usize = 0;
    for point in points {
        let expected_of: &Basic = if point.is_rational_class() { &f_ } else { &g_ };
        let at: [(Basic, Basic); 1] = [(x.clone(), point)];
        let expected = reliable_complex(expected_of, DIGITS, &at);
        let got = reliable_complex(&derivative, DIGITS, &at);
        let (Some(expected), Some(got)) = (expected, got) else {
            continue;
        };
        if distance(got, expected) > TOLERANCE * size(expected).max(1.0) {
            return Ok(false);
        }
        tested += 1;
    }
    Ok(tested >= 3)
}

// ---------------------------------------------------------------------------
// The integrand on the cells

/// An antiderivative of `f`, rational in `x` and in the square root of a
/// squarefree cubic or quartic `P` (one root, or several roots of rational
/// functions whose product is such a root up to a sign), in Legendre's
/// elliptic integrals `elliptic_f`, `elliptic_e` and `elliptic_pi` of an
/// amplitude which is an algebraic function of `x`, with the elementary part
/// of Trager's algorithm; `None` when `f` is not of this kind, the roots of
/// `P` are not found in real radicals (an irreducible cubic other than `y**3 +
/// q`, a quartic whose resolvent cubic has no positive rational root, a cubic
/// or a non-biquadratic quartic with parameters), the order of the real roots
/// or a sign is not decided under the `assumptions`, `P` is negative on the
/// whole line, or a check fails.
///
/// The answer is an antiderivative on every interval of the real line where
/// `P > 0` (where the integrand is real for real coefficients) and on complex
/// neighbourhoods of these intervals; a `Piecewise` by interval when there are
/// several, the last with the condition `True`; the amplitude increases with
/// `x` on the interval but on the one through infinity of Jacobi's map. See
/// the module documentation and `docs/conventions.md` for the third kind
/// beyond its pole.
///
/// The parameters are taken for real ones: when the substitution depends on
/// their signs, the answer is a `Piecewise` by region of the parameters, the
/// cases of the points cut between the regions first (computed there), the
/// regions in increasing order, the last with the condition `True` (the
/// formula taken for complex values of the parameters, right near the real
/// values of its region). The conditions on `x` are defined at every real
/// value of the parameters (at those of the assumptions when there are some):
/// the radicands of the ends which may be negative outside their region are
/// written `Abs(N)`, an end `N/D` is compared as `D*x` with `N`
/// ([`real_condition`], [`restored_condition`]), so that a value can be put in
/// the answer. `None` when there are more than 16 regions and points, a point
/// cut is an algebraic number of degree three or more, or one region or case
/// has no answer (`elliptic_antiderivative`).
pub fn elliptic_antiderivative(f: &Basic, x: &Basic, assumptions: &[Basic]) -> OptR {
    Ok(attempt(budget(), || antiderivative(f, x, assumptions))?.flatten())
}

/// [`elliptic_antiderivative`] for a variable without assumptions (the cells
/// and their checks reach the negative values of a positive `x`; the answer
/// holds where the assumptions put it) (`_antiderivative`).
fn antiderivative(f: &Basic, x: &Basic, assumptions: &[Basic]) -> OptR {
    let plain: Basic = fresh("x", &[]);
    match plain_antiderivative(&at(f, x, &plain)?, &plain, assumptions)? {
        None => Ok(None),
        Some(found) => at(&found, &plain, x).map(Some),
    }
}

fn symbol_name(s: &Basic) -> String {
    match s.head() {
        Head::Symbol(data) | Head::Dummy(data, _) => data.name.clone(),
        _ => s.to_string(),
    }
}

/// An antiderivative on a cell with the condition of the cell, or the value of
/// a case with its condition.
#[derive(Debug, Clone)]
struct Piece {
    value: Basic,
    condition: Basic,
}

/// (`_plain_antiderivative`)
fn plain_antiderivative(f: &Basic, x: &Basic, assumptions: &[Basic]) -> OptR {
    let Some(parsed) = parse(f, x)? else {
        return Ok(None);
    };
    let mut parameters: Vec<Basic> = f.free_symbols().into_iter().filter(|s| s != x).collect();
    parameters.sort_by_key(symbol_name);
    if let [parameter] = parameters.as_slice() {
        if let Some(region) = assumed_region(parameter, assumptions, true)? {
            return by_regions(f, x, parameter, &region, &parsed, assumptions);
        }
    }
    if parameters.len() > 1 {
        return by_conditions(f, x, &parameters, assumptions, parsed);
    }
    let problem: Problem = Problem::new(f, x, parsed)?;
    let mut constants: Constants = Constants::new(parameters, assumptions, None, false)?;
    match region_answer(&problem, &mut constants)? {
        None => Ok(None),
        Some(answer) => assembled(Vec::new(), &[(true_(), answer)], x, assumptions).map(Some),
    }
}

/// [`elliptic_antiderivative`] with several real parameters: the regions are
/// the conjunctions of signs of the polynomials in the parameters which the
/// reduction needs and the assumptions do not decide ([`Split::Factor`]), each
/// kept when it is not empty (`conditions::satisfiable_region`); the zero set
/// of such a polynomial linear in a parameter with a numerical coefficient is
/// a case of its own, the problem with that parameter substituted (other zero
/// sets get no case, as in [`crate::special_values`]) (`_by_conditions`).
fn by_conditions(f: &Basic, x: &Basic, parameters: &[Basic], base: &[Basic], parsed: Integrand) -> OptR {
    use crate::integrals::conditions::satisfiable_region;
    if parameters
        .iter()
        .any(|s| !s.is_symbol() || is(s, Predicate::extended_real) == Some(false))
    {
        return Ok(None);
    }
    let problem: Problem = Problem::new(f, x, parsed)?;
    let mut pending: VecDeque<Vec<Basic>> = VecDeque::from([Vec::new()]);
    let mut answers: Vec<(Basic, Answer)> = Vec::new();
    let mut cases: Vec<Piece> = Vec::new();
    loop {
        if pending.is_empty() {
            break;
        }
        if answers.len() + pending.len() + cases.len() > MOST_REGIONS {
            return Ok(None);
        }
        let Some(conditions) = pending.pop_front() else {
            break;
        };
        let assumed: Vec<Basic> = base.iter().chain(&conditions).cloned().collect();
        let mut constants: Constants = Constants::new(parameters.to_vec(), &assumed, None, true)?;
        let answer: Option<Answer> = match region_answer(&problem, &mut constants) {
            Ok(answer) => answer,
            Err(error) => {
                let Some(Split::Factor(factor_)) = constants.split.take() else {
                    return Err(error);
                };
                let mut branches: Vec<Vec<Basic>> = Vec::new();
                for relation in [gt(&factor_, &zero())?, lt(&factor_, &zero())?] {
                    let mut branch: Vec<Basic> = conditions.clone();
                    branch.push(normalised(&relation, parameters)?);
                    let known: Vec<Basic> = base.iter().chain(&branch).cloned().collect();
                    match satisfiable_region(parameters, &known)? {
                        None => return Ok(None),
                        Some(true) => branches.push(branch),
                        Some(false) => {}
                    }
                }
                if branches.len() < 2 {
                    // (the conditions decide the sign which ask did not)
                    return Ok(None);
                }
                for branch in branches.into_iter().rev() {
                    pending.push_front(branch);
                }
                let Some(case) = on_zero_set(f, x, parameters, &factor_, base, &conditions)? else {
                    return Ok(None);
                };
                cases.extend(case);
                continue;
            }
        };
        let Some(answer) = answer else {
            return Ok(None);
        };
        answers.push((
            if conditions.is_empty() {
                true_()
            } else {
                and_(&conditions)
            },
            answer,
        ));
    }
    assembled(cases, &answers, x, base).map(Some)
}

/// The operator of a relation.
fn relation_of(condition: &Basic) -> Option<RelOp> {
    match condition.head() {
        Head::Relational(op) => Some(*op),
        _ => None,
    }
}

/// The coefficients of `g`, linear in `s` with a numerical coefficient of `s`
/// (`None` otherwise): that of `s`, not zero, and the rest.
fn linear_in(g: &Basic, s: &Basic) -> PolyResult<Option<(Basic, Basic)>> {
    let Some(c) = coefficients(g, s)? else {
        return Ok(None);
    };
    if top(&c) != 1 || !c[&1].is_rational_class() {
        return Ok(None);
    }
    Ok(Some((c[&1].clone(), get(&c, 0))))
}

/// `g > 0` or `g < 0` written `s > v` or `s < v` when `g` is linear in one
/// parameter `s` with a numerical coefficient and no other (the form of the
/// intervals of [`assumed_region`]) (`_normalised`).
fn normalised(relation: &Basic, parameters: &[Basic]) -> R {
    let Some(op) = relation_of(relation).filter(|op| matches!(op, RelOp::Gt | RelOp::Lt)) else {
        return Ok(relation.clone());
    };
    let g: Basic = (ex(&relation.args()[0]) - &relation.args()[1]).get()?;
    let symbols: BTreeSet<Basic> = g.free_symbols();
    if symbols.len() != 1 {
        return Ok(relation.clone());
    }
    let Some(s) = parameters.iter().find(|s| symbols.contains(s)) else {
        return Ok(relation.clone());
    };
    let Some((lead, rest)) = linear_in(&g, s)?.filter(|(_, rest)| rest.is_rational_class()) else {
        return Ok(relation.clone());
    };
    let value: Basic = (-ex(&rest) / &lead).get()?;
    let increasing_: bool = lead.as_rational().is_some_and(|r| *r > Rat::ZERO);
    if (op == RelOp::Gt) == increasing_ {
        gt(s, &value)
    } else {
        lt(s, &value)
    }
}

/// The case of the zero set of the polynomial `factor_` in the region of the
/// `conditions`: none when it is not of the form `s = v(other parameters)`
/// (linear in `s` with a numerical coefficient), when it is empty or the
/// problem is not defined there; `None` when the antiderivative there is not
/// found (`_on_zero_set`).
fn on_zero_set(
    f: &Basic,
    x: &Basic,
    parameters: &[Basic],
    factor_: &Basic,
    base: &[Basic],
    conditions: &[Basic],
) -> PolyResult<Option<Vec<Piece>>> {
    for s in parameters {
        let Some((lead, rest)) = linear_in(factor_, s)? else {
            continue;
        };
        let value: Basic = cancel(&(-ex(&rest) / &lead).get()?)?;
        let others: Vec<Basic> = parameters.iter().filter(|p| *p != s).cloned().collect();
        let mut assumed: Vec<Basic> = Vec::new();
        for statement in base.iter().chain(conditions) {
            let statement: Basic = at(statement, s, &value)?;
            if statement != true_() {
                assumed.push(normalised(&statement, &others)?);
            }
        }
        if assumed.iter().any(|statement| *statement == false_()) {
            return Ok(Some(Vec::new()));
        }
        match crate::integrals::conditions::satisfiable_region(&others, &assumed)? {
            None => return Ok(None),
            Some(false) => return Ok(Some(Vec::new())),
            Some(true) => {}
        }
        let g: Basic = at(f, s, &value)?;
        if !crate::special_values::defined_problem(&g, std::slice::from_ref(x)) {
            return Ok(Some(Vec::new()));
        }
        let mut computed: Option<Basic> = plain_antiderivative(&g, x, &assumed)?;
        if computed.is_none() {
            // (with the cases of the parameters left: 1/sqrt(x**2*(x - a)) at
            // b = 0 has its own at a = 0)
            computed = attempt(budget(), || {
                crate::integrals::indefinite::indefinite_integral(&g, x, &assumed, true)
            })?;
        }
        let Some(computed) = computed.filter(|e| !crate::integrals::definite::is_unevaluated(e)) else {
            return Ok(None);
        };
        let mut condition: Vec<Basic> = vec![eq(s, &value)?];
        condition.extend(conditions.iter().cloned());
        return Ok(Some(vec![Piece {
            value: computed,
            condition: and_(&condition),
        }]));
    }
    Ok(Some(Vec::new()))
}

/// Trager's reduction of the integrand: the integral of `A`, the elementary
/// part of `B*root` and `R` with the rest `R/root`.
#[derive(Debug, Clone)]
struct Reduced {
    rational: Basic,
    elementary: Basic,
    r: Basic,
}

/// The integrand split once for all the regions of the parameter, `f = A +
/// B*root`, and Trager's reduction of `B*root`, computed when it is first
/// needed (`_Problem`).
struct Problem {
    f: Basic,
    x: Basic,
    parsed: Integrand,
    /// the integrand is written in the one square root `sqrt(P)` (times a sign
    /// on each cell for several roots)
    root: Basic,
    algebraic: Basic,
    known: RefCell<Option<Option<Reduced>>>,
}

impl Problem {
    fn new(f: &Basic, x: &Basic, parsed: Integrand) -> PolyResult<Problem> {
        let root: Basic = if parsed.single {
            parsed.root.clone()
        } else {
            sqrt(&parsed.p).get()?
        };
        let algebraic: Basic = (ex(&parsed.b) * &root).get()?;
        Ok(Problem {
            f: f.clone(),
            x: x.clone(),
            parsed,
            root,
            algebraic,
            known: RefCell::new(None),
        })
    }

    /// The reduction; `None` when the rest is not of the form `R/root`
    /// (`reduced`).
    fn reduced(&self) -> PolyResult<Option<Reduced>> {
        let known: Option<Option<Reduced>> = self.known.borrow().clone();
        if let Some(known) = known {
            return Ok(known);
        }
        let found: Option<Reduced> = self.reduce()?;
        *self.known.borrow_mut() = Some(found.clone());
        Ok(found)
    }

    /// (`_reduce`)
    fn reduce(&self) -> PolyResult<Option<Reduced>> {
        let (parsed, x) = (&self.parsed, &self.x);
        let rational: Basic = if parsed.a != zero() {
            crate::integrals::trager::ratint_expr(&parsed.a, x)?
        } else {
            zero()
        };
        let mut elementary: Basic = zero();
        let mut rest: Basic = self.algebraic.clone();
        let reduced = attempt(quarter(), || {
            crate::integrals::trager::trager_reduce(&self.algebraic, x)
        })?
        .flatten();
        if let Some((found, remainder)) = reduced {
            let same_curve: bool = remainder == zero()
                || match parse(&remainder, x)? {
                    None => false,
                    Some(again) => again.a == zero() && expand(&(ex(&again.p) - &parsed.p).get()?)? == zero(),
                };
            if same_curve {
                (elementary, rest) = (found, remainder);
            }
        }
        let mut r: Basic = zero();
        if rest != zero() {
            let Some(again) = parse(&rest, x)? else {
                return Ok(None);
            };
            r = cancel(&(ex(&again.b) * &parsed.p).get()?)?;
        }
        Ok(Some(Reduced {
            rational,
            elementary,
            r,
        }))
    }
}

/// The antiderivative on a region of the parameters: `common` (the same on
/// every cell) plus the piece of the cell, `pieces` by cell with their
/// conditions (that of the last cell is not used: it is the rest of the line)
/// (`_Answer`).
#[derive(Debug, Clone)]
struct Answer {
    common: Basic,
    pieces: Vec<Piece>,
}

impl Answer {
    /// (`replaced`)
    fn replaced(&self, rule: &[(Basic, Basic)]) -> PolyResult<Answer> {
        let mut pieces: Vec<Piece> = Vec::new();
        for piece in &self.pieces {
            pieces.push(Piece {
                value: replaced(&piece.value, rule)?,
                condition: replaced(&piece.condition, rule)?,
            });
        }
        Ok(Answer {
            common: replaced(&self.common, rule)?,
            pieces,
        })
    }
}

/// The antiderivative on the cells of the region of `constants` (an error with
/// [`Constants::split`] set when a sign changes on it); `None` when the
/// integrand is not of this kind or a check fails (`_region_answer`).
fn region_answer(problem: &Problem, constants: &mut Constants) -> PolyResult<Option<Answer>> {
    let (parsed, x, root, algebraic) = (&problem.parsed, &problem.x, &problem.root, &problem.algebraic);
    let Some(radicand) = radicand(&parsed.p, x, constants)? else {
        return Ok(None);
    };
    let Some(cells) = cells(&radicand, constants)?.filter(|cells| !cells.is_empty()) else {
        return Ok(None);
    };
    let Some(reduced) = problem.reduced()? else {
        return Ok(None);
    };
    let elementary: &Basic = &reduced.elementary;
    let few: bool = !constants.parameters.is_empty();
    let integrand: Basic = (ex(&problem.f) - &parsed.a).get()?;
    let mut pieces: Vec<Piece> = Vec::new();
    for cell in cells {
        let mut piece: Basic = elementary.clone();
        if reduced.r != zero() {
            let found = cell_antiderivative(&reduced.r, &parsed.p, root, &cell, &radicand, x, constants)?;
            let Some(found) = found else {
                return Ok(None);
            };
            let factor_: Basic = simplified(&constants.restore(&found.algebraic)?, few)?;
            piece = (ex(&piece) + constants.restore(&found.transcendental) + ex(factor_) * root).get()?;
        }
        // several roots: their product is sqrt(P) times a sign which may change
        // at infinity (sqrt(x)*sqrt(x**3 + 1) on x > 0 and x < -1)
        let halves: Vec<Cell> = if !parsed.single && cell.wraps {
            let half_line = |a: Option<Basic>, b: Option<Basic>| -> Cell {
                Cell {
                    a,
                    b,
                    rest: Vec::new(),
                    wraps: false,
                }
            };
            vec![half_line(cell.a.clone(), None), half_line(None, cell.b.clone())]
        } else {
            Vec::new()
        };
        let mut parts: Vec<&Cell> = if halves.is_empty() {
            vec![&cell]
        } else {
            halves.iter().collect()
        };
        let mut signs: Vec<i64> = Vec::new();
        for part in &parts {
            let mut sign: i64 = 1;
            if !parsed.single {
                let Some(decided) = cell_sign(&parsed.root, root, part, x, constants)? else {
                    return Ok(None);
                };
                sign = decided;
            }
            signs.push(sign);
        }
        if parts.len() == 2 && signs[0] == signs[1] {
            // (the same sign on both sides of infinity: one piece)
            parts = vec![&cell];
            signs.truncate(1);
        }
        for (part, sign) in parts.into_iter().zip(signs) {
            let value: Basic = (ex(sign) * &piece).get()?;
            let form: Basic = (ex(sign) * algebraic).get()?;
            if !checked(&value, &integrand, &form, x, part, constants)? {
                return Ok(None);
            }
            pieces.push(Piece {
                value,
                condition: restored_condition(part, x, constants)?,
            });
        }
    }
    if !parsed.single {
        return Ok(Some(Answer {
            common: reduced.rational,
            pieces,
        }));
    }
    // the elementary part is the same on every cell
    for piece in &mut pieces {
        piece.value = (ex(&piece.value) - elementary).get()?;
    }
    Ok(Some(Answer {
        common: (ex(&reduced.rational) + elementary).get()?,
        pieces,
    }))
}

/// The `Piecewise` of the values at the isolated points of the parameter, then
/// of the regions by cell, the last region the rest (its last cell with the
/// condition `True`); the part common to every cell and region written once.
/// The ends of the cells are written by [`real_condition`]: real for every
/// real value of the parameters (`_assembled`).
fn assembled(cases: Vec<Piece>, regions: &[(Basic, Answer)], x: &Basic, statements: &[Basic]) -> R {
    let shared: Basic = match regions.first() {
        Some((_, first)) if cases.is_empty() && regions.iter().all(|(_, a)| a.common == first.common) => {
            first.common.clone()
        }
        _ => zero(),
    };
    let mut flat: Vec<(Basic, Basic)> = cases.into_iter().map(|case| (case.value, case.condition)).collect();
    for (i, (condition, answer)) in regions.iter().enumerate() {
        let last_region: bool = i + 1 == regions.len();
        for (j, piece) in answer.pieces.iter().enumerate() {
            let last_cell: bool = j + 1 == answer.pieces.len();
            let cell: Basic = real_condition(&piece.condition, x, statements)?;
            let value: Basic = (ex(&piece.value) + &answer.common - &shared).get()?;
            let holds: Basic = match (last_region, last_cell) {
                (true, true) => true_(),
                (true, false) => cell,
                (false, true) => condition.clone(),
                (false, false) => and_(&[condition.clone(), cell]),
            };
            flat.push((value, holds));
        }
    }
    if let [(value, _)] = flat.as_slice() {
        return (ex(&shared) + value).get();
    }
    (ex(&shared) + crate::functions::elementary::piecewise::piecewise(&flat)?).get()
}

/// The condition of a cell, `x` compared with ends which are real in the region
/// of the parameters, with every radicand `N` in the parameters whose
/// positivity the `statements` do not imply written `Abs(N)`: the same in the
/// region (where `N > 0`), and real outside it, so that the condition is
/// defined at every real value of the parameters. `x > -sqrt(-2*a -
/// 4*sqrt(a**2/4 - 1))/2` (a cell of `1/sqrt(x**4 + a*x**2 + 1)` for `a < -2`)
/// raised `NonRealComparison` when `a = 3` was put in the answer, by an
/// evaluation which builds every condition before it drops the pairs whose
/// region does not hold (`_real_condition`).
fn real_condition(condition: &Basic, x: &Basic, statements: &[Basic]) -> R {
    let arguments = || -> PolyResult<Vec<Basic>> {
        condition
            .args()
            .iter()
            .map(|arg| real_condition(arg, x, statements))
            .collect()
    };
    match condition.head() {
        Head::And => Ok(and_(&arguments()?)),
        Head::Or => Ok(or_(&arguments()?)),
        Head::Relational(op @ (RelOp::Gt | RelOp::Lt)) => {
            let lhs: Basic = real_form(&condition.args()[0], x, statements)?;
            let rhs: Basic = real_form(&condition.args()[1], x, statements)?;
            if *op == RelOp::Gt {
                gt(&lhs, &rhs)
            } else {
                lt(&lhs, &rhs)
            }
        }
        _ => Ok(condition.clone()),
    }
}

/// `e` with `Abs` around the radicands in the parameters (see
/// [`real_condition`]) (`_real_form`).
fn real_form(e: &Basic, x: &Basic, statements: &[Basic]) -> R {
    if e.free_symbols().iter().all(|s| s == x) {
        return Ok(e.clone());
    }
    if e.is_pow() {
        let base: Basic = real_form(&e.args()[0], x, statements)?;
        let exponent: &Basic = &e.args()[1];
        if exponent.is_rational_class() && !exponent.is_integer_value() && !base.has(x) {
            let positive: bool = !statements.is_empty()
                && crate::assumptions::ask::ask(&gt(&base, &zero())?, statements, None)? == Some(true);
            if !positive {
                return ex(crate::functions::elementary::complexes::abs_(&base)?)
                    .pow(exponent)
                    .get();
            }
        }
        return ex(&base).pow(exponent).get();
    }
    if !e.is_add() && !e.is_mul() {
        return Ok(e.clone());
    }
    let args: Vec<Basic> = e
        .args()
        .iter()
        .map(|arg| real_form(arg, x, statements))
        .collect::<PolyResult<_>>()?;
    if e.is_add() {
        add_all(&args)
    } else {
        crate::core::mul::mul(&args)
    }
}

/// The most regions and isolated points of a parameter (`_MOST_REGIONS`).
const MOST_REGIONS: usize = 16;

/// The answers on the regions of the parameter and the points cut between
/// them.
struct Regions {
    answers: Vec<(Region, Answer)>,
    points: Vec<Algebraic>,
}

/// [`elliptic_antiderivative`] with one real parameter on the interval
/// `region`, which is cut where a sign which the reduction needs changes: a
/// `Piecewise` by region of the parameter, with the values at the points cut
/// first (computed there). A cubic whose real root is the cube root of
/// `alpha*parameter + beta` is integrated in that cube root `rho` (`parameter =
/// (rho**3 - beta)/alpha`), cut at `rho = 0` (`_by_regions`).
fn by_regions(
    f: &Basic,
    x: &Basic,
    parameter: &Basic,
    region: &Region,
    parsed: &Integrand,
    statements: &[Basic],
) -> OptR {
    let found: Option<Regions> = match cube_root_substitution(&parsed.p, x, parameter)? {
        None => regions(f, x, parameter, region, &[])?,
        Some((alpha, beta)) => in_the_cube_root(f, x, parameter, region, &alpha, &beta)?,
    };
    let Some(Regions { answers, points }) = found else {
        return Ok(None);
    };
    let mut cases: Vec<Piece> = Vec::new();
    for point in &points {
        let Some(value) = algebraic_expression(point)? else {
            return Ok(None);
        };
        match at_point(f, x, parameter, &value)? {
            PointCase::NotFound => return Ok(None),
            PointCase::Undefined => {}
            PointCase::Value(computed) => cases.push(Piece {
                value: computed,
                condition: eq(parameter, &value)?,
            }),
        }
    }
    let mut conditioned: Vec<(Basic, Answer)> = Vec::new();
    for (Region { lower, upper }, answer) in answers {
        let mut condition: Basic = true_();
        for (end, above) in [(&lower, true), (&upper, false)] {
            let Some(end) = end else {
                continue;
            };
            let mut is_cut: bool = false;
            for point in &points {
                if end.equals(point)? {
                    is_cut = true;
                    break;
                }
            }
            if !is_cut {
                continue;
            }
            let Some(expressed) = algebraic_expression(end)? else {
                return Ok(None);
            };
            let relation: Basic = if above {
                gt(parameter, &expressed)?
            } else {
                lt(parameter, &expressed)?
            };
            condition = and_(&[condition, relation]);
        }
        conditioned.push((condition, answer));
    }
    assembled(cases, &conditioned, x, statements).map(Some)
}

/// The regions of [`by_regions`] in the real cube root `rho` of
/// `alpha*parameter + beta`, mapped back to the parameter.
fn in_the_cube_root(
    f: &Basic,
    x: &Basic,
    parameter: &Basic,
    region: &Region,
    alpha: &Basic,
    beta: &Basic,
) -> PolyResult<Option<Regions>> {
    let (Some(a), Some(b)) = (alpha.as_rational(), beta.as_rational()) else {
        return Ok(None);
    };
    if a.is_zero() {
        return Ok(None);
    }
    let upwards: bool = *a > Rat::ZERO;
    let (a, b): (Algebraic, Algebraic) = (Algebraic::from_rational(a), Algebraic::from_rational(b));
    let oriented = |first: Bound, second: Bound| -> Region {
        let (lower, upper) = if upwards { (first, second) } else { (second, first) };
        Region { lower, upper }
    };
    let rho: Basic = fresh("rho", &[]);
    let g: Basic = at(f, parameter, &((ex(&rho).pow(3) - beta) / alpha).get()?)?;
    let forth = |end: &Bound| -> PolyResult<Bound> {
        end.as_ref()
            .map(|end| real_cube(&end.mul(&a)?.add(&b)?))
            .transpose()
    };
    let back = |point: &Algebraic| -> PolyResult<Algebraic> { point.pow(3)?.sub(&b)?.div(&a) };
    let back_end = |end: &Bound| -> PolyResult<Bound> { end.as_ref().map(back).transpose() };
    let rho_region: Region = oriented(forth(&region.lower)?, forth(&region.upper)?);
    let found = regions(&g, x, &rho, &rho_region, &[Algebraic::from_rational(&Rat::ZERO)])?;
    let Some(found) = found else {
        return Ok(None);
    };
    let linear: Basic = (ex(alpha) * parameter + beta).get()?;
    let third: Basic = rational_number(1, 3);
    // (sorted by their lower ends, None first)
    let mut answers: Vec<(Region, Answer)> = Vec::new();
    for (Region { lower, upper }, answer) in found.answers {
        let positive: bool = match &lower {
            Some(lower) => lower.sign()? >= 0,
            None => false,
        };
        let value: Basic = if positive {
            ex(&linear).pow(&third).get()?
        } else {
            (-(-ex(&linear)).pow(&third)).get()?
        };
        let mapped: Region = oriented(back_end(&lower)?, back_end(&upper)?);
        let mut position: usize = answers.len();
        while position > 0 && starts_before(&mapped, &answers[position - 1].0)? {
            position -= 1;
        }
        answers.insert(position, (mapped, answer.replaced(&[(rho.clone(), value)])?));
    }
    let points: Vec<Algebraic> = found.points.iter().map(back).collect::<PolyResult<_>>()?;
    Ok(Some(Regions {
        answers,
        points: increasing(&points)?,
    }))
}

/// Whether the lower end of `a` is before that of `b` (`_RegionKey`).
fn starts_before(a: &Region, b: &Region) -> PolyResult<bool> {
    match (&a.lower, &b.lower) {
        (_, None) => Ok(false),
        (None, Some(_)) => Ok(true),
        (Some(a), Some(b)) => Ok(a.compare(b)? < 0),
    }
}

/// The antiderivatives on the regions into which `region` is cut, in increasing
/// order, and the points cut (`forced` ones among them); `None` when a region
/// has none, or there are more than [`MOST_REGIONS`] of them (`_regions`).
fn regions(
    f: &Basic,
    x: &Basic,
    parameter: &Basic,
    region: &Region,
    forced: &[Algebraic],
) -> PolyResult<Option<Regions>> {
    let Some(parsed) = parse(f, x)? else {
        return Ok(None);
    };
    let problem: Problem = Problem::new(f, x, parsed)?;
    let mut points: Vec<Algebraic> = inside(forced, region)?;
    let mut pending: VecDeque<Region> = region.cut(&points).into();
    let mut answers: Vec<(Region, Answer)> = Vec::new();
    loop {
        if !pending.is_empty() && answers.len() + pending.len() + points.len() > MOST_REGIONS {
            return Ok(None);
        }
        let Some(current) = pending.pop_front() else {
            break;
        };
        let mut constants: Constants = Constants::new(vec![parameter.clone()], &[], Some(current.clone()), true)?;
        match region_answer(&problem, &mut constants) {
            Ok(None) => return Ok(None),
            Ok(Some(answer)) => answers.push((current, answer)),
            Err(error) => {
                let Some(Split::Points(found)) = constants.split.take() else {
                    return Err(error);
                };
                let cuts: Vec<Algebraic> = inside(&found, &current)?;
                if cuts.is_empty() {
                    return Ok(None);
                }
                for part in current.cut(&cuts).into_iter().rev() {
                    pending.push_front(part);
                }
                points.extend(cuts);
            }
        }
    }
    Ok(Some(Regions {
        answers,
        points: increasing(&points)?,
    }))
}

/// The points inside the region.
fn inside(points: &[Algebraic], region: &Region) -> PolyResult<Vec<Algebraic>> {
    let mut found: Vec<Algebraic> = Vec::new();
    for point in points {
        if region.contains(point)? {
            found.push(point.clone());
        }
    }
    Ok(found)
}

/// The real cube root of the real number `v` (`_real_cube`).
fn real_cube(v: &Algebraic) -> PolyResult<Algebraic> {
    if v.is_zero() {
        return Ok(v.clone());
    }
    if v.sign()? > 0 {
        return v.nth_root(3);
    }
    Ok(v.neg().nth_root(3)?.neg())
}

/// The real algebraic number `v` as an expression: a rational number or a
/// quadratic irrationality; `None` for a higher degree
/// (`_algebraic_expression`).
fn algebraic_expression(v: &Algebraic) -> OptR {
    if v.is_rational() {
        return Ok(Some(Basic::from_rational(v.rational_value()?)));
    }
    let [a, b, c]: [Int; 3] = match <[Int; 3]>::try_from(v.minpoly()) {
        Ok(found) => found,
        Err(_) => return Ok(None),
    };
    let root: Basic = sqrt(Basic::integer(&b * &b - Int::from(4) * &a * &c)).get()?;
    let double: Int = Int::from(2) * &a;
    let centre: Rat = crate::numbers::rat_from_parts(-&b, double.clone());
    let minus_b: Basic = Basic::integer(-&b);
    let numerator: E = if v.compare(&Algebraic::from_rational(&centre))? > 0 {
        ex(minus_b) + root
    } else {
        ex(minus_b) - root
    };
    (numerator / Basic::integer(double)).get().map(Some)
}

/// `(alpha, beta)` when an irreducible cubic factor of `P` is `y**3 + q` after
/// the shift with `q = k*(alpha*parameter + beta)**e*g**3` (`k` rational, `e`
/// not a multiple of three, `g` a rational function of the parameter): its real
/// root is a rational function of the real cube root of `alpha*parameter +
/// beta`; `None` otherwise (`_cube_root_substitution`).
fn cube_root_substitution(p: &Basic, x: &Basic, parameter: &Basic) -> PolyResult<Option<(Basic, Basic)>> {
    let Some((_, list)) = factor_list_(p, x)? else {
        return Ok(None);
    };
    for (factor_, _) in &list {
        let Some(c) = coefficients(factor_, x)?.filter(|c| !c.is_empty() && top(c) == 3) else {
            continue;
        };
        let a: Vec<Basic> = (0..=3)
            .map(|j| cancel(&(ex(get(&c, j)) / &c[&3]).get()?))
            .collect::<PolyResult<_>>()?;
        if cancel(&(ex(&a[1]) - ex(&a[2]).pow(2) / 3).get()?)? != zero() {
            return Ok(None);
        }
        let q: Basic = cancel(&(ex(&a[0]) - ex(&a[2]) * &a[1] / 3 + ex(2) * ex(&a[2]).pow(3) / 27).get()?)?;
        if !q.has(parameter) || cube_root(&q)?.is_some() {
            continue;
        }
        let Some(factored) = attempt(budget(), || factor(&q))? else {
            return Ok(None);
        };
        let mut linear: Option<Basic> = None;
        for part in factors_of(&factored) {
            let (base, exponent): (Basic, Option<Int>) = if part.is_pow() {
                (part.args()[0].clone(), integer_exponent(&part))
            } else {
                (part.clone(), Some(Int::ONE))
            };
            if !base.has(parameter) {
                continue;
            }
            let Some(exponent) = exponent else {
                return Ok(None);
            };
            if crate::numbers::mod_floor(&exponent, &Int::from(3)) == Int::ZERO {
                continue;
            }
            if coefficients(&base, parameter)?.map_or(true, |c| top(&c) != 1) {
                return Ok(None);
            }
            if let Some(known) = &linear {
                if expand(&(ex(known) - &base).get()?)? != zero() {
                    return Ok(None);
                }
            }
            linear = Some(base);
        }
        let Some(linear) = linear else {
            return Ok(None);
        };
        return Ok(coefficients(&linear, parameter)?.map(|c| (c[&1].clone(), get(&c, 0))));
    }
    Ok(None)
}

/// What is known of the integral at an isolated value of the parameter
/// ([`at_point`]).
enum PointCase {
    /// no antiderivative was found
    NotFound,
    /// the integrand is not defined there: no case
    Undefined,
    /// the antiderivative there
    Value(Basic),
}

/// The integral at the value of the parameter: no case when the integrand is
/// not defined there (as for `special_values::with_special_values`), otherwise
/// its antiderivative there, in elliptic integrals when it still is one of
/// them, by [`crate::integrals::indefinite::indefinite_integral`] otherwise (a
/// radicand with a double root) (`_at_point`).
fn at_point(f: &Basic, x: &Basic, parameter: &Basic, value: &Basic) -> PolyResult<PointCase> {
    let g: Basic = at(f, parameter, value)?;
    if !crate::special_values::defined_problem(&g, std::slice::from_ref(x)) {
        return Ok(PointCase::Undefined);
    }
    if let Some(found) = plain_antiderivative(&g, x, &[])? {
        return Ok(PointCase::Value(found));
    }
    let computed: Option<Basic> = attempt(budget(), || {
        crate::integrals::indefinite::indefinite_integral(&g, x, &[], false)
    })?;
    Ok(
        match computed.filter(|e| !crate::integrals::definite::is_unevaluated(e)) {
            Some(computed) => PointCase::Value(computed),
            None => PointCase::NotFound,
        },
    )
}

/// A quarter of the time limit, for Trager's reduction: its search of the
/// logarithms on a curve of genus one can take minutes in vain (the answer is
/// then the elliptic form without its elementary part split off)
/// (`_quarter`).
fn quarter() -> Option<f64> {
    budget().map(|t| t / 4.0)
}

/// The rational function `e` of `x` with algebraic coefficients in lowest
/// terms (within [`short_budget`]) (`_simplified`).
fn simplified(e: &Basic, few: bool) -> R {
    use crate::polys::numberfieldpolys::Extension;
    let found: Option<Basic> = attempt(short_budget(few), || {
        crate::polys::polytools::cancel_ext(e, &[], &Extension::Automatic, false)
    })?;
    match found {
        Some(found) => Ok(found),
        None => tidy(e, few),
    }
}

/// A tenth of the time limit for the cosmetic cancellations, a hundredth with
/// parameters (`few`) (`_short_budget`).
fn short_budget(few: bool) -> Option<f64> {
    budget().map(|t| t / if few { 100.0 } else { 10.0 })
}

/// The rational function `e` cancelled, or as it is when that takes longer than
/// [`short_budget`], or with parameters (`few`: the multivariate gcds over the
/// Gaussian rationals took minutes for `1/((x**2 + p)*sqrt(x**3 + 1))`, for a
/// cosmetic change) (`_tidy`).
fn tidy(e: &Basic, few: bool) -> R {
    if few {
        return Ok(e.clone());
    }
    Ok(attempt(short_budget(few), || cancel(e))?.unwrap_or_else(|| e.clone()))
}

/// The condition of the cell on `x`, its ends restored; an end `N/D` with `D`
/// in the parameters is compared as `D*x` with `N` (the relation turned when `D
/// < 0` in the region), defined at the values of the parameters where `D`
/// vanishes (`x < 1/k` was `x < zoo` at `k = 0`, a cut point of `sqrt(1 -
/// k**2*x**2)/sqrt(1 - x**2)` whose case comes first, but whose other
/// conditions are built too when the value is put in) (`_restored_condition`).
fn restored_condition(cell: &Cell, x: &Basic, constants: &Constants) -> R {
    match (&cell.a, &cell.b) {
        (None, None) => Ok(true_()),
        (None, Some(b)) => end_relation(x, b, false, constants),
        (Some(a), None) => end_relation(x, a, true, constants),
        (Some(a), Some(b)) => {
            let ends: [Basic; 2] = [
                end_relation(x, a, true, constants)?,
                end_relation(x, b, false, constants)?,
            ];
            Ok(if cell.wraps { or_(&ends) } else { and_(&ends) })
        }
    }
}

/// `x > end` (`above`) or `x < end`, `end` a constant of `constants`, as in
/// [`restored_condition`] (`_end_relation`).
fn end_relation(x: &Basic, end: &Basic, above: bool, constants: &Constants) -> R {
    let compared = |left: &Basic, right: &Basic, above: bool| -> R {
        if above {
            gt(left, right)
        } else {
            lt(left, right)
        }
    };
    let plain: Basic = constants.restore(end)?;
    if constants.parameters.is_empty() {
        return compared(x, &plain, above);
    }
    let (numerator, denominator) = fraction(&cancel(end)?)?;
    if !constants.parameters.iter().any(|s| denominator.has(s))
        && !constants.squares.iter().any(|(symbol, _)| denominator.has(symbol))
    {
        return compared(x, &plain, above);
    }
    let sign: Option<i64> = match constants.sign(&denominator) {
        Ok(sign) => sign,
        // (Python's except (_Split, _SplitOn))
        Err(_) if constants.split.take().is_some() => None,
        Err(error) => return Err(error),
    };
    let Some(sign) = sign.filter(|sign| *sign != 0) else {
        return compared(x, &plain, above);
    };
    let left: Basic = (ex(constants.restore(&denominator)?) * x).get()?;
    let right: Basic = constants.restore(&numerator)?;
    compared(&left, &right, above == (sign == 1))
}

/// The constant sign of `product/root` on the cell (both square roots of
/// `P`) (`_cell_sign`).
fn cell_sign(product: &Basic, root: &Basic, cell: &Cell, x: &Basic, constants: &Constants) -> PolyResult<Option<i64>> {
    // (the radicands have constant signs on the cell, for every value of the
    // parameters in their region: the sign at one point is that of the whole
    // cell)
    let Some(values) = constants.sample(&product.to_string())? else {
        return Ok(None);
    };
    let Some(points) = points(cell, &values, constants)? else {
        return Ok(None);
    };
    let mut at: Vec<(Basic, Basic)> = vec![(x.clone(), points[1].clone())];
    at.extend(values);
    let (Some(z1), Some(z2)) = (
        reliable_complex(product, DIGITS, &at),
        reliable_complex(root, DIGITS, &at),
    ) else {
        return Ok(None);
    };
    let norm: f64 = z2.0 * z2.0 + z2.1 * z2.1;
    if size(z2) < 1e-20 {
        return Ok(None);
    }
    let ratio: (f64, f64) = ((z1.0 * z2.0 + z1.1 * z2.1) / norm, (z1.1 * z2.0 - z1.0 * z2.1) / norm);
    if distance(ratio, (1.0, 0.0)) < 1e-15 {
        return Ok(Some(1));
    }
    if distance(ratio, (-1.0, 0.0)) < 1e-15 {
        return Ok(Some(-1));
    }
    Ok(None)
}

/// The functions `T` of [`elliptic_by_parts`], whose derivatives are algebraic
/// (`_PARTS`).
const PARTS: [Function; 9] = [
    Function::Asin,
    Function::Acos,
    Function::Atan,
    Function::Acot,
    Function::Asinh,
    Function::Acosh,
    Function::Atanh,
    Function::Acoth,
    Function::Log,
];

/// Whether `e` is built from `x` and constants by sums, products and rational
/// powers (`_is_algebraic`).
fn is_algebraic(e: &Basic, x: &Basic) -> bool {
    if e == x || !e.has(x) {
        return true;
    }
    if e.is_add() || e.is_mul() {
        return e.args().iter().all(|arg| is_algebraic(arg, x));
    }
    e.is_pow() && e.args()[1].is_rational_class() && is_algebraic(&e.args()[0], x)
}

/// The antiderivative of `A(x)*T(u(x))` by parts, `T` an inverse trigonometric
/// or hyperbolic function or `log`, when `A` has an algebraic antiderivative `G`
/// and `G*T(u)'` an elliptic one `H` ([`elliptic_antiderivative`]): `G*T(u) -
/// H`. `None` otherwise.
///
/// `sqrt(x)*asin(x)` (integration round 32, task EL) is `2*x**(3/2)*asin(x)/3`
/// minus the integral of `2*x**(3/2)/(3*sqrt(1 - x**2))`, an elliptic one: the
/// answer is a `Piecewise` by the intervals of that integral, right on each of
/// them (`(0, 1)`, and `(-oo, -1)` where the integrand is real too), not on
/// `(-1, 0)` and `(1, oo)` where it is not real (the convention of
/// [`elliptic_antiderivative`]: right where the radicand of `H` is positive).
/// The derivative is checked at real points (`elliptic_by_parts`).
pub fn elliptic_by_parts(f: &Basic, x: &Basic, assumptions: &[Basic]) -> OptR {
    let candidates: Vec<Basic> = factors_of(f)
        .into_iter()
        .filter(|part| matches!(part.head(), Head::Function(t) if PARTS.contains(t)) && part.has(x))
        .collect();
    let [t] = candidates.as_slice() else {
        return Ok(None);
    };
    if !is_algebraic(&t.args()[0], x) {
        return Ok(None);
    }
    let a: Basic = cancel(&(ex(f) / t).get()?)?;
    if !is_algebraic(&a, x) {
        return Ok(None);
    }
    let g: Option<Basic> = attempt(budget(), || {
        crate::integrals::indefinite::indefinite_integral(&a, x, assumptions, true)
    })?;
    let g = g.filter(|g| !crate::integrals::definite::is_unevaluated(g) && is_algebraic(g, x));
    let Some(g) = g else {
        return Ok(None);
    };
    let diff = |e: &Basic| -> R { crate::core::function::diff(e, &[(x.clone(), 1)]) };
    let rest: Basic = (ex(&g) * diff(t)?).get()?;
    let Some(h) = elliptic_antiderivative(&rest, x, assumptions)? else {
        return Ok(None);
    };
    let big_f: Basic = (ex(&g) * t - &h).get()?;
    // the derivative checked at real points where the integrand is real (G
    // comes from another method)
    let derivative: Basic = diff(&big_f)?;
    let mut checked: bool = false;
    for k in (-40..=40).step_by(3) {
        let point: Basic = Basic::from_rational(crate::numbers::rat(k, 8) + crate::numbers::rat(1, 53));
        let at: [(Basic, Basic); 1] = [(x.clone(), point)];
        let Some(expected) = reliable_complex(f, 30, &at) else {
            continue;
        };
        if expected.1.abs() > 1e-20 * expected.0.abs().max(1.0) {
            continue;
        }
        match reliable_complex(&derivative, 30, &at) {
            Some(got) if distance(got, expected) <= 1e-12 * size(expected).max(1.0) => checked = true,
            _ => return Ok(None),
        }
    }
    Ok(checked.then_some(big_f))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_resolvent_cubic_of_a_quartic_has_its_rational_roots() {
        let whole = |n: i64| -> Rat { crate::numbers::rat(n, 1) };
        // 8 z**3 - 4 z**2 - 2 z + 1 = (2 z - 1)**2 (2 z + 1)
        let roots = positive_rational_roots(&[whole(-4), whole(-2), whole(1)], &whole(8));
        assert_eq!(roots, vec![crate::numbers::rat(1, 2)]);
        // no constant term: refused
        assert!(positive_rational_roots(&[whole(1), whole(0), whole(0)], &whole(1)).is_empty());
    }

    #[test]
    fn the_divisors_are_refused_beyond_the_bound() {
        let mut found: Vec<u64> = divisors(&Int::from(-12));
        found.sort_unstable();
        assert_eq!(found, vec![1, 2, 3, 4, 6, 12]);
        assert!(divisors(&Int::from(1_000_000_000_001i64)).is_empty());
    }

    #[test]
    fn an_integrand_with_a_part_of_the_roots_is_refused() {
        let x: Basic = crate::core::symbol::Symbol::new("x", &[]).0;
        let read = |text: &str| crate::core::parsing::parse(text, true).expect("an expression");
        let parsed = parse(&read("1/(sqrt(x)*sqrt(x**2 - 1))"), &x)
            .expect("no error")
            .expect("an integrand");
        assert!(!parsed.single);
        assert_eq!(parsed.p, read("x**3 - x"));
        assert!(parse(&read("sqrt(x) + sqrt(x**2 - 1)"), &x)
            .expect("no error")
            .is_none());
    }
}
