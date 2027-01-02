//! Port of `sympy_extras/integrals/risch/mixed_exponential.py`.
//!
//! Algebraic functions over a transcendental tower whose radicals mix `x`
//! with the top monomial `t` (an exponential, a logarithm or a tangent) in
//! more than one way: **several radicands** (`\sqrt{e^x + x}\sqrt{e^x -
//! x}`, `\sqrt{e^x + x} + (e^x - x)^{1/3}`, `\sqrt{x}\,\sqrt{x + e^x}`),
//! which no change of variable of `algebraic` removes and which
//! `radical_tower` (one radicand) does not take; and **exponentials of a
//! radical** whose radicand mixes `x` with an exponential `t`
//! (`e^{\sqrt{x + e^x}}`, `integrate_exponential_of_radical`, at the
//! end).
//!
//! **The field.** `K = k(t)` is the transcendental tower of
//! `risch.DifferentialExtension` (constant field `C`) and `L =
//! K(y_1, \ldots, y_r)` with `y_i^{N_i} = B_i \in K` the principal radicals
//! of the integrand (`y_i = B_i^{1/N_i}`; a power `B_i^{p/q}` is
//! `y_i^{pN_i/q}`). Over `\bar C K`, which contains the roots of unity, `L` is
//! a Kummer extension: for an exponent vector `a` (`0 \le a_i < N_i`) let
//! `z_a = \prod_i y_i^{a_i}`, `N'_a` the order of `a` in `G = \prod_i
//! \mathbb Z/N_i` and `R_a = z_a^{N'_a} = \prod_i B_i^{a_i N'_a/N_i} \in K`.
//! When no `z_a`, `a \ne 0`, lies in `\bar C K` (**the radicals are
//! independent**: `R_a` is no `N'_a`-th power in `\bar C K`, which the
//! multiplicities of its square-free factors in `t` and of its content in
//! the generators below `t` show), `[\bar C L : \bar C K] = |G|` and the
//! Galois group of `\bar C L/\bar C K` is the dual of `G` (Kummer theory):
//! `\sigma_\chi(y_i) = \chi_i y_i` for the `N_i`-th roots of unity `\chi_i`.
//! These automorphisms commute with `D` (`Dy_i = \frac{DB_i}{N_i B_i}y_i`),
//! and `L = \bigoplus_a K z_a`.
//!
//! **Components.** The integrand is `f = \sum_a g_a z_a` with `g_a \in K`
//! (computed by reducing modulo `y_i^{N_i} - B_i` one radical at a time, the
//! others as indeterminates). The projections `\pi_a = |G|^{-1}
//! \sum_\sigma \chi_a(\sigma)^{-1}\sigma` commute with `D` and send a
//! logarithmic derivative `c\,Dv/v` to a sum of logarithmic derivatives with
//! constant coefficients, so (Liouville's theorem; \[Risch\], \[Bronstein90\])
//! **`f` has an elementary integral over `\bar C L` if and only if every
//! `g_a z_a` has one**; and `g_a z_a` has one over `\bar C L` if and only if
//! it has one over `\bar C K(z_a)`: the trace from `L` to `K(z_a)` (a
//! subextension of an abelian, hence Galois, extension) maps `g_a z_a` to
//! `[L : K(z_a)]\,g_a z_a`, an elementary integral `v_0 + \sum c\log v` to
//! `\operatorname{Tr} v_0 + \sum c \log \operatorname{N} v`. So every component
//! is an integral over the field of **one** radical `z_a`, with `z_a^{N'_a}
//! = R_a` and `Dz_a = \frac{DR_a}{N'_a R_a} z_a`:
//!
//! * `a = 0`: `g_0 \in K`, the transcendental Risch algorithm;
//! * `R_a` involving `t`, its multiplicities in `t` prime to `N'_a`: the
//!   algorithm of `radical_tower` for the curve `z^{N'_a} = R_a` over
//!   `K` (Risch differential equation, residues at the normal places, units
//!   of the places above the special polynomials and infinity), the answer
//!   written with `z_a = \prod_i y_i^{a_i}` itself (it is rational in `z_a`
//!   with logarithms of such functions, and `z_a` satisfies the algebraic
//!   and differential relations the answer was computed with, so that
//!   `D` of the answer is the integrand wherever the radicals are
//!   analytic);
//! * `R_a` free of `t` and of every `B_i` with `a_i \ne 0` involving `t`
//!   (`\sqrt x` next to `\sqrt{x + e^x}`): the radicals of the field below `t`,
//!   `risch.risch_integrate_separate` on `g_a z_a` (the changes of
//!   variable of `algebraic`, or `algebraic_exponential`).
//!
//! A component proved nonelementary proves the whole integral nonelementary
//! (the projection above); the answer is then the elementary components and
//! a `risch.NonElementaryIntegral` of the others, as
//! `risch.risch_integrate_separate` returns it. When the radicals
//! are not independent, or a component is not decided (refused by the
//! algorithms above, or `R_a` involves `t` with a common multiplicity), the
//! integral is refused (`None`).
//!
//! **Exponentials of a radical.** Let `K = C(x)(t)`, `t = e^u` (`u \in
//! C(x)`), `L = K(y)`, `y^N = B` irreducible over `\bar C K` (the
//! multiplicities of `B` in `t` prime to `N`) and `\theta = e^v`, `v = r y^s`
//! (`r \in K`, `0 < s < N`). `v` has a pole at some place of `L` (otherwise
//! `y^s` would be algebraic over `C(x)`); at a normal place `Dv` then has a
//! pole of order at least `2`, above `t = 0` or `\infty` a pole while a
//! logarithmic derivative has none, so `m\,Dv` is no logarithmic derivative
//! of `\bar C L` and `\theta` is a monomial over `L` without new constants.
//! By Liouville's theorem in the form of \[Risch69\] (the exponential case,
//! valid over any differential field of characteristic `0`; Bronstein's
//! *IntegrateHyperexponentialPolynomial*, \[Bronstein\] section 5.9) the
//! integral of `\sum_m a_m \theta^m` (`a_m \in L`) is elementary if and
//! only if each `Db + m\,Dv\,b = a_m`, `m \ne 0`, has a solution `b \in L`
//! and `\int a_0` is elementary over `L`; the solutions give
//! `\sum_m b_m\theta^m`.
//!
//! The **Risch differential equation in `L`** is solved in the components
//! `b = \sum_i b_i y^i`, `b_i \in K`: `Db_i + \frac{i}{N}\frac{DB}{B} b_i +
//! \varphi\,B^{[j + s \ge N]} b_j = a_i` (`j = i - s \bmod N`, `m\,Dv =
//! \varphi y^s`). **Other radicals** `y_k = B_k^{1/N_k}` of the integrand,
//! outside the exponent (`\sqrt{x}\,e^{\sqrt{x + e^x}}`, batch 40, task
//! B40I), independent of `y` and of each other over `\bar C K`, make `L' =
//! L(y_2, \ldots)` a Kummer extension of `L`: its automorphisms over `L`
//! commute with `D` and with the product by `Dv`, so the coefficient of
//! `\theta^m z_j` (`z_j = \prod_k y_k^{j_k}`) has its own equation `D(b z_j)
//! + m\,Dv\,b z_j = a z_j`, that is the equation above with the twist
//! `Dz_j/z_j = \sum_k j_k DB_k/(N_k B_k) \in K` added to the diagonal; the
//! bounds below are those of `b z_j` (`\nu(z_j) = \sum_k j_k\nu(B_k)/N_k`
//! shifts `\nu(a)` and the orders of the `b_i`, and the ramification index
//! of `K(y, z_j)` is the least common multiple of those of `y` and `z_j`).
//! **Parameters** in `r`, `B`, `B_k` and the coefficients are constants of
//! `C`; the verdict is that of their generic values (as for `e^{a x^2}`), and
//! an elementary answer gets the cases of the zeros of the leading and
//! trailing coefficients in `t` of `B`, `r` and the `B_k`
//! (`algebraic.parameter_cases`: `a = 0` in `e^{a\sqrt{x + e^x}}/a`).
//! An exponential of a radical in a denominator (`\theta` not a Laurent
//! monomial), radicals of two radicands in the exponents and dependent
//! radicals are refused (`None`). At a place `p` of `K` the automorphisms `y
//! \mapsto \zeta y` permute the places above it, so a lower bound `\beta` of `\nu_P(b)` (in
//! the units of `p`) the same at all of them holds exactly when
//! `\nu_p(b_i) \ge \lceil \beta - i\,\nu_p(B)/N \rceil` for every `i`
//! (each `b_i y^i` is a projection of `b`). The bounds, with `\nu(a) =
//! \min_i(\nu_p(a_i) + i\nu_p(B)/N)` and `f = m\,Dv`:
//!
//! * normal `p` (`D` lowers the order of a pole by one): `\beta = \min(0,
//!   \nu(a) - \nu(f))` where `v` has a pole (then `f b` dominates), else
//!   `\min(0, \nu(a) + 1)` (then `Db` does); only the factors of the
//!   denominators of the data and of `B` can give `\beta < 0`;
//! * `t = 0` and `\infty` (`D` keeps the order of a pole): `\beta = \nu(a) -
//!   \nu(f)` where `v` has a pole; else `\min(0, \nu(a), -\mu/e)`, where
//!   `\mu > 0` is the one order at which the leading terms of `Db` and `f b`
//!   may cancel: `Dc/c = \pm\mu u'/e - m\,D\bar v` (`\bar v` the value of
//!   `v` there, `e` the ramification index) needs `e^{\pm\mu u/e - m\bar v}`
//!   algebraic over `C(x)`, so `\pm\mu u/e - m\bar v` constant, `\bar v =
//!   \zeta g` with `\bar v^{N'} = \lambda g^{N'}`, `g \in C(x)` and
//!   `\mu^{N'} = (\pm e m\,Dg/Du)^{N'}\lambda` a positive integer power.
//!
//! The `b_i` are then `t^{e_i}\tilde N_i/Q_i` with `\tilde N_i \in C(x)[t]` of
//! bounded degree, and their coefficients `c \in C(x)^n` solve the linear
//! system `\Phi c' + \Psi c = A` of the coefficients of the powers of `t`. A
//! row echelon form of `[\Phi | \Psi | A]` gives the linear equations
//! `\Psi_2 c = A_2` (their solutions `c = c_0 + Kz` substituted into the
//! other rows, with fewer unknowns) or, when one unknown and one equation are
//! left, a Risch differential equation over `C(x)`
//! (`ratsols.rational_solutions`). An inconsistent row or no rational
//! solution proves that there is no `b`; two or more coupled differential
//! equations, or a space too large for the elimination, are not decided
//! (`None`). Every solution is checked exactly.
//!
//! # References
//!
//! - \[Risch\] R. H. Risch, *The solution of the problem of integration in
//!   finite terms*, Bull. AMS 76 (1970), 605-608 (the decomposition of the
//!   integrand by the Galois action on the radicals).
//! - \[Bronstein90\] M. Bronstein, *Integration of elementary functions*, J.
//!   Symbolic Computation 9 (1990), 117-173.
//! - \[Risch69\] R. H. Risch, *The problem of integration in finite terms*,
//!   Trans. AMS 139 (1969), 167-189 (the exponential case of the main
//!   theorem).
//! - \[Bronstein\] M. Bronstein, *Symbolic Integration I*, 2nd edition,
//!   Springer, 2005, sections 5.9 and 6 (the hyperexponential case, the
//!   Risch differential equation).
//! - \[Stichtenoth\] H. Stichtenoth, *Algebraic Function Fields and Codes*,
//!   2nd edition, Springer, 2009, Proposition 3.7.3 and section 3.7 (Kummer
//!   extensions).

#![allow(non_snake_case, clippy::type_complexity)]

use std::collections::BTreeMap;

use super::algebraic::parameter_cases;
use super::polymatrix::FieldMatrix;
use super::radical_tower::{
    answer_expr, back, common_multiplicity, component, index_gcd, is_refusal, is_root, is_value_or_zero_division,
    leading, lower_generators, nth_root, power_part, rational_in, rf, small, Answer, Logarithms, NthRoot, Tower,
};
use super::ratsols::{rational_solutions, MAX_DEGREE};
use super::risch::{
    add, atoms, derivation_element, exp, frac_in, int, is_fn, mul, non_elementary_integral, pw,
    risch_integrate_separate, small_rational, unique_dummy, unsupported_constant, xrep, Case, DifferentialExtension,
};
use super::tower::{RationalFunction, TowerPoly};
use crate::core::basic::{Basic, Function, Head};
use crate::core::expr::{polynomial_like, PolynomialKind};
use crate::core::sorting::sort_key;
use crate::error::{PolyError, PolyResult};
use crate::numbers::{denom, lcm, numer, rat, rat_ceil, Int, Rat};

type R = PolyResult<Basic>;

/// `(ans, i)` of [`risch_integrate_separate`].
type Integral = (Basic, Basic);

/// An exponent vector of the radicals (`Exponents`).
type Exponents = Vec<usize>;

fn has(e: &RationalFunction, t: &Basic) -> bool {
    e.has(std::slice::from_ref(t))
}

fn is_nonelementary(i: &Basic) -> bool {
    matches!(i.head(), Head::NonElementaryIntegral)
}

/// The powers `(node, exponent)` with a fractional exponent of a base with `x`
/// (`_radical_nodes`).
fn radical_nodes(f: &Basic, x: &Basic) -> Vec<(Basic, Rat)> {
    atoms(f, &|e| is_root(e) && e.args()[0].has(x))
        .into_iter()
        .filter_map(|p| p.args()[1].as_rational().cloned().map(|q| (p, q)))
        .collect()
}

/// The least common denominator of the exponents.
fn index_of<'a>(exponents: impl Iterator<Item = &'a Rat>) -> Int {
    exponents.fold(Int::ONE, |index, q| lcm(&index, &denom(q)))
}

/// `Y**k` for the power `y**(k/N)` of `y == Y**N`.
fn power_of(y: &Basic, exponent: &Rat, index: &Int) -> R {
    pw(y, &Basic::integer(numer(exponent) * (index / denom(exponent))))
}

// ---------------------------------------------------------------------
// the components of the integrand

/// The integrand `sum_a components[a]*prod_i bases[i]**(a[i]/orders[i])` (`_Radicals`).
struct Radicals {
    bases: Vec<Basic>,
    orders: Vec<usize>,
    components: Vec<(Exponents, Basic)>,
}

/// The components of `f` in the products of powers of its radicals (two radicands at
/// least), `None` when a radical is inside a function or inside a radicand, or the
/// reduction fails (`_split`).
fn split(f: &Basic, x: &Basic) -> PolyResult<Option<Radicals>> {
    let nodes: Vec<(Basic, Rat)> = radical_nodes(f, x);
    let mut bases: Vec<Basic> = Vec::new();
    for (p, _) in &nodes {
        if !bases.contains(&p.args()[0]) {
            bases.push(p.args()[0].clone());
        }
    }
    if bases.len() < 2 || bases.iter().any(|b| !radical_nodes(b, x).is_empty()) {
        return Ok(None);
    }
    bases.sort_by_cached_key(sort_key);
    let indices: Vec<Int> = bases
        .iter()
        .map(|b| index_of(nodes.iter().filter(|(p, _)| p.args()[0] == *b).map(|(_, q)| q)))
        .collect();
    let orders: Vec<usize> = indices
        .iter()
        .map(|n| Ok(small(n)? as usize))
        .collect::<PolyResult<_>>()?;
    let ys: Vec<Basic> = bases.iter().map(|_| unique_dummy("y")).collect();
    let mut rule: Vec<(Basic, Basic)> = Vec::new();
    for (p, q) in &nodes {
        if let Some(i) = bases.iter().position(|b| *b == p.args()[0]) {
            rule.push((p.clone(), power_of(&ys[i], q, &indices[i])?));
        }
    }
    let h: Basic = xrep(f, &rule)?;
    if !ys.iter().all(|y| rational_in(&h, y)) || !radical_nodes(&h, x).is_empty() {
        return Ok(None);
    }
    let elements = || -> PolyResult<(RationalFunction, Vec<RationalFunction>)> {
        let r: RationalFunction = RationalFunction::from_expr(&h)?;
        Ok((
            r,
            bases
                .iter()
                .map(RationalFunction::from_expr)
                .collect::<PolyResult<_>>()?,
        ))
    };
    let (mut r, bs) = match elements() {
        Ok(found) => found,
        Err(e) if unsupported_constant(&e) || matches!(e, PolyError::ZeroDivision(_)) => return Ok(None),
        Err(e) => return Err(e),
    };
    if bs.iter().any(|b| b.has(&ys)) {
        return Ok(None);
    }
    // one radical at a time, the later ones as indeterminates: the denominator is inverted
    // modulo Y_i**N_i - B_i (its coefficients have denominators in the later radicals only)
    for ((y, n), b) in ys.iter().zip(&orders).zip(&bs) {
        crate::timeout::check()?;
        let Some(reduced) = reduced_modulo(&r, y, *n, b)? else {
            return Ok(None);
        };
        r = reduced.as_element()?;
    }
    let Some(parts) = expanded_in(r, &ys, &orders)? else {
        return Ok(None);
    };
    let components: Vec<(Exponents, Basic)> = parts
        .into_iter()
        .map(|(a, c)| Ok((a, c.as_expr()?)))
        .collect::<PolyResult<_>>()?;
    Ok(Some(Radicals {
        bases,
        orders,
        components,
    }))
}

/// The nonzero coefficients of `c` in the products of powers of the `ys`, by their exponents;
/// `None` when `c` is no polynomial of degree less than `orders[i]` in every `ys[i]` (the
/// last loop of `_split`, and the one over the other radicals of `_exponential_split`).
fn expanded_in(
    c: RationalFunction,
    ys: &[Basic],
    orders: &[usize],
) -> PolyResult<Option<Vec<(Exponents, RationalFunction)>>> {
    let mut parts: Vec<(Exponents, RationalFunction)> = vec![(Vec::new(), c)];
    for (y, n) in ys.iter().zip(orders) {
        let mut expanded: Vec<(Exponents, RationalFunction)> = Vec::new();
        for (key, c) in &parts {
            let Some(poly) = TowerPoly::from_element(c, y)?.filter(|p| p.degree(None) < *n as i64) else {
                return Ok(None);
            };
            for k in 0..*n {
                let coefficient: RationalFunction = poly.nth(k as i64);
                if !coefficient.is_zero() {
                    let mut longer: Exponents = key.clone();
                    longer.push(k);
                    expanded.push((longer, coefficient));
                }
            }
        }
        parts = expanded;
    }
    Ok(Some(parts))
}

/// `Y**N - B`.
fn modulus_of(y: &Basic, n: usize, b: &RationalFunction) -> PolyResult<TowerPoly> {
    TowerPoly::monomial(y, n, &rf(1)).sub(&TowerPoly::ground(b, y)?)
}

/// `R` (rational in `Y`) as a polynomial in `Y` modulo `Y**N - B`, `None` when it is not
/// rational in `Y` or its denominator has no inverse.
fn reduced_modulo(r: &RationalFunction, y: &Basic, n: usize, b: &RationalFunction) -> PolyResult<Option<TowerPoly>> {
    let p: Option<TowerPoly> = TowerPoly::from_element(&r.numerator()?, y)?;
    let q: Option<TowerPoly> = TowerPoly::from_element(&r.denominator()?, y)?;
    let (Some(p), Some(q)) = (p, q) else {
        return Ok(None);
    };
    let modulus: TowerPoly = modulus_of(y, n, b)?;
    let inverse: TowerPoly = match q.invert(&modulus) {
        Ok(inverse) => inverse,
        Err(e) if is_value_or_zero_division(&e) => return Ok(None),
        Err(e) => return Err(e),
    };
    Ok(Some(p.mul(&inverse)?.rem(&modulus)?))
}

// ---------------------------------------------------------------------
// the tower

/// The radicands `B` and the components `G` of the integrand (in the order of
/// [`Radicals::components`]) in a tower `DE` whose top generator one radicand at least
/// involves (`_Field`).
struct Field {
    de: DifferentialExtension,
    b: Vec<RationalFunction>,
    g: Vec<RationalFunction>,
}

/// The first tower of the components and the radicands, in the orders of `handle_first`
/// (as [`super::radical_tower`]); the caller of the generator in Python returns with the
/// first one (`_fields`).
fn field_of(
    radicals: &Radicals,
    x: &Basic,
    handle_first: &str,
    rewrite_complex: Option<bool>,
) -> PolyResult<Option<Field>> {
    let z: Vec<Basic> = radicals.components.iter().map(|_| unique_dummy("z")).collect();
    let w: Vec<Basic> = radicals.bases.iter().map(|_| unique_dummy("w")).collect();
    let mut terms: Vec<Basic> = Vec::new();
    for ((_, c), zj) in radicals.components.iter().zip(&z) {
        terms.push(mul(&[c.clone(), zj.clone()])?);
    }
    for (b, wj) in radicals.bases.iter().zip(&w) {
        terms.push(mul(&[b.clone(), wj.clone()])?);
    }
    let e: Basic = add(&terms)?;
    let placeholders: Vec<Basic> = z.iter().chain(&w).cloned().collect();
    let mut orders: Vec<&str> = vec![handle_first];
    orders.extend(["log", "exp"].into_iter().filter(|h| *h != handle_first));
    for order in orders {
        let de: DifferentialExtension = match DifferentialExtension::new(&e, x, order, true, rewrite_complex) {
            Ok(de) => de,
            Err(error) if unsupported_constant(&error) => continue,
            Err(error) => return Err(error),
        };
        if !matches!(de.case, Case::Exp | Case::Primitive | Case::Tan) {
            continue;
        }
        let element: RationalFunction = de.fa.as_element()?.div(&de.fd.as_element()?)?;
        let derivatives = |of: &[Basic]| -> PolyResult<Vec<RationalFunction>> {
            of.iter().map(|symbol| element.diff(symbol)).collect()
        };
        let (b, g) = (derivatives(&w)?, derivatives(&z)?);
        if b.iter().chain(&g).any(|c| c.has(&placeholders)) {
            continue;
        }
        if !b.iter().any(|c| has(c, &de.t)) {
            continue;
        }
        return Ok(Some(Field { de, b, g }));
    }
    Ok(None)
}

/// The order of `a` in the product of the groups `Z/N_i` (`_order`).
fn order_of(a: &[usize], orders: &[usize]) -> usize {
    let mut n: usize = 1;
    for (ai, order) in a.iter().zip(orders) {
        let m: usize = order / index_gcd(*ai, *order);
        n = n * m / index_gcd(n, m);
    }
    n
}

/// `z_a**N'` for `z_a = prod_i y_i**a_i`, `N'` the order of `a` (`_radicand`).
fn radicand(a: &[usize], orders: &[usize], bs: &[RationalFunction]) -> PolyResult<RationalFunction> {
    let n: usize = order_of(a, orders);
    let mut r: RationalFunction = rf(1);
    for ((ai, order), b) in a.iter().zip(orders).zip(bs) {
        if *ai > 0 {
            r = r.mul(&b.pow((ai * n / order) as i64)?)?;
        }
    }
    Ok(r)
}

/// Whether `R` (nonzero, in the tower) may be an `n`-th power in `Cbar*K`: `false` when the
/// multiplicity of a square-free factor of `R` in `t` is not divisible by `n`, or its
/// content is no `n`-th power in the field below `t` (a square-free factor in one of its
/// generators with such a multiplicity) (`_is_power`).
fn is_power(r: &RationalFunction, n: usize, de: &DifferentialExtension) -> PolyResult<bool> {
    let (bn, bd) = frac_in(r, &de.t, false)?;
    for part in [&bn, &bd] {
        let (_, factors) = part.sqf_list();
        if factors.iter().any(|(p, m)| p.degree(None) > 0 && m % n != 0) {
            return Ok(false);
        }
    }
    let content: RationalFunction = bn.LC().div(&bd.LC())?;
    Ok(!matches!(
        nth_root(&content, n, &lower_generators(de))?,
        NthRoot::NotAPower
    ))
}

/// Whether no product `z_a` (`a != 0`) of the radicals lies in `Cbar*K`: `R_a` is no
/// `N'_a`-th power (Kummer theory) (`_independent`).
fn independent(field: &Field, orders: &[usize]) -> PolyResult<bool> {
    let total: usize = orders.iter().product();
    for index in 1..total {
        crate::timeout::check()?;
        let mut a: Exponents = Vec::new();
        let mut rest: usize = index;
        for n in orders {
            a.push(rest % n);
            rest /= n;
        }
        if is_power(&radicand(&a, orders, &field.b)?, order_of(&a, orders), &field.de)? {
            return Ok(false);
        }
    }
    Ok(true)
}

/// `z_a` written with the principal radicals of the integrand (`_product`).
fn product(a: &[usize], radicals: &Radicals) -> R {
    let mut factors: Vec<Basic> = Vec::new();
    for ((ai, b), n) in a.iter().zip(&radicals.bases).zip(&radicals.orders) {
        if *ai > 0 {
            factors.push(pw(b, &small_rational(*ai as i64, *n as i64))?);
        }
    }
    mul(&factors)
}

/// `e` with the powers `S**(k/n)` replaced by `z**k` (`None` when `S` stays)
/// (`_substituted_root`).
fn substituted_root(e: &Basic, s: &Basic, n: usize, z: &Basic) -> PolyResult<Option<Basic>> {
    let mut rule: Vec<(Basic, Basic)> = Vec::new();
    for node in atoms(e, &|p| p.is_pow() && p.args()[0] == *s) {
        let Some(exponent) = node.args()[1].as_rational() else {
            continue;
        };
        let k: Rat = exponent * Rat::from(Int::from(n));
        if denom(&k) != Int::ONE {
            return Ok(None);
        }
        rule.push((node.clone(), pw(z, &Basic::integer(numer(&k)))?));
    }
    let found: Basic = xrep(e, &rule)?;
    Ok(if found.has(s) { None } else { Some(found) })
}

/// The integral of one component: `elementary` and, when the component is proved
/// nonelementary, `rest` (its integrand) (`_Part`).
struct Part {
    elementary: Basic,
    rest: Option<Basic>,
}

/// The options of [`risch_integrate_separate`] handed down.
#[derive(Clone, Copy)]
struct Options<'a> {
    handle_first: &'a str,
    rewrite_complex: Option<bool>,
    conds: &'a str,
}

impl Options<'_> {
    fn integrate(&self, f: &Basic, x: &Basic) -> PolyResult<Integral> {
        risch_integrate_separate(f, x, None, self.handle_first, self.rewrite_complex, self.conds)
    }
}

/// The integral of the component `G[index]*z_a` (`a != 0`) (`_radical_component`).
fn radical_component(field: &Field, index: usize, radicals: &Radicals, options: Options) -> PolyResult<Option<Part>> {
    let (de, t) = (&field.de, &field.de.t);
    let (a, g) = &radicals.components[index];
    let orders: &[usize] = &radicals.orders;
    let n: usize = order_of(a, orders);
    let r: RationalFunction = radicand(a, orders, &field.b)?;
    let z: Basic = product(a, radicals)?;
    if !has(&r, t) {
        if a.iter().zip(&field.b).any(|(ai, b)| *ai > 0 && has(b, t)) {
            return Ok(None);
        }
        // radicals of the field below t: the changes of variable of algebraic (no radicand
        // of this integrand involves t)
        let (elementary, i) = options.integrate(&mul(&[g.clone(), z])?, &de.x)?;
        let rest: Option<Basic> = is_nonelementary(&i).then(|| i.args()[0].clone());
        return Ok(Some(Part { elementary, rest }));
    }
    if common_multiplicity(&r, t, n)? != 1 {
        return Ok(None);
    }
    let (bn, bd) = frac_in(&r, t, false)?;
    let ft: TowerPoly = bn.mul(&bd.pow(n - 1))?;
    let mut components: Vec<RationalFunction> = vec![rf(0); n];
    components[1] = field.g[index].div(&bd.as_element()?)?;
    let mut tower: Tower = Tower {
        de: de.clone(),
        n,
        ft,
        bd,
        g: components,
    };
    let answer = match component(&mut tower, 1)? {
        None => return Ok(None),
        Some(Answer::Nonelementary) => {
            return Ok(Some(Part {
                elementary: Basic::zero(),
                rest: Some(mul(&[g.clone(), z])?),
            }))
        }
        Some(Answer::Elementary(answer)) => answer,
    };
    let s: Basic = unique_dummy("S");
    let mut logarithms: Logarithms = Logarithms::new();
    let mut terms: Vec<Basic> = vec![answer_expr(&answer, &tower, 1, &s, &mut logarithms)?];
    terms.extend(logarithms.terms(de)?);
    let found: Option<Basic> = substituted_root(&add(&terms)?, &s, n, &z)?;
    Ok(found.map(|elementary| Part { elementary, rest: None }))
}

/// The leading (and, for an exponential, trailing) coefficients in `t` of the radicands,
/// whose zeros change the structure of the radicals ([`parameter_cases`])
/// (`_parts_of_parameters`).
fn parts_of_parameters(field: &Field) -> PolyResult<Vec<Basic>> {
    let de: &DifferentialExtension = &field.de;
    let mut parts: Vec<Basic> = Vec::new();
    for b in field.b.iter().filter(|b| has(b, &de.t)) {
        let (bn, bd) = frac_in(b, &de.t, false)?;
        for p in [bn, bd] {
            parts.push(back(&p.LC(), de)?);
            if de.case == Case::Exp {
                parts.push(back(&leading(&p, false).1, de)?);
            }
        }
    }
    Ok(parts)
}

/// The integral of `f`, rational in `x`, the transcendental functions of the Risch
/// algorithm and the radicals of two or more radicands, one of which at least involves the
/// top generator of the tower, as [`risch_integrate_separate`] returns it: `(ans, i)` with
/// `ans` elementary and `i` a `NonElementaryIntegral` (proved: the components of the
/// integrand in the products of the radicals without an elementary integral) or `0`; `None`
/// when the integrand is not of this kind, the radicals are not independent or a component
/// is not decided (see the module documentation).
///
/// `sqrt(exp(x) + x) + sqrt(exp(x) - x)` gives `(0, Integral(sqrt(-x + exp(x)) + sqrt(x +
/// exp(x)), x))` (`integrate_mixed_radicals`).
pub fn integrate_mixed_radicals(
    f: &Basic,
    x: &Basic,
    handle_first: &str,
    rewrite_complex: Option<bool>,
    conds: &str,
) -> PolyResult<Option<Integral>> {
    if polynomial_like(f, std::slice::from_ref(x), PolynomialKind::Algebraic) == Some(true) {
        return Ok(None);
    }
    let Some(radicals) = split(f, x)? else {
        return Ok(None);
    };
    let options: Options = Options {
        handle_first,
        rewrite_complex,
        conds,
    };
    match integrate(f, x, &radicals, options) {
        Err(e) if is_refusal(&e) => Ok(None),
        found => found,
    }
}

/// `_integrate`.
fn integrate(f: &Basic, x: &Basic, radicals: &Radicals, options: Options) -> PolyResult<Option<Integral>> {
    let Some(field) = field_of(radicals, x, options.handle_first, options.rewrite_complex)? else {
        return Ok(None);
    };
    if !independent(&field, &radicals.orders)? {
        // the decomposition into components is not unique: no verdict
        return Ok(None);
    }
    let mut elementary: Vec<Basic> = Vec::new();
    let mut rest: Vec<Basic> = Vec::new();
    for (index, (a, g)) in radicals.components.iter().enumerate() {
        crate::timeout::check()?;
        if field.g[index].is_zero() {
            continue;
        }
        if a.iter().all(|ai| *ai == 0) {
            let (ans, i) = options.integrate(g, x)?;
            elementary.push(ans);
            if is_nonelementary(&i) {
                rest.push(i.args()[0].clone());
            }
            continue;
        }
        let Some(part) = radical_component(&field, index, radicals, options)? else {
            return Ok(None);
        };
        elementary.push(part.elementary);
        rest.extend(part.rest);
    }
    let result: Basic = add(&elementary)?;
    if rest.is_empty() {
        let parts: Vec<Basic> = parts_of_parameters(&field)?;
        let cases: Basic = parameter_cases(
            f,
            x,
            &result,
            &parts,
            options.handle_first,
            options.rewrite_complex,
            options.conds,
        )?;
        return Ok(Some((cases, Basic::zero())));
    }
    assembled(f, x, result, &rest).map(Some)
}

/// The answer with the elementary part `result` and the integrands `rest` proved
/// nonelementary (none: `0`).
fn assembled(f: &Basic, x: &Basic, result: Basic, rest: &[Basic]) -> PolyResult<Integral> {
    if rest.is_empty() {
        return Ok((result, Basic::zero()));
    }
    let left: Basic = if result == Basic::zero() { f.clone() } else { add(rest)? };
    Ok((result, non_elementary_integral(&left, x)?))
}

/// An elementary antiderivative of `f` by [`integrate_mixed_radicals`] or
/// [`integrate_exponential_of_radical`], `None` when there is none or it is not decided (a
/// method for [`crate::integrals::indefinite::indefinite_integral`]): `x*exp(sqrt(x +
/// exp(x)))` for its derivative (`mixed_exponential_antiderivative`).
pub fn mixed_exponential_antiderivative(f: &Basic, x: &Basic) -> PolyResult<Option<Basic>> {
    let mut found: Option<Integral> = integrate_mixed_radicals(f, x, "log", None, "piecewise")?;
    if found.is_none() {
        found = integrate_exponential_of_radical(f, x)?;
    }
    Ok(found
        .filter(|(_, rest)| *rest == Basic::zero())
        .map(|(elementary, _)| elementary))
}

// ---------------------------------------------------------------------
// exponentials of a radical: the Risch differential equation in L = K(y)

/// The integrand `sum terms[(m, i, j)]*theta**m*y**i*z_j` with `y = base**(1/N)`, `theta =
/// exp(r*y**s)` and `z_j = prod_k others[k]**(j[k]/orders[k])`, the radicals of the integrand
/// which are not in the exponent (none: `j` is empty) (`_ExponentialSplit`).
struct ExponentialSplit {
    base: Basic,
    n: usize,
    s: usize,
    r: Basic,
    others: Vec<Basic>,
    orders: Vec<usize>,
    terms: Vec<((i64, usize, Exponents), Basic)>,
}

/// A radicand with the common denominator of the exponents of its powers and the symbol of
/// its principal radical.
struct Radical {
    base: Basic,
    index: Int,
    symbol: Basic,
}

impl Radical {
    /// The radical of `base` in the powers `nodes` (`_order_of`).
    fn new(base: Basic, nodes: &[(Basic, Rat)], name: &str) -> Radical {
        let index: Int = index_of(nodes.iter().filter(|(p, _)| p.args()[0] == base).map(|(_, q)| q));
        Radical {
            base,
            index,
            symbol: unique_dummy(name),
        }
    }
}

/// `f` as a Laurent polynomial in one exponential `theta = exp(r*y**s)` of a radical `y`
/// with coefficients in `K(y, y_2, ..., y_k)`, the other radicals `y_k` of the integrand
/// outside the exponent; `None` when the exponentials have radicals of several radicands, no
/// exponential of a radical is there, the exponentials of the radical are not rational
/// multiples of one `r*y**s` (up to terms without the radical), or `theta` is in a
/// denominator (`_exponential_split`).
fn exponential_split(f: &Basic, x: &Basic) -> PolyResult<Option<ExponentialSplit>> {
    let nodes: Vec<(Basic, Rat)> = radical_nodes(f, x);
    let mut exponentials: Vec<Basic> = atoms(f, &|e| {
        is_fn(e, &[Function::Exp]) && !radical_nodes(&e.args()[0], x).is_empty()
    });
    exponentials.sort_by_cached_key(sort_key);
    let mut inner = exponentials
        .iter()
        .flat_map(|e| radical_nodes(&e.args()[0], x))
        .map(|(p, _)| p.args()[0].clone());
    let Some(base) = inner.next() else {
        return Ok(None);
    };
    if inner.any(|b| b != base) {
        return Ok(None);
    }
    let mut others: Vec<Basic> = Vec::new();
    for (p, _) in &nodes {
        let b: &Basic = &p.args()[0];
        if *b != base && !others.contains(b) {
            others.push(b.clone());
        }
    }
    others.sort_by_cached_key(sort_key);
    if !radical_nodes(&base, x).is_empty() || others.iter().any(|b| !radical_nodes(b, x).is_empty()) {
        return Ok(None);
    }
    let main: Radical = Radical::new(base, &nodes, "y");
    let others: Vec<Radical> = others.into_iter().map(|b| Radical::new(b, &nodes, "w")).collect();
    let mut rule: Vec<(Basic, Basic)> = Vec::new();
    for (p, q) in &nodes {
        if let Some(radical) = [&main].into_iter().chain(&others).find(|a| a.base == p.args()[0]) {
            rule.push((p.clone(), power_of(&radical.symbol, q, &radical.index)?));
        }
    }
    match split_exponentials(f, x, main, others, rule, &exponentials) {
        Err(e) if unsupported_constant(&e) || matches!(e, PolyError::ZeroDivision(_)) => Ok(None),
        found => found,
    }
}

/// [`exponential_split`] for the `exponentials` of the radical `Y` of `main`, `Y**N ==
/// base`, and the radicals `others` outside them (the body of its `try`).
fn split_exponentials(
    f: &Basic,
    x: &Basic,
    main: Radical,
    others: Vec<Radical>,
    mut rule: Vec<(Basic, Basic)>,
    exponentials: &[Basic],
) -> PolyResult<Option<ExponentialSplit>> {
    let (n, y): (usize, &Basic) = (small(&main.index)? as usize, &main.symbol);
    let orders: Vec<usize> = others
        .iter()
        .map(|a| Ok(small(&a.index)? as usize))
        .collect::<PolyResult<_>>()?;
    let ws: Vec<Basic> = others.iter().map(|a| a.symbol.clone()).collect();
    let b: RationalFunction = RationalFunction::from_expr(&main.base)?;
    let bs: Vec<RationalFunction> = others
        .iter()
        .map(|a| RationalFunction::from_expr(&a.base))
        .collect::<PolyResult<_>>()?;
    // the power s of Y and the coefficient of Y**s in the first exponent
    let mut reference: Option<(usize, RationalFunction)> = None;
    let mut parts: Vec<(Basic, RationalFunction, Rat)> = Vec::new();
    for e in exponentials {
        let w: Basic = xrep(&e.args()[0], &rule)?;
        if !rational_in(&w, y) || ws.iter().any(|wk| w.has(wk)) {
            return Ok(None);
        }
        // (the components of the exponent in the powers of Y: _components)
        let Some(found) = reduced_modulo(&RationalFunction::from_expr(&w)?, y, n, &b)? else {
            return Ok(None);
        };
        let nonzero: Vec<usize> = (1..n).filter(|i| !found.nth(*i as i64).is_zero()).collect();
        let [power] = nonzero[..] else {
            return Ok(None);
        };
        let coefficient: RationalFunction = found.nth(power as i64);
        let (s, first) = reference.get_or_insert_with(|| (power, coefficient.clone()));
        if power != *s {
            return Ok(None);
        }
        let Some(ratio) = coefficient.div(first)?.as_fraction() else {
            return Ok(None);
        };
        parts.push((e.clone(), found.nth(0), ratio));
    }
    let Some((s, reference)) = reference else {
        return Ok(None);
    };
    let denominator: Int = index_of(parts.iter().map(|(_, _, ratio)| ratio));
    let theta: Basic = unique_dummy("theta");
    for (e, w0, ratio) in &parts {
        let power: Basic = power_of(&theta, ratio, &denominator)?;
        rule.push((e.clone(), mul(&[exp(&w0.as_expr()?)?, power])?));
    }
    let h: Basic = xrep(f, &rule)?;
    if !rational_in(&h, y)
        || !rational_in(&h, &theta)
        || !ws.iter().all(|wk| rational_in(&h, wk))
        || !radical_nodes(&h, x).is_empty()
    {
        return Ok(None);
    }
    let mut r: RationalFunction = RationalFunction::from_expr(&h)?;
    let symbols: Vec<Basic> = [y, &theta].into_iter().chain(&ws).cloned().collect();
    if [&b].into_iter().chain(&bs).any(|c| c.has(&symbols)) {
        return Ok(None);
    }
    // the other radicals first, one at a time (as split): the denominator is then free of
    // them, a monomial in theta when the integrand is a Laurent polynomial in theta
    for ((wk, nk), bk) in ws.iter().zip(&orders).zip(&bs) {
        crate::timeout::check()?;
        let Some(reduced) = reduced_modulo(&r, wk, *nk, bk)? else {
            return Ok(None);
        };
        r = reduced.as_element()?;
    }
    // the powers of theta first (the denominator is a monomial in it), then the components
    // of each coefficient, with one inverse of the common denominator modulo Y**N - B:
    // Euclid's algorithm with theta in the coefficients took most of the time
    let num: Option<TowerPoly> = TowerPoly::from_element(&r.numerator()?, &theta)?;
    let den: Option<TowerPoly> = TowerPoly::from_element(&r.denominator()?, &theta)?;
    let (Some(num), Some(den)) = (num, den.filter(TowerPoly::is_monomial)) else {
        return Ok(None);
    };
    let d: i64 = den.degree(None);
    let Some(q) = TowerPoly::from_element(&den.LC(), y)? else {
        return Ok(None);
    };
    let modulus: TowerPoly = modulus_of(y, n, &b)?;
    let inverse: TowerPoly = match q.invert(&modulus) {
        Ok(inverse) => inverse,
        Err(e) if is_value_or_zero_division(&e) => return Ok(None),
        Err(e) => return Err(e),
    };
    let mut terms: Vec<((i64, usize, Exponents), Basic)> = Vec::new();
    for (k, coefficient) in num.terms() {
        crate::timeout::check()?;
        let Some(p) = TowerPoly::from_element(&coefficient, y)? else {
            return Ok(None);
        };
        let reduced: TowerPoly = p.mul(&inverse)?.rem(&modulus)?;
        for i in 0..n {
            let c: RationalFunction = reduced.nth(i as i64);
            if c.is_zero() {
                continue;
            }
            let Some(pieces) = expanded_in(c, &ws, &orders)? else {
                return Ok(None);
            };
            for (key, piece) in pieces {
                terms.push(((k as i64 - d, i, key), piece.as_expr()?));
            }
        }
    }
    let r: Basic = reference.div(&RationalFunction::from_int(&denominator))?.as_expr()?;
    Ok(Some(ExponentialSplit {
        base: main.base,
        n,
        s,
        r,
        others: others.into_iter().map(|a| a.base).collect(),
        orders,
        terms,
    }))
}

/// `L = K(y)`, `y**N = B`, `K = C(x)(t)` with `t` an exponential, the exponent `v =
/// r*y**s`, the radicands `bs` (of orders `orders`) of the other radicals and the components
/// `a[(m, j)]` of the coefficient of `theta**m*z_j` (`_KummerField`).
struct KummerField {
    de: DifferentialExtension,
    n: usize,
    s: usize,
    b: RationalFunction,
    r: RationalFunction,
    bs: Vec<RationalFunction>,
    orders: Vec<usize>,
    a: BTreeMap<(i64, Exponents), Vec<RationalFunction>>,
}

/// The tower `C(x)(t)` of the integrand (`None` unless it is one exponential over the
/// rational functions, the radicand of the exponent involves it, `Y**N - B` is irreducible
/// over `Cbar*K` and the radicals are independent over it) (`_kummer_field`).
fn kummer_field(split: &ExponentialSplit, x: &Basic) -> PolyResult<Option<KummerField>> {
    let z: Vec<Basic> = split.terms.iter().map(|_| unique_dummy("z")).collect();
    let (w, v) = (unique_dummy("w"), unique_dummy("v"));
    let ws: Vec<Basic> = split.others.iter().map(|_| unique_dummy("w")).collect();
    let mut summands: Vec<Basic> = Vec::new();
    for ((_, c), zj) in split.terms.iter().zip(&z) {
        summands.push(mul(&[c.clone(), zj.clone()])?);
    }
    summands.push(mul(&[split.base.clone(), w.clone()])?);
    summands.push(mul(&[split.r.clone(), v.clone()])?);
    for (bk, wk) in split.others.iter().zip(&ws) {
        summands.push(mul(&[bk.clone(), wk.clone()])?);
    }
    let de: DifferentialExtension = match DifferentialExtension::new(&add(&summands)?, x, "exp", true, None) {
        Ok(de) => de,
        Err(e) if unsupported_constant(&e) => return Ok(None),
        Err(e) => return Err(e),
    };
    if de.case != Case::Exp || de.T.len() != 2 {
        return Ok(None);
    }
    let element: RationalFunction = de.fa.as_element()?.div(&de.fd.as_element()?)?;
    let b: RationalFunction = element.diff(&w)?;
    let r: RationalFunction = element.diff(&v)?;
    let derivatives =
        |of: &[Basic]| -> PolyResult<Vec<RationalFunction>> { of.iter().map(|symbol| element.diff(symbol)).collect() };
    let (bs, g) = (derivatives(&ws)?, derivatives(&z)?);
    let mut placeholders: Vec<Basic> = z;
    placeholders.extend([w, v]);
    placeholders.extend(ws);
    if [&b, &r].into_iter().chain(&bs).chain(&g).any(|c| c.has(&placeholders)) {
        return Ok(None);
    }
    if !has(&b, &de.t) || common_multiplicity(&b, &de.t, split.n)? != 1 {
        return Ok(None);
    }
    let mut de: DifferentialExtension = de;
    if !bs.is_empty() {
        let field: Field = Field {
            de,
            b: [&b].into_iter().chain(&bs).cloned().collect(),
            g: Vec::new(),
        };
        let orders: Vec<usize> = [split.n].into_iter().chain(split.orders.iter().copied()).collect();
        if !independent(&field, &orders)? {
            // a product of the radicals in K: the components in the other radicals are not
            // unique
            return Ok(None);
        }
        de = field.de;
    }
    let mut a: BTreeMap<(i64, Exponents), Vec<RationalFunction>> = BTreeMap::new();
    for (((m, i, j), _), c) in split.terms.iter().zip(g) {
        a.entry((*m, j.clone())).or_insert_with(|| vec![rf(0); split.n])[*i] = c;
    }
    Ok(Some(KummerField {
        de,
        n: split.n,
        s: split.s,
        b,
        r,
        bs,
        orders: split.orders.clone(),
        a,
    }))
}

/// A place of `K`: a normal square-free `q` (a polynomial in `x` and `t`, primitive in `t`)
/// of a coprime basis (all its irreducible factors have the same orders in the elements of
/// the problem), `t = 0` or infinity (`_Place`).
enum Place {
    Normal(RationalFunction),
    Zero,
    Infinity,
}

// The polynomials of the places are kept as elements of ZZ[x, t] (the numerators and
// denominators of RationalFunction, whose canonical form cancels by the multivariate gcd
// over ZZ): Euclid's algorithm over QQ(x) (TowerPoly's gcd, sqf_list) swells the
// coefficients and took minutes on norms of degree 18 in t

/// A gcd of the polynomials `a` and `b` (up to a constant) (`_gcd`).
fn poly_gcd(a: &RationalFunction, b: &RationalFunction) -> PolyResult<RationalFunction> {
    a.div(&a.div(b)?.numerator()?)
}

/// A least common multiple of the polynomials `a` and `b` (`_lcm`).
fn poly_lcm(a: &RationalFunction, b: &RationalFunction) -> PolyResult<RationalFunction> {
    a.mul(&a.div(b)?.denominator()?)
}

/// `p/q` when it is a polynomial (`q` primitive in `t`), else `None` (`_divides`).
fn divides(q: &RationalFunction, p: &RationalFunction) -> PolyResult<Option<RationalFunction>> {
    let quotient: RationalFunction = p.div(q)?;
    Ok(if quotient.denominator()?.is_rational() {
        Some(quotient)
    } else {
        None
    })
}

/// The order of the polynomial `p` (nonzero) at `t = 0` (`_t_order`).
fn t_order(p: &RationalFunction, t: &Basic) -> PolyResult<i64> {
    let Some(i) = p.gens.iter().position(|g| g == t) else {
        return Ok(0);
    };
    let low: Option<i64> = p.numer.terms.keys().map(|m| m[i] as i64).min();
    low.ok_or_else(|| PolyError::Value("min() arg is an empty sequence".to_string()))
}

/// The square-free parts of positive degree in `t` of the polynomial `p` prime to `t`
/// (Yun's algorithm in `t`; the factors free of `t` are dropped) (`_square_free_parts`).
fn square_free_parts(p: &RationalFunction, t: &Basic) -> PolyResult<Vec<RationalFunction>> {
    let mut parts: Vec<RationalFunction> = Vec::new();
    let dp: RationalFunction = p.diff(t)?;
    if dp.is_zero() {
        return Ok(parts);
    }
    let c: RationalFunction = poly_gcd(p, &dp)?;
    let mut w: RationalFunction = p.div(&c)?;
    let mut y: RationalFunction = dp.div(&c)?;
    let mut z: RationalFunction = y.sub(&w.diff(t)?)?;
    while has(&w, t) {
        crate::timeout::check()?;
        if z.is_zero() {
            parts.push(w);
            break;
        }
        let g: RationalFunction = poly_gcd(&w, &z)?;
        w = w.div(&g)?;
        y = z.div(&g)?;
        z = y.sub(&w.diff(t)?)?;
        if has(&g, t) {
            parts.push(g);
        }
    }
    Ok(parts)
}

/// Pairwise coprime square-free polynomials of positive degree in `t`, prime to `t`,
/// primitive in `t`, whose powers give each polynomial of `support` up to a power of `t`
/// and a factor free of `t`, and each of whose irreducible factors has the same
/// multiplicity in every polynomial of `others` (which add no place of their own)
/// (`_coprime_basis`).
fn coprime_basis(
    support: &[RationalFunction],
    others: &[RationalFunction],
    t: &Basic,
) -> PolyResult<Vec<RationalFunction>> {
    let mut work: Vec<RationalFunction> = Vec::new();
    for p in support.iter().filter(|p| has(p, t)) {
        let prime: RationalFunction = p.div(&RationalFunction::generator(t).pow(t_order(p, t)?)?)?;
        work.extend(square_free_parts(&prime, t)?);
    }
    let mut basis: Vec<RationalFunction> = Vec::new();
    while let Some(q) = work.pop() {
        crate::timeout::check()?;
        if !has(&q, t) {
            continue;
        }
        let mut common: Option<(usize, RationalFunction)> = None;
        for (index, b) in basis.iter().enumerate() {
            let g: RationalFunction = poly_gcd(&q, b)?;
            if has(&g, t) {
                common = Some((index, g));
                break;
            }
        }
        match common {
            Some((index, g)) => {
                let b: RationalFunction = basis.remove(index);
                let (left, right) = (b.div(&g)?, q.div(&g)?);
                work.extend([g, left, right]);
            }
            None => basis.push(q),
        }
    }
    // primitive first: then q divides n over QQ(x) exactly when n/q is a polynomial (Gauss's
    // lemma), and the parts of q stay primitive
    basis = basis.iter().map(|q| primitive(q, t)).collect::<PolyResult<_>>()?;
    for n in others.iter().filter(|n| has(n, t)) {
        let mut parts: Vec<RationalFunction> = Vec::new();
        for q in &basis {
            parts.extend(refined(q, n, t)?);
        }
        basis = parts;
    }
    Ok(basis)
}

/// The square-free `q` (primitive in `t`) split into factors each of whose irreducible
/// factors has the same multiplicity in the polynomial `n` (`_refined`).
fn refined(q: &RationalFunction, n: &RationalFunction, t: &Basic) -> PolyResult<Vec<RationalFunction>> {
    crate::timeout::check()?;
    let g: RationalFunction = poly_gcd(q, n)?;
    if !has(&g, t) {
        return Ok(vec![q.clone()]);
    }
    if g.degree(t) < q.degree(t) {
        let mut parts: Vec<RationalFunction> = refined(&g, n, t)?;
        parts.extend(refined(&q.div(&g)?, n, t)?);
        return Ok(parts);
    }
    // q divides n
    refined(q, &n.div(q)?, t)
}

/// The polynomial `q` without its content in `t` (the gcd of its coefficients, polynomials
/// in `x`), so that by Gauss's lemma `q` divides a polynomial over `QQ(x)` exactly when it
/// divides it over `ZZ` (`_primitive`).
fn primitive(q: &RationalFunction, t: &Basic) -> PolyResult<RationalFunction> {
    let Some(poly) = TowerPoly::from_element(q, t)? else {
        return Err(PolyError::Value(format!("{} is not a polynomial in {}", q, t)));
    };
    let mut content: RationalFunction = rf(0);
    for c in poly.all_coeffs() {
        if !c.is_zero() {
            content = if content.is_zero() { c } else { poly_gcd(&content, &c)? };
        }
    }
    q.div(&content)
}

/// `_multiplicity`.
fn multiplicity(p: &RationalFunction, q: &RationalFunction) -> PolyResult<i64> {
    let mut p: RationalFunction = p.clone();
    let mut k: i64 = 0;
    while let Some(quotient) = divides(q, &p)? {
        crate::timeout::check()?;
        p = quotient;
        k += 1;
    }
    Ok(k)
}

/// The order of `F` (nonzero) at `place` (at a normal `q`, the order at each of its roots)
/// (`_nu`).
fn nu(f: &RationalFunction, place: &Place, t: &Basic) -> PolyResult<i64> {
    let (num, den) = (f.numerator()?, f.denominator()?);
    match place {
        Place::Zero => Ok(t_order(&num, t)? - t_order(&den, t)?),
        Place::Infinity => Ok(den.degree(t) - num.degree(t)),
        Place::Normal(q) => Ok(multiplicity(&num, q)? - multiplicity(&den, q)?),
    }
}

/// The value at `t = 0` (`at_zero`) or infinity of `F` of order zero there (`_value`).
fn value(f: &RationalFunction, at_zero: bool, t: &Basic) -> PolyResult<RationalFunction> {
    let (num, den) = frac_in(f, t, false)?;
    if at_zero {
        return leading(&num, false).1.div(&leading(&den, false).1);
    }
    num.LC().div(&den.LC())
}

/// The positive integer `mu` with `mu**n == q`, if any (`_integer_root`; the Python rounds
/// a floating root and tries the neighbours).
fn integer_root(q: &Rat, n: usize) -> PolyResult<Option<Int>> {
    if *q <= Rat::ZERO || denom(q) != Int::ONE {
        return Ok(None);
    }
    let (mu, exact) = crate::core::intfunc::integer_nthroot(&numer(q), &Int::from(n))?;
    Ok(exact.then_some(mu))
}

/// The order `mu > 0` of a pole of `b` (in the units of a place above `t = 0`, `sign = 1`,
/// or infinity, `sign = -1`, ramified with index `e`) at which the leading terms of `Db` and
/// `m*Dv*b` may cancel, `0` when there is none; `V0` is the value of `v**nprime` there
/// (nonzero, in `k = C(x)`).
///
/// The leading coefficients cancel when `Dc/c = mu*kappa - m*D(vbar)` has a solution in the
/// residue field (`kappa = (Dpi/pi)(P)`), that is when `exp(sign*mu*u/e - m*vbar)` is
/// algebraic over `C(x)`: then `sign*mu*u/e - m*vbar` is a constant (the exponential of a
/// nonconstant algebraic function is transcendental), `vbar` is in `Cbar(x)` and `mu =
/// sign*e*m*D(vbar)/D(u)`. With `vbar = zeta*g`, `V0 = lam*g**nprime` (`lam` constant) and
/// `kappa0 = Dg/Du` a constant, `mu**nprime = (sign*e*m*kappa0)**nprime*lam` (any of the
/// `nprime`-th roots of `lam` may be the one of the place) (`_cancellation_order`).
fn cancellation_order(
    v0: &RationalFunction,
    nprime: usize,
    factor: i64,
    de: &DifferentialExtension,
) -> PolyResult<Int> {
    // (factor == sign*e*m)
    let x: &Basic = &de.T[0];
    let Some(g) = power_part(v0, nprime, std::slice::from_ref(x))? else {
        // vbar is not in Cbar(x): no cancellation
        return Ok(Int::ZERO);
    };
    let lam: RationalFunction = v0.div(&g.pow(nprime as i64)?)?;
    let eta: RationalFunction = de.d.nth(1);
    let kappa0: RationalFunction = g.diff(x)?.div(&eta)?;
    if !kappa0.diff(x)?.is_zero() {
        return Ok(Int::ZERO);
    }
    let power: RationalFunction = kappa0.mul(&rf(factor))?.pow(nprime as i64)?.mul(&lam)?;
    let Some(q) = power.as_fraction() else {
        return Ok(Int::ZERO);
    };
    Ok(integer_root(&q, nprime)?.unwrap_or(Int::ZERO))
}

/// The answer of a Risch differential equation: not decided, proved to have no solution, or
/// a solution (`_Outcome`).
enum Outcome {
    Undecided,
    NoSolution,
    Solution(Vec<RationalFunction>),
}

/// The most unknowns (coefficients in `C(x)`) of the bounded space (`_MAX_UNKNOWNS`).
const MAX_UNKNOWNS: usize = 20;

/// The most unknowns times one more than the degree in `x` and the parameters (the sum of the
/// degrees in each) of the entries of the linear system: the elimination over `QQ(x)` fills in (25 unknowns of degree 10 took minutes, 13
/// of degree 6 a fifth of a second) (`_MAX_WEIGHT`).
const MAX_WEIGHT: i64 = 140;

/// The order at `place` (in the units of `K`) of `z_j = prod_k y_k**j[k]`, the product of
/// the other radicals (`_twist_order`).
fn twist_order(field: &KummerField, j: &[usize], place: &Place, t: &Basic) -> PolyResult<Rat> {
    let mut total: Rat = Rat::ZERO;
    for ((jk, bk), nk) in j.iter().zip(&field.bs).zip(&field.orders) {
        if *jk > 0 {
            total += rat(*jk as i64 * nu(bk, place, t)?, *nk as i64);
        }
    }
    Ok(total)
}

/// The places where a solution may have poles and a lower bound `beta` of the order of
/// `b*z_j` there (in the units of `K`: at every place `P` above, `nu_P(b*z_j)/e_P >= beta`), by the module
/// documentation; `None` when `theta` is not a monomial over `L` (`v` has no pole)
/// (`_bounds`).
fn bounds(
    field: &KummerField,
    a: &[RationalFunction],
    phi: &RationalFunction,
    m: i64,
    j: &[usize],
) -> PolyResult<Option<Vec<(Place, Rat)>>> {
    let (de, n, s, b, r) = (&field.de, field.n, field.s, &field.b, &field.r);
    let t: &Basic = &de.t;
    // a pole of b (beta < 0) needs nu(a) < 0 or a pole of v, f: the denominators of the data
    // and the radicands; their numerators only split the places
    let mut support: Vec<RationalFunction> = Vec::new();
    let mut others: Vec<RationalFunction> = Vec::new();
    for ai in a.iter().filter(|ai| !ai.is_zero()) {
        support.push(ai.denominator()?);
        others.push(ai.numerator()?);
    }
    support.extend([phi.denominator()?, r.denominator()?, b.numerator()?, b.denominator()?]);
    for (_, bk) in j.iter().zip(&field.bs).filter(|(jk, _)| **jk > 0) {
        support.extend([bk.numerator()?, bk.denominator()?]);
    }
    others.extend([phi.numerator()?, r.numerator()?]);
    let mut places: Vec<Place> = coprime_basis(&support, &others, t)?
        .into_iter()
        .map(Place::Normal)
        .collect();
    places.extend([Place::Zero, Place::Infinity]);
    let mut out: Vec<(Place, Rat)> = Vec::new();
    let mut pole: bool = false;
    let nprime: usize = n / index_gcd(n, s);
    let v: RationalFunction = r.pow(nprime as i64)?.mul(&b.pow((s * nprime / n) as i64)?)?;
    let whole = |k: i64| rat(k, 1);
    let index: i64 = n as i64;
    for place in places {
        crate::timeout::check()?;
        let mb: i64 = nu(b, &place, t)?;
        let mut nu_a: Option<Rat> = None;
        for (i, ai) in a.iter().enumerate().filter(|(_, ai)| !ai.is_zero()) {
            let order: Rat = whole(nu(ai, &place, t)?) + rat(i as i64 * mb, index);
            nu_a = Some(match nu_a {
                Some(least) if least <= order => least,
                _ => order,
            });
        }
        let Some(nu_a) = nu_a else {
            return Err(PolyError::Value("min() arg is an empty sequence".to_string()));
        };
        let nu_z: Rat = twist_order(field, j, &place, t)?;
        let nu_a: Rat = nu_a + nu_z.clone();
        let nu_v: Rat = whole(nu(r, &place, t)?) + rat(s as i64 * mb, index);
        let nu_f: Rat = whole(nu(phi, &place, t)?) + rat(s as i64 * mb, index);
        pole = pole || nu_v < Rat::ZERO;
        let beta: Rat = if let Place::Normal(_) = place {
            // D lowers the order of a pole by one exactly (in the units of K); Dv has a pole
            // of order one less than one where v is regular, of one more than v where v has
            // one
            if nu_v < Rat::ZERO {
                if nu_f != nu_v - whole(1) {
                    return Ok(None);
                }
                (nu_a - nu_f).min(Rat::ZERO)
            } else {
                (nu_a + whole(1)).min(Rat::ZERO)
            }
        } else if nu_v < Rat::ZERO {
            // above t = 0 and infinity D keeps the order of a pole; Dv has the order of v
            // where v has a pole
            if nu_f != nu_v {
                return Ok(None);
            }
            nu_a - nu_f
        } else {
            // the ramification index of the places of K(y, z_j) above
            let of_y: Int = Int::from(n / index_gcd(n, mb.unsigned_abs() as usize));
            let e: i64 = small(&lcm(&of_y, &denom(&nu_z)))?;
            let mut mu: Int = Int::ZERO;
            if nu_v == Rat::ZERO {
                let at_zero: bool = matches!(place, Place::Zero);
                let sign: i64 = if at_zero { 1 } else { -1 };
                mu = cancellation_order(&value(&v, at_zero, t)?, nprime, sign * e * m, de)?;
            }
            nu_a.min(Rat::ZERO).min(Rat::from(-mu) / whole(e))
        };
        out.push((place, beta));
    }
    Ok(if pole { Some(out) } else { None })
}

type Rows = Vec<Vec<RationalFunction>>;

/// `Sum(a_i*b_i)` of the pairs.
fn dot<'a>(pairs: impl Iterator<Item = (&'a RationalFunction, &'a RationalFunction)>) -> PolyResult<RationalFunction> {
    let mut total: RationalFunction = rf(0);
    for (a, b) in pairs {
        if !a.is_zero() && !b.is_zero() {
            total = total.add(&a.mul(b)?)?;
        }
    }
    Ok(total)
}

/// The column `j` of the rows.
fn column(rows: &[Vec<RationalFunction>], j: usize) -> impl Iterator<Item = &RationalFunction> {
    rows.iter().map(move |row| &row[j])
}

/// The derivatives in `x` of the entries.
fn derivatives(entries: &[RationalFunction], x: &Basic) -> PolyResult<Vec<RationalFunction>> {
    entries.iter().map(|e| e.diff(x)).collect()
}

/// [`Outcome::Solution`] of `c` when the right hand sides `a` of the equations without
/// unknowns are all zero.
fn consistent(a: &[RationalFunction], c: Vec<RationalFunction>) -> Outcome {
    if a.iter().all(RationalFunction::is_zero) {
        Outcome::Solution(c)
    } else {
        Outcome::NoSolution
    }
}

/// The solution `c` in `C(x)**n` of `Phi*c' + Psi*c = A` (`n` the number of columns), by
/// elimination: the rows of a row echelon form of `[Phi | Psi | A]` without a pivot in `Phi`
/// are linear equations `Psi_2*c = A_2`, whose solutions `c = c0 + K*z` turn the other rows
/// into a system for `z` with fewer unknowns; one unknown left with one differential
/// equation is a Risch differential equation over `C(x)` ([`rational_solutions`]). Not
/// decided when two unknowns or more remain with as many differential equations
/// (`_solve_system`).
fn solve_system(mut phi: Rows, mut psi: Rows, mut a: Vec<RationalFunction>, x: &Basic) -> PolyResult<Outcome> {
    let n: usize = phi.first().map_or(0, Vec::len);
    let mut c0: Vec<RationalFunction> = vec![rf(0); n];
    let mut k: Rows = (0..n)
        .map(|i| (0..n).map(|j| rf(i64::from(i == j))).collect())
        .collect();
    for _ in 0..2 * n + 2 {
        crate::timeout::check()?;
        let nz: usize = k.first().map_or(0, Vec::len);
        if nz == 0 || phi.is_empty() {
            return Ok(consistent(&a, c0));
        }
        let rows: Rows = phi
            .iter()
            .zip(&psi)
            .zip(&a)
            .map(|((p, q), rhs)| p.iter().chain(q).chain([rhs]).cloned().collect())
            .collect();
        let (reduced, pivots) = FieldMatrix::from_rows(&rows, 2 * nz + 1)?.rref()?;
        if pivots.contains(&(2 * nz)) {
            return Ok(Outcome::NoSolution);
        }
        let differential: Vec<usize> = (0..pivots.len()).filter(|row| pivots[*row] < nz).collect();
        let algebraic: Vec<usize> = (0..pivots.len()).filter(|row| pivots[*row] >= nz).collect();
        // the entries of the given rows in the columns from first to last
        let block = |rows: &[usize], first: usize, last: usize| -> PolyResult<Rows> {
            rows.iter()
                .map(|row| {
                    (first..last)
                        .map(|j| Ok(reduced.entry(*row as i64, j as i64)?.clone()))
                        .collect()
                })
                .collect()
        };
        let phi_d: Rows = block(&differential, 0, nz)?;
        let psi_d: Rows = block(&differential, nz, 2 * nz)?;
        let a_d: Vec<RationalFunction> = block(&differential, 2 * nz, 2 * nz + 1)?.concat();
        if algebraic.is_empty() {
            if differential.is_empty() {
                // every row is zero: z = 0
                return Ok(Outcome::Solution(c0));
            }
            if differential.len() > 1 || nz > 1 {
                return Ok(Outcome::Undecided);
            }
            let (p, q, rhs) = (&phi_d[0][0], &psi_d[0][0], &a_d[0]);
            let equation = (vec![q.div(p)?, rf(1)], vec![rhs.div(p)?]);
            for (c, y) in rational_solutions(&[equation], 1, x, MAX_DEGREE)? {
                if !c[0].is_zero() {
                    let z: RationalFunction = y.div(&c[0])?;
                    for (ci, row) in c0.iter_mut().zip(&k) {
                        *ci = ci.add(&row[0].mul(&z)?)?;
                    }
                    return Ok(Outcome::Solution(c0));
                }
            }
            return Ok(Outcome::NoSolution);
        }
        // the linear equations: z = z0 + K2*w
        let psi_a: Rows = block(&algebraic, nz, 2 * nz)?;
        let a_a: Vec<RationalFunction> = block(&algebraic, 2 * nz, 2 * nz + 1)?.concat();
        let mut z0: Vec<RationalFunction> = vec![rf(0); nz];
        for ((row, line), rhs) in algebraic.iter().zip(&psi_a).zip(&a_a) {
            let pivot: usize = pivots[*row] - nz;
            z0[pivot] = rhs.div(&line[pivot])?;
        }
        let kernel: Vec<FieldMatrix> = FieldMatrix::from_rows(&psi_a, nz)?.nullspace()?;
        let k2: Rows = (0..nz)
            .map(|i| kernel.iter().map(|v| v.element(i).clone()).collect())
            .collect();
        let nw: usize = kernel.len();
        let dz0: Vec<RationalFunction> = derivatives(&z0, x)?;
        let dk2: Rows = k2.iter().map(|row| derivatives(row, x)).collect::<PolyResult<_>>()?;
        let (mut phi_new, mut psi_new): (Rows, Rows) = (Vec::new(), Vec::new());
        let mut a_new: Vec<RationalFunction> = Vec::new();
        for ((p, q), rhs) in phi_d.iter().zip(&psi_d).zip(&a_d) {
            let first: Vec<RationalFunction> = (0..nw)
                .map(|j| dot(p.iter().zip(column(&k2, j))))
                .collect::<PolyResult<_>>()?;
            let second: Vec<RationalFunction> = (0..nw)
                .map(|j| dot(p.iter().zip(column(&dk2, j)).chain(q.iter().zip(column(&k2, j)))))
                .collect::<PolyResult<_>>()?;
            phi_new.push(first);
            psi_new.push(second);
            a_new.push(rhs.sub(&dot(p.iter().zip(&dz0).chain(q.iter().zip(&z0)))?)?);
        }
        for (ci, row) in c0.iter_mut().zip(&k) {
            *ci = ci.add(&dot(row.iter().zip(&z0))?)?;
        }
        k = k
            .iter()
            .map(|row| (0..nw).map(|j| dot(row.iter().zip(column(&k2, j)))).collect())
            .collect::<PolyResult<_>>()?;
        (phi, psi, a) = (phi_new, psi_new, a_new);
        if nw == 0 {
            return Ok(consistent(&a, c0));
        }
    }
    Ok(Outcome::Undecided)
}

/// The solution `b` in `L` (its components) of `D(b*z_j) + m*Dv*b*z_j = a*z_j`, that is `Db
/// + (Dz_j/z_j)*b + m*Dv*b = a` (`a` the coefficient of `theta**m*z_j`; `Dz_j/z_j = sum_k
/// j_k*DB_k/(N_k*B_k)`), by the bounds of [`bounds`] on `b*z_j` and [`solve_system`]; every
/// solution is checked (`_rde_in_kummer`).
fn rde_in_kummer(field: &KummerField, m: i64, j: &[usize], a: &[RationalFunction]) -> PolyResult<Outcome> {
    let (de, n, s, b, r) = (&field.de, field.n, field.s, &field.b, &field.r);
    let (t, x) = (&de.t, &de.T[0]);
    // DB/(N*B)
    let slope: RationalFunction = derivation_element(b, de, false)?.div(&b.mul(&rf(n as i64))?)?;
    // Dz_j/z_j
    let mut twist: RationalFunction = rf(0);
    for ((jk, bk), nk) in j.iter().zip(&field.bs).zip(&field.orders) {
        if *jk > 0 {
            let dbk: RationalFunction = derivation_element(bk, de, false)?;
            twist = twist.add(&rf(*jk as i64).mul(&dbk)?.div(&bk.mul(&rf(*nk as i64))?)?)?;
        }
    }
    let dv: RationalFunction = derivation_element(r, de, false)?.add(&slope.mul(&rf(s as i64))?.mul(r)?)?;
    let phi: RationalFunction = rf(m).mul(&dv)?;
    if phi.is_zero() {
        return Ok(Outcome::Undecided);
    }
    let Some(places) = bounds(field, a, &phi, m, j)? else {
        return Ok(Outcome::Undecided);
    };
    // the orders of B and of z_j
    let orders_at: Vec<(i64, Rat)> = places
        .iter()
        .map(|(place, _)| Ok((nu(b, place, t)?, twist_order(field, j, place, t)?)))
        .collect::<PolyResult<_>>()?;
    let mut unknowns: Vec<(usize, RationalFunction)> = Vec::new();
    for i in 0..n {
        let mut denominator: RationalFunction = rf(1);
        let (mut low, mut top): (i64, i64) = (0, 0);
        for ((place, beta), (mb, nu_z)) in places.iter().zip(&orders_at) {
            let order: i64 = small(&rat_ceil(&(beta - rat(i as i64 * mb, n as i64) - nu_z)))?;
            match place {
                Place::Normal(q) if order < 0 => denominator = denominator.mul(&q.pow(-order)?)?,
                Place::Normal(_) => {}
                Place::Zero => low = order,
                Place::Infinity => top = order,
            }
        }
        let delta: i64 = denominator.degree(t).max(0) - low - top;
        for k in 0..=delta {
            let power: RationalFunction = RationalFunction::generator(t).pow(low + k)?;
            unknowns.push((i, power.div(&denominator)?));
            if unknowns.len() > MAX_UNKNOWNS {
                return Ok(Outcome::Undecided);
            }
        }
    }
    let count: usize = unknowns.len();
    let wrapped = |e: RationalFunction, wraps: bool| -> PolyResult<RationalFunction> {
        if wraps {
            e.mul(b)
        } else {
            Ok(e)
        }
    };
    let mut p: Rows = vec![vec![rf(0); count]; n];
    let mut q: Rows = vec![vec![rf(0); count]; n];
    for (u, (i, element)) in unknowns.iter().enumerate() {
        p[*i][u] = element.clone();
        let twisted: RationalFunction = slope.mul(&rf(*i as i64))?.add(&twist)?.mul(element)?;
        q[*i][u] = q[*i][u].add(&derivation_element(element, de, false)?)?.add(&twisted)?;
        let target: usize = (i + s) % n;
        q[target][u] = q[target][u].add(&wrapped(phi.mul(element)?, i + s >= n)?)?;
    }
    let (mut big_phi, mut big_psi): (Rows, Rows) = (Vec::new(), Vec::new());
    let mut rhs: Vec<RationalFunction> = Vec::new();
    for i in 0..n {
        crate::timeout::check()?;
        let entries: Vec<&RationalFunction> = p[i].iter().chain(&q[i]).chain([&a[i]]).collect();
        let mut common: RationalFunction = rf(1);
        for e in &entries {
            if !e.is_zero() {
                common = poly_lcm(&common, &e.denominator()?)?;
            }
        }
        let mut polys: Vec<TowerPoly> = Vec::new();
        for e in entries {
            let Some(cleared) = TowerPoly::from_element(&e.mul(&common)?, t)? else {
                return Err(PolyError::Value(format!("the common denominator does not clear {}", e)));
            };
            polys.push(cleared);
        }
        let top: i64 = polys.iter().map(|e| e.degree(None)).max().unwrap_or(-1);
        for k in 0..=top {
            big_phi.push(polys[..count].iter().map(|e| e.nth(k)).collect());
            big_psi.push(polys[count..2 * count].iter().map(|e| e.nth(k)).collect());
            rhs.push(polys[2 * count].nth(k));
        }
    }
    if count == 0 {
        return Ok(Outcome::NoSolution);
    }
    // the degrees in the parameters count as those in x: the gcds of the elimination over
    // QQ(x, a) are multivariate (a cube root with a**2 in its radicand took minutes)
    let mut degree: i64 = 0;
    for e in big_phi.iter().chain(&big_psi).flatten().filter(|e| !e.is_zero()) {
        let denominator: RationalFunction = e.denominator()?;
        let total: i64 = e.gens.iter().map(|g| e.degree(g).max(denominator.degree(g))).sum();
        degree = degree.max(total);
    }
    if count as i64 * (degree + 1) > MAX_WEIGHT {
        return Ok(Outcome::Undecided);
    }
    let solution: Vec<RationalFunction> = match solve_system(big_phi, big_psi, rhs, x)? {
        Outcome::Solution(solution) => solution,
        other => return Ok(other),
    };
    let mut found: Vec<RationalFunction> = vec![rf(0); n];
    for (c, (i, element)) in solution.iter().zip(&unknowns) {
        found[*i] = found[*i].add(&c.mul(element)?)?;
    }
    for i in 0..n {
        let previous: usize = (i + n - s) % n;
        let residual: RationalFunction = derivation_element(&found[i], de, false)?
            .add(&slope.mul(&rf(i as i64))?.add(&twist)?.mul(&found[i])?)?
            .add(&wrapped(phi.mul(&found[previous])?, previous + s >= n)?)?
            .sub(&a[i])?;
        if !residual.is_zero() {
            return Err(PolyError::NotImplemented(
                "the Risch differential equation over the radical returned a wrong solution".to_string(),
            ));
        }
    }
    Ok(Outcome::Solution(found))
}

/// The integral of `f`, a Laurent polynomial in one exponential `theta = exp(v)` of a
/// radical `v = r*y**s` (`y**N = B`, `r` and `B` rational in `x` and one exponential `t =
/// exp(u)`, `B` involving `t`), with coefficients rational in `x`, `t` and `y` (`exp(sqrt(x
/// + exp(x)))`), as [`risch_integrate_separate`] returns it: `(ans, i)` with `i` a
/// `NonElementaryIntegral` (proved) or `0`; `None` when `f` is not of this kind or the
/// integral is not decided (see the module documentation)
/// (`integrate_exponential_of_radical`).
pub fn integrate_exponential_of_radical(f: &Basic, x: &Basic) -> PolyResult<Option<Integral>> {
    let Some(split) = exponential_split(f, x)? else {
        return Ok(None);
    };
    match integrate_exponential(f, x, &split) {
        Err(e) if is_refusal(&e) => Ok(None),
        found => found,
    }
}

/// `z_j` written with the principal radicals of the integrand (`_other_product`).
fn other_product(j: &[usize], split: &ExponentialSplit) -> R {
    let mut factors: Vec<Basic> = Vec::new();
    for ((jk, b), nk) in j.iter().zip(&split.others).zip(&split.orders) {
        if *jk > 0 {
            factors.push(pw(b, &small_rational(*jk as i64, *nk as i64))?);
        }
    }
    mul(&factors)
}

/// The leading and trailing coefficients in `t` of the radicands and of `r`, whose zeros in
/// the parameters change the structure of the field or of the exponent ([`parameter_cases`])
/// (`_exponential_parts`).
fn exponential_parts(field: &KummerField) -> PolyResult<Vec<Basic>> {
    let de: &DifferentialExtension = &field.de;
    let mut parts: Vec<Basic> = Vec::new();
    for element in [&field.b, &field.r].into_iter().chain(&field.bs) {
        let (num, den) = frac_in(element, &de.t, false)?;
        for p in [num, den] {
            parts.push(back(&p.LC(), de)?);
            parts.push(back(&leading(&p, false).1, de)?);
        }
    }
    Ok(parts)
}

/// `_integrate_exponential`.
fn integrate_exponential(f: &Basic, x: &Basic, split: &ExponentialSplit) -> PolyResult<Option<Integral>> {
    let Some(field) = kummer_field(split, x)? else {
        return Ok(None);
    };
    let n: i64 = field.n as i64;
    let y: Basic = pw(&split.base, &small_rational(1, n))?;
    let v: Basic = mul(&[split.r.clone(), pw(&split.base, &small_rational(split.s as i64, n))?])?;
    let theta = |m: i64| -> R { exp(&mul(&[int(m), v.clone()])?) };
    // the coefficient of theta**m*z_j, with z_j, as it is written in the integrand
    let written = |m: i64, j: &[usize]| -> R {
        let mut terms: Vec<Basic> = Vec::new();
        for ((k, i, key), c) in &split.terms {
            if *k == m && key == j {
                terms.push(mul(&[c.clone(), pw(&y, &int(*i as i64))?])?);
            }
        }
        mul(&[add(&terms)?, other_product(j, split)?])
    };
    let mut elementary: Vec<Basic> = Vec::new();
    let mut rest: Vec<Basic> = Vec::new();
    for ((m, j), a) in &field.a {
        if *m == 0 {
            continue;
        }
        match rde_in_kummer(&field, *m, j, a)? {
            Outcome::Undecided => return Ok(None),
            // Liouville's theorem for the hyperexponential monomial theta over L (Bronstein,
            // section 5.9, the theorem behind IntegrateHyperexponentialPolynomial): the
            // coefficient of theta**m needs a solution of the Risch equation in L, whose
            // components in the other radicals z_j (the automorphisms of L over K(y) commute
            // with D and with the product by Dv) are the solutions of the equations of each
            // z_j
            Outcome::NoSolution => rest.push(mul(&[written(*m, j)?, theta(*m)?])?),
            Outcome::Solution(solution) => {
                let mut terms: Vec<Basic> = Vec::new();
                for (i, bi) in solution.iter().enumerate() {
                    if !bi.is_zero() {
                        terms.push(mul(&[back(bi, &field.de)?, pw(&y, &int(i as i64))?])?);
                    }
                }
                elementary.push(mul(&[add(&terms)?, other_product(j, split)?, theta(*m)?])?);
            }
        }
    }
    let mut constant_terms: Vec<Basic> = Vec::new();
    for (_, j) in field.a.keys().filter(|(m, _)| *m == 0) {
        constant_terms.push(written(0, j)?);
    }
    if !constant_terms.is_empty() {
        let g: Basic = add(&constant_terms)?;
        let (ans, i) = risch_integrate_separate(&g, x, None, "log", None, "piecewise")?;
        elementary.push(ans);
        if is_nonelementary(&i) {
            rest.push(i.args()[0].clone());
        }
    }
    let result: Basic = add(&elementary)?;
    if rest.is_empty() {
        let parts: Vec<Basic> = exponential_parts(&field)?;
        let cases: Basic = parameter_cases(f, x, &result, &parts, "log", None, "piecewise")?;
        return Ok(Some((cases, Basic::zero())));
    }
    assembled(f, x, result, &rest).map(Some)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(e: &str) -> Basic {
        crate::core::parsing::parse(e, true).unwrap()
    }

    #[test]
    fn coprime_polynomials() {
        let t: Basic = parse("t");
        let element = |e: &str| RationalFunction::from_expr(&parse(e)).unwrap();
        let mut shown: Vec<String> = coprime_basis(
            &[element("t**3*(t + x)**2*(t - 1)"), element("x*(t + x)")],
            &[element("(t - 1)*(t + 5)")],
            &t,
        )
        .unwrap()
        .iter()
        .map(|q| q.to_string().trim_start_matches('-').to_string())
        .collect();
        shown.sort();
        assert_eq!(shown.len(), 2, "{:?}", shown);
        assert_eq!(multiplicity(&element("(t + x)**3*x"), &element("t + x")).unwrap(), 3);
        assert_eq!(integer_root(&rat(27, 1), 3).unwrap(), Some(Int::from(3)));
        assert_eq!(integer_root(&rat(1, 4), 2).unwrap(), None);
    }

    // (`integrals/risch/tests/test_round32_RTE.py`)
    #[test]
    fn several_radicands_and_exponentials_of_a_radical() {
        let x: Basic = parse("x");
        let f: Basic = parse("sqrt(exp(x) + x)*sqrt(exp(x) - x)");
        let found = integrate_mixed_radicals(&f, &x, "log", None, "piecewise").unwrap();
        let (ans, rest) = found.unwrap();
        assert!(ans == Basic::zero() && is_nonelementary(&rest));
        let dependent: Basic = parse("sqrt(x + exp(x))*sqrt(x**2*exp(x) + x**3)");
        assert!(integrate_mixed_radicals(&dependent, &x, "log", None, "piecewise")
            .unwrap()
            .is_none());
        let (ans, rest) = integrate_exponential_of_radical(&parse("exp(sqrt(x + exp(x)))"), &x)
            .unwrap()
            .unwrap();
        assert!(ans == Basic::zero() && is_nonelementary(&rest));
        let f: Basic = parse("(1 + exp(x))*exp(sqrt(x + exp(x)))/sqrt(x + exp(x))");
        assert_eq!(
            mixed_exponential_antiderivative(&f, &x).unwrap(),
            Some(parse("2*exp(sqrt(x + exp(x)))"))
        );
    }

    // (`integrals/risch/tests/test_batch40_B40I.py`)
    #[test]
    fn exponentials_of_a_radical_with_parameters_and_other_radicands() {
        let x: Basic = parse("x");
        let verdict = |f: &str| integrate_exponential_of_radical(&parse(f), &x).unwrap();
        for f in ["exp(a*sqrt(x + exp(x)))", "sqrt(exp(x) - x)*exp(sqrt(x + exp(x)))"] {
            let (ans, rest) = verdict(f).unwrap();
            assert!(ans == Basic::zero() && is_nonelementary(&rest), "{}", f);
        }
        // radicals of two radicands in the exponent, dependent radicals
        assert!(verdict("exp(sqrt(x + exp(x)) + sqrt(exp(x) - x))").is_none());
        assert!(verdict("exp(sqrt(x + exp(x)))*sqrt(2*x + 2*exp(x))").is_none());
    }
}
