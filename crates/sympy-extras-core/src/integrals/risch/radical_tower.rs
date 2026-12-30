//! Port of `sympy_extras/integrals/risch/radical_tower.py`.
//!
//! Radicals over a transcendental tower: the integrands rational in `x`, in the
//! exponentials, logarithms, tangents and arc-tangents of the Risch algorithm
//! and in one radical `y = B^{1/N}` whose radicand `B` depends on the top
//! generator `t` of the tower (`\sqrt{x + e^x}`, `(x + e^x)^{1/3}`,
//! `\sqrt{x + \log x}`, `\sqrt{x e^x}`), which no change of variable of
//! `algebraic` makes transcendental.
//!
//! **The setting.** `K = k(t)` is the transcendental tower of
//! `risch.DifferentialExtension` (constant field `C`), `t` a
//! primitive, hyperexponential or hypertangent monomial over `k`, and `L =
//! K(y)`. With `B = b_n/b_d` (`b_n, b_d \in k[t]`) the element `\tilde y = y
//! b_d` satisfies `\tilde y^N = f := b_n b_d^{N-1} \in k[t]`; the multiplicities
//! of the square-free factors of `f` in `k[t]` (the special ones included) must
//! have no common divisor with `N`. Then `Y^N - f` is irreducible over `\bar
//! C K` and the constant field of `\bar C L` is `\bar C` (an intermediate field
//! `\bar C k''(t)` would be `K(\tilde y^d)` with `\tilde y^d \in \bar k''(t)`,
//! and `N/d` would divide every multiplicity). The automorphism `\sigma:
//! \tilde y \mapsto \zeta \tilde y` (`\zeta` a primitive `N`-th root of unity)
//! commutes with `D`.
//!
//! **Components.** The integrand is `g = \sum_{j<N} g_j \tilde y^j` with `g_j
//! \in K` (reduction modulo `Y^N - B`). The projections `\pi_j = \frac1N
//! \sum_k \zeta^{-jk} \sigma^k` commute with `D` and send a logarithmic
//! derivative `c\,Dv/v` to a sum of logarithmic derivatives with constant
//! coefficients, so **`g` has an elementary integral if and only if every
//! component `g_j \tilde y^j` has one** \[Risch\], \[Bronstein90\]. The component
//! `j = 0` lies in `K` and goes to the transcendental Risch algorithm (an
//! integral elementary over `L` is elementary over `K`: take traces). For `j >
//! 0` write `d = \gcd(j, N)`, `N' = N/d`, `w = \tilde y^d` (`w^{N'} = f`, `L_j =
//! K(w)` the field of the component, by Liouville's theorem over `L_j` the only
//! field which matters) and `\tilde y^j = w^{j'}`, `j' = j/d`.
//!
//! **The part without logarithms** is `h w^{j'}` with `D(h w^{j'}) = (Dh +
//! \frac{j}{N}\frac{Df}{f} h) w^{j'}`: the Risch differential equation `Dh +
//! \frac{j}{N}\frac{Df}{f} h = g_j` in `K`, solved by `rde.rischDE`.
//! Every solution is checked exactly in the tower.
//!
//! **Proving that there is no elementary integral** when the equation has no
//! solution in `K`. Let `g_j w^{j'} = D v_0 + \sum_i c_i Dv_i/v_i` (Liouville's
//! theorem, `v_i \in \bar C L_j`, the `c_i` linearly independent over `\mathbb
//! Q`).
//!
//! 1. *Residues at the normal places.* At a place `P` of `L_j` above a normal
//!    irreducible `p \in k[t]` with ramification index `e`, there is a
//!    `\bar C`-linear residue map with `\operatorname{res}_P(Dv) = 0` and
//!    `\operatorname{res}_P(Dv/v) = \nu_P(v)/e` (`D` is transversal at a normal
//!    place: `\nu_P(Dv) = \nu_P(v) - e` when `\nu_P(v) \neq 0`; Bronstein,
//!    *Symbolic Integration I*, section 4.4 for `e = 1`, \[Bronstein90\] in
//!    general). At a ramified place `\sigma` fixes `P` and multiplies the
//!    component by `\zeta^{j}`, a root of unity other than 1, so its residue
//!    there is zero. At the unramified places the residues are those of the
//!    reduced form: a twisted Hermite reduction for the operator `h \mapsto Dh +
//!    (Dz/z) h` (`z = w^{j'}/b` integral, `b \in k[t]`) leaves `A/V`, `V`
//!    square-free and normal, and the residue at a place above a root `\theta`
//!    of `V` is `(A/DV)(\theta)\,z(P)` with `z(P)^{N'} = (z^{N'})(\theta)`.
//!    Residues of an elementary integral are constants (Liouville's theorem):
//!    **a residue which is not a constant proves the integral nonelementary**.
//!    Nonzero constant residues need functions with these divisors: the
//!    residues above a root `\theta` of `V` are `\zeta^i r` at the `N'` places
//!    (`z(P) = \zeta^i \beta(\theta)`), so they are a multiple of the
//!    `\zeta`-eigencomponent of the places above `\theta`. For each rational
//!    value `\rho` of `r^{N'}`, with `V_\rho = \gcd(V, R - \rho)`, `r` an
//!    `N'`-th root of `\rho` in the field (a rational, or a Gaussian square
//!    root `\sqrt{a + bi}` when `|a + bi|` is rational) and `\beta = r DV/A
//!    \bmod V_\rho`, a polynomial `p \equiv \zeta^k \beta \bmod V_\rho` (the
//!    same `k` at every root) with `p^{N'} - z^{N'} = V_\rho^m Q`, `m > 0`, `Q`
//!    prime to `V_\rho` and a unit at the normal places, gives `u_\rho = z - p`
//!    (for `j' = 1`; `w - p` with the value `(b\beta)^a f^{-e}` of `w`, `a j' -
//!    e N' = 1`, otherwise), which vanishes at one place above each root of
//!    `V_\rho` only (among the normal ones): its divisor there spans the
//!    eigencomponent. The `p` are searched among `\beta`, its Hensel lifts
//!    (`p^{N'} \equiv z^{N'} \bmod V_\rho^i`) and the truncations of the
//!    expansions of `z` at infinity and at `t = 0` (a search for a principal
//!    divisor `m D_\rho` plus places of `S`); when none is found, or a value
//!    `\rho` is irrational, the integral is refused. After the logarithms of
//!    the `u_\rho`, the residues are zero: every remaining `v_i` has order zero
//!    at every normal place, an `S`-unit, `S` the places above the special
//!    polynomials and above infinity.
//! 2. *The logarithmic part.* The group `U` of `S`-units modulo `\bar C^*`
//!    embeds `\sigma`-equivariantly into the divisors supported on `S`, and the
//!    component of the logarithmic part lies in the image of the
//!    `\zeta^{j'}`-eigenspace of `U \otimes \bar C`. On an orbit of `s` places
//!    of `S` the permutation action of `\sigma` has the `s`-th roots of unity
//!    as eigenvalues, so the primitive `N'`-th roots only occur on free orbits:
//!    `N'` places permuted cyclically, that is a place of `S` that splits
//!    completely in `L_j` (unramified, `f/p^\mu` an `N'`-th power at it).
//!    **If no place of `S` splits completely, the logarithmic part of the
//!    component is zero**, and the Risch differential equation without
//!    solution proves the integral nonelementary. Each free orbit adds one
//!    dimension to the eigenspace. **`\pi_{j'}(Du/u)` depends only on the
//!    `\zeta^{j'}`-eigencomponent of the divisor of the `S`-unit `u`** (for
//!    any `N'`: write `u = \prod_i u_i^{q_i}` over a `\mathbb Q`-basis of the
//!    constants in the exponents of a basis of the `S`-units; the components
//!    `\pi_{j'}` of `Du_i/u_i` for the `u_i` with zero eigencomponent are the
//!    logarithmic derivatives of products of `\sigma`-conjugates which are
//!    constants). The places of `S` are those above infinity, above `t = 0`
//!    for an exponential and above `t = \pm i` for a tangent; at a place of a
//!    free orbit `w` has an expansion `\gamma s^e + \dots` (`s` a local
//!    parameter), the truncations `p` of the `N'` expansions which make `f -
//!    p^{N'}` a unit outside `S` give `S`-units `u = w - p`, and the
//!    eigencomponent of `u` on an orbit is `(v - N' e)\zeta^{-j' k_0}` when
//!    `p` begins with `\zeta^{k_0} \gamma s^e` (`v` the order of the norm `p^{N'} -
//!    f`) and zero otherwise. When the matrix of these components has the
//!    rank of the number of free orbits (exact elimination over the
//!    constants), a basis of the units spans the eigenspace, the logarithmic
//!    part is `\sum c_u \pi_{j'}(Du/u)` over them and the `u_\rho`, and the
//!    parametric Risch differential equation `Dh + \frac{j}{N}\frac{Df}{f} h +
//!    \sum c_u q_u = g_j` (`q_u w^{j'} = \pi_{j'}(Du/u)`,
//!    `prde.param_rischDE`) decides the component: no solution, a
//!    nonelementary integral; a solution, the antiderivative `h w^{j'} +
//!    \sum_u \frac{c_u}{N'} \sum_k \zeta^{-j' k} \log(\zeta^k w - p_u)`, for
//!    `N' = 2` written `\frac{c_u}{2}\log\frac{w - p_u}{w + p_u}`, with `I c_u
//!    \operatorname{atan}(w/r)` for `p_u = I r`. The roots of unity `\zeta`
//!    of order `N' = 2, 3, 4, 6` are in `\mathbb Q(i, \sqrt 3)`; the others
//!    are refused when logarithms are needed. When the rank is smaller (or
//!    the roots at an orbit are not in the field), the units found are still
//!    tried: a solution of the parametric equation gives an antiderivative
//!    (checked exactly), no solution decides nothing and is refused.
//!
//! **Reducible radicands.** When the multiplicities of the square-free factors
//! of `f` have a common divisor `g > 1` (`\sqrt{\log(x)^2}`), `B = c Q^g` with
//! `Q \in K` and `s = B^{1/N}/Q^{g/N}` satisfies `s^N = c` wherever
//! `B^{1/N}` is analytic: `s` is a locally constant function (constant on
//! every region of the plane where the principal branch is analytic). The
//! integrand is `\sum_j s^j G_j Q^{jg/N}` with radicals of the index `N/g`,
//! each part is integrated by this module (or by the transcendental algorithm
//! when `g = N`) and the answer is `\sum_j s^j A_j`. On each region it is an
//! antiderivative; **a part proved nonelementary proves the whole integral
//! nonelementary on at least one branch** (the values of `s` run over all the
//! `N`-th roots of `c` on the branches `y^{N/g} = \zeta^{k} Q`, and the
//! Vandermonde matrix of the `\zeta^{kj}` is invertible), which is the
//! meaning of the verdict for such an integrand. When `g = N` and the content
//! `R \in k` is no `N`-th power (`\sqrt{x \log(x)^2}`), `s = B^{1/N}/(Q
//! R^{1/N})` and the parts carry the radical `R^{1/N}` of the field below
//! `t`, removed by `algebraic`.
//!
//! Everything else is refused (`None`): radicands not involving the top
//! generator of the tower (an algebraic base below a transcendental monomial),
//! several radicands, radicals inside exponentials and logarithms, monomials
//! other than primitive, hyperexponential and hypertangent ones, logarithms
//! when `N' \notin \{2, 3, 4, 6\}`, irrational `N'`-th powers of residues,
//! residue units or free orbits whose units are not found (a divisor of
//! infinite order on a curve of positive genus over `K`: the place at
//! infinity of `y^2 = t^4 + \dots` splits, but no `w - p` has a nonzero
//! eigencomponent there), roots of leading coefficients outside the field of
//! the tower (`\sqrt[3]{2}` at `t = 0` of `(e^x - 2)^{1/3}`).
//!
//! **Isolated values of the parameters.** With parameters in the radicand
//! the answer holds for their generic values; when `conds='piecewise'`, the
//! zeros of the leading (and, for an exponential, the trailing) coefficient
//! of `f` in `t` where the generic answer is undefined get their own case
//! (`algebraic.parameter_cases`): `Piecewise((sqrt(b)*x, Eq(a, 0)),
//! (..., True))` for `\sqrt{a e^x + b}`.
//!
//! The answers are written with the radicals of the integrand: `\tilde y^j =
//! b_d^j B^{j/N}` with the principal power `B^{j/N} = (B^{1/N})^j`, so that
//! `D` of the answer is the integrand wherever `B^{1/N}` is analytic.
//!
//! # References
//!
//! - \[Risch\] R. H. Risch, *The solution of the problem of integration in
//!   finite terms*, Bull. AMS 76 (1970), 605-608 (the decomposition of the
//!   integrand by the Galois action on a radical).
//! - \[Bronstein90\] M. Bronstein, *Integration of elementary functions*, J.
//!   Symbolic Computation 9 (1990), 117-173 (residues at the normal places of
//!   an algebraic extension of a monomial extension).
//! - \[Bronstein\] M. Bronstein, *Symbolic Integration I: Transcendental
//!   Functions*, 2nd edition, Springer, 2005, sections 3.5 (special and
//!   normal polynomials), 4.4 (residues), 5.1 (Liouville's theorem), 6 and 7
//!   (the Risch differential equation and its parametric form).
//! - \[Stichtenoth\] H. Stichtenoth, *Algebraic Function Fields and Codes*,
//!   2nd edition, Springer, 2009, Proposition 3.7.3 (the places of a Kummer
//!   extension: ramification and splitting).

#![allow(non_snake_case, clippy::type_complexity, clippy::too_many_arguments)]

use super::prde::param_risch_de;
use super::rde::{rational_roots, risch_de};
use super::risch::{
    add, atan, atoms, derivation, derivation_element, frac_in, int, is_non_elementary, log, mul,
    non_elementary_integral, pw, risch_integrate_separate, small_rational, splitfactor, subs_seq, unique_dummy,
    unsupported_constant, xrep, Case, DifferentialExtension,
};
use super::tower::{RationalFunction, TowerPoly};
use crate::core::basic::{Basic, Head};
use crate::core::expr::{is_integer_class, polynomial_like, PolynomialKind};
use crate::error::{PolyError, PolyResult};
use crate::numbers::{abs, denom, is_negative, isqrt, lcm, numer, rat_is_negative, Int, Rat};

type R = PolyResult<Basic>;

/// The most steps of the twisted Hermite reduction (each lowers a multiplicity)
/// (`_MAX_STEPS`).
const MAX_STEPS: usize = 64;

/// The residues of a component at the normal places (`Residues`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ResidueKind {
    Zero,
    Constant,
    Nonconstant,
}

/// `_rf`.
fn rf(n: i64) -> RationalFunction {
    RationalFunction::from_int(&Int::from(n))
}

/// The machine integer of a small exponent or index.
fn small(n: &Int) -> PolyResult<i64> {
    i64::try_from(n).map_err(|_| PolyError::Value(format!("the exponent {} is too large", n)))
}

/// Whether `e` is a power with a fractional exponent
/// (`isinstance(p.exp, Rational) and not isinstance(p.exp, Integer)`).
fn is_root(e: &Basic) -> bool {
    e.is_pow() && e.args()[1].as_rational().is_some() && !is_integer_class(&e.args()[1])
}

/// Whether Python's `except (NotImplementedError, ValueError,
/// ZeroDivisionError)` catches the error: a gap of the port, a time limit and
/// the exception of a proved nonelementary integral pass.
fn is_refusal(e: &PolyError) -> bool {
    unsupported_constant(e)
        || matches!(e, PolyError::ZeroDivision(_))
        || (matches!(e, PolyError::Value(_)) && !is_non_elementary(e))
}

fn is_value_or_zero_division(e: &PolyError) -> bool {
    matches!(e, PolyError::Value(_) | PolyError::ZeroDivision(_)) && !is_non_elementary(e)
}

// ---------------------------------------------------------------------
// the components of the integrand

/// The integrand `sum_j components[j]*base**(j/N)` (`_Split`).
struct Split {
    base: Basic,
    n: usize,
    components: Vec<Basic>,
}

/// Whether `e` is built from `Y` by sums, products and integer powers only (`Y`
/// not inside a function) (`_rational_in`).
fn rational_in(e: &Basic, y: &Basic) -> bool {
    if !e.has(y) || e == y {
        return true;
    }
    if e.is_add() || e.is_mul() {
        return e.args().iter().all(|a| rational_in(a, y));
    }
    if e.is_pow() && is_integer_class(&e.args()[1]) {
        return rational_in(&e.args()[0], y);
    }
    false
}

/// The components of `f` in the powers of its only radical, `None` when `f` has
/// no radical or several radicands, a radical inside a function or inside the
/// radicand, or the reduction fails (`_split`).
fn split(f: &Basic, x: &Basic) -> PolyResult<Option<Split>> {
    let nodes: Vec<Basic> = atoms(f, &|e| is_root(e) && e.args()[0].has(x));
    let Some(first) = nodes.first() else {
        return Ok(None);
    };
    let base: Basic = first.args()[0].clone();
    if nodes.iter().any(|p| p.args()[0] != base) {
        return Ok(None);
    }
    if !atoms(&base, &is_root).is_empty() {
        return Ok(None);
    }
    let exponents: Vec<(Basic, Rat)> = nodes
        .iter()
        .filter_map(|p| p.args()[1].as_rational().map(|q| (p.clone(), q.clone())))
        .collect();
    let mut index: Int = Int::ONE;
    for (_, q) in &exponents {
        index = lcm(&index, &denom(q));
    }
    let y: Basic = unique_dummy("y");
    let mut rule: Vec<(Basic, Basic)> = Vec::new();
    for (p, q) in &exponents {
        let k: Rat = q * Rat::from(index.clone());
        rule.push((p.clone(), pw(&y, &Basic::integer(numer(&k)))?));
    }
    let h: Basic = xrep(f, &rule)?;
    if !rational_in(&h, &y) || !atoms(&h, &|e| is_root(e) && e.args()[0].has(x)).is_empty() {
        return Ok(None);
    }
    let elements = || -> PolyResult<(RationalFunction, RationalFunction)> {
        Ok((RationalFunction::from_expr(&h)?, RationalFunction::from_expr(&base)?))
    };
    let (r, b) = match elements() {
        Ok(found) => found,
        Err(e) if unsupported_constant(&e) || matches!(e, PolyError::ZeroDivision(_)) => return Ok(None),
        Err(e) => return Err(e),
    };
    let p: Option<TowerPoly> = TowerPoly::from_element(&r.numerator()?, &y)?;
    let q: Option<TowerPoly> = TowerPoly::from_element(&r.denominator()?, &y)?;
    let (Some(p), Some(q)) = (p, q) else {
        return Ok(None);
    };
    if b.has(std::slice::from_ref(&y)) {
        return Ok(None);
    }
    let n: usize = small(&index)? as usize;
    let modulus: TowerPoly = TowerPoly::monomial(&y, n, &rf(1)).sub(&TowerPoly::ground(&b, &y)?)?;
    let inverse: TowerPoly = match q.invert(&modulus) {
        Ok(inverse) => inverse,
        Err(e) if is_value_or_zero_division(&e) => return Ok(None),
        Err(e) => return Err(e),
    };
    let reduced: TowerPoly = p.mul(&inverse)?.rem(&modulus)?;
    let components: Vec<Basic> = (0..n)
        .map(|j| reduced.nth(j as i64).as_expr())
        .collect::<PolyResult<_>>()?;
    Ok(Some(Split { base, n, components }))
}

// ---------------------------------------------------------------------
// the tower

/// The tower of the integrand: `ft = ytilde**N` in `k[t]` with `ytilde = y*bd` and
/// the components `G[j]` of `ytilde**j` (`_Tower`).
struct Tower {
    de: DifferentialExtension,
    n: usize,
    ft: TowerPoly,
    bd: TowerPoly,
    g: Vec<RationalFunction>,
}

/// The radicand `B` and the components `G` of the integrand in a tower `DE` whose top
/// generator `B` involves (`_Field`).
struct Field {
    de: DifferentialExtension,
    b: RationalFunction,
    g: Vec<RationalFunction>,
}

/// The towers of the components and the radicand, in the orders of `handle_first`
/// (none when the radicand does not involve the top generator, or that is not a
/// primitive, hyperexponential or hypertangent monomial): the generator `_fields`, one
/// tower at a time by [`Fields::advance`].
struct Fields<'a> {
    x: &'a Basic,
    rewrite_complex: Option<bool>,
    orders: std::vec::IntoIter<&'a str>,
    z: Vec<Basic>,
    w: Basic,
    e: Basic,
}

impl<'a> Fields<'a> {
    fn new(
        split: &Split,
        x: &'a Basic,
        handle_first: &'a str,
        rewrite_complex: Option<bool>,
    ) -> PolyResult<Fields<'a>> {
        let z: Vec<Basic> = (0..split.n).map(|_| unique_dummy("z")).collect();
        let w: Basic = unique_dummy("w");
        let mut terms: Vec<Basic> = Vec::new();
        for (g, zj) in split.components.iter().zip(&z) {
            terms.push(mul(&[g.clone(), zj.clone()])?);
        }
        terms.push(mul(&[split.base.clone(), w.clone()])?);
        let e: Basic = add(&terms)?;
        let mut orders: Vec<&'a str> = vec![handle_first];
        orders.extend(["log", "exp"].into_iter().filter(|h| *h != handle_first));
        Ok(Fields {
            x,
            rewrite_complex,
            orders: orders.into_iter(),
            z,
            w,
            e,
        })
    }

    /// The next tower, `None` after the last one.
    fn advance(&mut self) -> PolyResult<Option<Field>> {
        let mut placeholders: Vec<Basic> = self.z.clone();
        placeholders.push(self.w.clone());
        for order in self.orders.by_ref() {
            let de: DifferentialExtension =
                match DifferentialExtension::new(&self.e, self.x, order, true, self.rewrite_complex) {
                    Ok(de) => de,
                    Err(error) if unsupported_constant(&error) => continue,
                    Err(error) => return Err(error),
                };
            if !matches!(de.case, Case::Exp | Case::Primitive | Case::Tan) {
                continue;
            }
            let element: RationalFunction = de.fa.as_element()?.div(&de.fd.as_element()?)?;
            let b: RationalFunction = element.diff(&self.w)?;
            if !b.has(std::slice::from_ref(&de.t)) || b.has(&placeholders) {
                continue;
            }
            let g: Vec<RationalFunction> = self.z.iter().map(|zj| element.diff(zj)).collect::<PolyResult<_>>()?;
            if g.iter().any(|gj| gj.has(&placeholders)) {
                continue;
            }
            return Ok(Some(Field { de, b, g }));
        }
        Ok(None)
    }
}

/// The greatest common divisor of two indices.
fn index_gcd(a: usize, b: usize) -> usize {
    let (mut a, mut b): (usize, usize) = (a, b);
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a
}

/// The gcd of `N` and the multiplicities of the factors of the numerator and the
/// denominator of `B` in `t` (those of `b_n b_d^{N-1}`, since `N - 1` is prime to `N`)
/// (`_common_multiplicity`).
fn common_multiplicity(b: &RationalFunction, t: &Basic, n: usize) -> PolyResult<usize> {
    let mut common: usize = n;
    let (bn, bd) = frac_in(b, t, false)?;
    for part in [bn, bd] {
        for (p, m) in part.sqf_list().1 {
            if p.degree(None) > 0 {
                common = index_gcd(common, m);
            }
        }
    }
    Ok(common)
}

/// The tower of the components and the radicand (`None` when the radicand does
/// not involve its top generator, or the top generator is not a primitive,
/// hyperexponential or hypertangent monomial, or the multiplicities of the
/// radicand share a factor with `N`) (`_tower`).
fn tower_of(split: &Split, x: &Basic, handle_first: &str, rewrite_complex: Option<bool>) -> PolyResult<Option<Tower>> {
    let n: usize = split.n;
    let mut fields: Fields = Fields::new(split, x, handle_first, rewrite_complex)?;
    while let Some(Field { de, b, g }) = fields.advance()? {
        if common_multiplicity(&b, &de.t, n)? != 1 {
            continue;
        }
        let (bn, bd) = frac_in(&b, &de.t, false)?;
        let ft: TowerPoly = bn.mul(&bd.pow(n - 1))?;
        let bd_element: RationalFunction = bd.as_element()?;
        let mut scaled: Vec<RationalFunction> = Vec::new();
        for (j, gj) in g.iter().enumerate() {
            scaled.push(gj.div(&bd_element.pow(j as i64)?)?);
        }
        return Ok(Some(Tower {
            de,
            n,
            ft,
            bd,
            g: scaled,
        }));
    }
    Ok(None)
}

/// An element of the tower as a function of `x` (`_back`).
fn back(e: &RationalFunction, de: &DifferentialExtension) -> R {
    let expr: Basic = subs_seq(&subs_seq(&e.as_expr()?, &de.backsubstitutions()?)?, &de.backsubs)?;
    de.restore_hyperbolic(&de.restore_sincos(&expr, false)?, false)
}

// ---------------------------------------------------------------------
// polynomials of k[t]

/// `p` without the irreducible factors of `primes` (`_without`).
fn without(p: &TowerPoly, primes: &TowerPoly) -> PolyResult<TowerPoly> {
    let mut p: TowerPoly = p.clone();
    let mut g: TowerPoly = p.gcd(primes)?;
    while g.degree(None) > 0 {
        p = p.exquo(&g)?;
        g = p.gcd(&g)?;
    }
    Ok(p)
}

/// `(P, E)`: `P/E` (in lowest terms, `deg P < deg E`) is the part of `num/den` with
/// poles at the roots of `primes` (`_polar_part`).
fn polar_part(num: &TowerPoly, den: &TowerPoly, primes: &TowerPoly) -> PolyResult<(TowerPoly, TowerPoly)> {
    let t: &Basic = &den.gen;
    let rest: TowerPoly = without(den, primes)?;
    let e: TowerPoly = den.exquo(&rest)?;
    if e.degree(None) <= 0 {
        return Ok((TowerPoly::zero(t), TowerPoly::one(t)));
    }
    let p: TowerPoly = num.mul(&rest.invert(&e)?)?.rem(&e)?;
    if p.is_zero() {
        return Ok((p, TowerPoly::one(t)));
    }
    p.cancel(&e)
}

/// The reduced polar part `P/V` (`V` square-free) of the constant residues, `rho`
/// (`rho(theta)` the `Np`-th power of the residues above a root `theta` of `V`) and
/// the monic polynomial `R` of the values of `rho` (constant coefficients).
struct ConstantResidues {
    p: TowerPoly,
    v: TowerPoly,
    rho: TowerPoly,
    r: TowerPoly,
}

/// The residues of `H*z` at the unramified normal places: the kind, and the data
/// of the constant ones (`_Residues`).
struct Residues {
    kind: ResidueKind,
    data: Option<ConstantResidues>,
}

impl Residues {
    fn of(kind: ResidueKind) -> Residues {
        Residues { kind, data: None }
    }
}

/// The residues of `H*z` (`Dz/z = a`, `z**Np = Fz`) at the places of `K(z)` above the
/// normal primes which do not divide `ramified` (unramified there), after the
/// twisted Hermite reduction of `H` for the operator `h -> Dh + a*h`: all zero, all
/// constant (one at least nonzero) or one of them not a constant. `None` when the
/// reduction does not end (`_normal_residues`).
fn normal_residues(
    h: &RationalFunction,
    a: &RationalFunction,
    ramified: &TowerPoly,
    fz: &TowerPoly,
    np: usize,
    de: &DifferentialExtension,
) -> PolyResult<Option<Residues>> {
    let t: &Basic = &de.t;
    let (ha, hd) = frac_in(h, t, false)?;
    let (normal, _) = splitfactor(&hd, de, false)?;
    let e0: TowerPoly = without(&normal, ramified)?;
    if e0.degree(None) <= 0 {
        return Ok(Some(Residues::of(ResidueKind::Zero)));
    }
    let (aa, ad) = frac_in(a, t, false)?;
    let (mut p, mut e) = polar_part(&ha, &hd, &e0)?;
    let mut ended: bool = false;
    for _ in 0..MAX_STEPS {
        crate::timeout::check()?;
        if p.is_zero() {
            return Ok(Some(Residues::of(ResidueKind::Zero)));
        }
        let (_, factors) = e.sqf_list();
        let Some(m) = factors.iter().map(|(_, k)| *k).max() else {
            return Err(PolyError::Value("max() arg is an empty sequence".to_string()));
        };
        if m <= 1 {
            ended = true;
            break;
        }
        let v: TowerPoly = factors
            .into_iter()
            .find(|(_, k)| *k == m)
            .map(|(q, _)| q)
            .expect("the factor of the highest multiplicity");
        let u: TowerPoly = e.exquo(&v.pow(m))?;
        let dv: TowerPoly = derivation(&v, de, false)?;
        let order: RationalFunction = rf(m as i64 - 1);
        // Hermite's step for the twisted operator: L(B/V**(m - 1)) has the
        // polar term -(m - 1)*B*DV/V**m (a is regular at V), which cancels
        // P/E at V**m for B = -P/((m - 1)*U*DV) modulo V
        let b: TowerPoly = p.neg().mul(&u.mul(&dv)?.mul_ground(&order).invert(&v)?)?.rem(&v)?;
        let db: TowerPoly = derivation(&b, de, false)?;
        let num_l: TowerPoly = ad
            .mul(&db.mul(&v)?.sub(&b.mul(&dv)?.mul_ground(&order))?)?
            .add(&aa.mul(&b)?.mul(&v)?)?;
        let den_l: TowerPoly = ad.mul(&v.pow(m))?;
        (p, e) = polar_part(&p.mul(&den_l)?.sub(&num_l.mul(&e)?)?, &e.mul(&den_l)?, &e0)?;
    }
    if !ended {
        return Ok(None);
    }
    if p.is_zero() {
        return Ok(Some(Residues::of(ResidueKind::Zero)));
    }
    // the residue at a place above a root theta of E is (P/DE)(theta)*z(P)
    // with z(P)**Np = Fz(theta): its Np-th power is rho(theta)
    let d_e: TowerPoly = derivation(&e, de, false)?;
    let rho: TowerPoly = p.pow(np).mul(fz)?.mul(&d_e.pow(np).invert(&e)?)?.rem(&e)?;
    let z: Basic = unique_dummy("z");
    let shifted: TowerPoly = rho.sub(&TowerPoly::ground(&RationalFunction::generator(&z), t)?)?;
    let r: TowerPoly = TowerPoly::from_element_strict(&e.resultant(&shifted)?, &z)?.monic()?;
    if derivation(&r, de, false)?.is_zero() {
        return Ok(Some(Residues {
            kind: ResidueKind::Constant,
            data: Some(ConstantResidues { p, v: e, rho, r }),
        }));
    }
    Ok(Some(Residues::of(ResidueKind::Nonconstant)))
}

/// The polynomials `p` of the units `u = z - p` for the constant residues, one for each
/// value `r**Np` of the `Np`-th powers of the residues: `u` vanishes at the places above
/// the roots `theta` of `Vr` where the residue is `r` (`z(P) = beta(theta)` there; at the
/// other places above `theta` it is `(1 - zeta**k)*beta(theta)`, not zero) and nowhere
/// else among the unramified normal places, so that a multiple of the component of
/// `Du/u` has the residues of the integrand at these places (`u` may vanish to a higher
/// order `m` there, the same at all of them: `p**Np - Fz` is `Vr**m` times a unit);
/// `None` when a value is not rational, `r` is not in the field of the tower or no such
/// `p` is found ([`residue_unit`]). For `jp != 1` the units are `w - p` instead (`w**Np =
/// ft`, `z = w**jp/b`): `z - p` would vanish at the places where `w` is any of the `jp`-th
/// roots of `b*beta`, `w - p` at the one where `w = (b*beta)**a/ft**e` (`a*jp - e*Np = 1`)
/// (`_residue_units`).
fn residue_units(
    residues: &Residues,
    fz: &TowerPoly,
    np: usize,
    jp: usize,
    b: &TowerPoly,
    ft: &TowerPoly,
    ramified: &TowerPoly,
    de: &DifferentialExtension,
) -> PolyResult<Option<Vec<RationalFunction>>> {
    let Some(ConstantResidues { p, v, rho, r: big_r }) = &residues.data else {
        return Ok(None);
    };
    let Some(zeta) = zeta(np)? else {
        return Ok(None);
    };
    let t: &Basic = &de.t;
    let values: Vec<RationalFunction> = rational_roots(big_r)?;
    if values.len() as i64 != big_r.degree(None) {
        return Ok(None);
    }
    let dv: TowerPoly = derivation(v, de, false)?;
    let mut units: Vec<RationalFunction> = Vec::new();
    let mut distinct: Vec<RationalFunction> = Vec::new();
    for value in values {
        if !distinct.contains(&value) {
            distinct.push(value);
        }
    }
    for value in &distinct {
        let vr: TowerPoly = v.gcd(&rho.sub(&TowerPoly::ground(value, t)?)?)?;
        if vr.degree(None) <= 0 {
            continue;
        }
        let Some(r) = constant_root(value, np)? else {
            return Ok(None);
        };
        // the residue (P/DV)(theta)*z(P) is r where z(P) = r*DV(theta)/P(theta)
        let beta: TowerPoly = dv.mul_ground(&r).mul(&p.invert(&vr)?)?.rem(&vr)?;
        let unit: Option<TowerPoly> = if jp == 1 {
            residue_unit(&beta, &vr, fz, np, &zeta, ramified, de)?
        } else {
            let a: usize = (1..np)
                .find(|k| (k * jp) % np == 1)
                .expect("jp is prime to the index of its component");
            let e: usize = (a * jp - 1) / np;
            let target = || -> PolyResult<TowerPoly> { b.mul(&beta)?.pow(a).mul(&ft.pow(e).invert(&vr)?)?.rem(&vr) };
            match target() {
                Ok(target) => residue_unit(&target, &vr, ft, np, &zeta, ramified, de)?,
                Err(error) if is_value_or_zero_division(&error) => return Ok(None),
                Err(error) => return Err(error),
            }
        };
        let Some(unit) = unit else {
            return Ok(None);
        };
        units.push(unit.as_element()?);
    }
    Ok(Some(units))
}

/// `(Q/V**m, m)` with `m` the largest power of `V` dividing `Q` (`_vanishing_order`).
fn vanishing_order(q: TowerPoly, v: &TowerPoly) -> PolyResult<(TowerPoly, usize)> {
    let mut q: TowerPoly = q;
    let mut m: usize = 0;
    loop {
        crate::timeout::check()?;
        let (quotient, remainder) = q.div(v)?;
        if !remainder.is_zero() {
            return Ok((q, m));
        }
        q = quotient;
        m += 1;
    }
}

/// A polynomial `p` with `p = zeta**k*beta` modulo `Vr` (the same `k` at every root) and
/// `p**Np - Fz = Vr**m*Q`, `m > 0` and `Q` prime to `Vr` and a unit at the unramified
/// normal places: `z - p` vanishes to the order `m` at the places above the roots of
/// `Vr` where `z = zeta**k*beta`, and nowhere else among the unramified normal places
/// (at the other places above a root it is `(zeta**i - zeta**k)*beta(theta)`, not
/// zero). `None` when none of the candidates is one (`_residue_unit`).
///
/// The candidates (a search for a principal divisor `m*D_r` plus places of `S`, of the
/// form `z - p`): `beta` itself; its Hensel lifts `beta_i` with `beta_i**Np = Fz` modulo
/// `Vr**i` (`p` is `beta_i` when `deg p < i*deg Vr` and `Vr**i` divides `p**Np - Fz`); the
/// truncations of the expansions of `z` at infinity and, for an exponential, at `t = 0`
/// (`p**Np - Fz` of a lower degree than `Fz`: completing the square for `Np = 2`).
fn residue_unit(
    beta: &TowerPoly,
    vr: &TowerPoly,
    fz: &TowerPoly,
    np: usize,
    zeta: &RationalFunction,
    ramified: &TowerPoly,
    de: &DifferentialExtension,
) -> PolyResult<Option<TowerPoly>> {
    let gens: Vec<Basic> = lower_generators(de);
    let index: i64 = np as i64;
    let mut candidates: Vec<TowerPoly> = vec![beta.clone()];
    // Hensel's lifting: beta_(i+1) = beta_i - (beta_i**Np - Fz)/(Np*beta_i**(Np - 1))
    // modulo Vr**(i + 1)
    let steps: i64 = (fz.degree(None) / vr.degree(None).max(1) + 2).min(12);
    let mut lifted: TowerPoly = beta.clone();
    let mut modulus: TowerPoly = vr.clone();
    for _ in 0..steps {
        crate::timeout::check()?;
        modulus = modulus.mul(vr)?;
        let inverse: TowerPoly = match lifted.pow(np - 1).mul_ground(&rf(index)).invert(&modulus) {
            Ok(inverse) => inverse,
            Err(e) if is_value_or_zero_division(&e) => break,
            Err(e) => return Err(e),
        };
        lifted = lifted.sub(&lifted.pow(np).sub(fz)?.mul(&inverse)?)?.rem(&modulus)?;
        if !candidates.contains(&lifted) {
            candidates.push(lifted.clone());
        }
    }
    let mut places: Vec<(RationalFunction, i64, bool)> = Vec::new();
    let delta: i64 = fz.degree(None);
    if delta % index == 0 {
        places.push((fz.LC(), delta / index, true));
    }
    if de.case == Case::Exp {
        let (low, c) = leading(fz, false);
        if low % index == 0 {
            places.push((c, low / index, false));
        }
    }
    for (c, order, at_infinity) in places {
        let NthRoot::Found(gamma) = nth_root(&c, np, &gens)? else {
            continue;
        };
        for k in 0..index {
            let branch: RationalFunction = gamma.mul(&zeta.pow(k)?)?;
            for p in truncated_roots(fz, np, &branch, order, at_infinity, fz.degree(None))? {
                if !candidates.contains(&p) {
                    candidates.push(p);
                }
            }
        }
    }
    for p in candidates {
        let mut expands: bool = false;
        for k in 0..index {
            if p.sub(&beta.mul_ground(&zeta.pow(k)?))?.rem(vr)?.is_zero() {
                expands = true;
                break;
            }
        }
        if !expands {
            continue;
        }
        let (q, m) = vanishing_order(p.pow(np).sub(fz)?, vr)?;
        if m > 0 && q.gcd(vr)?.degree(None) <= 0 && is_s_unit(&q, de, Some(ramified))? {
            return Ok(Some(p));
        }
    }
    Ok(None)
}

/// The generators of the tower below the top one.
fn lower_generators(de: &DifferentialExtension) -> Vec<Basic> {
    de.T.iter().filter(|v| **v != de.t).cloned().collect()
}

// ---------------------------------------------------------------------
// the places above the special polynomials and infinity

/// An `n`-th root of the rational number `c` in the field of the tower (`I` and the
/// square roots of integers) (`_constant_root`).
fn constant_root(c: &RationalFunction, n: usize) -> PolyResult<Option<RationalFunction>> {
    let Some(q) = c.as_fraction() else {
        return if n == 2 { gaussian_square_root(c) } else { Ok(None) };
    };
    if q.is_zero() {
        return Ok(None);
    }
    let (a, b) = (numer(&q), denom(&q));
    if n == 2 {
        // sqrt(a/b) = sqrt(a*b)/b, sqrt of a negative number through I
        let root: Basic = mul(&[
            pw(&Basic::integer(&a * &b), &small_rational(1, 2))?,
            pw(&Basic::integer(b), &int(-1))?,
        ])?;
        return match RationalFunction::from_expr(&root) {
            Ok(r) => Ok(Some(r)),
            Err(e) if unsupported_constant(&e) => Ok(None),
            Err(e) => Err(e),
        };
    }
    if is_negative(&a) && n % 2 == 0 {
        return Ok(None);
    }
    // (the Python rounds floating roots and tries the neighbours)
    let index: Int = Int::from(n);
    let (ra, exact_a) = crate::core::intfunc::integer_nthroot(&abs(&a), &index)?;
    let (rb, exact_b) = crate::core::intfunc::integer_nthroot(&b, &index)?;
    if !exact_a || !exact_b {
        return Ok(None);
    }
    let root: Rat = Rat::from(if is_negative(&a) { -ra } else { ra }) / Rat::from(rb);
    Ok(Some(RationalFunction::from_fraction(&root)))
}

/// A square root of `c = a + b*I` (`a`, `b` rational, `b != 0`) in the field of the tower:
/// `sqrt((m + a)/2) + I*sign(b)*sqrt((m - a)/2)` with `m = |c|` when `m` is rational (its
/// square is `a + I*|b|*sign(b)`); `None` otherwise (`_gaussian_square_root`).
fn gaussian_square_root(c: &RationalFunction) -> PolyResult<Option<RationalFunction>> {
    let i: RationalFunction = RationalFunction::imaginary_unit();
    let conjugate: RationalFunction = c.conjugate_i()?;
    let a: Option<Rat> = c.add(&conjugate)?.div(&rf(2))?.as_fraction();
    let b: Option<Rat> = c.sub(&conjugate)?.div(&i.mul(&rf(2))?)?.as_fraction();
    let (Some(a), Some(b)) = (a, b.filter(|b| !b.is_zero())) else {
        return Ok(None);
    };
    let m2: Rat = &a * &a + &b * &b;
    let m: Rat = Rat::from(isqrt(&numer(&m2))) / Rat::from(isqrt(&denom(&m2)));
    if &m * &m != m2 {
        return Ok(None);
    }
    let two: Rat = Rat::from(Int::from(2));
    let mut parts: Vec<RationalFunction> = Vec::new();
    for v in [(&m + &a) / &two, (&m - &a) / &two] {
        if v.is_zero() {
            parts.push(rf(0));
            continue;
        }
        let Some(root) = constant_root(&RationalFunction::from_fraction(&v), 2)? else {
            return Ok(None);
        };
        parts.push(root);
    }
    let sign: RationalFunction = rf(if rat_is_negative(&b) { -1 } else { 1 });
    let root: RationalFunction = parts[0].add(&i.mul(&parts[1])?.mul(&sign)?)?;
    Ok(if root.pow(2)? == *c { Some(root) } else { None })
}

/// An `n`-th root in `k` over the algebraic closure of the constants
/// ([`nth_root`]).
enum NthRoot {
    /// Not an `n`-th power.
    NotAPower,
    /// A power whose root is not in the field of the tower.
    Outside,
    Found(RationalFunction),
}

/// [`NthRoot::NotAPower`] when `beta` (an element of `k`, a rational function of
/// `gens` over the constants) is not an `n`-th power in `k` over the algebraic
/// closure of the constants (a square-free factor in one of `gens` has a
/// multiplicity which `n` does not divide); `gamma` with `gamma**n == beta`
/// otherwise ([`NthRoot::Outside`] when the root of the constant factor is not in
/// the field of the tower) (`_nth_root`).
fn nth_root(beta: &RationalFunction, n: usize, gens: &[Basic]) -> PolyResult<NthRoot> {
    let Some(root) = power_of_factors(beta, n, gens)? else {
        return Ok(NthRoot::NotAPower);
    };
    let rest: RationalFunction = beta.div(&root.pow(n as i64)?)?;
    if rest.has(gens) {
        // not reached: the factors in every generator were taken out
        return Ok(NthRoot::Outside);
    }
    Ok(match constant_root(&rest, n)? {
        None => NthRoot::Outside,
        Some(c) => NthRoot::Found(root.mul(&c)?),
    })
}

/// The product of the square-free factors of `beta` in every one of `gens`, each to its
/// multiplicity over `n`; `None` when `n` does not divide a multiplicity (the common loop
/// of `_nth_root` and `_power_part`).
fn power_of_factors(beta: &RationalFunction, n: usize, gens: &[Basic]) -> PolyResult<Option<RationalFunction>> {
    let mut root: RationalFunction = rf(1);
    for v in gens {
        let rest: RationalFunction = beta.div(&root.pow(n as i64)?)?;
        if !rest.has(std::slice::from_ref(v)) {
            continue;
        }
        for (part, sign) in [(rest.numerator()?, 1i64), (rest.denominator()?, -1i64)] {
            let p: TowerPoly = TowerPoly::from_element_strict(&part, v)?;
            let (_, factors) = p.sqf_list();
            for (factor, m) in &factors {
                if factor.degree(None) <= 0 {
                    continue;
                }
                if m % n != 0 {
                    return Ok(None);
                }
                root = root.mul(&factor.as_element()?.pow(sign * (m / n) as i64)?)?;
            }
        }
    }
    Ok(Some(root))
}

/// Whether `p` is a nonzero element of `k` times special polynomials (a unit at the
/// normal places), and times powers of the factors of `allowed`: for `u = w - gs`
/// with norm `p`, the places above a ramified prime are fixed by `sigma`, so that
/// `u/sigma(u)` is a unit there and `pi_1(Du/u) = D log(u/sigma(u))/2` has no residue
/// there (`_is_S_unit`).
fn is_s_unit(p: &TowerPoly, de: &DifferentialExtension, allowed: Option<&TowerPoly>) -> PolyResult<bool> {
    if p.is_zero() {
        return Ok(false);
    }
    let mut p: TowerPoly = p.clone();
    if let Some(allowed) = allowed {
        loop {
            let common: TowerPoly = p.gcd(allowed)?;
            if common.degree(None) <= 0 {
                break;
            }
            p = p.exquo(&common)?;
        }
    }
    let (normal, _) = splitfactor(&p, de, false)?;
    Ok(normal.degree(None) <= 0)
}

/// The truncations `p` of the expansion of one branch `w` of `ft**(1/Np)` at infinity
/// (`gamma*t**order` and the next lower powers) or at `t = 0` (`gamma*t**order` and the
/// next higher powers): each step makes `ft - p**Np` vanish to one more order there,
/// as completing the square does for `Np = 2` (`_truncated_roots`).
fn truncated_roots(
    ft: &TowerPoly,
    np: usize,
    gamma: &RationalFunction,
    order: i64,
    at_infinity: bool,
    steps: i64,
) -> PolyResult<Vec<TowerPoly>> {
    let t: &Basic = &ft.gen;
    let mut p: TowerPoly = TowerPoly::monomial(t, order as usize, gamma);
    let mut found: Vec<TowerPoly> = vec![p.clone()];
    let scale: RationalFunction = gamma.pow(np as i64 - 1)?.mul(&rf(np as i64))?.invert()?;
    let top: i64 = np as i64 * order;
    for i in 1..=steps {
        if at_infinity && order - i < 0 {
            break;
        }
        crate::timeout::check()?;
        let r: TowerPoly = ft.sub(&p.pow(np))?;
        let shift: i64 = if at_infinity { -i } else { i };
        let c: RationalFunction = r.nth(top + shift);
        p = p.add(&TowerPoly::monomial(t, (order + shift) as usize, &c.mul(&scale)?))?;
        found.push(p.clone());
    }
    Ok(found)
}

/// A place of `K` in `S` which splits completely in `K(w)`: above the root `root` of a
/// special polynomial (`t = 0` of an exponential, `t = +-I` of a tangent) or above
/// infinity (`root` is `None`). At its `Np` places `w` is `zeta**k*gamma*s**order + ...` (`s
/// = t - root`, or `1/t` at infinity, where `order` is minus the degree of `ft` over
/// `Np`) (`_Orbit`).
struct Orbit {
    root: Option<RationalFunction>,
    order: i64,
    gamma: RationalFunction,
}

/// `p(t + rho)` (`_shift`).
fn shift(p: &TowerPoly, rho: &RationalFunction) -> PolyResult<TowerPoly> {
    let t: &Basic = &p.gen;
    let linear: TowerPoly = TowerPoly::from_list(&[rf(1), rho.clone()], t);
    let mut found: TowerPoly = TowerPoly::zero(t);
    for c in p.all_coeffs() {
        found = found.mul(&linear)?.add(&TowerPoly::ground(&c, t)?)?;
    }
    Ok(found)
}

/// The order of `p` (nonzero) at `t = root` (at infinity for `None`: minus the degree)
/// and the coefficient of its leading term there (`_valuation`).
fn valuation(p: &TowerPoly, root: Option<&RationalFunction>) -> PolyResult<(i64, RationalFunction)> {
    match root {
        None => Ok((-p.degree(None), p.LC())),
        Some(root) => Ok(leading(&shift(p, root)?, false)),
    }
}

/// A primitive `n`-th root of unity in the field of the tower (`n = 2, 3, 4, 6`; `None`
/// for the others) (`_zeta`).
fn zeta(n: usize) -> PolyResult<Option<RationalFunction>> {
    let sixth = |real: i64| -> R {
        let root: Basic = mul(&[Basic::imaginary_unit(), pw(&int(3), &small_rational(1, 2))?])?;
        mul(&[add(&[int(real), root])?, small_rational(1, 2)])
    };
    let found: Basic = match n {
        2 => int(-1),
        3 => sixth(-1)?,
        4 => Basic::imaginary_unit(),
        6 => sixth(1)?,
        _ => return Ok(None),
    };
    Ok(Some(RationalFunction::from_expr(&found)?))
}

/// The places above the special polynomials and above infinity which split
/// completely in `K(w)`, `w**Np == ft` (Kummer theory: an unramified place splits
/// completely when the leading coefficient of `ft` there is an `Np`-th power in the
/// residue field); `None` when one of these roots is not in the field of the tower
/// (`_free_orbits`).
fn free_orbits(ft: &TowerPoly, np: usize, de: &DifferentialExtension) -> PolyResult<Option<Vec<Orbit>>> {
    let gens: Vec<Basic> = lower_generators(de);
    let index: i64 = np as i64;
    let mut roots: Vec<Option<RationalFunction>> = match de.case {
        Case::Exp => vec![Some(rf(0))],
        Case::Tan => {
            let i: RationalFunction = RationalFunction::imaginary_unit();
            vec![Some(i.clone()), Some(i.neg())]
        }
        _ => Vec::new(),
    };
    roots.push(None);
    let mut orbits: Vec<Orbit> = Vec::new();
    for root in roots {
        let (mu, c) = valuation(ft, root.as_ref())?;
        if mu % index != 0 {
            continue;
        }
        match nth_root(&c, np, &gens)? {
            NthRoot::NotAPower => {}
            NthRoot::Outside => return Ok(None),
            NthRoot::Found(gamma) => orbits.push(Orbit {
                root,
                order: mu / index,
                gamma,
            }),
        }
    }
    Ok(Some(orbits))
}

/// The truncations `p` of the expansion of `w` at the places of `orbit` whose `w - p` is
/// an `S`-unit (`ft - p**Np` a unit at the unramified normal places)
/// (`_orbit_candidates`).
fn orbit_candidates(
    ft: &TowerPoly,
    np: usize,
    orbit: &Orbit,
    ramified: &TowerPoly,
    de: &DifferentialExtension,
) -> PolyResult<Vec<TowerPoly>> {
    let steps: i64 = ft.degree(None);
    let truncations: Vec<TowerPoly> = match &orbit.root {
        None => truncated_roots(ft, np, &orbit.gamma, -orbit.order, true, steps)?,
        Some(root) => {
            let back: RationalFunction = root.neg();
            truncated_roots(&shift(ft, root)?, np, &orbit.gamma, orbit.order, false, steps)?
                .iter()
                .map(|p| shift(p, &back))
                .collect::<PolyResult<_>>()?
        }
    };
    let mut found: Vec<TowerPoly> = Vec::new();
    for p in truncations {
        if !found.contains(&p) && is_s_unit(&ft.sub(&p.pow(np))?, de, Some(ramified))? {
            found.push(p);
        }
    }
    Ok(found)
}

/// The `zeta**jp`-component of the divisor of `u = w - p` on the places `P_k` of `orbit`
/// (`w = zeta**k*gamma*s**order + ...` at `P_k`), `sum_k zeta**(-jp*k)*ord_(P_k)(u)`. When
/// the leading term of `p` there is `zeta**k0*gamma*s**order`, `u` has the order `e =
/// order` at the places `P_k`, `k != k0`, and `v - (Np - 1)*e` at `P_k0` (`v` the order of the
/// norm `p**Np - ft`): the component is `(v - Np*e)*zeta**(-jp*k0)`; otherwise the orders
/// are all equal and the component is zero (`_eigencomponent`).
fn eigencomponent(
    p: &TowerPoly,
    ft: &TowerPoly,
    np: usize,
    jp: usize,
    orbit: &Orbit,
    zeta: &RationalFunction,
) -> PolyResult<RationalFunction> {
    if p.is_zero() {
        return Ok(rf(0));
    }
    let (order, c) = valuation(p, orbit.root.as_ref())?;
    if order != orbit.order {
        return Ok(rf(0));
    }
    let norm: TowerPoly = p.pow(np).sub(ft)?;
    if norm.is_zero() {
        return Ok(rf(0));
    }
    let (v, _) = valuation(&norm, orbit.root.as_ref())?;
    let index: i64 = np as i64;
    for k in 0..index {
        if c == zeta.pow(k)?.mul(&orbit.gamma)? {
            let conjugate: RationalFunction = zeta.pow((-(jp as i64) * k).rem_euclid(index))?;
            return rf(v - index * orbit.order).mul(&conjugate);
        }
    }
    Ok(rf(0))
}

/// The indices of rows which form a basis of the span of `rows` (exact Gaussian
/// elimination over the constants) (`_rank_basis`).
fn rank_basis(rows: &[Vec<RationalFunction>]) -> PolyResult<Vec<usize>> {
    let mut basis: Vec<(Vec<RationalFunction>, usize)> = Vec::new();
    let mut chosen: Vec<usize> = Vec::new();
    for (index, row) in rows.iter().enumerate() {
        let mut r: Vec<RationalFunction> = row.clone();
        for (b, column) in &basis {
            if !r[*column].is_zero() {
                let factor: RationalFunction = r[*column].div(&b[*column])?;
                r = r
                    .iter()
                    .zip(b)
                    .map(|(u, v)| u.sub(&factor.mul(v)?))
                    .collect::<PolyResult<_>>()?;
            }
        }
        if let Some(pivot) = r.iter().position(|u| !u.is_zero()) {
            basis.push((r, pivot));
            chosen.push(index);
        }
    }
    Ok(chosen)
}

/// `S`-units `w - p` whose divisors have independent `zeta**jp`-components on the free
/// orbits of `S` (each free orbit adds one dimension to the `zeta**jp`-eigenspace of the
/// divisors, the other places of `S` none): the units found on every orbit, their
/// components on every orbit computed by [`eigencomponent`], and a basis of rows; with
/// `true` when they span the eigenspace (the rank is the number of free orbits),
/// `false` when they may not (the units of a higher degree in `w`, or a divisor of
/// infinite order on a curve of positive genus, are not searched; a root of unity or
/// of a leading coefficient is not in the field) (`_orbit_units`).
fn orbit_units(
    ft: &TowerPoly,
    np: usize,
    jp: usize,
    ramified: &TowerPoly,
    de: &DifferentialExtension,
) -> PolyResult<(Vec<TowerPoly>, bool)> {
    let Some(orbits) = free_orbits(ft, np, de)? else {
        return Ok((Vec::new(), false));
    };
    if orbits.is_empty() {
        return Ok((Vec::new(), true));
    }
    let Some(zeta) = zeta(np)? else {
        return Ok((Vec::new(), false));
    };
    let mut candidates: Vec<TowerPoly> = Vec::new();
    for orbit in &orbits {
        for p in orbit_candidates(ft, np, orbit, ramified, de)? {
            if !candidates.contains(&p) {
                candidates.push(p);
            }
        }
    }
    let mut rows: Vec<Vec<RationalFunction>> = Vec::new();
    for p in &candidates {
        let row: Vec<RationalFunction> = orbits
            .iter()
            .map(|orbit| eigencomponent(p, ft, np, jp, orbit, &zeta))
            .collect::<PolyResult<_>>()?;
        rows.push(row);
    }
    let chosen: Vec<usize> = rank_basis(&rows)?;
    let complete: bool = chosen.len() == orbits.len();
    Ok((chosen.into_iter().map(|i| candidates[i].clone()).collect(), complete))
}

/// The order and the coefficient of the leading term of the nonzero `p` at infinity
/// (the degree) or at `t = 0` (the lowest power) (`_leading`).
fn leading(p: &TowerPoly, at_infinity: bool) -> (i64, RationalFunction) {
    if at_infinity {
        return (p.degree(None), p.LC());
    }
    let (k, c) = p.ET();
    (k as i64, c)
}

// ---------------------------------------------------------------------
// one component

/// The integral of a component: `X*ytilde**j` plus, for each `(c, gs)` of `logs`, `c` times
/// the integral of the component of `Du/u`, `u = z - gs`, `z = ytilde**j/b` (the generator
/// of the field of the component with `z**Np` in `k[t]`); `Nonelementary` when it is
/// proved not to be elementary (`_Answer`).
enum Answer {
    Nonelementary,
    Elementary(ElementaryAnswer),
}

/// The fields of an elementary [`Answer`].
struct ElementaryAnswer {
    x: RationalFunction,
    logs: Vec<(RationalFunction, RationalFunction)>,
    b: RationalFunction,
}

/// The solution `h` in `K` of `Dh + a*h == g`, `None` when there is none
/// (`NotImplementedError` when it is not decided); the solution is checked exactly
/// (`_solve_rde`).
fn solve_rde(
    a: &RationalFunction,
    g: &RationalFunction,
    de: &mut DifferentialExtension,
) -> PolyResult<Option<RationalFunction>> {
    let (aa, ad) = frac_in(a, &de.t, false)?;
    let (ga, gd) = frac_in(g, &de.t, false)?;
    let (ya, yd) = match risch_de(&aa, &ad, &ga, &gd, de) {
        Ok(found) => found,
        Err(e) if is_non_elementary(&e) => return Ok(None),
        Err(e) => return Err(e),
    };
    let h: RationalFunction = ya.as_element()?.div(&yd.as_element()?)?;
    if !derivation_element(&h, de, false)?.add(&a.mul(&h)?)?.sub(g)?.is_zero() {
        return Err(PolyError::NotImplemented(
            "the Risch differential equation of a radical component returned a wrong solution".to_string(),
        ));
    }
    Ok(Some(h))
}

/// Decide `g == Dh + a*h + sum_i c_i*q_i` (`q_i*W**jp` the component of `D(u_i)/u_i`, `u_i =
/// W - gs_i` for `gs_i` in `units`, `W**Np = F`, `D(W**jp)/W**jp = a`) by the parametric
/// Risch differential equation; the answer `h*W**jp = (h/b)*ytilde**j` (`W` is `z =
/// ytilde**j/b` for `jp = 1`, `w = ytilde**d` and `b = 1` otherwise) (`_logarithmic_part`).
fn logarithmic_part(
    a: &RationalFunction,
    g: &RationalFunction,
    big_f: &TowerPoly,
    np: usize,
    jp: usize,
    units: Vec<RationalFunction>,
    b: RationalFunction,
    de: &mut DifferentialExtension,
) -> PolyResult<Option<Answer>> {
    let t: Basic = de.t.clone();
    let f: RationalFunction = big_f.as_element()?;
    let df: RationalFunction = derivation(big_f, de, false)?.as_element()?;
    let index: i64 = np as i64;
    let mut qs: Vec<RationalFunction> = Vec::new();
    for gs in &units {
        // 1/u = sum_i gs**(Np - 1 - i)*W**i/(f - gs**Np) and
        // Du = (Df/(Np*f))*W - D(gs): the coefficient of W**jp of Du/u
        let first: RationalFunction = df.div(&f.mul(&rf(index))?)?.mul(&gs.pow(index - jp as i64)?)?;
        let second: RationalFunction = derivation_element(gs, de, false)?.mul(&gs.pow(index - 1 - jp as i64)?)?;
        qs.push(first.sub(&second)?.div(&f.sub(&gs.pow(index)?)?)?);
    }
    let (aa, ad) = frac_in(a, &t, false)?;
    let mut right: Vec<(TowerPoly, TowerPoly)> = vec![frac_in(g, &t, false)?];
    for q in &qs {
        right.push(frac_in(q, &t, false)?);
    }
    let (hs, matrix) = param_risch_de(&aa, &ad, &right, de)?;
    let Some(v) = matrix.nullspace()?.into_iter().find(|v| !v.element(0).is_zero()) else {
        // Theorem (module documentation): the logarithmic part of an elementary
        // integral is a combination of the pi(Du_i/u_i); there is none
        return Ok(Some(Answer::Nonelementary));
    };
    let v = v.div(v.element(0))?;
    let cs: Vec<RationalFunction> = (0..qs.len()).map(|i| v.element(1 + i).neg()).collect();
    let mut x: RationalFunction = rf(0);
    for (i, (ha, hd)) in hs.iter().enumerate() {
        let h: RationalFunction = ha.as_element()?.div(&hd.as_element()?)?;
        x = x.add(&v.element(1 + qs.len() + i).mul(&h)?)?;
    }
    let mut check: RationalFunction = derivation_element(&x, de, false)?.add(&a.mul(&x)?)?.sub(g)?;
    for (c, q) in cs.iter().zip(&qs) {
        check = check.add(&c.mul(q)?)?;
    }
    if !check.is_zero() {
        return Err(PolyError::NotImplemented(
            "the parametric Risch differential equation returned a wrong solution".to_string(),
        ));
    }
    let logs: Vec<(RationalFunction, RationalFunction)> =
        cs.into_iter().zip(units).filter(|(c, _)| !c.is_zero()).collect();
    if !logs.is_empty() && zeta(np)?.is_none() {
        // the logarithms need the roots of unity of order Np
        return Ok(None);
    }
    Ok(Some(Answer::Elementary(ElementaryAnswer { x: x.div(&b)?, logs, b })))
}

/// The integral of the component `G[j]*ytilde**j` (`j > 0`) (`_component`).
fn component(tower: &mut Tower, j: usize) -> PolyResult<Option<Answer>> {
    let n: usize = tower.n;
    let ft: TowerPoly = tower.ft.clone();
    let g: RationalFunction = tower.g[j].clone();
    let de: &mut DifferentialExtension = &mut tower.de;
    let d: usize = index_gcd(j, n);
    let (np, jp) = (n / d, j / d);
    let f: RationalFunction = ft.as_element()?;
    let df: RationalFunction = derivation(&ft, de, false)?.as_element()?;
    let a: RationalFunction = rf(j as i64).mul(&df)?.div(&f.mul(&rf(n as i64))?)?;
    if let Some(x) = solve_rde(&a, &g, de)? {
        return Ok(Some(Answer::Elementary(ElementaryAnswer {
            x,
            logs: Vec::new(),
            b: rf(1),
        })));
    }
    // no part without logarithms: the component is (g*b)*z with z =
    // w**jp/b integral over k[t], z**Np = Fz, a generator of K(w) (jp is
    // prime to Np) on which sigma**jp' (jp*jp' = 1 modulo Np) acts as
    // z -> zeta*z: residues at the normal places, units of the form z - p
    let (_, factors) = ft.sqf_list();
    let mut b: TowerPoly = TowerPoly::one(&de.t);
    let mut ramified: TowerPoly = TowerPoly::one(&de.t);
    for (p, m) in &factors {
        b = b.mul(&p.pow((jp * m) / np))?;
        if (jp * m) % np != 0 {
            ramified = ramified.mul(p)?;
        }
    }
    let fz: TowerPoly = ft.pow(jp).exquo(&b.pow(np))?;
    let b_element: RationalFunction = b.as_element()?;
    let az: RationalFunction = a.sub(&derivation_element(&b_element, de, false)?.div(&b_element)?)?;
    let gz: RationalFunction = g.mul(&b_element)?;
    let Some(residues) = normal_residues(&gz, &az, &ramified, &fz, np, de)? else {
        return Ok(None);
    };
    let mut units: Vec<RationalFunction> = Vec::new();
    match residues.kind {
        // Liouville's theorem: the residues of an elementary integral at
        // the normal places are constants
        ResidueKind::Nonconstant => return Ok(Some(Answer::Nonelementary)),
        ResidueKind::Constant => {
            let Some(found) = residue_units(&residues, &fz, np, jp, &b, &ft, &ramified, de)? else {
                return Ok(None);
            };
            units.extend(found);
        }
        ResidueKind::Zero => {}
    }
    // the units z - p for jp = 1, w - p otherwise (z - p would vanish at
    // several places of an orbit)
    let (found_units, complete) = if jp == 1 {
        orbit_units(&fz, np, 1, &ramified, de)?
    } else {
        orbit_units(&ft, np, jp, &ramified, de)?
    };
    for p in &found_units {
        let unit: RationalFunction = p.as_element()?;
        if !units.contains(&unit) {
            units.push(unit);
        }
    }
    if units.is_empty() {
        if !complete {
            return Ok(None);
        }
        // Theorem (module documentation): no residue at a normal place and no
        // completely split place of S, so the logarithmic part of the
        // component is zero, and the Risch differential equation has no
        // solution in K
        return Ok(Some(Answer::Nonelementary));
    }
    let answer: Option<Answer> = if jp == 1 {
        logarithmic_part(&az, &gz, &fz, np, 1, units, b_element, de)?
    } else {
        logarithmic_part(&a, &g, &ft, np, jp, units, rf(1), de)?
    };
    if matches!(answer, Some(Answer::Nonelementary)) && !complete {
        // the units found may not span the logarithmic part: an answer
        // with them is right (checked), no answer proves nothing
        return Ok(None);
    }
    Ok(answer)
}

/// The integral of a component as a function of `x`; the logarithms of the conjugates
/// `zeta**k*w - gs` for `Np > 2` are added to `merged` (their argument and coefficient),
/// where those of the components of the same unit are collected (`_answer_expr`).
fn answer_expr(
    answer: &ElementaryAnswer,
    tower: &Tower,
    j: usize,
    base: &Basic,
    merged: &mut Vec<(Basic, RationalFunction)>,
) -> R {
    let (de, n) = (&tower.de, tower.n);
    let bd: RationalFunction = tower.bd.as_element()?;
    let mut result: Basic = mul(&[
        back(&answer.x.mul(&bd.pow(j as i64)?)?, de)?,
        pw(base, &small_rational(j as i64, n as i64))?,
    ])?;
    let i: RationalFunction = RationalFunction::imaginary_unit();
    let unit: [Basic; 1] = [Basic::imaginary_unit()];
    let d: usize = index_gcd(j, n);
    let (np, jp) = (n / d, j / d);
    for (c, gz) in &answer.logs {
        // u = z - gz with z = ytilde**j/b for jp = 1, written b*u = w - b*gz
        // with w = ytilde**d, the radical of the integrand; u = w - gz for
        // jp != 1
        let gs: RationalFunction = if jp == 1 { gz.mul(&answer.b)? } else { gz.clone() };
        let w: Basic = mul(&[
            back(&bd.pow(d as i64)?, de)?,
            pw(base, &small_rational(d as i64, n as i64))?,
        ])?;
        if np != 2 {
            // c*pi_jp(Du/u) = (c/Np)*sum_k zeta**(-jp*k)*D log(zeta**k*w - gs)
            let Some(zeta) = zeta(np)? else {
                return Err(PolyError::NotImplemented(format!("the roots of unity of order {}", np)));
            };
            let g: Basic = mul(&[int(-1), back(&gs, de)?])?;
            let index: i64 = np as i64;
            for k in 0..index {
                let argument: Basic = add(&[mul(&[back(&zeta.pow(k)?, de)?, w.clone()])?, g.clone()])?;
                let conjugate: RationalFunction = zeta.pow((-(jp as i64) * k).rem_euclid(index))?;
                let weight: RationalFunction = c.mul(&conjugate)?.div(&rf(index))?;
                match merged.iter_mut().find(|(known, _)| *known == argument) {
                    Some(entry) => entry.1 = entry.1.add(&weight)?,
                    None => merged.push((argument, weight)),
                }
            }
            continue;
        }
        // c*pi_1(Du/u) = (c/2)*D log(u/sigma(u)), u = w - gs, sigma(u) = -w - gs
        let r: RationalFunction = gs.div(&i)?;
        let ci: RationalFunction = c.mul(&i)?;
        let term: Basic = if gs.has(&unit) && !r.has(&unit) && !ci.has(&unit) {
            // gs = I*r: D log((w - I*r)/(w + I*r)) = 2*I*D atan(w/r), so the
            // term is I*c*atan(w/r) up to a constant, real for real w, r
            let quotient: Basic = mul(&[w, pw(&back(&r, de)?, &int(-1))?])?;
            mul(&[back(&ci, de)?, atan(&quotient)?])?
        } else {
            let g: Basic = back(&gs, de)?;
            let above: Basic = add(&[w.clone(), mul(&[int(-1), g.clone()])?])?;
            let quotient: Basic = mul(&[above, pw(&add(&[w, g])?, &int(-1))?])?;
            mul(&[mul(&[back(c, de)?, small_rational(1, 2)])?, log(&quotient)?])?
        };
        result = add(&[result, term])?;
    }
    Ok(result)
}

/// The integral of `f`, rational in `x`, the transcendental functions of the Risch
/// algorithm and one radical `B**(1/N)` whose radicand involves the top generator of
/// the tower, as [`risch_integrate_separate`] returns it: `(ans, i)` with `ans`
/// elementary and `i` a `NonElementaryIntegral` (proved: the components of the
/// integrand in the powers of the radical without an elementary integral) or 0;
/// `None` when the integrand is not of this kind or the integral is not decided (see
/// the module documentation) (`integrate_radical_tower`).
pub fn integrate_radical_tower(
    f: &Basic,
    x: &Basic,
    handle_first: &str,
    rewrite_complex: Option<bool>,
    conds: &str,
) -> PolyResult<Option<(Basic, Basic)>> {
    if polynomial_like(f, std::slice::from_ref(x), PolynomialKind::Algebraic) == Some(true) {
        return Ok(None);
    }
    let Some(split) = split(f, x)? else {
        return Ok(None);
    };
    match integrate(f, x, &split, handle_first, rewrite_complex, conds) {
        Err(e) if is_refusal(&e) => Ok(None),
        found => found,
    }
}

// WAVE24: owned by exponential (algebraic.rs: `pub fn parameter_cases` with this
// signature); the stub gives the generic antiderivative without the cases of the
// isolated values of the parameters.
fn parameter_cases(
    _f: &Basic,
    _x: &Basic,
    generic: &Basic,
    _parts: &[Basic],
    _handle_first: &str,
    _rewrite_complex: Option<bool>,
    _conds: &str,
) -> R {
    Ok(generic.clone())
}

/// `_integrate`.
fn integrate(
    f: &Basic,
    x: &Basic,
    split: &Split,
    handle_first: &str,
    rewrite_complex: Option<bool>,
    conds: &str,
) -> PolyResult<Option<(Basic, Basic)>> {
    let Some(mut tower) = tower_of(split, x, handle_first, rewrite_complex)? else {
        return reducible(f, x, split, handle_first, rewrite_complex, conds);
    };
    let mut elementary: Vec<Basic> = Vec::new();
    let mut rest: Vec<Basic> = Vec::new();
    if !tower.g[0].is_zero() {
        let (a, i) = risch_integrate_separate(&split.components[0], x, None, handle_first, rewrite_complex, conds)?;
        elementary.push(a);
        if matches!(i.head(), Head::NonElementaryIntegral) {
            rest.push(i.args()[0].clone());
        }
    }
    let mut merged: Vec<(Basic, RationalFunction)> = Vec::new();
    for j in 1..split.n {
        crate::timeout::check()?;
        if tower.g[j].is_zero() {
            continue;
        }
        match component(&mut tower, j)? {
            None => return Ok(None),
            Some(Answer::Nonelementary) => {
                let power: Basic = pw(&split.base, &small_rational(j as i64, split.n as i64))?;
                rest.push(mul(&[split.components[j].clone(), power])?);
            }
            Some(Answer::Elementary(answer)) => {
                elementary.push(answer_expr(&answer, &tower, j, &split.base, &mut merged)?);
            }
        }
    }
    for (argument, weight) in &merged {
        if !weight.is_zero() {
            elementary.push(mul(&[back(weight, &tower.de)?, log(argument)?])?);
        }
    }
    let result: Basic = add(&elementary)?;
    if rest.is_empty() {
        // the isolated values of the parameters where the radicand loses
        // its degree in t (or its order at t = 0 of an exponential)
        let mut parts: Vec<Basic> = vec![back(&tower.ft.LC(), &tower.de)?];
        if tower.de.case == Case::Exp {
            parts.push(back(&leading(&tower.ft, false).1, &tower.de)?);
        }
        let cases: Basic = parameter_cases(f, x, &result, &parts, handle_first, rewrite_complex, conds)?;
        return Ok(Some((cases, Basic::zero())));
    }
    if result == Basic::zero() {
        return Ok(Some((Basic::zero(), non_elementary_integral(f, x)?)));
    }
    Ok(Some((result, non_elementary_integral(&add(&rest)?, x)?)))
}

// ---------------------------------------------------------------------
// a reducible radicand

/// `h` with `beta/h**n` free of `gens` (a constant), `None` when `beta` (an element of `k`,
/// rational in `gens` over the constants) is not an `n`-th power up to a constant (a
/// square-free factor in one of `gens` has a multiplicity which `n` does not divide)
/// (`_power_part`).
fn power_part(beta: &RationalFunction, n: usize, gens: &[Basic]) -> PolyResult<Option<RationalFunction>> {
    let Some(root) = power_of_factors(beta, n, gens)? else {
        return Ok(None);
    };
    if beta.div(&root.pow(n as i64)?)?.has(gens) {
        return Ok(None);
    }
    Ok(Some(root))
}

/// The integral of `f` when `Y**N - B` is reducible over the tower (`sqrt(log(x)**2)`):
/// the multiplicities of the factors of `B` in `t` have a common divisor `g > 1` with `N`,
/// and `B = c*Q**g` with `c` a constant and `Q` in the tower (the factors of `B` in `t` to
/// the powers `e/g`, times `h` with `h**g` its content up to the constant). With `N' =
/// N/g`, `Z = Q**(1/N')` (principal; `Q` itself when `N' = 1`) and `y = B**(1/N)`, the
/// function `s = y/Z` has `s**N = B/Q**g = c`: it is locally constant (`Ds = 0` wherever it
/// is analytic). The integrand `sum_j G_j y**j` is `sum_j s**j phi_j` with `phi_j = G_j
/// Z**j`, a radical of index `N'` whose multiplicities are prime to it (or no radical),
/// and `sum_j s**j int(phi_j)` is an antiderivative wherever `s` and the parts are
/// analytic (`_reducible`).
///
/// The ring `K[Y]/(Y**N - B)` is the product of the fields `K[Y]/(Y**N' - v Q)` over the
/// `g`-th roots `v` of `c` (`v = s**N'`, the value of `y**N'/Q` on a branch): when every
/// `phi_j` has an elementary integral, the integrand has one on every branch; when
/// `phi_j` has none, the integrand has none on one branch at least (the parts with the
/// same `j mod N'` are the coefficients of the powers `v**q` of one component of `K(Z)`,
/// which the values at the `g` distinct `v` give back by a Vandermonde system, and the
/// components of `K(Z)` are independent \[Bronstein90\]), and the remainder `sum s**j
/// rest_j` over these parts is proved not elementary in that sense. When `g == N` and
/// the content `R` (in the field below `t`) is not a constant times an `N`-th power
/// (`sqrt(x*log(x)**2)`), `Z = Q*R**(1/N)` and the parts `phi_j = G_j*Q**j*R**(j/N)` have a
/// radical of the field below `t`, which `algebraic` removes (the same argument over
/// `K(R**(1/N))`). `None` when the content is not a constant times a `g`-th power for `g <
/// N`, or a part is not decided.
fn reducible(
    f: &Basic,
    x: &Basic,
    split: &Split,
    handle_first: &str,
    rewrite_complex: Option<bool>,
    conds: &str,
) -> PolyResult<Option<(Basic, Basic)>> {
    let n: usize = split.n;
    let Some(field) = Fields::new(split, x, handle_first, rewrite_complex)?.advance()? else {
        return Ok(None);
    };
    let de: &DifferentialExtension = &field.de;
    let t: &Basic = &de.t;
    let g: usize = common_multiplicity(&field.b, t, n)?;
    if g == 1 {
        return Ok(None);
    }
    let (bn, bd) = frac_in(&field.b, t, false)?;
    let content: RationalFunction = bn.LC().div(&bd.LC())?;
    let np: usize = n / g;
    // the content left under its own radical: R**(1/N), a radical of
    // the field below t, when it is not a g-th power and g == N
    let (h, radicand): (RationalFunction, Option<Basic>) = match power_part(&content, g, &lower_generators(de))? {
        Some(h) => (h, None),
        None if np != 1 => return Ok(None),
        None => (rf(1), Some(back(&content, de)?)),
    };
    let mut q: RationalFunction = h;
    for (part, sign) in [(&bn, 1i64), (&bd, -1i64)] {
        for (p, m) in part.sqf_list().1 {
            if p.degree(None) > 0 {
                q = q.mul(&p.as_element()?.pow(sign * (m / g) as i64)?)?;
            }
        }
    }
    let qx: Basic = back(&q, de)?;
    let index: i64 = n as i64;
    let mut z: Basic = if np == 1 {
        qx.clone()
    } else {
        pw(&qx, &small_rational(1, np as i64))?
    };
    if let Some(r) = &radicand {
        z = mul(&[z, pw(r, &small_rational(1, index))?])?;
    }
    let s: Basic = mul(&[pw(&split.base, &small_rational(1, index))?, pw(&z, &int(-1))?])?;
    let mut elementary: Vec<Basic> = Vec::new();
    let mut rest: Vec<Basic> = Vec::new();
    for (j, gj) in split.components.iter().enumerate() {
        crate::timeout::check()?;
        if *gj == Basic::zero() {
            continue;
        }
        let j: i64 = j as i64;
        let mut phi: Basic = mul(&[gj.clone(), pw(&qx, &small_rational(j, np as i64))?])?;
        if let Some(r) = &radicand {
            phi = mul(&[phi, pw(r, &small_rational(j, index))?])?;
        }
        let (a, i) = risch_integrate_separate(&phi, x, None, handle_first, rewrite_complex, conds)?;
        let sj: Basic = pw(&s, &int(j))?;
        let integrated: bool = a != Basic::zero();
        if integrated {
            elementary.push(mul(&[sj.clone(), a])?);
        }
        if matches!(i.head(), Head::NonElementaryIntegral) {
            rest.push(if integrated {
                mul(&[sj, i.args()[0].clone()])?
            } else {
                mul(&[gj.clone(), pw(&split.base, &small_rational(j, index))?])?
            });
        }
    }
    let result: Basic = add(&elementary)?;
    if rest.is_empty() {
        return Ok(Some((result, Basic::zero())));
    }
    if result == Basic::zero() {
        return Ok(Some((Basic::zero(), non_elementary_integral(f, x)?)));
    }
    Ok(Some((result, non_elementary_integral(&add(&rest)?, x)?)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roots_of_constants() {
        let q = |n: i64, d: i64| RationalFunction::from_fraction(&crate::numbers::rat(n, d));
        assert_eq!(constant_root(&q(-8, 27), 3).unwrap(), Some(q(-2, 3)));
        assert_eq!(constant_root(&q(2, 27), 3).unwrap(), None);
        assert_eq!(constant_root(&q(-16, 1), 4).unwrap(), None);
        assert_eq!(constant_root(&q(9, 4), 2).unwrap(), Some(q(3, 2)));
        assert_eq!(
            constant_root(&q(-1, 1), 2).unwrap(),
            Some(RationalFunction::imaginary_unit())
        );
        assert_eq!(constant_root(&q(0, 1), 3).unwrap(), None);
    }

    #[test]
    fn a_part_without_logarithms() {
        use super::super::risch::exp;
        let x: Basic = crate::core::symbol::Symbol::new("x", &[]).0;
        let e: Basic = exp(&x).unwrap();
        let y: Basic = pw(&add(&[x.clone(), e.clone()]).unwrap(), &small_rational(1, 2)).unwrap();
        let f: Basic = mul(&[add(&[int(1), e]).unwrap(), pw(&y, &int(-1)).unwrap()]).unwrap();
        let (a, rest) = integrate_radical_tower(&f, &x, "log", None, "piecewise")
            .unwrap()
            .unwrap();
        assert_eq!(a.to_string(), "2*sqrt(x + exp(x))");
        assert_eq!(rest, Basic::zero());
        let (a, rest) = integrate_radical_tower(&y, &x, "log", None, "piecewise")
            .unwrap()
            .unwrap();
        assert_eq!(a, Basic::zero());
        assert!(matches!(rest.head(), Head::NonElementaryIntegral));
    }

    #[test]
    fn roots_of_gaussian_numbers_and_of_unity() {
        let i: RationalFunction = RationalFunction::imaginary_unit();
        // sqrt(I) = (1 + I)/sqrt(2), sqrt(3 - 4*I) = 2 - I
        let root = constant_root(&i, 2).unwrap().unwrap();
        assert_eq!(root.pow(2).unwrap(), i);
        let c = rf(3).sub(&i.mul(&rf(4)).unwrap()).unwrap();
        assert_eq!(constant_root(&c, 2).unwrap(), Some(rf(2).sub(&i).unwrap()));
        // |1 + I| is irrational
        assert_eq!(constant_root(&rf(1).add(&i).unwrap(), 2).unwrap(), None);
        for n in [2usize, 3, 4, 6] {
            let z = zeta(n).unwrap().unwrap();
            for k in 1..n {
                assert_ne!(z.pow(k as i64).unwrap(), rf(1));
            }
            assert_eq!(z.pow(n as i64).unwrap(), rf(1));
        }
        assert!(zeta(5).unwrap().is_none());
    }

    #[test]
    fn bases_of_rows() {
        let row = |v: &[i64]| -> Vec<RationalFunction> { v.iter().map(|n| rf(*n)).collect() };
        let rows = [row(&[0, 0]), row(&[0, 2]), row(&[0, 3]), row(&[1, 1])];
        assert_eq!(rank_basis(&rows).unwrap(), vec![1, 3]);
    }

    #[test]
    fn a_reducible_radicand() {
        let x: Basic = crate::core::symbol::Symbol::new("x", &[]).0;
        let f: Basic = crate::core::parsing::parse("sqrt(log(x)**2)", true).unwrap();
        let (a, rest) = integrate_radical_tower(&f, &x, "log", None, "piecewise")
            .unwrap()
            .unwrap();
        assert_eq!(rest, Basic::zero());
        assert_eq!(
            a,
            crate::core::parsing::parse("(x*log(x) - x)*sqrt(log(x)**2)/log(x)", true).unwrap()
        );
    }

    // (refused before: the orbits of a tangent, cube roots, reducible radicands)
    #[test]
    fn answers_of_the_python() {
        let cases: Vec<(&str, Option<(&str, &str)>)> = vec![
            ("sqrt(tan(x))", Some(("(sqrt(2)/4 - sqrt(2)*I/4)*log((sqrt(tan(x)) - sqrt(2)/2 - sqrt(2)*I/2)/(sqrt(tan(x)) + sqrt(2)/2 + sqrt(2)*I/2)) + (sqrt(2)/4 + sqrt(2)*I/4)*log((sqrt(tan(x)) - sqrt(2)/2 + sqrt(2)*I/2)/(sqrt(tan(x)) + sqrt(2)/2 - sqrt(2)*I/2))", "0"))),
            ("(1 + exp(x))/((x + exp(x))*(x + exp(x) + 1)**(1/3))", Some(("(-1/2 - sqrt(3)*I/2)*log((-1/2 - sqrt(3)*I/2)*(x + exp(x) + 1)**(1/3) - 1) + (-1/2 + sqrt(3)*I/2)*log((-1/2 + sqrt(3)*I/2)*(x + exp(x) + 1)**(1/3) - 1) + log((x + exp(x) + 1)**(1/3) - 1)", "0"))),
            ("(1 + exp(x))/((x + exp(x))*(x + exp(x) + 1)**(2/3))", Some(("(-1/2 + sqrt(3)*I/2)*log((-1/2 - sqrt(3)*I/2)*(x + exp(x) + 1)**(1/3) - 1) + (-1/2 - sqrt(3)*I/2)*log((-1/2 + sqrt(3)*I/2)*(x + exp(x) + 1)**(1/3) - 1) + log((x + exp(x) + 1)**(1/3) - 1)", "0"))),
            ("sqrt(x*log(x)**2)", Some(("sqrt(x*log(x)**2)*(2*x**(3/2)*log(x)/3 - 4*x**(3/2)/9)/(sqrt(x)*log(x))", "0"))),
            ("(x*(exp(x) + 1)**3)**(1/3)", Some(("3*x*(x*(exp(x) + 1)**3)**(1/3)/(4*(exp(x) + 1))", "Integral((x*(exp(x) + 1)**3)**(1/3)*exp(x)/(exp(x) + 1), x)"))),
            ("-x*((exp(x) + 3)**2)**(1/4)", Some(("0", "Integral(-x*((exp(x) + 3)**2)**(1/4), x)"))),
            ("x*(3*tan(x) - 1)*((tan(x) - 1)**3)**(1/3)", Some(("3*x*((tan(x) - 1)**3)**(1/3)*tan(x)/(tan(x) - 1)", "Integral((-4*x*tan(x) - 2*x - 3*tan(x))*((tan(x) - 1)**3)**(1/3)/(tan(x) - 1), x)"))),
            ("sqrt(exp(2*x) + 1)", Some(("sqrt(exp(2*x) + 1) + log((sqrt(exp(2*x) + 1) - 1)/(sqrt(exp(2*x) + 1) + 1))/2", "0"))),
        ];
        for (text, expected) in cases {
            let f: Basic = crate::core::parsing::parse(text, true).unwrap();
            let found = integrate_radical_tower(
                &f,
                &crate::core::symbol::Symbol::new("x", &[]).0,
                "log",
                None,
                "piecewise",
            )
            .unwrap()
            .map(|(a, rest)| (a.to_string(), rest.to_string()));
            let expected = expected.map(|(a, rest)| (a.to_string(), rest.to_string()));
            assert_eq!(found, expected, "{}", text);
        }
    }
}
