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
//!    divisor `m D_\rho` plus places of `S`); when none is found, the same
//!    search on each irreducible factor of `V_\rho` (over `\mathbb Q`, then
//!    over `\mathbb Q(i)`: `\log(w^2 + 1)` needs `w - i` and `w + i` at the
//!    places above `f = \mp i`, conjugate over `\mathbb Q`) gives one unit
//!    per factor, which span the divisor `D_\rho` too; when that fails, or a
//!    value `\rho` is irrational, the integral is refused. After the logarithms of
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
//!    \operatorname{atan}(w/r)` for `p_u = I r`. When the rank is smaller (or
//!    the roots at an orbit are not in the field), the units found are still
//!    tried: a solution of the parametric equation gives an antiderivative
//!    (checked exactly), no solution decides nothing and is refused, unless
//!    the theorem of 3. applies.
//!
//!    **No root of unity is adjoined to the field**, whatever `N'`: the
//!    expansions of the `N'` branches at an orbit are `\zeta^k` times that of
//!    the branch whose leading coefficient `\gamma` is in the field, so its
//!    truncations `p` give all the units (`w - \zeta^k p = \zeta^k
//!    \sigma^{-k}(w - p)`, whose component is a multiple of that of `w - p`);
//!    the eigencomponent of `w - p` is `(v - N'e)\rho^{-j'}` with `\rho =
//!    \zeta^{k_0}` the ratio of the leading coefficient of `p` to `\gamma`, in
//!    the field; a residue unit needs `p \equiv \rho\beta \bmod V_\rho` for a
//!    `\rho` with `\rho^{N'} = 1`, that is `p\beta^{-1} \bmod V_\rho` a
//!    constant `N'`-th root of unity (in the field). The parametric equation
//!    has its coefficients in `K`. `\zeta` only appears in the answer, which
//!    is written without it: the coefficient of `\log(\zeta^k w - p)` is
//!    `W_k = \frac{1}{N'}\sum_{j'} c_{j'}\zeta^{-j'k}` (the components of one
//!    unit collected), and for `0 < k < N'/2`, `\theta = 2\pi k/N'`, `W_k
//!    \log(\zeta^k w - p) + W_{N' - k} \log(\zeta^{-k} w - p) \equiv A
//!    \log(w^2 - 2\cos\theta\, p w + p^2) + 2B \operatorname{atan}\frac{p -
//!    w\cos\theta}{w\sin\theta}` with `A = \frac{1}{N'}\sum c_{j'}\cos
//!    j'\theta` and `B = \frac{1}{N'}\sum c_{j'}\sin j'\theta` (`W_k = A - iB`,
//!    `W_{N'-k} = A + iB`; an identity of derivatives whatever the values), next
//!    to `W_0\log(w - p)` and, for an even `N'`, `W_{N'/2}\log(w + p)`: real
//!    where `w`, `p` and the `c_{j'}` are, the arc tangent without a jump where
//!    `w > 0`. The cosines of a full set of primitive `N'/h`-th roots with one
//!    coefficient are written as their sum `\mu(N'/h)/2` (Ramanujan).
//! 3. *Radicands of degree one in a generator below `t`* ([`pencil_units`]).
//!    When `f = f_1(t) v + f_0(t)` for a generator `v` of the field below `t`
//!    (`x`, or a lower monomial; not a constant), `v = (w^{N'} - f_0)/f_1`
//!    and `\bar C L = \bar C(T)(t, w)` is the field of fractions of the
//!    factorial ring `\bar C(T)[t, w]` (`T` the other generators). **Theorem:
//!    the `S`-units with a nonzero `\zeta^{j'}`-component are, up to
//!    elements of `\bar C K`, products of the factors `w - \mu\zeta^l h` of
//!    the fibres `v = c` where `f_0 + c f_1 = \mu^{N'} h^{N'}`** (`h \in \bar
//!    C(T)[t]`). Proof: an irreducible factor `\pi` of an `S`-unit on which
//!    `v` is transcendental is a place of `L` with a finite `t` where the
//!    unit has a zero or a pole, so a place above a special polynomial:
//!    `\pi = t` (or `t \mp i` for a tangent), in `K`. On the other factors `v`
//!    is algebraic: `\pi` divides `f_1` (in `\bar C(T)[t]`) or the norm of
//!    `w^{N'} - (f_0 + c f_1) = f_1(v - c)`, irreducible when `f_0 + c f_1`
//!    is not a constant times a `d`-th power, `d > 1` dividing `N'`
//!    (Capelli), and then in `\bar C K`; for `d < N'` its factors `w^{N'/d} -
//!    \zeta_d^l \mu h` are fixed by `\sigma^d`, on which the character
//!    `\zeta^{j'}` is not trivial, so their components vanish. The values
//!    `c` are those where `f_0 + c f_1` drops its degree, and the roots of
//!    the gcd of the numerators of the coefficients of `H_c/\mathrm{lc}(H_c)
//!    - h_c^{N'}`, `h_c` the truncated root of `H_c = f_0 + c f_1` at infinity
//!    (coefficients rational in `c`); a root outside the field is refused.
//!    So, with the units `w - \mu h` of these fibres added (they are `S`-units
//!    when `f_1` is special; otherwise candidates for the residue units, at
//!    the places above the roots of `f_1`), the units span the components
//!    and the parametric equation decides: **when there is no such fibre, no
//!    `S`-unit carries a logarithm** (`\sqrt{e^{4x} + x e^x + 1}`: `t^4 + c t
//!    + 1` is never a square). A radicand of a higher degree in every
//!    generator (`\sqrt{e^{4x} + x^2 e^x + 1}`) keeps the refusal of 2.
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
//! other than primitive, hyperexponential and hypertangent ones, irrational
//! `N'`-th powers of residues, residue units or free orbits whose units are
//! not found when the radicand is of degree two or more in every generator
//! below `t` (a divisor of infinite order on a curve of positive genus over
//! `K`: the place at infinity of `y^2 = t^4 + x^2 t + 1` splits, but no `w -
//! p` has a nonzero eigencomponent there, and no theorem here bounds the
//! other units), roots of leading coefficients outside the field of the
//! tower (`\sqrt[3]{2}` at `t = 0` of `(e^x - 2)^{1/3}`).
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

use std::collections::BTreeMap;

use super::algebraic::parameter_cases;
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
use crate::error::{PolyError, PolyResult, PolysErrorKind};
use crate::functions::elementary::trigonometric::{cos, sin};
use crate::numbers::{abs, denom, is_negative, isqrt, lcm, numer, rat_is_negative, Int, Rat};

use crate::polys::polytools::{factor_list_ext, Extension};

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
pub(super) fn rf(n: i64) -> RationalFunction {
    RationalFunction::from_int(&Int::from(n))
}

/// The machine integer of a small exponent or index.
pub(super) fn small(n: &Int) -> PolyResult<i64> {
    i64::try_from(n).map_err(|_| PolyError::Value(format!("the exponent {} is too large", n)))
}

/// Whether `e` is a power with a fractional exponent
/// (`isinstance(p.exp, Rational) and not isinstance(p.exp, Integer)`).
pub(super) fn is_root(e: &Basic) -> bool {
    e.is_pow() && e.args()[1].as_rational().is_some() && !is_integer_class(&e.args()[1])
}

/// Whether Python's `except (NotImplementedError, ValueError,
/// ZeroDivisionError)` catches the error: a gap of the port, a time limit and
/// the exception of a proved nonelementary integral pass.
pub(super) fn is_refusal(e: &PolyError) -> bool {
    unsupported_constant(e)
        || matches!(e, PolyError::ZeroDivision(_))
        || (matches!(e, PolyError::Value(_)) && !is_non_elementary(e))
}

pub(super) fn is_value_or_zero_division(e: &PolyError) -> bool {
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
pub(super) fn rational_in(e: &Basic, y: &Basic) -> bool {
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
pub(super) struct Tower {
    pub(super) de: DifferentialExtension,
    pub(super) n: usize,
    pub(super) ft: TowerPoly,
    pub(super) bd: TowerPoly,
    pub(super) g: Vec<RationalFunction>,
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
pub(super) fn index_gcd(a: usize, b: usize) -> usize {
    let (mut a, mut b): (usize, usize) = (a, b);
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a
}

/// The gcd of `N` and the multiplicities of the factors of the numerator and the
/// denominator of `B` in `t` (those of `b_n b_d^{N-1}`, since `N - 1` is prime to `N`)
/// (`_common_multiplicity`).
pub(super) fn common_multiplicity(b: &RationalFunction, t: &Basic, n: usize) -> PolyResult<usize> {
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
pub(super) fn back(e: &RationalFunction, de: &DifferentialExtension) -> R {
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
    // (P/DE_)**Np*Fz modulo E, the quotient inverted before the power and
    // every product reduced (the Np-th powers themselves are large)
    let rho: TowerPoly = power_modulo(&p.mul(&d_e.invert(&e)?)?.rem(&e)?, np, &e)?;
    let rho: TowerPoly = rho.mul(&fz.rem(&e)?)?.rem(&e)?;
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

/// `p**n` modulo `m` (`n >= 1`), by squarings reduced modulo `m` (`_power_modulo`).
fn power_modulo(p: &TowerPoly, n: usize, m: &TowerPoly) -> PolyResult<TowerPoly> {
    let mut result: Option<TowerPoly> = None;
    let mut base: TowerPoly = p.rem(m)?;
    let mut n: usize = n;
    while n > 0 {
        crate::timeout::check()?;
        if n & 1 == 1 {
            result = Some(match result {
                None => base.clone(),
                Some(r) => r.mul(&base)?.rem(m)?,
            });
        }
        n >>= 1;
        if n > 0 {
            base = base.mul(&base)?.rem(m)?;
        }
    }
    Ok(result.unwrap_or_else(|| TowerPoly::one(&m.gen)))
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
/// roots of `b*beta`, `w - p` at the one where `w = (b*beta)**a/ft**e` (`a*jp - e*Np = 1`).
/// `extra` are further candidates `p` (of the units of [`pencil_units`])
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
    extra: &[TowerPoly],
) -> PolyResult<Option<Vec<RationalFunction>>> {
    let Some(ConstantResidues { p, v, rho, r: big_r }) = &residues.data else {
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
        let (target, radicand): (TowerPoly, &TowerPoly) = if jp == 1 {
            (beta, fz)
        } else {
            let a: usize = (1..np)
                .find(|k| (k * jp) % np == 1)
                .expect("jp is prime to the index of its component");
            let e: usize = (a * jp - 1) / np;
            let target = || -> PolyResult<TowerPoly> { b.mul(&beta)?.pow(a).mul(&ft.pow(e).invert(&vr)?)?.rem(&vr) };
            match target() {
                Ok(target) => (target, ft),
                Err(error) if is_value_or_zero_division(&error) => return Ok(None),
                Err(error) => return Err(error),
            }
        };
        if let Some(unit) = residue_unit(&target, &vr, radicand, np, ramified, de, extra)? {
            units.push(unit.as_element()?);
            continue;
        }
        // several places with the same residue may need one unit each
        // (log(w**2 - 1) = log(w - 1) + log(w + 1) for w**5 = x*log(x) + 2:
        // no w - p vanishes at both; log(w - I) + log(w + I) at the places
        // above x*log(x) + 2 = +-I): a unit per irreducible factor of Vr,
        // over QQ and then over QQ(I), spans the same divisors and more
        let mut found: Option<Vec<RationalFunction>> = None;
        for gaussian in [false, true] {
            let Some(factors) = irreducible_factors(&vr, gaussian)?.filter(|f| f.len() >= 2) else {
                continue;
            };
            let mut parts: Vec<RationalFunction> = Vec::new();
            for v1 in &factors {
                match residue_unit(&target.rem(v1)?, v1, radicand, np, ramified, de, extra)? {
                    None => break,
                    Some(unit) => parts.push(unit.as_element()?),
                }
            }
            if parts.len() == factors.len() {
                found = Some(parts);
                break;
            }
        }
        match found {
            None => return Ok(None),
            Some(parts) => units.extend(parts),
        }
    }
    Ok(Some(units))
}

/// The monic irreducible factors in `t` of the square-free `V` over the field of the
/// lower generators (with `I` when `gaussian`); `None` when they cannot be computed
/// (`_irreducible_factors`).
fn irreducible_factors(v: &TowerPoly, gaussian: bool) -> PolyResult<Option<Vec<TowerPoly>>> {
    let t: &Basic = &v.gen;
    let factors = || -> PolyResult<Vec<TowerPoly>> {
        // in all the generators: the factorisation in t alone does not
        // split over ZZ_I[x] (only the factors involving t are kept, the
        // others are the content, of the field below t)
        let (_, found) = factor_list_ext(&v.as_expr()?, &[], &Extension::None, gaussian)?;
        let mut factors: Vec<TowerPoly> = Vec::new();
        for (f, _) in &found {
            let factor: TowerPoly = TowerPoly::from_expr(f, t)?;
            if factor.degree(None) > 0 {
                factors.push(factor.monic()?);
            }
        }
        Ok(factors)
    };
    let factors: Vec<TowerPoly> = match factors() {
        Ok(factors) => factors,
        Err(e)
            if unsupported_constant(&e)
                || matches!(
                    e,
                    PolyError::Polys(PolysErrorKind::PolynomialError | PolysErrorKind::NotWellOriented, _)
                ) =>
        {
            return Ok(None)
        }
        Err(e) => return Err(e),
    };
    let total: i64 = factors.iter().map(|f| f.degree(None)).sum();
    Ok((total == v.degree(None)).then_some(factors))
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

/// Whether `p = rho*beta` modulo `Vr` for a constant `rho` with `rho**Np == 1` (`p(theta)
/// = zeta**k*beta(theta)` with the same `k` at every root `theta` of the square-free
/// `Vr`; `beta` is prime to `Vr`). `rho` is then in the field of the tower: no root of
/// unity needs to be adjoined to test it (`_root_of_unity_multiple`).
fn root_of_unity_multiple(p: &TowerPoly, beta: &TowerPoly, vr: &TowerPoly, np: usize) -> PolyResult<bool> {
    let ratio = || -> PolyResult<TowerPoly> { p.mul(&beta.invert(vr)?)?.rem(vr) };
    let ratio: TowerPoly = match ratio() {
        Ok(ratio) => ratio,
        Err(e) if is_value_or_zero_division(&e) => return Ok(false),
        Err(e) => return Err(e),
    };
    if ratio.degree(None) > 0 || ratio.is_zero() {
        return Ok(false);
    }
    Ok(ratio.LC().pow(np as i64)?.is_one())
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
/// (`p**Np - Fz` of a lower degree than `Fz`: completing the square for `Np = 2`), of the
/// branch whose leading coefficient `gamma` is in the field: those of the other branches
/// are `zeta**k` times these, and `zeta**k*p` is a candidate exactly when `p` is one
/// (`(zeta**k*p)**Np = p**Np`), so that no root of unity is adjoined to the field. `extra`
/// are further candidates.
fn residue_unit(
    beta: &TowerPoly,
    vr: &TowerPoly,
    fz: &TowerPoly,
    np: usize,
    ramified: &TowerPoly,
    de: &DifferentialExtension,
    extra: &[TowerPoly],
) -> PolyResult<Option<TowerPoly>> {
    let gens: Vec<Basic> = lower_generators(de);
    let index: i64 = np as i64;
    let mut candidates: Vec<TowerPoly> = vec![beta.clone()];
    candidates.extend(extra.iter().filter(|p| *p != beta).cloned());
    // Hensel's lifting: beta_(i+1) = beta_i - (beta_i**Np - Fz)/(Np*beta_i**(Np - 1))
    // modulo Vr**(i + 1)
    let steps: i64 = (fz.degree(None) / vr.degree(None).max(1) + 2).min(12);
    // (the products reduced modulo Vr**(i + 1); the inverse of
    // Np*beta_i**(Np - 1) lifted by Newton's step I*(2 - a*I), right modulo
    // Vr**(2*i) when I is modulo Vr**i)
    let mut lifted: TowerPoly = beta.clone();
    let mut modulus: TowerPoly = vr.clone();
    let first = || -> PolyResult<TowerPoly> { power_modulo(beta, np - 1, vr)?.mul_ground(&rf(index)).invert(vr) };
    let start: Option<TowerPoly> = match first() {
        Ok(inverse) => Some(inverse),
        Err(e) if is_value_or_zero_division(&e) => None,
        Err(e) => return Err(e),
    };
    if let Some(mut inverse) = start {
        let two: TowerPoly = TowerPoly::ground(&rf(2), &de.t)?;
        for _ in 0..steps {
            crate::timeout::check()?;
            modulus = modulus.mul(vr)?;
            let power: TowerPoly = power_modulo(&lifted, np - 1, &modulus)?;
            let a: TowerPoly = power.mul_ground(&rf(index)).rem(&modulus)?;
            inverse = inverse
                .mul(&two.sub(&a.mul(&inverse)?.rem(&modulus)?)?)?
                .rem(&modulus)?;
            let residual: TowerPoly = power.mul(&lifted)?.rem(&modulus)?.sub(&fz.rem(&modulus)?)?;
            lifted = lifted.sub(&residual.mul(&inverse)?.rem(&modulus)?)?.rem(&modulus)?;
            if !candidates.contains(&lifted) {
                candidates.push(lifted.clone());
            }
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
        for p in truncated_roots(fz, np, &gamma, order, at_infinity, fz.degree(None))? {
            if !candidates.contains(&p) {
                candidates.push(p);
            }
        }
    }
    for p in candidates {
        if !root_of_unity_multiple(&p, beta, vr, np)? {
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
pub(super) fn lower_generators(de: &DifferentialExtension) -> Vec<Basic> {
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
pub(super) enum NthRoot {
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
pub(super) fn nth_root(beta: &RationalFunction, n: usize, gens: &[Basic]) -> PolyResult<NthRoot> {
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
    if p.is_zero() || surely_not_s_unit(p, de, allowed)? {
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

/// The values of the generators below `t` in [`specialized`] (two sets, the second when
/// the first is a pole or drops a degree) (`_SPECIALIZATIONS`).
const SPECIALIZATIONS: [[(i64, i64); 6]; 2] = [
    [(3, 7), (-5, 11), (7, 13), (-11, 17), (13, 19), (-17, 23)],
    [(-2, 9), (9, 5), (-13, 3), (4, 15), (-19, 7), (8, 21)],
];

/// The `polys` (polynomials in `t`) with the symbols of their coefficients (the
/// generators below `t` and the parameters) given rational values, at which no
/// coefficient has a pole and no leading coefficient vanishes; `None` when neither set
/// of values does (`_specialized`).
fn specialized(polys: &[&TowerPoly], t: &Basic) -> PolyResult<Option<Vec<TowerPoly>>> {
    let mut symbols: Vec<Basic> = Vec::new();
    for p in polys {
        for c in p.all_coeffs() {
            for g in &c.gens {
                if g.is_symbol() && g != t && !symbols.contains(g) {
                    symbols.push(g.clone());
                }
            }
        }
    }
    'values: for values in &SPECIALIZATIONS {
        if symbols.len() > values.len() {
            return Ok(None);
        }
        let rule: Vec<(Basic, RationalFunction)> = symbols
            .iter()
            .zip(values)
            .map(|(g, (a, b))| (g.clone(), RationalFunction::from_fraction(&crate::numbers::rat(*a, *b))))
            .collect();
        let mut images: Vec<TowerPoly> = Vec::new();
        for p in polys {
            let coefficients: PolyResult<Vec<RationalFunction>> =
                p.all_coeffs().iter().map(|c| c.xreplace(&rule)).collect();
            match coefficients {
                Ok(coefficients) => images.push(TowerPoly::new(coefficients, t)),
                Err(PolyError::ZeroDivision(_)) => continue 'values,
                Err(e) => return Err(e),
            }
        }
        if images
            .iter()
            .zip(polys)
            .all(|(image, p)| image.degree(None) == p.degree(None))
        {
            return Ok(Some(images));
        }
    }
    Ok(None)
}

/// A fast test for [`is_s_unit`] on a specialisation of the generators below `t`
/// ([`specialized`]): `true` when `p` is proved not to be an element of `k` times special
/// polynomials and factors of `allowed`. For an exponential the special polynomials are
/// the powers of `t`, for a tangent those of `t**2 + 1`, for a primitive there are none
/// (Bronstein, Theorems 5.1.1 and 5.1.2); in `Q[T][t]` (`T` the symbols of the
/// coefficients), `p = c*s*a` with `s` special and `a` primitive dividing a power of the
/// primitive part of `allowed` (Gauss's lemma) specialises to `p0 = c0*s0*a0` with `a0`
/// dividing a power of `allowed0` wherever the values are no poles and keep the degrees,
/// so that `p0` stripped of its common factors with `allowed0` and of the special factors
/// is a constant. Only for `exp`, `primitive` and `tan` towers and polynomials of degree 3
/// or more (the exact test needs gcds over the field below `t`, slow for the norms of
/// long truncations) (`_surely_not_S_unit`).
fn surely_not_s_unit(p: &TowerPoly, de: &DifferentialExtension, allowed: Option<&TowerPoly>) -> PolyResult<bool> {
    if !matches!(de.case, Case::Exp | Case::Primitive | Case::Tan) || p.degree(None) < 3 {
        return Ok(false);
    }
    let t: &Basic = &de.t;
    let polys: Vec<&TowerPoly> = std::iter::once(p).chain(allowed).collect();
    let Some(images) = specialized(&polys, t)? else {
        return Ok(false);
    };
    let mut images = images.into_iter();
    let Some(mut q) = images.next() else {
        return Ok(false);
    };
    let mut strip: Vec<TowerPoly> = images.filter(|image| image.degree(None) > 0).collect();
    match de.case {
        Case::Exp => strip.push(TowerPoly::monomial(t, 1, &rf(1))),
        Case::Tan => strip.push(TowerPoly::from_list(&[rf(1), rf(0), rf(1)], t)),
        _ => {}
    }
    for r in &strip {
        while q.degree(None) > 0 {
            let common: TowerPoly = q.gcd(r)?;
            if common.degree(None) <= 0 {
                break;
            }
            q = q.exquo(&common)?;
        }
    }
    Ok(q.degree(None) > 0)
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
/// are all equal and the component is zero. `zeta**k0` is the ratio `rho` of the leading
/// coefficient of `p` to `gamma` (both in the field, so that `rho**(-jp)` is in it,
/// whatever `Np`) (`_eigencomponent`).
fn eigencomponent(p: &TowerPoly, ft: &TowerPoly, np: usize, jp: usize, orbit: &Orbit) -> PolyResult<RationalFunction> {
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
    let rho: RationalFunction = c.div(&orbit.gamma)?;
    if !rho.pow(index)?.is_one() {
        return Ok(rf(0));
    }
    rf(v - index * orbit.order).mul(&rho.pow((-(jp as i64)).rem_euclid(index))?)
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
/// infinite order on a curve of positive genus, are not searched; a root of a leading
/// coefficient is not in the field) (`_orbit_units`).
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
            .map(|orbit| eigencomponent(p, ft, np, jp, orbit))
            .collect::<PolyResult<_>>()?;
        rows.push(row);
    }
    let chosen: Vec<usize> = rank_basis(&rows)?;
    let complete: bool = chosen.len() == orbits.len();
    Ok((chosen.into_iter().map(|i| candidates[i].clone()).collect(), complete))
}

/// `F == F1*v + F0` with `v` a generator of the field below `t` and `F1`, `F0` free of it
/// (`_Pencil`).
struct Pencil {
    f1: TowerPoly,
    f0: TowerPoly,
}

/// `F` as `F1*v + F0` for a generator `v` of the field below `t` (`x` or a lower monomial,
/// not a constant) in which its coefficients are polynomials of degree one at most, one
/// at least of degree one; `None` when there is no such generator (`_pencil`).
fn pencil(big_f: &TowerPoly, de: &DifferentialExtension) -> PolyResult<Option<Pencil>> {
    let t: &Basic = &de.t;
    let coefficients: Vec<RationalFunction> = big_f.all_coeffs();
    for v in de.T.iter().filter(|v| *v != t && v.is_symbol()) {
        let generator: &[Basic] = std::slice::from_ref(v);
        if !coefficients.iter().any(|c| c.has(generator)) {
            continue;
        }
        if !coefficients.iter().all(|c| c.is_polynomial_in(v) && c.degree(v) <= 1) {
            continue;
        }
        let slopes: Vec<RationalFunction> = coefficients.iter().map(|c| c.diff(v)).collect::<PolyResult<_>>()?;
        let f1: TowerPoly = TowerPoly::new(slopes, t);
        let f0: TowerPoly = big_f.sub(&f1.mul_ground(&RationalFunction::generator(v)))?;
        if f0.has(generator) || f1.has(generator) {
            continue;
        }
        return Ok(Some(Pencil { f1, f0 }));
    }
    Ok(None)
}

/// Whether the nonzero `H` is a constant times an `Np`-th power in `t` over the algebraic
/// closure (the multiplicities of its square-free factors divisible by `Np`):
/// [`NthRoot::NotAPower`] when it is not, `g` with `g**Np == H` when it is
/// ([`NthRoot::Outside`] when the `Np`-th root of its content is not in the field)
/// (`_power_of`).
fn power_of(big_h: &TowerPoly, np: usize, gens: &[Basic]) -> PolyResult<NthRoot> {
    // (a content which is no power of an element is one over the algebraic
    // closure of the field below t: a power whose root is not found)
    let root_of = |content: &RationalFunction| -> PolyResult<NthRoot> {
        Ok(match nth_root(content, np, gens)? {
            NthRoot::Found(root) => NthRoot::Found(root),
            NthRoot::NotAPower | NthRoot::Outside => NthRoot::Outside,
        })
    };
    if big_h.degree(None) <= 0 {
        return root_of(&big_h.LC());
    }
    let mut h: TowerPoly = TowerPoly::one(&big_h.gen);
    for (p, m) in big_h.sqf_list().1 {
        if p.degree(None) <= 0 {
            continue;
        }
        if m % np != 0 {
            return Ok(NthRoot::NotAPower);
        }
        h = h.mul(&p.pow(m / np))?;
    }
    let content: RationalFunction = big_h.LC().div(&h.LC().pow(np as i64)?)?;
    Ok(match root_of(&content)? {
        NthRoot::Found(root) => NthRoot::Found(h.mul_ground(&root).as_element()?),
        other => other,
    })
}

/// The `S`-units `w - g` (`w**Np == F`) whose divisors span the
/// `zeta**jp`-eigencomponents of the divisors of all the `S`-units of `K(w)` (for every
/// `jp` prime to `Np`), when `F = F1*v + F0` is of degree one in a generator `v` of the
/// field below `t` ([`pencil`]); `None` when `F` is not of this kind or the units are not
/// found (a value `c` below, or the `Np`-th root of a constant, not in the field)
/// (`_pencil_units`).
///
/// **Theorem.** `v = (w**Np - F0(t))/F1(t)`, so that `\bar C L = \bar C(T)(t, w)` (`T` the
/// other generators), the field of fractions of the factorial ring `R = \bar C(T)[t, w]`.
/// An `S`-unit `u` (a logarithm of Liouville's theorem lies in `\bar C L`) is a constant
/// times a product of powers of irreducible elements `pi` of `R`. If `v` is transcendental
/// on the curve `pi = 0`, that curve is a place of `L` over the field below `t` where `u`
/// has a zero or a pole, at a finite `t`: an `S`-place at a finite `t` is above `t = 0` (an
/// exponential) or `t = +-I` (a tangent), so `pi` is `t` or `t -+ I`, in `K`. Otherwise `v` is
/// algebraic on it: `pi` divides `F1` (`v = oo`, then `pi` is in `\bar C(T)[t]`) or the norm
/// of `w**Np - H_c`, `H_c = F0 + c*F1` (`v = c`). When `H_c` is not a constant times a `d`-th
/// power for a `d > 1` dividing `Np`, `w**Np - H_c = F1*(v - c)` is irreducible (Capelli)
/// and in `\bar C(T)(v, t)`; when it is a `d`-th power, `d < Np`, its factors `w**(Np/d) -
/// zeta*h` are fixed by `sigma**d`, on which the character `zeta**jp` is not trivial, so
/// that the projection of their logarithmic derivatives is zero. Hence **only the values
/// `c` with `H_c = lambda*h**Np` (`lambda != 0`) give units with a nonzero component**, the
/// factors `w - mu*zeta**l*h` (`mu**Np = lambda`), conjugate to `w - mu*h`, of norm `F1*(v -
/// c)` up to a constant. When no such `c` exists, every `S`-unit has a zero component and
/// the logarithmic part of the component (beyond the residues) is zero; when they exist,
/// the components of the `S`-units are combinations of those of the `w - mu*h` (`S`-units
/// themselves when `F1` is a constant times special polynomials, otherwise candidates for
/// the units of the residues, at the places above the roots of `F1`).
///
/// The values `c`: those where `H_c` loses its degree `D` in `t` (`c = 0` when `deg F1 > deg
/// F0`, `c = -lc(F0)/lc(F1)` when the degrees are equal), tried one by one; for the others
/// `Np` divides `D` and `H_c/lc(H_c)` is the `Np`-th power of its truncated root at infinity
/// `h_c` (monic, of degree `D/Np`, coefficients rational in `c`): the numerators of the
/// coefficients of `H_c/lc(H_c) - h_c**Np` vanish, and their gcd `G(c)` has the values
/// among its roots (none when it is a constant).
fn pencil_units(big_f: &TowerPoly, np: usize, de: &DifferentialExtension) -> PolyResult<Option<Vec<RationalFunction>>> {
    let Some(Pencil { f1, f0 }) = pencil(big_f, de)? else {
        return Ok(None);
    };
    let gens: Vec<Basic> = lower_generators(de);
    let index: i64 = np as i64;
    let mut values: Vec<RationalFunction> = Vec::new();
    let (d1, d0) = (f1.degree(None), f0.degree(None));
    if !f0.is_zero() {
        if d1 > d0 {
            values.push(rf(0));
        } else if d1 == d0 {
            values.push(f0.LC().neg().div(&f1.LC())?);
        }
    }
    let degree: i64 = d1.max(d0);
    if degree % index == 0 && degree > 0 {
        let c: Basic = unique_dummy("c");
        let big_h: TowerPoly = f0.add(&f1.mul_ground(&RationalFunction::generator(&c)))?;
        let monic: TowerPoly = big_h.mul_ground(&big_h.LC().invert()?);
        let h: TowerPoly = truncated_roots(&monic, np, &rf(1), degree / index, true, degree)?
            .pop()
            .expect("the truncations begin with the leading term");
        let residual: TowerPoly = monic.sub(&h.pow(np))?;
        let mut common: Option<TowerPoly> = None;
        for coefficient in residual.all_coeffs().iter().filter(|a| !a.is_zero()) {
            let numerator: TowerPoly = TowerPoly::from_element_strict(&coefficient.numerator()?, &c)?;
            common = Some(match common {
                None => numerator,
                Some(g) => g.gcd(&numerator)?,
            });
        }
        if let Some(g) = common.filter(|g| g.degree(None) > 0) {
            for (p, _) in g.sqf_list().1 {
                if p.degree(None) <= 0 {
                    continue;
                }
                if p.degree(None) > 1 {
                    // a value outside the field (or not found by this
                    // search): not decided
                    return Ok(None);
                }
                let root: RationalFunction = p.nth(0).neg().div(&p.LC())?;
                if !values.contains(&root) {
                    values.push(root);
                }
            }
        }
    }
    let mut units: Vec<RationalFunction> = Vec::new();
    for value in &values {
        let hc: TowerPoly = f0.add(&f1.mul_ground(value))?;
        if hc.is_zero() {
            continue;
        }
        match power_of(&hc, np, &gens)? {
            NthRoot::NotAPower => {}
            NthRoot::Outside => return Ok(None),
            NthRoot::Found(g) => units.push(g),
        }
    }
    Ok(Some(units))
}

/// The order and the coefficient of the leading term of the nonzero `p` at infinity
/// (the degree) or at `t = 0` (the lowest power) (`_leading`).
pub(super) fn leading(p: &TowerPoly, at_infinity: bool) -> (i64, RationalFunction) {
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
pub(super) enum Answer {
    Nonelementary,
    Elementary(ElementaryAnswer),
}

/// The fields of an elementary [`Answer`].
pub(super) struct ElementaryAnswer {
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
    Ok(Some(Answer::Elementary(ElementaryAnswer { x: x.div(&b)?, logs, b })))
}

/// The integral of the component `G[j]*ytilde**j` (`j > 0`) (`_component`).
pub(super) fn component(tower: &mut Tower, j: usize) -> PolyResult<Option<Answer>> {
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
    if residues.kind == ResidueKind::Nonconstant {
        // Liouville's theorem: the residues of an elementary integral at
        // the normal places are constants
        return Ok(Some(Answer::Nonelementary));
    }
    // a radicand of degree one in a generator below t: the units with a
    // nonzero component are the factors of the fibres of a pencil
    // (pencil_units), w - g in the model w**Np = ft, z - g/b for jp = 1
    let scale: RationalFunction = if jp == 1 { b_element.clone() } else { rf(1) };
    let pencil: Option<Vec<RationalFunction>> = match pencil_units(&ft, np, de)? {
        None => None,
        Some(found) => Some(found.iter().map(|g| g.div(&scale)).collect::<PolyResult<_>>()?),
    };
    let mut units: Vec<RationalFunction> = Vec::new();
    if residues.kind == ResidueKind::Constant {
        let mut extra: Vec<TowerPoly> = Vec::new();
        for g in pencil.iter().flatten() {
            extra.extend(TowerPoly::from_element(g, &de.t)?);
        }
        let Some(found) = residue_units(&residues, &fz, np, jp, &b, &ft, &ramified, de, &extra)? else {
            return Ok(None);
        };
        units.extend(found);
    }
    // the units z - p for jp = 1, w - p otherwise (z - p would vanish at
    // several places of an orbit)
    let (found_units, mut complete) = if jp == 1 {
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
    if let Some(pencil) = pencil.filter(|_| !complete) {
        // the components of the S-units are combinations of those of the
        // units of the pencil (their span holds the logarithmic part)
        for g in pencil {
            if !units.contains(&g) {
                units.push(g);
            }
        }
        complete = true;
    }
    if units.is_empty() {
        if !complete {
            return Ok(None);
        }
        // Theorem (module documentation): no residue at a normal place and no
        // completely split place of S (or only S-units without a component,
        // pencil_units), so the logarithmic part of the component is zero,
        // and the Risch differential equation has no solution in K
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

/// The logarithms of the units `u = w - g` of the components with `Np > 2`, collected by
/// unit (the components `jp` of one unit share its conjugates): `c*pi_jp(Du/u) =
/// (c/Np)*sum_k zeta**(-jp*k)*D log(zeta**k*w - g)`, so that the coefficient of
/// `log(zeta**k*w - g)` is `W_k = sum_jp c_jp*zeta**(-jp*k)/Np`. [`Logarithms::terms`]
/// writes them without roots of unity: `W_0*log(w - g)`, `W_(Np/2)*log(w + g)` for an even
/// `Np` and, for `0 < k < Np/2`, with `theta = 2*pi*k/Np`,
///
/// `A*log(w**2 - 2*cos(theta)*g*w + g**2) + 2*B*atan((g - cos(theta)*w)/(sin(theta)*w))`,
///
/// `A = sum_jp c_jp*cos(jp*theta)/Np`, `B = sum_jp c_jp*sin(jp*theta)/Np`: `W_k = A - I*B`
/// and `W_(Np - k) = A + I*B`, the argument of the logarithm is `(zeta**k*w -
/// g)*(zeta**(-k)*w - g)` and `D atan(X) = D(log(zeta**k*w - g) - log(zeta**(-k)*w -
/// g))/(2*I)`, identities of analytic functions whatever the values of `c`, `g` and `w`.
/// The terms are real when `w`, `g` and the `c_jp` are (a real integrand), and the arc
/// tangent has no jump where `w > 0` (`_Logarithms`).
pub(super) struct Logarithms {
    /// For each `(w, g, Np)` the coefficients `c_jp`, in the order of insertion.
    units: Vec<((Basic, Basic, usize), Vec<(usize, RationalFunction)>)>,
}

impl Logarithms {
    pub(super) fn new() -> Logarithms {
        Logarithms { units: Vec::new() }
    }

    /// Add `c*pi_jp(D log(w - g))` (`add`).
    fn insert(&mut self, w: Basic, g: Basic, np: usize, jp: usize, c: &RationalFunction) -> PolyResult<()> {
        let key: (Basic, Basic, usize) = (w, g, np);
        let position: usize = match self.units.iter().position(|(known, _)| *known == key) {
            Some(position) => position,
            None => {
                self.units.push((key, Vec::new()));
                self.units.len() - 1
            }
        };
        let found: &mut Vec<(usize, RationalFunction)> = &mut self.units[position].1;
        match found.iter_mut().find(|(known, _)| *known == jp) {
            Some(entry) => entry.1 = entry.1.add(c)?,
            None => found.push((jp, c.clone())),
        }
        Ok(())
    }

    /// The logarithms and arc tangents, as functions of `x`.
    pub(super) fn terms(&self, de: &DifferentialExtension) -> PolyResult<Vec<Basic>> {
        let mut found: Vec<Basic> = Vec::new();
        for ((w, g, np), cs) in &self.units {
            let index: RationalFunction = rf(*np as i64);
            let mut total: RationalFunction = rf(0);
            let mut alternating: RationalFunction = rf(0);
            for (jp, c) in cs {
                total = total.add(c)?;
                alternating = if jp % 2 == 0 {
                    alternating.add(c)?
                } else {
                    alternating.sub(c)?
                };
            }
            if !total.is_zero() {
                let argument: Basic = add(&[w.clone(), mul(&[int(-1), g.clone()])?])?;
                found.push(mul(&[back(&total.div(&index)?, de)?, log(&argument)?])?);
            }
            if np % 2 == 0 && !alternating.is_zero() {
                // log(-w - g) and log(w + g) have the same derivative
                let argument: Basic = add(&[w.clone(), g.clone()])?;
                found.push(mul(&[back(&alternating.div(&index)?, de)?, log(&argument)?])?);
            }
            for k in 1..np.div_ceil(2) {
                crate::timeout::check()?;
                let (a, b) = trigonometric_coefficients(cs, *np, k, de)?;
                let theta: Basic = angle(k, *np)?;
                let (cosine, sine) = (cos(&theta)?, sin(&theta)?);
                if a != Basic::zero() {
                    let norm: Basic = add(&[
                        pw(w, &int(2))?,
                        mul(&[int(-2), cosine.clone(), g.clone(), w.clone()])?,
                        pw(g, &int(2))?,
                    ])?;
                    found.push(mul(&[a, log(&norm)?])?);
                }
                if b != Basic::zero() {
                    let above: Basic = add(&[g.clone(), mul(&[int(-1), cosine, w.clone()])?])?;
                    let quotient: Basic = crate::core::mul::div(&above, &mul(&[sine, w.clone()])?)?;
                    found.push(mul(&[int(2), b, atan(&quotient)?])?);
                }
            }
        }
        Ok(found)
    }
}

/// `2*pi*k/n`.
fn angle(k: usize, n: usize) -> R {
    mul(&[small_rational(2 * k as i64, n as i64), Basic::atom(Head::Pi)])
}

/// The Möbius function of `n >= 1` (`_mobius`).
fn mobius(n: usize) -> i64 {
    let mut n: usize = n;
    let mut result: i64 = 1;
    let mut p: usize = 2;
    while p * p <= n {
        if n % p == 0 {
            n /= p;
            if n % p == 0 {
                return 0;
            }
            result = -result;
        }
        p += 1;
    }
    if n > 1 {
        -result
    } else {
        result
    }
}

/// `(A, B)` of [`Logarithms`] for `theta = 2*pi*k/Np`: `sum_jp c_jp*cos(jp*theta)/Np` and
/// `sum_jp c_jp*sin(jp*theta)/Np`, the `c_jp` grouped by `m = min(r, Np - r)`, `r = jp*k mod
/// Np` (the value of `cos(2*pi*r/Np)` and, up to its sign, `sin(2*pi*r/Np)`). The `r` are
/// the residues with `gcd(r, Np) = h = gcd(k, Np)` (`jp` is prime to `Np`); when all the `m
/// < Np/2` with `gcd(m, Np) = h` have one coefficient `a`, their cosines are written as
/// their sum `a*mu(Np/h)/2` (Ramanujan's sum: the primitive `Np/h`-th roots of unity add up
/// to `mu(Np/h)`) (`_trigonometric_coefficients`).
fn trigonometric_coefficients(
    cs: &[(usize, RationalFunction)],
    np: usize,
    k: usize,
    de: &DifferentialExtension,
) -> PolyResult<(Basic, Basic)> {
    let index: RationalFunction = rf(np as i64);
    let mut cosines: BTreeMap<usize, RationalFunction> = BTreeMap::new();
    let mut sines: BTreeMap<usize, RationalFunction> = BTreeMap::new();
    let mut rational: RationalFunction = rf(0);
    for (jp, c) in cs {
        let r: usize = (jp * k) % np;
        let m: usize = r.min(np - r);
        if 2 * m == np {
            // cos(pi) = -1, sin(pi) = 0
            rational = rational.sub(c)?;
            continue;
        }
        let cosine: RationalFunction = cosines.get(&m).cloned().unwrap_or_else(|| rf(0)).add(c)?;
        cosines.insert(m, cosine);
        let sine: RationalFunction = sines.get(&m).cloned().unwrap_or_else(|| rf(0));
        sines.insert(m, if r == m { sine.add(c)? } else { sine.sub(c)? });
    }
    cosines.retain(|_, c| !c.is_zero());
    sines.retain(|_, c| !c.is_zero());
    let h: usize = index_gcd(k, np);
    let full: bool = (1..np.div_ceil(2))
        .filter(|m| index_gcd(*m, np) == h)
        .eq(cosines.keys().copied());
    let one_value: Option<RationalFunction> = cosines
        .values()
        .next()
        .filter(|first| cosines.values().all(|c| c == *first))
        .cloned();
    if let Some(value) = one_value.filter(|_| full) {
        rational = rational.add(&value.mul(&rf(mobius(np / h)))?.div(&rf(2))?)?;
        cosines.clear();
    }
    let mut a: Vec<Basic> = vec![back(&rational.div(&index)?, de)?];
    for (m, c) in &cosines {
        a.push(mul(&[back(&c.div(&index)?, de)?, cos(&angle(*m, np)?)?])?);
    }
    let mut b: Vec<Basic> = Vec::new();
    for (m, c) in &sines {
        b.push(mul(&[back(&c.div(&index)?, de)?, sin(&angle(*m, np)?)?])?);
    }
    Ok((add(&a)?, add(&b)?))
}

/// The integral of a component as a function of `x`; the logarithms of the conjugates
/// `zeta**k*w - gs` for `Np > 2` are added to `logarithms`, where those of the components
/// of the same unit are collected (`_answer_expr`).
pub(super) fn answer_expr(
    answer: &ElementaryAnswer,
    tower: &Tower,
    j: usize,
    base: &Basic,
    logarithms: &mut Logarithms,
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
            logarithms.insert(w, back(&gs, de)?, np, jp, c)?;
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
    let mut logarithms: Logarithms = Logarithms::new();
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
                elementary.push(answer_expr(&answer, &tower, j, &split.base, &mut logarithms)?);
            }
        }
    }
    elementary.extend(logarithms.terms(&tower.de)?);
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
pub(super) fn power_part(beta: &RationalFunction, n: usize, gens: &[Basic]) -> PolyResult<Option<RationalFunction>> {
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
    fn roots_of_gaussian_numbers() {
        let i: RationalFunction = RationalFunction::imaginary_unit();
        // sqrt(I) = (1 + I)/sqrt(2), sqrt(3 - 4*I) = 2 - I
        let root = constant_root(&i, 2).unwrap().unwrap();
        assert_eq!(root.pow(2).unwrap(), i);
        let c = rf(3).sub(&i.mul(&rf(4)).unwrap()).unwrap();
        assert_eq!(constant_root(&c, 2).unwrap(), Some(rf(2).sub(&i).unwrap()));
        // |1 + I| is irrational
        assert_eq!(constant_root(&rf(1).add(&i).unwrap(), 2).unwrap(), None);
    }

    #[test]
    fn mobius_function() {
        let values: Vec<i64> = (1..=12).map(mobius).collect();
        assert_eq!(values, vec![1, -1, -1, 0, -1, 1, -1, 0, 0, 1, -1, 0]);
    }

    #[test]
    fn powers_modulo_a_polynomial() {
        let t: Basic = crate::core::symbol::Symbol::new("t", &[]).0;
        let m: TowerPoly = TowerPoly::from_list(&[rf(1), rf(0), rf(-2)], &t);
        let p: TowerPoly = TowerPoly::from_list(&[rf(1), rf(1)], &t);
        for n in 1..8 {
            assert_eq!(power_modulo(&p, n, &m).unwrap(), p.pow(n).rem(&m).unwrap());
        }
    }

    #[test]
    fn multiples_by_roots_of_unity() {
        let t: Basic = crate::core::symbol::Symbol::new("t", &[]).0;
        let v: TowerPoly = TowerPoly::from_list(&[rf(1), rf(0), rf(-2)], &t);
        let beta: TowerPoly = TowerPoly::from_list(&[rf(1), rf(1)], &t);
        let i: RationalFunction = RationalFunction::imaginary_unit();
        let multiple =
            |c: &RationalFunction, n: usize| root_of_unity_multiple(&beta.mul_ground(c), &beta, &v, n).unwrap();
        assert!(multiple(&rf(-1), 2) && multiple(&i, 4));
        assert!(!multiple(&rf(-1), 3) && !multiple(&rf(2), 2));
    }

    #[test]
    fn factors_over_the_gaussian_rationals() {
        let t: Basic = crate::core::symbol::Symbol::new("t", &[]).0;
        let v: TowerPoly = TowerPoly::from_list(&[rf(1), rf(0), rf(1)], &t);
        assert_eq!(irreducible_factors(&v, false).unwrap().unwrap().len(), 1);
        assert_eq!(irreducible_factors(&v, true).unwrap().unwrap().len(), 2);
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
            ("(1 + exp(x))/((x + exp(x))*(x + exp(x) + 1)**(1/3))", Some(("log((x + exp(x) + 1)**(1/3) - 1) - log((x + exp(x) + 1)**(2/3) + (x + exp(x) + 1)**(1/3) + 1)/2 - sqrt(3)*atan(2*sqrt(3)*((x + exp(x) + 1)**(1/3)/2 + 1)/(3*(x + exp(x) + 1)**(1/3)))", "0"))),
            ("(1 + exp(x))/((x + exp(x))*(x + exp(x) + 1)**(2/3))", Some(("log((x + exp(x) + 1)**(1/3) - 1) - log((x + exp(x) + 1)**(2/3) + (x + exp(x) + 1)**(1/3) + 1)/2 + sqrt(3)*atan(2*sqrt(3)*((x + exp(x) + 1)**(1/3)/2 + 1)/(3*(x + exp(x) + 1)**(1/3)))", "0"))),
            ("exp(2*x)/sqrt(exp(4*x) + x*exp(x) + 1)", Some(("0", "Integral(exp(2*x)/sqrt(x*exp(x) + exp(4*x) + 1), x)"))),
            ("(x*exp(x) + 1)**(1/5)", Some(("0", "Integral((x*exp(x) + 1)**(1/5), x)"))),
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
