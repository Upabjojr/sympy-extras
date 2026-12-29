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
//!    Nonzero constant residues (`N' = 2` only: the residues come in pairs
//!    `\pm r` at the two places above `\theta`) need functions with these
//!    divisors: for each rational value `\rho` of `r^2`, with `V_\rho =
//!    \gcd(V, R - \rho)`, the residue `r(\theta) = r_0` at the place where
//!    `z = \beta(\theta)`, `\beta = r_0 DV/A \bmod V_\rho`; when `\beta^2 -
//!    z^2 = V_\rho Q` with `Q` a unit at the normal places, `u_\rho = w -
//!    b\beta` vanishes at these places only (among the normal ones). Other
//!    cases (an irrational `\rho`, another `Q`) are refused. After the
//!    logarithms of the `u_\rho`, the residues are zero: every remaining
//!    `v_i` has order zero at every normal place, an `S`-unit, `S` the places
//!    above the special polynomials and above infinity.
//! 2. *The logarithmic part.* The group `U` of `S`-units modulo `\bar C^*`
//!    embeds `\sigma`-equivariantly into the divisors supported on `S`, and the
//!    component of the logarithmic part lies in the image of the
//!    `\zeta^{j'}`-eigenspace of `U \otimes \bar C`. On an orbit of `s` places
//!    of `S` the permutation action of `\sigma` has the `s`-th roots of unity
//!    as eigenvalues, so the primitive `N'`-th roots only occur on free orbits:
//!    `N'` places permuted cyclically, that is a place of `S` that splits
//!    completely in `L_j` (unramified, `f/p^\mu` an `N'`-th power at it). **If
//!    no place of `S` splits completely, the logarithmic part of the
//!    component is zero**, and the Risch differential equation without
//!    solution proves the integral nonelementary. At a place which splits
//!    completely, `w` has an expansion `\gamma s + \dots` (`s = t^m` at
//!    infinity or at `t = 0`); when a truncation `p` of it (completing the
//!    square for `N' = 2`) makes `f - p^{N'}` a unit outside `S`, the
//!    `S`-unit `u = w - p` vanishes at the one place of the orbit where `p` is
//!    the expansion of `w`, so its divisor has a nonzero eigencomponent on that
//!    orbit. One free orbit, or the two of an exponential (`t = 0` and
//!    infinity) when the unit of one of them has the same order at the two
//!    places of the other (a triangular matrix), give units whose
//!    eigencomponents span the eigenspace; for `N' = 2` the component
//!    `\pi_1(Du/u)` of an `S`-unit depends only on the eigencomponent of its
//!    divisor (a product with the zero component is a constant), so the
//!    logarithmic part is `\sum c_u \pi_1(Du/u)` over these units and the
//!    `u_\rho`, and the parametric Risch differential equation `Dh +
//!    \frac{j}{N}\frac{Df}{f} h + \sum c_u q_u = g_j` (`q_u w = \pi_1(Du/u)`,
//!    `prde.param_rischDE`) decides the component: no solution, a
//!    nonelementary integral; a solution, the antiderivative `h w +
//!    \sum \frac{c_u}{2}\log\frac{w - p_u}{w + p_u}`, with `I c_u
//!    \operatorname{atan}(w/r)` for `p_u = I r`.
//!
//! Everything else is refused (`None`): radicands not involving the top
//! generator of the tower (an algebraic base below a transcendental monomial),
//! several radicands, radicals inside exponentials and logarithms, monomials
//! other than primitive, hyperexponential and hypertangent ones, logarithms
//! when `N' > 2`, irrational squares of residues, free orbits whose units are
//! not found or not known to be independent (the places above `t = \pm I` of
//! a tangent: `\sqrt{\tan x}`).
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

#![allow(non_snake_case, clippy::type_complexity)]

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
use crate::numbers::{abs, denom, gcd, is_negative, lcm, numer, Int, Rat};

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

/// The tower of the components and the radicand (`None` when the radicand does
/// not involve its top generator, or the top generator is not a primitive,
/// hyperexponential or hypertangent monomial, or the multiplicities of the
/// radicand share a factor with `N`) (`_tower`).
fn tower_of(split: &Split, x: &Basic, handle_first: &str, rewrite_complex: Option<bool>) -> PolyResult<Option<Tower>> {
    let n: usize = split.n;
    let z: Vec<Basic> = (0..n).map(|_| unique_dummy("z")).collect();
    let w: Basic = unique_dummy("w");
    let mut terms: Vec<Basic> = Vec::new();
    for (g, zj) in split.components.iter().zip(&z) {
        terms.push(mul(&[g.clone(), zj.clone()])?);
    }
    terms.push(mul(&[split.base.clone(), w.clone()])?);
    let e: Basic = add(&terms)?;
    let mut orders: Vec<&str> = vec![handle_first];
    orders.extend(["log", "exp"].into_iter().filter(|h| *h != handle_first));
    let mut placeholders: Vec<Basic> = z.clone();
    placeholders.push(w.clone());
    for order in orders {
        let de: DifferentialExtension = match DifferentialExtension::new(&e, x, order, true, rewrite_complex) {
            Ok(de) => de,
            Err(error) if unsupported_constant(&error) => continue,
            Err(error) => return Err(error),
        };
        if !matches!(de.case, Case::Exp | Case::Primitive | Case::Tan) {
            continue;
        }
        let t: Basic = de.t.clone();
        let element: RationalFunction = de.fa.as_element()?.div(&de.fd.as_element()?)?;
        let b: RationalFunction = element.diff(&w)?;
        if !b.has(std::slice::from_ref(&t)) || b.has(&placeholders) {
            continue;
        }
        let g: Vec<RationalFunction> = z.iter().map(|zj| element.diff(zj)).collect::<PolyResult<_>>()?;
        if g.iter().any(|gj| gj.has(&placeholders)) {
            continue;
        }
        let (bn, bd) = frac_in(&b, &t, false)?;
        let ft: TowerPoly = bn.mul(&bd.pow(n - 1))?;
        let (_, factors) = ft.sqf_list();
        let mut common: Int = Int::from(n);
        for (p, m) in &factors {
            if p.degree(None) > 0 {
                common = gcd(&common, &Int::from(*m));
            }
        }
        if common != Int::ONE {
            continue;
        }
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
        let b: TowerPoly = p
            .neg()
            .mul(&u.mul(&dv)?.mul_ground(&order).invert(&v)?)?
            .rem(&v)?;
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

/// For `Np = 2`: `gs = b*beta` for each value `r**2` of the squares of the residues,
/// with `u = w - gs` (`z - beta` up to the factor `b` of `K`) vanishing exactly at the
/// places with the residue `r` (`beta(theta) = z(P)` there; at the other place above
/// `theta` it is `-2*beta(theta)*b`, not zero) and a unit at the other unramified
/// normal places, so that a multiple of `pi_1(Du/u)` has the residues of the
/// integrand at these places (`u` may vanish to a higher order `m` there, the same at
/// all of them: `beta**2 - Fz` is `Vr**m` times a unit); `None` when a value is not
/// rational, `r` is not in the field of the tower or `beta**2 - Fz` has other normal
/// factors (`_residue_units`).
fn residue_units(
    residues: &Residues,
    b: &TowerPoly,
    fz: &TowerPoly,
    ramified: &TowerPoly,
    de: &DifferentialExtension,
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
        let Some(r) = constant_root(value, 2)? else {
            return Ok(None);
        };
        // the residue (P/DV)(theta)*z(P) is r where z(P) = r*DV(theta)/P(theta)
        let beta: TowerPoly = dv.mul_ground(&r).mul(&p.invert(&vr)?)?.rem(&vr)?;
        // beta**2 - Fz = Vr**m*Q with Q prime to Vr: u vanishes to the
        // same order m at the places of every root of Vr (a single unit
        // for the residue r at all of them; when the orders differ, the
        // function with the divisor of the residues is not w - b*beta)
        let mut q: TowerPoly = beta.pow(2).sub(fz)?;
        let mut m: usize = 0;
        loop {
            crate::timeout::check()?;
            let (quotient, remainder) = q.div(&vr)?;
            if !remainder.is_zero() {
                break;
            }
            q = quotient;
            m += 1;
        }
        if m == 0 || q.gcd(&vr)?.degree(None) > 0 || !is_s_unit(&q, de, Some(ramified))? {
            return Ok(None);
        }
        units.push(beta.mul(b)?.as_element()?);
    }
    Ok(Some(units))
}

// ---------------------------------------------------------------------
// the places above the special polynomials and infinity

/// An `n`-th root of the rational number `c` in the field of the tower (`I` and the
/// square roots of integers) (`_constant_root`).
fn constant_root(c: &RationalFunction, n: usize) -> PolyResult<Option<RationalFunction>> {
    let Some(q) = c.as_fraction().filter(|q| !q.is_zero()) else {
        return Ok(None);
    };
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
                    return Ok(NthRoot::NotAPower);
                }
                root = root.mul(&factor.as_element()?.pow(sign * (m / n) as i64)?)?;
            }
        }
    }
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

/// A place of `S` which splits completely in `K(w)`: above a root of a special
/// polynomial (`order` the order of `s`, `beta` the coefficient of `s**Np` in `ft`) or
/// above infinity (`order` the degree of `s`); `gs` is the polynomial of the
/// `S`-unit `w - gs` (`None` when none was found) (`_Orbit`).
struct Orbit {
    at_infinity: bool,
    order: i64,
    beta: RationalFunction,
    gs: Option<TowerPoly>,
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

/// The free orbit above a place where `ft` is `beta*s**Np` to the first order (`s =
/// t**order`, at infinity or at `t = 0`), `None` when the place does not split
/// completely; its `S`-unit `w - p` for a truncation `p` of the expansion of `w`
/// there with `ft - p**Np` a unit at the unramified normal places (`_orbit`).
fn orbit(
    ft: &TowerPoly,
    np: usize,
    beta: &RationalFunction,
    order: i64,
    at_infinity: bool,
    ramified: &TowerPoly,
    de: &DifferentialExtension,
    gens: &[Basic],
) -> PolyResult<Option<Orbit>> {
    let with = |gs: Option<TowerPoly>| Orbit {
        at_infinity,
        order,
        beta: beta.clone(),
        gs,
    };
    let gamma: RationalFunction = match nth_root(beta, np, gens)? {
        NthRoot::NotAPower => return Ok(None),
        NthRoot::Outside => return Ok(Some(with(None))),
        NthRoot::Found(gamma) => gamma,
    };
    for p in truncated_roots(ft, np, &gamma, order, at_infinity, ft.degree(None))? {
        if is_s_unit(&ft.sub(&p.pow(np))?, de, Some(ramified))? {
            return Ok(Some(with(Some(p))));
        }
    }
    Ok(Some(with(None)))
}

/// The free orbit above the root `+-I` of `t**2 + 1` (the candidate `w - gamma*(t -
/// root)**(mu/Np)` only) (`_special_orbit`).
fn special_orbit(
    ft: &TowerPoly,
    np: usize,
    root: &RationalFunction,
    ramified: &TowerPoly,
    de: &DifferentialExtension,
    gens: &[Basic],
) -> PolyResult<Option<Orbit>> {
    let linear: TowerPoly = TowerPoly::from_list(&[rf(1), root.neg()], &de.t);
    let mut mu: usize = 0;
    let mut rest: TowerPoly = ft.clone();
    loop {
        crate::timeout::check()?;
        let (q, r) = rest.div(&linear)?;
        if !r.is_zero() {
            break;
        }
        rest = q;
        mu += 1;
    }
    if mu % np != 0 {
        return Ok(None);
    }
    let beta: RationalFunction = rest.eval(root);
    let order: usize = mu / np;
    let gs: Option<TowerPoly> = match nth_root(&beta, np, gens)? {
        NthRoot::NotAPower => return Ok(None),
        NthRoot::Outside => None,
        NthRoot::Found(gamma) => {
            let gs: TowerPoly = linear.pow(order).mul_ground(&gamma);
            if is_s_unit(&ft.sub(&gs.pow(np))?, de, Some(ramified))? {
                Some(gs)
            } else {
                None
            }
        }
    };
    Ok(Some(Orbit {
        at_infinity: false,
        order: order as i64,
        beta,
        gs,
    }))
}

/// The places above the special polynomials and above infinity which split
/// completely in `K(w)`, `w**Np == ft` (Kummer theory: an unramified place splits
/// completely when the leading coefficient of `ft` there is an `Np`-th power in the
/// residue field) (`_free_orbits`).
fn free_orbits(ft: &TowerPoly, np: usize, ramified: &TowerPoly, de: &DifferentialExtension) -> PolyResult<Vec<Orbit>> {
    let gens: Vec<Basic> = de.T.iter().filter(|v| **v != de.t).cloned().collect();
    let index: i64 = np as i64;
    let mut orbits: Vec<Orbit> = Vec::new();
    match de.case {
        Case::Exp => {
            let (mu, beta) = leading(ft, false);
            if mu % index == 0 {
                orbits.extend(orbit(ft, np, &beta, mu / index, false, ramified, de, &gens)?);
            }
        }
        Case::Tan => {
            let i: RationalFunction = RationalFunction::imaginary_unit();
            for root in [i.clone(), i.neg()] {
                orbits.extend(special_orbit(ft, np, &root, ramified, de, &gens)?);
            }
        }
        _ => {}
    }
    let delta: i64 = ft.degree(None);
    if delta % index == 0 {
        orbits.extend(orbit(ft, np, &ft.LC(), delta / index, true, ramified, de, &gens)?);
    }
    Ok(orbits)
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

/// Whether the `S`-units `w - gs` of the free orbits have divisors whose
/// `zeta`-components span the `zeta`-eigenspace of the divisors on these orbits. On
/// its own orbit `w - gs` vanishes at the one place where `gs` is the expansion of `w`
/// and has the order of `s` at the others, a nonzero component; on another orbit,
/// where `w` is `zeta**k gamma s'` to the first order, its order is the same at every
/// place (a zero component) unless the leading term of `gs` there is one of these.
/// One free orbit, or the two of an exponential (`t = 0` and infinity) with one of the
/// two components zero (a triangular matrix); the orbits above `t = +-I` of a tangent
/// are not compared (`_independent`).
fn independent(orbits: &[Orbit], np: usize, case: Case) -> PolyResult<bool> {
    if orbits.len() <= 1 {
        return Ok(true);
    }
    if case != Case::Exp || orbits.len() != 2 || orbits[0].at_infinity == orbits[1].at_infinity {
        return Ok(false);
    }
    for (this, other) in [(&orbits[0], &orbits[1]), (&orbits[1], &orbits[0])] {
        let Some(gs) = &this.gs else {
            return Ok(false);
        };
        let (order, c) = leading(gs, other.at_infinity);
        if order != other.order || c.pow(np as i64)? != other.beta {
            return Ok(true);
        }
    }
    Ok(false)
}

// ---------------------------------------------------------------------
// one component

/// The integral of a component: `X*w**j'` plus, for each `(c, gs)` of `logs`, `c` times
/// the integral of the component of `Du/u`, `u = w - gs`; `Nonelementary` when it is
/// proved not to be elementary (`_Answer`).
enum Answer {
    Nonelementary,
    Elementary {
        x: RationalFunction,
        logs: Vec<(RationalFunction, RationalFunction)>,
    },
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

/// Decide `g == Dh + a*h + sum_i c_i*q_i` (`q_i*w**jp` the component of `D(u_i)/u_i`,
/// `u_i = w - gs_i` for `gs_i` in `units`) by the parametric Risch differential
/// equation (`_logarithmic_part`).
fn logarithmic_part(
    a: &RationalFunction,
    g: &RationalFunction,
    ft: &TowerPoly,
    np: usize,
    jp: usize,
    units: Vec<RationalFunction>,
    de: &mut DifferentialExtension,
) -> PolyResult<Option<Answer>> {
    let t: Basic = de.t.clone();
    let f: RationalFunction = ft.as_element()?;
    let df: RationalFunction = derivation(ft, de, false)?.as_element()?;
    let index: i64 = np as i64;
    let mut qs: Vec<RationalFunction> = Vec::new();
    for gs in &units {
        // 1/u = sum_i gs**(Np - 1 - i)*w**i/(f - gs**Np) and
        // Du = (Df/(Np*f))*w - D(gs): the coefficient of w**jp of Du/u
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
    let logs: Vec<(RationalFunction, RationalFunction)> = cs
        .into_iter().zip(units).filter(|(c, _)| !c.is_zero()).collect();
    if !logs.is_empty() && np != 2 {
        // the logarithms need the roots of unity of order Np
        return Ok(None);
    }
    Ok(Some(Answer::Elementary { x, logs }))
}

/// The integral of the component `G[j]*ytilde**j` (`j > 0`) (`_component`).
fn component(tower: &mut Tower, j: usize) -> PolyResult<Option<Answer>> {
    let n: usize = tower.n;
    let ft: TowerPoly = tower.ft.clone();
    let g: RationalFunction = tower.g[j].clone();
    let de: &mut DifferentialExtension = &mut tower.de;
    let d: usize = small(&gcd(&Int::from(j), &Int::from(n)))? as usize;
    let (np, jp) = (n / d, j / d);
    let f: RationalFunction = ft.as_element()?;
    let df: RationalFunction = derivation(&ft, de, false)?.as_element()?;
    let a: RationalFunction = rf(j as i64).mul(&df)?.div(&f.mul(&rf(n as i64))?)?;
    if let Some(x) = solve_rde(&a, &g, de)? {
        return Ok(Some(Answer::Elementary { x, logs: Vec::new() }));
    }
    // no part without logarithms: residues at the normal places, for
    // z = w**jp/b integral over k[t], z**Np = Fz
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
    let Some(residues) = normal_residues(&g.mul(&b_element)?, &az, &ramified, &fz, np, de)? else {
        return Ok(None);
    };
    let mut units: Vec<RationalFunction> = Vec::new();
    match residues.kind {
        // Liouville's theorem: the residues of an elementary integral at
        // the normal places are constants
        ResidueKind::Nonconstant => return Ok(Some(Answer::Nonelementary)),
        ResidueKind::Constant => {
            if np != 2 {
                return Ok(None);
            }
            let Some(found) = residue_units(&residues, &b, &fz, &ramified, de)? else {
                return Ok(None);
            };
            units.extend(found);
        }
        ResidueKind::Zero => {}
    }
    let orbits: Vec<Orbit> = free_orbits(&ft, np, &ramified, de)?;
    for orbit in &orbits {
        let Some(gs) = &orbit.gs else {
            return Ok(None);
        };
        units.push(gs.as_element()?);
    }
    if !independent(&orbits, np, de.case)? {
        return Ok(None);
    }
    if units.is_empty() {
        // Theorem (module documentation): no residue at a normal place and no
        // completely split place of S, so the logarithmic part of the
        // component is zero, and the Risch differential equation has no
        // solution in K
        return Ok(Some(Answer::Nonelementary));
    }
    logarithmic_part(&a, &g, &ft, np, jp, units, de)
}

/// The integral of a component as a function of `x` (`_answer_expr`).
fn answer_expr(
    x: &RationalFunction,
    logs: &[(RationalFunction, RationalFunction)],
    tower: &Tower,
    j: usize,
    base: &Basic,
) -> R {
    let (de, n) = (&tower.de, tower.n);
    let bd: RationalFunction = tower.bd.as_element()?;
    let mut result: Basic = mul(&[
        back(&x.mul(&bd.pow(j as i64)?)?, de)?,
        pw(base, &small_rational(j as i64, n as i64))?,
    ])?;
    let i: RationalFunction = RationalFunction::imaginary_unit();
    let unit: [Basic; 1] = [Basic::imaginary_unit()];
    for (c, gs) in logs {
        // c*pi_1(Du/u) = (c/2)*D log(u/sigma(u)), u = w - gs, sigma(u) = -w - gs
        let w: Basic = mul(&[
            back(&bd.pow((n / 2) as i64)?, de)?,
            pw(base, &small_rational(1, 2))?,
        ])?;
        let r: RationalFunction = gs.div(&i)?;
        let ci: RationalFunction = c.mul(&i)?;
        let term: Basic = if gs.has(&unit) && !r.has(&unit) && !ci.has(&unit) {
            // gs = I*r: D log((w - I*r)/(w + I*r)) = 2*I*D atan(w/r), so the
            // term is I*c*atan(w/r) up to a constant, real for real w, r
            let quotient: Basic = mul(&[w, pw(&back(&r, de)?, &int(-1))?])?;
            mul(&[back(&ci, de)?, atan(&quotient)?])?
        } else {
            let g: Basic = back(gs, de)?;
            let above: Basic = add(&[w.clone(), mul(&[int(-1), g.clone()])?])?;
            let quotient: Basic = mul(&[above, pw(&add(&[w, g])?, &int(-1))?])?;
            mul(&[
                mul(&[back(c, de)?, small_rational(1, 2)])?,
                log(&quotient)?,
            ])?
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
        return Ok(None);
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
            Some(Answer::Elementary { x: h, logs }) => {
                elementary.push(answer_expr(&h, &logs, &tower, j, &split.base)?);
            }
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
        let (a, rest) = integrate_radical_tower(&f, &x, "log", None, "piecewise").unwrap().unwrap();
        assert_eq!(a.to_string(), "2*sqrt(x + exp(x))");
        assert_eq!(rest, Basic::zero());
        let (a, rest) = integrate_radical_tower(&y, &x, "log", None, "piecewise").unwrap().unwrap();
        assert_eq!(a, Basic::zero());
        assert!(matches!(rest.head(), Head::NonElementaryIntegral));
    }
}
