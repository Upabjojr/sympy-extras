//! The named sets of numbers, ported from `sympy_extras.sets.fancysets`:
//! the singletons `Naturals`, `Naturals0`, `Integers`, `Rationals`,
//! `Complexes` (memberships decided from the assumptions, and of a number from
//! its value too), ordered as SymPy orders them, and the images of sets
//! (`ImageSet`), with [`image_set`] evaluating as SymPy's constructor.
//!
//! The images `p*k + q` of the integers (the families, with parameters in `p`
//! and `q`), the lattices `a*m + b*n + c` and the polynomial images of the
//! integers have their memberships (conditions where they are not decided),
//! and the families their intersections, unions and complements, which SymPy
//! does not have but for the intersection of two families (by its Diophantine
//! solver; the linear equation is solved here by the extended Euclidean
//! algorithm): see "Images of the integers, lattices and condition sets" in
//! `docs/conventions.md`.

// PORTED FROM SYMPY: sympy/sets/fancysets.py (SymPy 1.14)
// Copyright (c) 2006-2023 SymPy Development Team. BSD 3-clause license,
// see sympy_extras/LICENSE-SymPy.

#![allow(clippy::mutable_key_type)]

use std::cell::RefCell;
use std::collections::{BTreeSet, HashMap};
use std::sync::OnceLock;

use crate::core::add::{add, sub};
use crate::core::assumptions::{is_number, Predicate};
use crate::core::basic::{Basic, Head};
use crate::core::expr::{is, is_expr};
use crate::core::function::{expand_default, xreplace_evaluated};
use crate::core::logic::{and_, boolean, false_, or_, true_, truth};
use crate::core::mul::{div, mul, neg};
use crate::error::{value_error, PolyError, PolyResult};
use crate::functions::elementary::complexes::real_imag_parts;
use crate::numbers::{denom, gcd, is_negative, lcm, mod_floor, mod_inverse, numer, rat_ceil, rat_floor, Int, Rat};

use super::sets::{
    complement, contains, empty_set, finite_set, fuzzy_and, intersection, interval, interval_parts, is_interval, union,
};

/// Whether the head is one of the named sets of numbers.
pub fn is_named_set(e: &Basic) -> bool {
    matches!(
        e.head(),
        Head::Naturals | Head::Naturals0 | Head::Integers | Head::Rationals | Head::Complexes
    )
}

/// The printed name of a named set (`set_name`).
pub fn set_name(e: &Basic) -> &'static str {
    match e.head() {
        Head::Naturals => "Naturals",
        Head::Naturals0 => "Naturals0",
        Head::Integers => "Integers",
        Head::Rationals => "Rationals",
        _ => "Complexes",
    }
}

fn tfn(value: Option<bool>) -> Option<Basic> {
    value.map(boolean)
}

/// The membership of an expression (`_contains`).
pub fn named_contains(s: &Basic, x: &Basic) -> PolyResult<Option<Basic>> {
    Ok(match s.head() {
        Head::Naturals | Head::Naturals0 => {
            let sign: Predicate = if matches!(s.head(), Head::Naturals) {
                Predicate::positive
            } else {
                Predicate::nonnegative
            };
            let integer: Option<bool> = integer_truth(x)?;
            if integer == Some(true) && is(x, sign) == Some(true) {
                return Ok(Some(true_()));
            }
            if integer == Some(false) || is(x, sign) == Some(false) {
                return Ok(Some(false_()));
            }
            None
        }
        // (a number is decided by its value too, as the ends of the intervals are: log(3)/log(2) was left undecided, and
        // so was log(3) in the image log(2)*k of the integers)
        Head::Integers => tfn(integer_truth(x)?),
        Head::Rationals => tfn(is(x, Predicate::rational)),
        _ => tfn(is(x, Predicate::complex)),
    })
}

/// The inclusions of the named sets (SymPy's, through its `Range`: `Naturals`
/// is a subset of `Integers`, the `Integers` of the `Rationals`, ...), and of
/// the integers in an image `step*k + offset` of them ([`family_subset`])
/// (`_NamedSet._eval_is_subset`).
pub(crate) fn named_eval_is_subset(s: &Basic, other: &Basic) -> PolyResult<Option<bool>> {
    if let (Some(mine), Some(theirs)) = (rank(s), rank(other)) {
        return Ok(Some(mine <= theirs));
    }
    if matches!(s.head(), Head::Integers) {
        if let (Some(f), Some(g)) = (family(s)?, family(other)?) {
            return family_subset(&f, &g);
        }
    }
    Ok(None)
}

// PORTED FROM SYMPY: sympy/sets/fancysets.py:Naturals.as_relational, Integers.as_relational
/// `x` is an integer greater than `-oo` (`low` is `-oo`) or at least `low`,
/// and less than `oo`: SymPy's `Eq(floor(x), x)` with the bounds, which also
/// keep out the complex numbers whose parts are integers (`floor(1 + I)` is
/// `1 + I`) (`_integer_relation`).
pub(crate) fn integer_relation(x: &Basic, low: &Basic) -> PolyResult<Basic> {
    use crate::core::relational::{eq, ge, lt};
    let integer: Basic = eq(&crate::functions::elementary::integers::floor(x)?, x)?;
    let lower: Basic = if matches!(low.head(), Head::NegativeInfinity) {
        lt(low, x)?
    } else {
        ge(x, low)?
    };
    Ok(crate::core::logic::and_(&[integer, lower, lt(x, &Basic::oo())?]))
}

/// The variables, the image and the base sets of an `ImageSet`.
fn image_parts(s: &Basic) -> (&[Basic], &Basic, &[Basic]) {
    (s.args()[0].args(), &s.args()[1], &s.args()[2..])
}

/// Whether an `ImageSet` is the image of an empty set (whether the image of
/// other sets is empty is not decided: the function may be undefined on them,
/// but a linear function with finite coefficients is defined everywhere)
/// (`ImageSet.is_empty`).
pub(crate) fn image_set_is_empty(s: &Basic) -> PolyResult<Option<bool>> {
    let (variables, image, base_sets) = image_parts(s);
    match any_is_empty(base_sets)? {
        Some(false) if is_expr(image) && linear_parts(image, variables)?.is_some() => Ok(Some(false)),
        Some(true) => Ok(Some(true)),
        _ => Ok(None),
    }
}

/// Whether the image is finite: the image of a finite set is, the image of an
/// infinite set under a linear function with a coefficient which vanishes at no
/// value of the parameters is not (that of one variable on an infinite base
/// set; `None` otherwise) (`ImageSet.is_finite_set`).
pub(crate) fn image_set_is_finite_set(s: &Basic) -> PolyResult<Option<bool>> {
    use super::sets::is_finite_set;
    let (variables, image, base_sets) = image_parts(s);
    if image_set_is_empty(s)? == Some(true) {
        return Ok(Some(true));
    }
    let mut finite: Vec<Option<bool>> = Vec::new();
    for base in base_sets {
        finite.push(is_finite_set(base)?);
    }
    let infinite_base: bool = finite.len() == 1 && finite[0] == Some(false);
    if fuzzy_and(finite) == Some(true) {
        return Ok(Some(true));
    }
    if infinite_base && is_expr(image) {
        if let Some((coefficients, _)) = linear_parts(image, variables)? {
            if nonzero(&coefficients[0])? == Some(true) {
                return Ok(Some(false));
            }
        }
    }
    Ok(None)
}

/// Whether one of the sets is empty.
fn any_is_empty(base_sets: &[Basic]) -> PolyResult<Option<bool>> {
    let mut values: Vec<Option<bool>> = Vec::new();
    for s in base_sets {
        values.push(crate::sets::sets::is_empty(s)?);
    }
    Ok(crate::sets::sets::fuzzy_or(values))
}

/// The membership of an expression in an `ImageSet`, `None` when it is not
/// decided. SymPy solves the equation of the image: not ported, but for an
/// image `p*k + q` of one set (`k` in it is `(other - q)/p`, with the case `p =
/// 0` where `p` may vanish), a polynomial image of the integers, the natural
/// numbers or the rationals with rational coefficients at a number (its
/// rational roots), and a lattice `a*m + b*n + c` of the integers with numbers
/// `a`, `b` linearly independent over the reals (the coordinates of `other -
/// c`): conditions on the parameters and on `other` where they are not decided
/// (0 and pi/2 in the families `pi*k` and `2*pi*k + pi/2` were left undecided,
/// and so were all the memberships with a symbol) (`ImageSet._contains`).
pub(crate) fn image_set_contains(s: &Basic, other: &Basic) -> PolyResult<Option<Basic>> {
    // nothing is in the image of an empty set (the bug in SymPy: 3 was in ImageSet(Lambda((x, y), x), Integers,
    // EmptySet), whose variable y does not occur in the image; sympy/sympy#32183 TI5)
    if image_set_is_empty(s)? == Some(true) {
        return Ok(Some(false_()));
    }
    let (variables, image, base_sets) = image_parts(s);
    if !is_expr(image) {
        return Ok(None);
    }
    if variables.len() == 1 && base_sets.len() == 1 {
        let (k, base): (&Basic, &Basic) = (&variables[0], &base_sets[0]);
        if let Some((coefficients, constant)) = linear_parts(image, variables)? {
            if coefficients[0] != Basic::zero() {
                return family_member(other, &coefficients[0], &constant, base);
            }
        }
        return polynomial_member(other, image, k, base);
    }
    if variables.len() >= 2 && base_sets.iter().all(|b| matches!(b.head(), Head::Integers)) {
        if let Some(reduced) = reduced_lattice(variables, image, base_sets)? {
            return contains(&reduced, other).map(Some);
        }
        return lattice_member(other, image, variables);
    }
    Ok(None)
}

/// The condition that `x` is an element, for an image `p*k + q` of one set with
/// `p` nonzero at every value of the parameters: the relation of `(x - q)/p` in
/// the base set (`NotImplementedError` for another image, as in SymPy)
/// (`ImageSet.as_relational`).
pub(crate) fn image_set_as_relational(s: &Basic, x: &Basic) -> PolyResult<Basic> {
    let (variables, image, base_sets) = image_parts(s);
    if variables.len() == 1 && base_sets.len() == 1 && is_expr(image) {
        if let Some((coefficients, q)) = linear_parts(image, variables)? {
            let p: &Basic = &coefficients[0];
            if nonzero(p)? == Some(true) {
                return super::sets::as_relational(&base_sets[0], &div(&sub(x, &q)?, p)?);
            }
        }
    }
    Err(PolyError::NotImplemented("ImageSet.as_relational".to_string()))
}

/// The inclusions of the images `step*k + offset` of the integers in each
/// other and in the named sets ([`family_subset`])
/// (`ImageSet._eval_is_subset`).
pub(crate) fn image_set_eval_is_subset(s: &Basic, other: &Basic) -> PolyResult<Option<bool>> {
    let Some(f) = family(s)? else {
        return Ok(None);
    };
    if let Some(g) = family(other)? {
        return family_subset(&f, &g);
    }
    let place: Option<u8> = rank(other);
    if place == Some(COMPLEXES_RANK) {
        return Ok(Some(true));
    }
    if is_interval(other) || place.is_some() {
        // (an infinite family is unbounded, and has at most one real element if it is not real)
        let Some(real) = family_real(s, &f)? else {
            return Ok(None);
        };
        if nonzero(&f.step)? != Some(true) {
            return Ok(None);
        }
        if !real.ptr_eq(s) {
            return Ok(Some(false));
        }
        if is_real_line(other) {
            return Ok(Some(true));
        }
        if is_interval(other) || matches!(other.head(), Head::Naturals | Head::Naturals0) {
            return Ok(Some(false));
        }
    }
    Ok(None)
}

/// `other - s` for two images of the integers (the integers themselves among
/// them): `other` when they are disjoint, the other residues of the finer one
/// when `s` is part of `other` (at most [`MAX_RESIDUES`] of them), the
/// complement of their common points when they are finitely many; `None` for
/// the rules of the other sets (`IntegersClass._complement`,
/// `ImageSet._complement`).
pub(crate) fn family_complement_rule(s: &Basic, other: &Basic) -> PolyResult<Option<Basic>> {
    match (family(s)?, family(other)?) {
        (Some(f), Some(g)) => families_complement(&g, &f, other),
        _ => Ok(None),
    }
}

/// The membership of a tuple in an `ImageSet`, `None` when it is not decided
/// (`ImageSet._contains_point`).
pub(crate) fn image_set_contains_point(s: &Basic, other: &Basic) -> PolyResult<Option<Basic>> {
    // an image which is an expression is no tuple, nor a tuple of another length (SymPy solves the equations of the
    // image: not ported)
    let image: &Basic = &s.args()[1];
    if !matches!(image.head(), Head::Tuple)
        || image.args().len() != other.args().len()
        || image_set_is_empty(s)? == Some(true)
    {
        return Ok(Some(false_()));
    }
    // a coordinate which is a tuple or a set is no value of a coordinate which is a number (SymPy raised AttributeError
    // on ((1, 2), 3) in the image of (a, b) on the integers, sympy/sympy#32183 TA21)
    for (value, given) in image.args().iter().zip(other.args()) {
        if (matches!(given.head(), Head::Tuple) || crate::sets::sets::is_set(given))
            && crate::core::expr::is_expr(value)
            && never_equal(s, value, given)
        {
            return Ok(Some(false_()));
        }
    }
    Ok(None)
}

/// Whether the coordinate `value` of the image never equals the tuple or set
/// `given`: a variable on a base set of numbers (an interval, a named set, a
/// finite set of expressions which are not symbols standing for tuples) is a
/// number; a symbol which is not a variable is no set and may stand for a
/// tuple (SymPy's `Eq`, [`crate::sets::sets::may_be_a_tuple`]); an expression
/// of another kind (a sum, a product, a number) is a number
/// (`ImageSet._never_equal`).
fn never_equal(s: &Basic, value: &Basic, given: &Basic) -> bool {
    use crate::sets::sets::{is_set, may_be_a_tuple};
    if value.is_symbol() {
        if let Some(position) = s.args()[0].args().iter().position(|v| v == value) {
            let base: &Basic = &s.args()[2 + position];
            return match base.head() {
                Head::Interval | Head::Reals => true,
                Head::FiniteSet => !base.args().iter().any(may_be_a_tuple),
                _ => is_named_set(base),
            };
        }
    }
    is_set(given) || !may_be_a_tuple(value)
}

/// The substitution in an `ImageSet`, `None` for the substitution in every
/// argument. The variables are bound: one is renamed to a symbol which occurs
/// nowhere in the set, but neither it nor an expression of the variables is
/// replaced by anything else; only their occurrences in the base sets, which
/// are outside of their scope, are (the bugs: `ImageSet(Lambda(n, n**2),
/// Naturals).subs(n, 10)` was `{100}`, `ImageSet(Lambda(n, n*y),
/// Naturals).subs(n, y)` the set of the squares, `ImageSet(Lambda(n, n**2 +
/// n), Interval(0, n)).subs(n, 1)` `{2}`; sympy/sympy#32183 TI7)
/// (`ImageSet._subs_partial`).
pub(crate) fn image_set_subs(
    e: &Basic,
    old: &Basic,
    new: &Basic,
    substituted: &dyn Fn(&Basic) -> PolyResult<Basic>,
) -> PolyResult<Option<Basic>> {
    let variables: &[Basic] = e.args()[0].args();
    if !old.free_symbols().iter().any(|s| variables.contains(s)) {
        return Ok(None);
    }
    if new.is_symbol() && variables.contains(old) && !variables.contains(new) && !e.free_symbols().contains(new) {
        return Ok(None);
    }
    let mut args: Vec<Basic> = e.args()[..2].to_vec();
    for s in &e.args()[2..] {
        args.push(substituted(s)?);
    }
    if args.iter().zip(e.args()).all(|(a, b)| a.ptr_eq(b)) {
        return Ok(Some(e.clone()));
    }
    rebuild_image_set(&args).map(Some)
}

/// The infimum of a named set (`Complexes` has none).
pub fn named_inf(s: &Basic) -> PolyResult<Basic> {
    match s.head() {
        Head::Naturals => Ok(Basic::one()),
        Head::Naturals0 => Ok(Basic::zero()),
        Head::Integers | Head::Rationals => Ok(Basic::negative_oo()),
        _ => Err(PolyError::NotImplemented(format!("({})._inf", set_name(s)))),
    }
}

/// The supremum of a named set.
pub fn named_sup(s: &Basic) -> PolyResult<Basic> {
    match s.head() {
        Head::Complexes => Err(PolyError::NotImplemented("(Complexes)._sup".to_string())),
        _ => Ok(Basic::oo()),
    }
}

/// The unevaluated `ImageSet(variables, image, *base_sets)`.
pub fn image_set_node(variables: &Basic, image: &Basic, base_sets: &[Basic]) -> PolyResult<Basic> {
    if !variables.args().iter().all(|v| v.is_symbol()) {
        return Err(PolyError::Type(format!(
            "the variables of an ImageSet are symbols, got {}",
            variables
        )));
    }
    let expression = |e: &Basic| !matches!(e.head(), Head::Tuple) && !crate::sets::sets::is_set(e);
    if !(expression(image) || (matches!(image.head(), Head::Tuple) && image.args().iter().all(expression))) {
        return Err(PolyError::Type(format!(
            "the image of an ImageSet is an expression or a tuple of them, got {}",
            image
        )));
    }
    let mut args: Vec<Basic> = vec![variables.clone(), image.clone()];
    args.extend(base_sets.iter().cloned());
    Ok(Basic::new(Head::ImageSet, args))
}

/// The image of `base`, a closed interval or an intersection of closed
/// intervals with real ends, under `f`, a polynomial in `t` with numerical
/// coefficients and no critical point inside the intersection `H` of the
/// intervals with numerical ends: with `L` and `U` the greatest start and the
/// least end, the interval between `f(L)` and `f(U)`. When the ends are
/// symbolic, `L <= U` is not known: the interval is then the base set of a
/// `ConditionSet` whose condition is `L <= U` (empty otherwise), except for an
/// `f` increasing on the whole real line, whose interval is empty when `L >
/// U`. The image of `t**2` on `[-2, 0] & [x, y]` is `[Min(0, y)**2, Max(-2,
/// x)**2]` where `Max(-2, x) <= Min(0, y)` and empty elsewhere
/// (sympy/sympy#31275 V224); `None` when not handled (`_monotone_image`).
fn monotone_image(t: &Basic, f: &Basic, base: &Basic) -> PolyResult<Option<Basic>> {
    use crate::core::expr::{is_comparable, polynomial_like, PolynomialKind};
    use crate::core::relational::{gt, le, lt};
    use crate::functions::elementary::miscellaneous::{max_, min_};
    let parts: Vec<Basic> = if matches!(base.head(), Head::Intersection) {
        base.args().to_vec()
    } else {
        vec![base.clone()]
    };
    let mut starts: Vec<Basic> = Vec::new();
    let mut stops: Vec<Basic> = Vec::new();
    for p in &parts {
        if !matches!(p.head(), Head::Interval | Head::Reals) {
            return Ok(None);
        }
        let (start, end, left_open, right_open) = interval_parts(p);
        if left_open || right_open {
            return Ok(None);
        }
        starts.push(start);
        stops.push(end);
    }
    if f.free_symbols() != BTreeSet::from([t.clone()])
        || polynomial_like(f, std::slice::from_ref(t), PolynomialKind::Polynomial) != Some(true)
    {
        return Ok(None);
    }
    if starts
        .iter()
        .chain(&stops)
        .any(|e| is(e, Predicate::extended_real) != Some(true))
    {
        return Ok(None);
    }
    let infinite = |e: &Basic| is(e, Predicate::infinite) == Some(true);
    let numerical = |e: &Basic| e.is_number_class() || (infinite(e) && is_number(e));
    let of_numbers =
        |ends: &[Basic]| -> Vec<Basic> { ends.iter().filter(|e: &&Basic| numerical(e)).cloned().collect() };
    let (known_starts, known_stops): (Vec<Basic>, Vec<Basic>) = (of_numbers(&starts), of_numbers(&stops));
    let lo: Basic = if known_starts.is_empty() {
        Basic::negative_oo()
    } else {
        max_(&known_starts)?
    };
    let hi: Basic = if known_stops.is_empty() {
        Basic::oo()
    } else {
        min_(&known_stops)?
    };
    let holds = |relation: Basic| relation == true_();
    if is_comparable(&lo) && is_comparable(&hi) && holds(gt(&lo, &hi)?) {
        return Ok(Some(empty_set()));
    }
    let derivative: Basic = crate::core::function::derivative(f, t)?;
    if derivative == Basic::zero() {
        return Ok(None);
    }
    let critical: Vec<Basic> = match crate::polys::complexrootof::real_roots(&derivative, Some(t), true) {
        Ok(found) => found,
        Err(PolyError::Value(_) | PolyError::NotImplemented(_)) => return Ok(None),
        Err(e) => return Err(e),
    };
    // a sample point of each piece between the critical points: the
    // derivative keeps its sign on every one (t**3 is increasing, 0 a
    // critical point)
    let mut cuts: Vec<Basic> = vec![lo.clone()];
    for r in critical {
        // (increasing, the multiple ones side by side)
        if holds(gt(&r, &lo)?) && holds(lt(&r, &hi)?) && cuts.last() != Some(&r) {
            cuts.push(r);
        }
    }
    cuts.push(hi.clone());
    let mut signs: BTreeSet<bool> = BTreeSet::new();
    for ends in cuts.windows(2) {
        let (left, right): (&Basic, &Basic) = (&ends[0], &ends[1]);
        let probe: Basic = match (infinite(left), infinite(right)) {
            (true, true) => Basic::zero(),
            (true, false) => sub(right, &Basic::one())?,
            (false, true) => add(&[left.clone(), Basic::one()])?,
            (false, false) => {
                // a rational point between the ends, which may be algebraic
                let Some(probe) = rational_middle(left, right)? else {
                    return Ok(None);
                };
                probe
            }
        };
        let slope: Basic = crate::core::subs::subs(&derivative, t, &probe)?;
        if !slope.is_number_class() || slope == Basic::zero() {
            return Ok(None);
        }
        signs.insert(holds(gt(&slope, &Basic::zero())?));
    }
    if signs.len() != 1 {
        return Ok(None);
    }
    let increasing: bool = signs.contains(&true);
    let (least, greatest): (Basic, Basic) = (max_(&starts)?, min_(&stops)?);
    let a: Basic = crate::core::subs::subs(f, t, &least)?;
    let b: Basic = crate::core::subs::subs(f, t, &greatest)?;
    let found: Basic = if increasing {
        interval(&a, &b, false, false)?
    } else {
        interval(&b, &a, false, false)?
    };
    if starts.iter().chain(&stops).all(numerical) || (increasing && infinite(&lo) && infinite(&hi)) {
        return Ok(Some(found));
    }
    let bound: Basic = crate::core::symbol::Dummy::new("t", &[]).0;
    crate::sets::conditionset::condition_set(&bound, &le(&least, &greatest)?, &found).map(Some)
}

/// A rational number strictly between two finite real numbers, near the
/// middle of their floats with a denominator at most `10**12`; `None` when the
/// floats do not separate them.
pub(crate) fn rational_middle(left: &Basic, right: &Basic) -> PolyResult<Option<Basic>> {
    use crate::simplify::nsimplify::{f64_to_rat, limit_denominator};
    let (a, b): (f64, f64) = (
        crate::core::evalf::to_float(left)?,
        crate::core::evalf::to_float(right)?,
    );
    let middle: Rat = f64_to_rat((a + b) / 2.0)?;
    let probe: Basic = Basic::from_rational(limit_denominator(&middle, &Int::from(1_000_000_000_000i64)));
    let inside: bool =
        crate::core::relational::gt(&probe, left)? == true_() && crate::core::relational::lt(&probe, right)? == true_();
    Ok(inside.then_some(probe))
}

/// The image of the base sets, evaluated as SymPy's `ImageSet` does: the
/// base set itself for the identity, a single point for a constant function.
/// Not SymPy's: the image of a closed interval, or of an intersection of
/// closed intervals, under a polynomial with numerical coefficients monotone
/// on the numerical part of the intersection is an interval
/// ([`monotone_image`]), and the image of an empty set is empty whether or not
/// the variables occur in the image (SymPy keeps `ImageSet(Lambda((x, y), x),
/// {3}, EmptySet)`).
///
/// The variables are a tuple of symbols, or a symbol. They are bound: a
/// substitution renames one to a symbol which occurs nowhere in the set and
/// otherwise only replaces its occurrences in the base sets, outside of its
/// scope (SymPy raises for a value, sympy/sympy#32183 TI7).
///
/// A variable which is a tuple of symbols unpacks the tuples of its base set,
/// as in SymPy's `Lambda(((x, y),), x)`: on a product of as many sets, it is a
/// variable on each factor (the image of a set of pairs being the image of the
/// pairs of its factors); on a finite set of points, the union of the images at
/// the points; on a union, the union of the images; another set of tuples is
/// `NotImplemented`. Not SymPy's either: the image under the projection to one
/// variable is its base set when the other base sets are not empty (SymPy
/// leaves `ImageSet(Lambda((x, y), x), A, B)` unevaluated, and took the
/// projection `Lambda(((x, y),), x)` for the identity: the image of `{1, 2} x
/// {5, 6}` was the product itself, sympy/sympy#32183 TA3). Not SymPy's either:
/// a linear image `a*m + b*n + ... + c` of the integers in several variables
/// whose coefficients are rational multiples of fewer numbers is written with
/// one variable for each ([`reduced_lattice`]: `2*m + 3*n` is `Integers`,
/// `2*pi*m + 3*pi*n` is `pi*m`); SymPy leaves it as it is (`image_set`,
/// `_image_set`).
pub fn image_set(variables: &Basic, image: &Basic, base_sets: &[Basic]) -> PolyResult<Basic> {
    use crate::sets::sets::{is_empty, point_set};
    if variables.is_symbol() {
        return image_set(&Basic::new(Head::Tuple, vec![variables.clone()]), image, base_sets);
    }
    let symbols: &[Basic] = variables.args();
    if symbols.len() != base_sets.len() {
        return Err(value_error("Incompatible signature".to_string()));
    }
    if symbols.iter().any(|v| matches!(v.head(), Head::Tuple)) {
        return unpacked_image(variables, image, base_sets);
    }
    if !symbols.iter().all(|v| v.is_symbol()) {
        return Err(not_variables(variables));
    }
    if base_sets.len() == 1 && symbols == std::slice::from_ref(image) {
        return Ok(base_sets[0].clone());
    }
    let some_empty: Option<bool> = any_is_empty(base_sets)?;
    if some_empty == Some(true) {
        // the image of an empty set, whatever the function (not SymPy's constructor, which keeps
        // ImageSet(Lambda((x, y), x), {3}, EmptySet) when the image has a variable; sympy/sympy#32183 TI5)
        return Ok(empty_set());
    }
    if let Some(position) = symbols.iter().position(|v| v == image) {
        // (the projection to one variable: its base set, when none of the others is empty)
        let mut others_nonempty: bool = true;
        for (i, s) in base_sets.iter().enumerate() {
            if i != position && is_empty(s)? != Some(false) {
                others_nonempty = false;
                break;
            }
        }
        if others_nonempty {
            return Ok(base_sets[position].clone());
        }
    }
    if let Some(lattice) = reduced_lattice(symbols, image, base_sets)? {
        return Ok(lattice);
    }
    if base_sets.len() == 1 && crate::core::expr::is_expr(image) {
        if let Some(monotone) = monotone_image(&symbols[0], image, &base_sets[0])? {
            return Ok(monotone);
        }
    }
    let free: BTreeSet<Basic> = image.free_symbols();
    if !symbols.iter().any(|v| free.contains(v)) && some_empty == Some(false) {
        if matches!(image.head(), Head::Tuple) {
            return point_set(std::slice::from_ref(image));
        }
        if crate::core::expr::is_expr(image) {
            return Ok(finite_set(std::slice::from_ref(image)));
        }
    }
    image_set_node(variables, image, base_sets)
}

fn not_variables(variables: &Basic) -> PolyError {
    PolyError::Type(format!(
        "the variables of an ImageSet are symbols or tuples of them, got {}",
        variables
    ))
}

/// The image under a function whose signature unpacks tuples (SymPy's
/// `Lambda(((x, y),), x)`): the first variable which is a tuple of signatures,
/// on a product of as many sets, becomes a variable on each factor; on a
/// finite set of points, the image is the union of the images with the
/// coordinates of each point put in; on a union, the union of the images; the
/// image of an empty base set is empty. `ValueError` for a point or a product
/// of another length (no element matches the signature), `NotImplemented` for
/// another set (`_unpacked_image`).
fn unpacked_image(variables: &Basic, image: &Basic, base_sets: &[Basic]) -> PolyResult<Basic> {
    use crate::sets::sets::{is_empty, point_set};
    let tuple = |items: Vec<Basic>| Basic::new(Head::Tuple, items);
    let symbols: &[Basic] = variables.args();
    let position: usize = symbols
        .iter()
        .position(|v| matches!(v.head(), Head::Tuple))
        .expect("a variable which is a tuple");
    let unpacked: &Basic = &symbols[position];
    let base: &Basic = &base_sets[position];
    // the variables, or the base sets, with the one at `position` replaced
    let spliced = |items: &[Basic], middle: &[Basic]| -> Vec<Basic> {
        let mut out: Vec<Basic> = items[..position].to_vec();
        out.extend(middle.iter().cloned());
        out.extend(items[position + 1..].iter().cloned());
        out
    };
    if is_empty(base)? == Some(true) {
        return Ok(empty_set());
    }
    match base.head() {
        Head::ProductSet => {
            if base.args().len() != unpacked.args().len() {
                return Err(value_error(format!("Incompatible signature: {} on {}", unpacked, base)));
            }
            image_set(
                &tuple(spliced(symbols, unpacked.args())),
                image,
                &spliced(base_sets, base.args()),
            )
        }
        Head::Union => {
            let mut images: Vec<Basic> = Vec::new();
            for member in base.args() {
                images.push(image_set(
                    variables,
                    image,
                    &spliced(base_sets, std::slice::from_ref(member)),
                )?);
            }
            union(&images)
        }
        Head::PointSet => {
            let mut images: Vec<Basic> = Vec::new();
            for point in base.args() {
                let mut rule: HashMap<Basic, Basic> = HashMap::new();
                bound_values(unpacked, point, &mut rule)?;
                let value: Basic = crate::core::function::xreplace_evaluated(image, &rule)?;
                if symbols.len() > 1 {
                    images.push(image_set(
                        &tuple(spliced(symbols, &[])),
                        &value,
                        &spliced(base_sets, &[]),
                    )?);
                } else if matches!(value.head(), Head::Tuple) {
                    images.push(point_set(&[value])?);
                } else if crate::core::expr::is_expr(&value) {
                    images.push(finite_set(&[value]));
                } else {
                    return Err(PolyError::Type(format!(
                        "the image of an ImageSet is an expression or a tuple of them, got {}",
                        value
                    )));
                }
            }
            union(&images)
        }
        _ => Err(PolyError::NotImplemented(format!(
            "the image of {} under a signature which unpacks tuples, {}",
            base, variables
        ))),
    }
}

/// The values of the symbols of a signature (a tuple of symbols and
/// signatures) at a point of the same shape (`ValueError` otherwise)
/// (`_bound_values`).
fn bound_values(signature: &Basic, point: &Basic, rule: &mut HashMap<Basic, Basic>) -> PolyResult<()> {
    let mismatch = || value_error(format!("Incompatible signature: {} at {}", signature, point));
    if signature.args().len() != point.args().len() {
        return Err(mismatch());
    }
    for (v, c) in signature.args().iter().zip(point.args()) {
        if matches!(v.head(), Head::Tuple) {
            if !matches!(c.head(), Head::Tuple) {
                return Err(mismatch());
            }
            bound_values(v, c, rule)?;
        } else if v.is_symbol() {
            rule.insert(v.clone(), c.clone());
        } else {
            return Err(not_variables(signature));
        }
    }
    Ok(())
}

/// The arguments of an `ImageSet` rebuild checked (`_image_set_args`).
pub fn rebuild_image_set(args: &[Basic]) -> PolyResult<Basic> {
    if !matches!(args[0].head(), Head::Tuple) {
        return Err(PolyError::Type(format!(
            "the variables of an ImageSet are a tuple, got {}",
            args[0]
        )));
    }
    if !args[2..].iter().all(crate::sets::sets::is_set) {
        return Err(PolyError::Type("the base sets of an ImageSet are sets".to_string()));
    }
    image_set(&args[0], &args[1], &args[2..])
}

/// The free symbols of an `ImageSet`: those of the image but the
/// variables, and those of the base sets.
pub fn image_set_free_symbols(e: &Basic) -> BTreeSet<Basic> {
    let variables: &[Basic] = e.args()[0].args();
    let mut result: BTreeSet<Basic> = e.args()[1]
        .free_symbols()
        .into_iter()
        .filter(|s| !variables.contains(s))
        .collect();
    for s in &e.args()[2..] {
        result.extend(s.free_symbols());
    }
    result
}

/// `ImageSet(Lambda(x, image), base sets)` (`StrPrinter._print_ImageSet`).
pub fn print_image_set(e: &Basic, doprint: &dyn Fn(&Basic) -> String) -> String {
    let variables: &[Basic] = e.args()[0].args();
    let shown: String = if variables.len() == 1 {
        doprint(&variables[0])
    } else {
        format!(
            "({})",
            variables.iter().map(doprint).collect::<Vec<String>>().join(", ")
        )
    };
    let bases: Vec<String> = e.args()[2..].iter().map(doprint).collect();
    format!(
        "ImageSet(Lambda({}, {}), {})",
        shown,
        doprint(&e.args()[1]),
        bases.join(", ")
    )
}

// ---------------------------------------------------------------------------
// The images step*k + offset of the integers (the families), the lattices of
// several variables and the relations of the named sets. Not SymPy's but
// where marked: SymPy meets two images of the integers by solving the
// Diophantine equation of their values (diophantine), which is solved here
// by the extended Euclidean algorithm for the linear ones, and has no rule
// for the unions and the complements of images.

/// The most points of an image listed for its part in a bounded interval (as
/// [`crate::solvers::inequalities_integers::MAX_LISTED`]) (`_MAX_LISTED`).
const MAX_LISTED: i64 = 1000;

/// The most families the complement of a family in a coarser one is written
/// with (`_MAX_RESIDUES`).
const MAX_RESIDUES: i64 = 12;

/// The rank of `Complexes` in [`rank`] (`_COMPLEXES_RANK`).
const COMPLEXES_RANK: u8 = 5;

/// The image `step*k + offset` of the integers `k`: `step` and `offset` free of
/// `k` and finite, `step` not the expression 0 (it may vanish at values of the
/// parameters) (`_Family`).
#[derive(Debug, Clone)]
struct Family {
    variable: Basic,
    step: Basic,
    offset: Basic,
}

/// The place of a named set in `Naturals < Naturals0 < Integers < Rationals <
/// Reals < Complexes`, `None` for another set (`_rank`).
fn rank(s: &Basic) -> Option<u8> {
    match s.head() {
        Head::Naturals => Some(0),
        Head::Naturals0 => Some(1),
        Head::Integers => Some(2),
        Head::Rationals => Some(3),
        Head::Complexes => Some(COMPLEXES_RANK),
        _ if is_real_line(s) => Some(4),
        _ => None,
    }
}

/// Whether the set is the real line, `Reals` or an interval
/// (`Interval._is_whole_line`).
fn is_real_line(s: &Basic) -> bool {
    matches!(s.head(), Head::Reals) || super::sets::is_whole_line(s)
}

/// Whether an infinity or `nan` occurs in `e` (`_unbounded`).
fn unbounded(e: &Basic) -> bool {
    e.preorder().iter().any(|n| {
        matches!(
            n.head(),
            Head::Infinity | Head::NegativeInfinity | Head::ComplexInfinity | Head::NaN
        )
    })
}

/// Whether `zoo` or `nan` occurs in `e`.
fn has_no_value(e: &Basic) -> bool {
    e.preorder()
        .iter()
        .any(|n| matches!(n.head(), Head::ComplexInfinity | Head::NaN))
}

/// Whether the expression has parameters.
fn has_symbols(e: &Basic) -> bool {
    !e.free_symbols().is_empty()
}

/// The errors `TypeError`, `ValueError` and `NotImplementedError`.
fn refused(e: &PolyError) -> bool {
    matches!(
        e,
        PolyError::Type(_) | PolyError::Value(_) | PolyError::NotImplemented(_)
    )
}

/// The errors of [`refused`] and the `BasePolynomialError`.
fn refused_by_polys(e: &PolyError) -> bool {
    refused(e) || matches!(e, PolyError::Polys(..) | PolyError::HeuristicGCDFailed(_))
}

/// The coefficients and the constant term of a linear image.
type LinearParts = (Vec<Basic>, Basic);

/// The most images whose linear parts are kept (the `maxsize` of the
/// `lru_cache` of `_cached_linear_parts`).
const KEPT_PARTS: usize = 4096;

thread_local! {
    /// The linear parts found by [`linear_parts`], by the image and its variables.
    static LINEAR_PARTS: RefCell<HashMap<(Basic, Vec<Basic>), Option<LinearParts>>> = RefCell::new(HashMap::new());
}

/// The coefficients and the constant term of `image` as a polynomial of degree
/// at most one in `variables`, finite and free of them; `None` for another
/// image (`_linear_parts`, `_cached_linear_parts`).
fn linear_parts(image: &Basic, variables: &[Basic]) -> PolyResult<Option<LinearParts>> {
    let key: (Basic, Vec<Basic>) = (image.clone(), variables.to_vec());
    let kept: Option<Option<LinearParts>> = LINEAR_PARTS.with(|c| c.borrow().get(&key).cloned());
    if let Some(found) = kept {
        return Ok(found);
    }
    let found: Option<LinearParts> = computed_linear_parts(image, variables)?;
    LINEAR_PARTS.with(|c| {
        let mut c = c.borrow_mut();
        if c.len() >= KEPT_PARTS {
            c.clear();
        }
        c.insert(key, found.clone());
    });
    Ok(found)
}

/// `_computed_linear_parts`.
fn computed_linear_parts(image: &Basic, variables: &[Basic]) -> PolyResult<Option<LinearParts>> {
    let depends = |e: &Basic| {
        let free: BTreeSet<Basic> = e.free_symbols();
        variables.iter().any(|v| free.contains(v))
    };
    if !depends(image) {
        return Ok(None);
    }
    let mut coefficients: Vec<Basic> = Vec::new();
    for v in variables {
        let c: Basic = match crate::core::function::diff(image, &[(v.clone(), 1)]) {
            Ok(c) => c,
            Err(raised) if refused(&raised) => return Ok(None),
            Err(raised) => return Err(raised),
        };
        if depends(&c) {
            return Ok(None);
        }
        coefficients.push(c);
    }
    let at_zero: HashMap<Basic, Basic> = variables.iter().map(|v| (v.clone(), Basic::zero())).collect();
    let constant: Basic = xreplace_evaluated(image, &at_zero)?;
    if depends(&constant) || unbounded(&constant) || coefficients.iter().any(unbounded) {
        return Ok(None);
    }
    let mut terms: Vec<Basic> = vec![constant.clone()];
    for (c, v) in coefficients.iter().zip(variables) {
        terms.push(mul(&[c.clone(), v.clone()])?);
    }
    if expand_default(&sub(image, &add(&terms)?)?)? != Basic::zero() {
        return Ok(None);
    }
    Ok(Some((coefficients, constant)))
}

/// `a/b`, cancelled when it has a sum (`(1 + sqrt(2))/(2 + 2*sqrt(2))`, `(a +
/// 1)/(2*a + 2)`) (`_ratio`).
fn ratio(a: &Basic, b: &Basic) -> PolyResult<Basic> {
    let q: Basic = div(a, b)?;
    if q.as_rational().is_some() || !q.preorder().iter().any(Basic::is_add) {
        return Ok(q);
    }
    match crate::polys::polytools::cancel(&q, &[]) {
        Err(raised) if refused_by_polys(&raised) => Ok(q),
        found => found,
    }
}

/// Whether `e` is nonzero at every finite value of its parameters at which it
/// is defined (`pi/a`: its numerator is a nonzero number); `Some(false)` when
/// it is zero, `None` when it may vanish (`a`) (`_nonzero`).
fn nonzero(e: &Basic) -> PolyResult<Option<bool>> {
    if let Some(zero) = is(e, Predicate::zero) {
        return Ok(Some(!zero));
    }
    let numerator: Basic = crate::core::expr::as_numer_denom(e)?.0;
    Ok(is(&numerator, Predicate::zero).map(|zero| !zero))
}

/// Whether `e` is an integer: by the core, and for a number by its value to 30
/// digits ([`crate::numeric::reliable_complex`]): not an integer when it is away
/// from the integers, an integer when its difference with the nearest one is
/// proved zero (`_integer_truth`).
fn integer_truth(e: &Basic) -> PolyResult<Option<bool>> {
    let found: Option<bool> = is(e, Predicate::integer);
    if found.is_some() || has_symbols(e) || !is_number(e) || super::sets::has_float(e) {
        // (a float stands for an approximate value: SymPy leaves Contains(2.0, Integers))
        return Ok(found);
    }
    let Some((real, imaginary)) = crate::numeric::reliable_complex(e, 30, &[]) else {
        return Ok(None);
    };
    if real.abs() > 2f64.powi(40) {
        return Ok(None);
    }
    let nearest: f64 = real.round();
    let scale: f64 = real.abs().max(1.0);
    if imaginary.abs() > 1e-12 * scale || (real - nearest).abs() > 1e-12 * scale {
        return Ok(Some(false));
    }
    let difference: Basic = sub(e, &Basic::int(nearest as i64))?;
    // (the numerator of the difference too, which the proofs know more often: log(8)/log(2) - 3 is (log(8) -
    // 3*log(2))/log(2), and the value of the difference is finite)
    let numerator: Basic = crate::core::expr::as_numer_denom(&difference)?.0;
    for candidate in [&difference, &numerator] {
        let proof: Option<bool> = crate::timeout::attempt_within(Some(super::sets::PROOF_SECONDS), || {
            crate::numeric::proved_zero_number(candidate)
        })?;
        if proof == Some(true) {
            return Ok(Some(true));
        }
    }
    Ok(None)
}

/// The variable of the integers as the family `k` (a variable of an image of
/// another family is preferred) (`_INTEGERS_VARIABLE`).
fn integers_variable() -> Basic {
    static VARIABLE: OnceLock<Basic> = OnceLock::new();
    VARIABLE
        .get_or_init(|| crate::core::symbol::Dummy::new("n", &[]).0)
        .clone()
}

/// The integers as a family.
fn integers_family() -> Family {
    Family {
        variable: integers_variable(),
        step: Basic::one(),
        offset: Basic::zero(),
    }
}

/// The family of `s`: the integers, or an image `step*k + offset` of them;
/// `None` for another set (`_family`, `_family_of`; the linear parts are kept
/// by [`linear_parts`]).
fn family(s: &Basic) -> PolyResult<Option<Family>> {
    if matches!(s.head(), Head::Integers) {
        return Ok(Some(integers_family()));
    }
    if !matches!(s.head(), Head::ImageSet) {
        return Ok(None);
    }
    let (variables, image, base_sets) = image_parts(s);
    if variables.len() != 1 || base_sets.len() != 1 || !matches!(base_sets[0].head(), Head::Integers) || !is_expr(image)
    {
        return Ok(None);
    }
    Ok(linear_parts(image, variables)?.and_then(|(coefficients, offset)| {
        let step: Basic = coefficients[0].clone();
        (step != Basic::zero()).then(|| Family {
            variable: variables[0].clone(),
            step,
            offset,
        })
    }))
}

/// The image `step*k + offset` of `base`.
fn line_image(k: &Basic, step: &Basic, offset: &Basic, base: Head) -> PolyResult<Basic> {
    let image: Basic = add(&[mul(&[step.clone(), k.clone()])?, offset.clone()])?;
    image_set(k, &image, &[Basic::atom(base)])
}

/// The image `step*k + offset` of the integers, with a positive step and the
/// offset in `[0, step)` when they are real numbers, and the offset `c*step`
/// with `c` in `[0, 1)` when it is a rational multiple of the step (`pi*k/a +
/// pi/a` is `pi*k/a`) (`_family_set`).
fn family_set(k: &Basic, step: &Basic, offset: &Basic) -> PolyResult<Basic> {
    let (mut step, mut offset): (Basic, Basic) = (step.clone(), offset.clone());
    if !(has_symbols(&step) || has_symbols(&offset))
        && is(&step, Predicate::extended_real) == Some(true)
        && is(&offset, Predicate::extended_real) == Some(true)
    {
        if is(&step, Predicate::negative) == Some(true) {
            step = neg(&step)?;
        }
        if is(&step, Predicate::positive) == Some(true) {
            let n: Basic = crate::functions::elementary::integers::floor(&div(&offset, &step)?)?;
            if n.as_rational().is_some_and(Rat::is_int) && n != Basic::zero() {
                offset = expand_default(&sub(&offset, &mul(&[n, step.clone()])?)?)?;
            }
        }
    } else if offset != Basic::zero() {
        if let Some(c) = ratio(&offset, &step)?.as_rational() {
            let whole: Int = rat_floor(c);
            if !whole.is_zero() {
                offset = mul(&[step.clone(), Basic::from_rational(c - Rat::from(whole))])?;
            }
        }
    }
    line_image(k, &step, &offset, Head::Integers)
}

/// `first + step*k` for the natural numbers `k` from 0: the part of an image of
/// the integers beyond one end (`Naturals0` and `Naturals` themselves for the
/// steps 1 from 0 and 1) (`_half_family`).
fn half_family(k: &Basic, step: &Basic, first: &Basic) -> PolyResult<Basic> {
    if *step == Basic::one() && *first == Basic::zero() {
        return Ok(Basic::atom(Head::Naturals0));
    }
    if *step == Basic::one() && *first == Basic::one() {
        return Ok(Basic::atom(Head::Naturals));
    }
    line_image(k, step, first, Head::Naturals0)
}

/// Whether `x` is `step*k + offset` for a `k` of `base`: `(x - offset)/step` in
/// `base`, and where `step` may vanish, the case `step = 0`, where the image is
/// `{offset}` (`_family_member`).
fn family_member(x: &Basic, step: &Basic, offset: &Basic, base: &Basic) -> PolyResult<Option<Basic>> {
    use crate::core::relational::{eq, ne};
    if is(x, Predicate::finite) == Some(false) || has_no_value(x) {
        // (the values of a function with finite coefficients at numbers are finite)
        return Ok((is_named_set(base) || is_interval(base)).then(false_));
    }
    let moving: Option<bool> = nonzero(step)?;
    if moving == Some(false) {
        return if super::sets::is_empty(base)? == Some(false) {
            eq(x, offset).map(Some)
        } else {
            Ok(None)
        };
    }
    // (a number is decided by its value where the core does not simplify it: see integer_truth)
    let index: Basic = div(&sub(x, offset)?, step)?;
    if moving == Some(true) {
        return contains(base, &index).map(Some);
    }
    if super::sets::is_empty(base)? != Some(false) {
        return Ok(None);
    }
    Ok(Some(or_(&[
        and_(&[ne(step, &Basic::zero())?, contains(base, &index)?]),
        and_(&[eq(step, &Basic::zero())?, eq(x, offset)?]),
    ])))
}

/// Whether `f` is a polynomial in `k`, without parameters.
fn is_polynomial_of(f: &Basic, k: &Basic) -> bool {
    use crate::core::expr::{polynomial_like, PolynomialKind};
    f.free_symbols() == BTreeSet::from([k.clone()])
        && polynomial_like(f, std::slice::from_ref(k), PolynomialKind::Polynomial) == Some(true)
}

/// The coefficients of a polynomial `f` in `k` of positive degree, the leading
/// one first, when they are all rational.
fn rational_coefficients(f: &Basic, k: &Basic) -> PolyResult<Option<Vec<Rat>>> {
    let coefficients: Vec<Basic> =
        match crate::polys::polytools::Poly::new(f, std::slice::from_ref(k)).and_then(|p| p.all_coeffs()) {
            Ok(coefficients) => coefficients,
            Err(raised) if refused_by_polys(&raised) => return Ok(None),
            Err(raised) => return Err(raised),
        };
    if coefficients.len() < 2 {
        return Ok(None);
    }
    Ok(coefficients.iter().map(|c| c.as_rational().cloned()).collect())
}

/// The rational roots of the polynomial `f` in `k`, `None` when it is not
/// factored.
fn rational_roots(f: &Basic, k: &Basic) -> PolyResult<Option<Vec<Basic>>> {
    let roots = || -> PolyResult<Vec<Basic>> {
        let mut roots: Vec<Basic> = Vec::new();
        for (factor, _) in crate::polys::polytools::Poly::new(f, std::slice::from_ref(k))?
            .factor_list()?
            .1
        {
            if factor.degree(0)? == 1 {
                let c: Vec<Basic> = factor.all_coeffs()?;
                roots.push(div(&neg(&c[1])?, &c[0])?);
            }
        }
        Ok(roots)
    };
    match roots() {
        Ok(found) => Ok(Some(found)),
        Err(raised) if refused_by_polys(&raised) => Ok(None),
        Err(raised) => Err(raised),
    }
}

/// Whether the number `x` is `f(k)` for a `k` of `base`, a named set of numbers
/// other than the reals, for a polynomial `f` of positive degree with rational
/// coefficients: by the rational roots of `f - x` (every complex number is a
/// value) (`_polynomial_member`).
fn polynomial_member(x: &Basic, f: &Basic, k: &Basic, base: &Basic) -> PolyResult<Option<Basic>> {
    if !is_named_set(base)
        || has_symbols(x)
        || !is_number(x)
        || !is_polynomial_of(f, k)
        || rational_coefficients(f, k)?.is_none()
    {
        return Ok(None);
    }
    if is(x, Predicate::finite) == Some(false) || has_no_value(x) {
        return Ok(Some(false_()));
    }
    if matches!(base.head(), Head::Complexes) {
        return Ok(Some(true_()));
    }
    // (the values at rational points are rational)
    if is(x, Predicate::rational) == Some(false) {
        return Ok(Some(false_()));
    }
    if x.as_rational().is_none() {
        return Ok(None);
    }
    let Some(roots) = rational_roots(&sub(f, x)?, k)? else {
        return Ok(None);
    };
    let mut verdicts: Vec<Option<bool>> = Vec::new();
    for r in &roots {
        verdicts.push(truth(&contains(base, r)?));
    }
    if verdicts.contains(&Some(true)) {
        return Ok(Some(true_()));
    }
    Ok(verdicts.iter().all(|v| *v == Some(false)).then(false_))
}

/// Whether `x` is `a*m + b*n + c` for integers `m`, `n`, with numbers `a` and
/// `b` linearly independent over the reals: the coordinates of `x - c` in the
/// basis `a`, `b` are integers (`_lattice_member`).
fn lattice_member(x: &Basic, image: &Basic, variables: &[Basic]) -> PolyResult<Option<Basic>> {
    use crate::functions::elementary::complexes::{im, re};
    if variables.len() != 2 {
        return Ok(None);
    }
    let Some((coefficients, c)) = linear_parts(image, variables)? else {
        return Ok(None);
    };
    let (a, b): (&Basic, &Basic) = (&coefficients[0], &coefficients[1]);
    let w: Basic = sub(x, &c)?;
    if is(&w, Predicate::zero) == Some(true) {
        return Ok(Some(true_()));
    }
    if has_symbols(a) || has_symbols(b) {
        return Ok(None);
    }
    let (ar, ai) = real_imag_parts(a)?;
    let (br, bi) = real_imag_parts(b)?;
    // u*v - s*t
    let cross = |u: &Basic, v: &Basic, s: &Basic, t: &Basic| -> PolyResult<Basic> {
        sub(&mul(&[u.clone(), v.clone()])?, &mul(&[s.clone(), t.clone()])?)
    };
    let determinant: Basic = expand_default(&cross(&ai, &br, &ar, &bi)?)?;
    if nonzero(&determinant)? != Some(true) {
        return Ok(None);
    }
    if is(x, Predicate::finite) == Some(false) || has_no_value(x) {
        return Ok(Some(false_()));
    }
    let (wr, wi): (Basic, Basic) = if has_symbols(&w) {
        (re(&w)?, im(&w)?)
    } else {
        real_imag_parts(&w)?
    };
    let first: Basic = expand_default(&div(&cross(&wi, &br, &wr, &bi)?, &determinant)?)?;
    let second: Basic = expand_default(&div(&cross(&wr, &ai, &wi, &ar)?, &determinant)?)?;
    let integers: Basic = Basic::atom(Head::Integers);
    Ok(Some(and_(&[
        contains(&integers, &first)?,
        contains(&integers, &second)?,
    ])))
}

/// The image of the integers in several variables under a linear function whose
/// coefficients are rational multiples of fewer numbers: with one variable for
/// each of them, its coefficient the greatest common divisor of the multiples
/// (`6*m + 4*n` is `2*m`; the variables which do not occur are left out); `None`
/// when no variable goes (`_reduced_lattice`).
fn reduced_lattice(symbols: &[Basic], image: &Basic, base_sets: &[Basic]) -> PolyResult<Option<Basic>> {
    if symbols.len() < 2
        || !symbols.iter().all(Basic::is_symbol)
        || !is_expr(image)
        || base_sets.len() != symbols.len()
        || !base_sets.iter().all(|s| matches!(s.head(), Head::Integers))
    {
        return Ok(None);
    }
    let Some((coefficients, constant)) = linear_parts(image, symbols)? else {
        return Ok(None);
    };
    let mut classes: Vec<(Basic, Basic, Vec<Rat>)> = Vec::new();
    for (v, c) in symbols.iter().zip(&coefficients) {
        if *c == Basic::zero() {
            continue;
        }
        let mut placed: bool = false;
        for (_, representative, multiples) in classes.iter_mut() {
            if let Some(multiple) = ratio(c, representative)?.as_rational() {
                multiples.push(multiple.clone());
                placed = true;
                break;
            }
        }
        if !placed {
            classes.push((v.clone(), c.clone(), vec![Rat::ONE]));
        }
    }
    if classes.len() == symbols.len() {
        return Ok(None);
    }
    let mut kept: Vec<Basic> = Vec::new();
    let mut terms: Vec<Basic> = vec![constant.clone()];
    for (v, representative, multiples) in &classes {
        let denominator: Int = multiples.iter().fold(Int::ONE, |l, m| lcm(&l, &denom(m)));
        let divisor: Int = multiples
            .iter()
            .fold(Int::ZERO, |g, m| gcd(&g, &(numer(m) * (&denominator / denom(m)))));
        kept.push(v.clone());
        let scaled: Basic = div(
            &mul(&[representative.clone(), Basic::integer(divisor)])?,
            &Basic::integer(denominator),
        )?;
        terms.push(mul(&[scaled, v.clone()])?);
    }
    if kept.is_empty() {
        return Ok(Some(finite_set(&[constant])));
    }
    let bases: Vec<Basic> = kept.iter().map(|_| Basic::atom(Head::Integers)).collect();
    image_set(&Basic::new(Head::Tuple, kept), &add(&terms)?, &bases).map(Some)
}

// ---------------------------------------------------------------------------
// intersections

/// The set `part` where `condition` on the parameters holds, empty elsewhere.
fn where_holds(condition: &Basic, part: &Basic) -> PolyResult<Basic> {
    let unknown: Basic = crate::core::symbol::Dummy::new("x", &[]).0;
    super::conditionset::condition_set(&unknown, condition, part)
}

/// The common part of two images of the integers, `None` when it is not found.
/// `f.step*k + f.offset = g.step*m + g.offset` is `r*k - m = d` with `r =
/// f.step/g.step` and `d = (g.offset - f.offset)/g.step`: for rational numbers
/// `r` and `d`, a linear Diophantine equation (PORTED FROM SYMPY in its purpose:
/// sympy/sets/handlers/intersection.py, intersection_sets(ImageSet, Set) solves
/// it by diophantine); for a rational `r` and an irrational number `d`, no
/// solution; for an integer `r` (or `1/r`) and a `d` with parameters, one
/// family within the other where `d` (`d/r`) is an integer; for an irrational
/// real `r`, at most one solution, found when `d` or `d/r` is rational; for a
/// number `r` which is not real, the one `k` of the imaginary parts. Where the
/// steps (proportional) may vanish, the families are the points `f.offset` and
/// `g.offset`: a case of its own where the generic answer does not hold there
/// (`_families_meet`).
fn families_meet(f: &Family, g: &Family) -> PolyResult<Option<Basic>> {
    let r: Basic = ratio(&f.step, &g.step)?;
    let delta: Basic = ratio(&sub(&g.offset, &f.offset)?, &g.step)?;
    if has_symbols(&r) || !is_number(&r) || is(&r, Predicate::zero) != Some(false) {
        return Ok(None);
    }
    if let Some(multiple) = r.as_rational() {
        let found: Basic = if let Some(d) = delta.as_rational() {
            lattice_solution(f, g, multiple, d)?
        } else if !has_symbols(&delta) && is_number(&delta) && is(&delta, Predicate::rational) == Some(false) {
            empty_set()
        } else {
            return conditional_meet(f, g, multiple, &delta);
        };
        if matches!(found.head(), Head::EmptySet) && nonzero(&g.step)? != Some(true) {
            // (the offsets differ by d*g.step: where the steps vanish, both families are the point f.offset)
            let vanishing: Basic = crate::core::relational::eq(&g.step, &Basic::zero())?;
            return where_holds(&vanishing, &finite_set(std::slice::from_ref(&f.offset))).map(Some);
        }
        return Ok(Some(found));
    }
    if [&f.step, &f.offset, &g.step, &g.offset].into_iter().any(has_symbols) {
        return Ok(None);
    }
    let imaginary: Basic = real_imag_parts(&r)?.1;
    let nonreal: Option<bool> = nonzero(&imaginary)?;
    if nonreal == Some(true) {
        // (the imaginary parts of r*k - m = d decide k)
        let k0: Basic = div(&real_imag_parts(&delta)?.1, &imaginary)?;
        let integral: Option<bool> = integer_truth(&k0)?;
        if integral != Some(true) {
            return Ok(integral.map(|_| empty_set()));
        }
        let integral: Option<bool> = integer_truth(&sub(&mul(&[r, k0.clone()])?, &delta)?)?;
        if integral != Some(true) {
            return Ok(integral.map(|_| empty_set()));
        }
        return Ok(Some(finite_set(&[expand_default(&point_of(f, &k0)?)?])));
    }
    if nonreal == Some(false) && is(&r, Predicate::rational) == Some(false) {
        // (r*k - m = d with r irrational: k = 0 for a rational d, m = 0 for a rational d/r)
        let only = |value: &Rat, offset: &Basic| -> Basic {
            if value.is_int() {
                finite_set(std::slice::from_ref(offset))
            } else {
                empty_set()
            }
        };
        if let Some(d) = delta.as_rational() {
            return Ok(Some(only(d, &f.offset)));
        }
        if let Some(rho) = ratio(&delta, &r)?.as_rational() {
            return Ok(Some(only(rho, &g.offset)));
        }
    }
    Ok(None)
}

/// The point `step*k + offset` of the family.
fn point_of(f: &Family, k: &Basic) -> PolyResult<Basic> {
    add(&[mul(&[f.step.clone(), k.clone()])?, f.offset.clone()])
}

/// The variable of `f` for a family made of `f` and `g`, that of `g` when `f` is
/// the integers (`_variable`).
fn variable_of(f: &Family, g: &Family) -> Basic {
    if f.variable == integers_variable() {
        g.variable.clone()
    } else {
        f.variable.clone()
    }
}

/// The values of `f` at the integers `k` with `ratio*k - m = delta` for an
/// integer `m`: a family of a larger step, or empty (`_lattice_solution`).
fn lattice_solution(f: &Family, g: &Family, multiple: &Rat, delta: &Rat) -> PolyResult<Basic> {
    let l: Int = lcm(&denom(multiple), &denom(delta));
    let a: Int = numer(multiple) * (&l / denom(multiple));
    let c: Int = numer(delta) * (&l / denom(delta));
    let divisor: Int = gcd(&a, &l);
    if !mod_floor(&c, &divisor).is_zero() {
        return Ok(empty_set());
    }
    let period: Int = &l / &divisor;
    let k0: Int = if period > Int::ONE {
        // (coprime to the period, the divisor being taken out)
        let inverse: Int = mod_inverse(&(&a / &divisor), &period)
            .ok_or_else(|| value_error("base is not invertible for the given modulus".to_string()))?;
        mod_floor(&(&c / &divisor * inverse), &period)
    } else {
        Int::ZERO
    };
    family_set(
        &variable_of(f, g),
        &mul(&[f.step.clone(), Basic::integer(period)])?,
        &point_of(f, &Basic::integer(k0))?,
    )
}

/// The common part of two families with a rational ratio `r` of the steps and a
/// ratio `d` of the offsets with parameters: for `r` an integer, `f` where `d`
/// is an integer (`f` is then part of `g`), for `1/r` an integer, `g` where
/// `d/r` is an integer, as a condition set on the parameters; `None` otherwise
/// (`_conditional_meet`).
fn conditional_meet(f: &Family, g: &Family, multiple: &Rat, delta: &Basic) -> PolyResult<Option<Basic>> {
    use crate::core::relational::{eq, ne};
    let integers: Basic = Basic::atom(Head::Integers);
    let (mut condition, part): (Basic, Basic) = if multiple.is_int() {
        (
            contains(&integers, delta)?,
            family_set(&variable_of(f, g), &f.step, &f.offset)?,
        )
    } else if crate::numbers::abs(&numer(multiple)).is_one() {
        (
            contains(&integers, &mul(&[Basic::integer(denom(multiple)), delta.clone()])?)?,
            family_set(&variable_of(g, f), &g.step, &g.offset)?,
        )
    } else {
        return Ok(None);
    };
    if nonzero(&g.step)? != Some(true) {
        condition = or_(&[
            and_(&[ne(&g.step, &Basic::zero())?, condition]),
            and_(&[eq(&g.step, &Basic::zero())?, eq(&f.offset, &g.offset)?]),
        ]);
    }
    where_holds(&condition, &part).map(Some)
}

/// The real numbers of the family `f` of `s`: `s` itself (the same node) when
/// its step and offset are real, the one point with an integer `k` where the
/// imaginary part vanishes for numbers, the empty set (`_family_real`).
fn family_real(s: &Basic, f: &Family) -> PolyResult<Option<Basic>> {
    let (p, q): (&Basic, &Basic) = (&f.step, &f.offset);
    if is(p, Predicate::extended_real) == Some(true) && is(q, Predicate::extended_real) == Some(true) {
        return Ok(Some(s.clone()));
    }
    if has_symbols(p) || has_symbols(q) {
        return Ok(None);
    }
    let (pr, pi) = real_imag_parts(p)?;
    let (qr, qi) = real_imag_parts(q)?;
    match nonzero(&pi)? {
        None => return Ok(None),
        Some(false) => {
            return Ok(nonzero(&qi)?.map(|shifted| if shifted { empty_set() } else { s.clone() }));
        }
        Some(true) => {}
    }
    let k0: Basic = div(&neg(&qi)?, &pi)?;
    match integer_truth(&k0)? {
        None => Ok(None),
        Some(false) => Ok(Some(empty_set())),
        Some(true) => {
            let point: Basic = add(&[mul(&[pr, k0])?, qr])?;
            Ok(Some(finite_set(&[expand_default(&point)?])))
        }
    }
}

/// Integers `m <= n` with every integer of `[low, high]` (finite ends) between
/// them, from the reliable values of the ends (`_bounds`).
fn bounds_between(low: &Basic, high: &Basic) -> Option<(i64, i64)> {
    let (lo, _) = crate::numeric::reliable_complex(low, 30, &[])?;
    let (hi, _) = crate::numeric::reliable_complex(high, 30, &[])?;
    let largest: f64 = 2f64.powi(50);
    if lo.abs() > largest || hi.abs() > largest {
        return None;
    }
    Some((lo.floor() as i64 - 1, hi.ceil() as i64 + 1))
}

/// The points of a real family with a numerical step and offset in an interval
/// with numerical ends which is not the real line: listed when it is bounded
/// (at most [`MAX_LISTED`] of them), an image of the natural numbers from the
/// first (the last) point beyond the finite end of a half line
/// (`_family_in_interval`).
fn family_in_interval(f: &Family, region: &Basic) -> PolyResult<Option<Basic>> {
    let (start, end, _, _) = interval_parts(region);
    let q: &Basic = &f.offset;
    if [&f.step, q, &start, &end].into_iter().any(has_symbols) {
        return Ok(None);
    }
    let p: Basic = if is(&f.step, Predicate::negative) == Some(true) {
        neg(&f.step)?
    } else if is(&f.step, Predicate::positive) == Some(true) {
        f.step.clone()
    } else {
        return Ok(None);
    };
    let index_of = |bound: &Basic| -> PolyResult<Option<Basic>> {
        if is(bound, Predicate::finite) != Some(true) {
            return Ok(None);
        }
        div(&sub(bound, q)?, &p).map(Some)
    };
    let (low, high): (Option<Basic>, Option<Basic>) = (index_of(&start)?, index_of(&end)?);
    let point = |n: i64| -> PolyResult<Basic> { add(&[mul(&[p.clone(), Basic::int(n)])?, q.clone()]) };
    let (first_end, upwards): (&Basic, bool) = match (&low, &high) {
        (None, None) => return Ok(None),
        (Some(low), Some(high)) => {
            let Some((first, last)) = bounds_between(low, high) else {
                return Ok(None);
            };
            if last - first > MAX_LISTED + 2 {
                return Ok(None);
            }
            let mut kept: Vec<Basic> = Vec::new();
            for n in first..=last {
                let candidate: Basic = point(n)?;
                match truth(&contains(region, &candidate)?) {
                    None => return Ok(None),
                    Some(true) => kept.push(candidate),
                    Some(false) => {}
                }
            }
            return Ok(Some(finite_set(&kept)));
        }
        (Some(low), None) => (low, true),
        (None, Some(high)) => (high, false),
    };
    let Some((first, last)) = bounds_between(first_end, first_end) else {
        return Ok(None);
    };
    // (the first point inside from the finite end: the one before it is outside)
    let candidates: Vec<i64> = if upwards {
        (first..=last).collect()
    } else {
        (first..=last).rev().collect()
    };
    let mut previous: Option<bool> = None;
    for n in candidates {
        let candidate: Basic = point(n)?;
        let Some(inside) = truth(&contains(region, &candidate)?) else {
            return Ok(None);
        };
        if inside && previous == Some(false) {
            let step: Basic = if upwards { p.clone() } else { neg(&p)? };
            return half_family(&f.variable, &step, &candidate).map(Some);
        }
        previous = Some(inside);
    }
    Ok(None)
}

/// The values in a bounded interval with numerical ends of a polynomial with
/// rational coefficients at the integers (the natural numbers): the `k` with
/// `|k| <= B`, beyond which `|f(k)| > max(|start|, |end|)` (`B` the sum of the
/// absolute values of the other coefficients and of that maximum, over the
/// absolute leading coefficient), listed when there are at most
/// [`MAX_LISTED`] of them (`_polynomial_in_interval`).
fn polynomial_in_interval(s: &Basic, region: &Basic) -> PolyResult<Option<Basic>> {
    let (variables, f, base_sets) = image_parts(s);
    if variables.len() != 1 || base_sets.len() != 1 || !is_expr(f) {
        return Ok(None);
    }
    let (k, base): (&Basic, &Basic) = (&variables[0], &base_sets[0]);
    let (start, end, _, _) = interval_parts(region);
    if !matches!(base.head(), Head::Integers | Head::Naturals | Head::Naturals0)
        || [&start, &end]
            .into_iter()
            .any(|e| has_symbols(e) || is(e, Predicate::finite) != Some(true))
        || !is_polynomial_of(f, k)
    {
        return Ok(None);
    }
    let Some(fractions) = rational_coefficients(f, k)? else {
        return Ok(None);
    };
    let Some((low, high)) = bounds_between(&start, &end) else {
        return Ok(None);
    };
    let absolute = |c: &Rat| -> Rat {
        if is_negative(&numer(c)) {
            -c.clone()
        } else {
            c.clone()
        }
    };
    let mut total: Rat = Rat::from(Int::from(low.abs().max(high.abs())));
    for c in &fractions[1..] {
        total += absolute(c);
    }
    let limit: Int = rat_ceil(&(total / absolute(&fractions[0]))).max(Int::ONE);
    if limit > Int::from(MAX_LISTED) {
        return Ok(None);
    }
    let Ok(limit) = i64::try_from(&limit) else {
        return Ok(None);
    };
    let first: i64 = match base.head() {
        Head::Naturals => 1,
        Head::Naturals0 => 0,
        _ => -limit,
    };
    let mut kept: Vec<Basic> = Vec::new();
    for n in first..=limit {
        let at: Rat = Rat::from(Int::from(n));
        let mut value: Rat = Rat::ZERO;
        for c in &fractions {
            value = value * &at + c;
        }
        let point: Basic = Basic::from_rational(value);
        match truth(&contains(region, &point)?) {
            Some(true) => kept.push(point),
            Some(false) => {}
            None => return Ok(None),
        }
    }
    Ok(Some(finite_set(&kept)))
}

/// The real numbers of a lattice `a*m + b*n + c` of the integers with numbers
/// `a`, `b`, `c`: those with `Im(a)*m + Im(b)*n = -Im(c)`, a family in one
/// variable when `Im(a)/Im(b)` is rational; `s` itself (the same node) when it
/// is real (`_lattice_real`).
fn lattice_real(s: &Basic) -> PolyResult<Option<Basic>> {
    let (variables, image, base_sets) = image_parts(s);
    if variables.len() != 2
        || base_sets.len() != 2
        || !base_sets.iter().all(|b| matches!(b.head(), Head::Integers))
        || !is_expr(image)
    {
        return Ok(None);
    }
    let Some((coefficients, c)) = linear_parts(image, variables)? else {
        return Ok(None);
    };
    let (a, b): (&Basic, &Basic) = (&coefficients[0], &coefficients[1]);
    if has_symbols(a) || has_symbols(b) || has_symbols(&c) {
        return Ok(None);
    }
    let (ar, ai) = real_imag_parts(a)?;
    let (br, bi) = real_imag_parts(b)?;
    let (cr, ci) = real_imag_parts(&c)?;
    let (Some(za), Some(zb)) = (nonzero(&ai)?, nonzero(&bi)?) else {
        return Ok(None);
    };
    let (m, n): (&Basic, &Basic) = (&variables[0], &variables[1]);
    if !za && !zb {
        return Ok(nonzero(&ci)?.map(|shifted| if shifted { empty_set() } else { s.clone() }));
    }
    if !za || !zb {
        // (one coordinate is fixed: the family of the other)
        let (free, moving_real, fixed_real, fixed_imaginary): (&Basic, &Basic, &Basic, &Basic) =
            if !za { (m, &ar, &br, &bi) } else { (n, &br, &ar, &ai) };
        let value: Basic = div(&neg(&ci)?, fixed_imaginary)?;
        let integral: Option<bool> = integer_truth(&value)?;
        if integral != Some(true) {
            return Ok(integral.map(|_| empty_set()));
        }
        let offset: Basic = expand_default(&add(&[mul(&[fixed_real.clone(), value])?, cr])?)?;
        return family_set(free, moving_real, &offset).map(Some);
    }
    let multiple: Basic = ratio(&ai, &bi)?;
    let gamma: Basic = ratio(&neg(&ci)?, &bi)?;
    let Some(multiple_value) = multiple.as_rational() else {
        if is(&multiple, Predicate::rational) == Some(false) && nonzero(&ci)? == Some(false) {
            // (Im(a)*m + Im(b)*n = 0 with an irrational ratio: m = n = 0)
            return Ok(Some(finite_set(&[cr])));
        }
        return Ok(None);
    };
    let Some(gamma_value) = gamma.as_rational() else {
        let irrational: bool = is_number(&gamma) && is(&gamma, Predicate::rational) == Some(false);
        return Ok(irrational.then(empty_set));
    };
    // ratio*m + n = gamma: A*m + B*n = C
    let l: Int = lcm(&denom(multiple_value), &denom(gamma_value));
    let big_a: Int = numer(multiple_value) * (&l / denom(multiple_value));
    let big_c: Int = numer(gamma_value) * (&l / denom(gamma_value));
    let (x0, y0, divisor) = crate::core::intfunc::igcdex(&big_a, &l);
    if !mod_floor(&big_c, &divisor).is_zero() {
        return Ok(Some(empty_set()));
    }
    let scale: Int = &big_c / &divisor;
    // the point (u, v) of the real parts
    let real_part = |u: Int, v: Int| -> PolyResult<Basic> {
        add(&[
            mul(&[ar.clone(), Basic::integer(u)])?,
            mul(&[br.clone(), Basic::integer(v)])?,
        ])
    };
    let step: Basic = expand_default(&real_part(&l / &divisor, -(&big_a / &divisor))?)?;
    let start: Basic = add(&[real_part(x0 * &scale, y0 * &scale)?, cr.clone()])?;
    family_set(m, &step, &expand_default(&start)?).map(Some)
}

/// The rules of the intersection of `a` (a named set or an image) with `b`,
/// `None` when none applies: the smaller of two named sets (SymPy's rules for
/// `Naturals`, `Integers`, `Rationals`, `Reals`; `Complexes` contains the
/// images, the intervals and the named sets); for an image `step*k + offset` of
/// the integers, its common part with another one or with the integers
/// ([`families_meet`]), the natural numbers, the reals ([`family_real`]) and an
/// interval ([`family_in_interval`]: the integers themselves in an interval are
/// left as they are, the counterpart of SymPy's `Range`, see
/// [`crate::solvers::inequalities_integers`]); for a polynomial image of the
/// integers, its values in a bounded interval; for a lattice in two variables,
/// its real numbers (`_image_intersection`).
pub(crate) fn image_intersection(a: &Basic, b: &Basic) -> PolyResult<Option<Basic>> {
    let (mine, theirs): (Option<u8>, Option<u8>) = (rank(a), rank(b));
    if let (Some(mine), Some(theirs)) = (mine, theirs) {
        return Ok(Some(if mine <= theirs { a.clone() } else { b.clone() }));
    }
    if mine == Some(COMPLEXES_RANK) && (is_interval(b) || family(b)?.is_some()) {
        return Ok(Some(b.clone()));
    }
    if !matches!(a.head(), Head::ImageSet) {
        return Ok(None);
    }
    if let Some(f) = family(a)? {
        if let Some(g) = family(b)? {
            return families_meet(&f, &g);
        }
        if matches!(b.head(), Head::Naturals | Head::Naturals0) {
            let Some(integral) = families_meet(&f, &integers_family())? else {
                return Ok(None);
            };
            if matches!(integral.head(), Head::Integers) {
                return Ok(Some(b.clone()));
            }
            let least: Basic = if matches!(b.head(), Head::Naturals) {
                Basic::one()
            } else {
                Basic::zero()
            };
            let ray: Basic = interval(&least, &Basic::oo(), false, false)?;
            if let Some(g) = family(&integral)? {
                return family_in_interval(&g, &ray);
            }
            if matches!(integral.head(), Head::EmptySet | Head::FiniteSet) {
                return intersection(&[integral, ray]).map(Some);
            }
            return Ok(None);
        }
        if is_interval(b) {
            let Some(real) = family_real(a, &f)? else {
                return Ok(None);
            };
            if !real.ptr_eq(a) {
                return intersection(&[real, b.clone()]).map(Some);
            }
            if is_real_line(b) {
                return Ok(Some(a.clone()));
            }
            return family_in_interval(&f, b);
        }
        return Ok(None);
    }
    if is_interval(b) && !is_real_line(b) {
        // (a bounded interval and a lattice: no polynomial in one variable, left as it is, as in the Python)
        return polynomial_in_interval(a, b);
    }
    if a.args()[0].args().len() == 2 {
        if is_real_line(b) {
            return lattice_real(a);
        }
        if is_named_set(b) && !matches!(b.head(), Head::Complexes) {
            return match lattice_real(a)? {
                Some(real) if !real.ptr_eq(a) => intersection(&[real, b.clone()]).map(Some),
                _ => Ok(None),
            };
        }
    }
    Ok(None)
}

// ---------------------------------------------------------------------------
// inclusions, unions and complements

/// Whether the family `f` is part of `g`: its step and its offset less that of
/// `g` are integer multiples of the step of `g`; not decided where these ratios
/// have parameters, nor `Some(false)` where the steps may vanish (both families
/// are then points) (`_family_subset`).
fn family_subset(f: &Family, g: &Family) -> PolyResult<Option<bool>> {
    let multiple: Basic = ratio(&f.step, &g.step)?;
    let delta: Basic = ratio(&sub(&f.offset, &g.offset)?, &g.step)?;
    if has_symbols(&multiple) || has_symbols(&delta) {
        return Ok(None);
    }
    let found: Option<bool> = fuzzy_and([integer_truth(&multiple)?, integer_truth(&delta)?]);
    if found == Some(false) && nonzero(&g.step)? != Some(true) {
        return Ok(None);
    }
    Ok(found)
}

/// Whether the steps of two families are equal up to the sign.
fn same_step(multiple: &Basic) -> bool {
    *multiple == Basic::one() || *multiple == Basic::negative_one()
}

/// The rules of the union of `a` (a named set or an image) with `b`: `b` when
/// `a` is part of it (SymPy's rules for the named sets; the images `step*k +
/// offset` of the integers), one family of half the step for two families of
/// the same step whose offsets differ by half of it (`_image_union`).
pub(crate) fn image_union(a: &Basic, b: &Basic) -> PolyResult<Option<Basic>> {
    let included: Option<bool> = if is_named_set(a) {
        named_eval_is_subset(a, b)?
    } else if matches!(a.head(), Head::ImageSet) {
        image_set_eval_is_subset(a, b)?
    } else {
        None
    };
    if included == Some(true) {
        return Ok(Some(b.clone()));
    }
    if rank(a) == Some(COMPLEXES_RANK) && is_interval(b) {
        return Ok(Some(a.clone()));
    }
    let (Some(f), Some(g)) = (family(a)?, family(b)?) else {
        return Ok(None);
    };
    let multiple: Basic = ratio(&f.step, &g.step)?;
    let delta: Basic = ratio(&sub(&g.offset, &f.offset)?, &f.step)?;
    if same_step(&multiple) && delta.as_rational().is_some_and(|d| denom(d) == Int::from(2)) {
        let half: Basic = div(&f.step, &Basic::int(2))?;
        return family_set(&variable_of(&f, &g), &half, &f.offset).map(Some);
    }
    Ok(None)
}

/// The families of one step (up to the sign) whose offsets differ by rational
/// multiples of it (a group of `_merged_families`).
struct FamilyGroup {
    base: Family,
    /// The offsets less that of `base`, as fractions of its step in `[0, 1)`.
    residues: Vec<Rat>,
    members: Vec<Basic>,
    names: Vec<Basic>,
}

/// `a % b` of two fractions, `b` positive.
fn remainder(a: &Rat, b: &Rat) -> Rat {
    a - b * Rat::from(rat_floor(&(a / b)))
}

/// The members of a union with the families `step*k + offset` of the same step
/// (up to the sign) and rational ratios of their offsets differences to it
/// joined where their offsets make up all the residues of a smaller step:
/// `3*k`, `3*k + 1` and `3*k + 2` are the integers (the offsets are taken as
/// fractions of the step in `[0, 1)`; the cosets of the largest subgroups
/// first) (`_merged_families`).
pub(crate) fn merged_families(sets: Vec<Basic>) -> PolyResult<Vec<Basic>> {
    let mut groups: Vec<FamilyGroup> = Vec::new();
    let mut out: Vec<Basic> = Vec::new();
    for s in &sets {
        let Some(f) = family(s)? else {
            out.push(s.clone());
            continue;
        };
        let mut placed: bool = false;
        for group in groups.iter_mut() {
            let multiple: Basic = ratio(&f.step, &group.base.step)?;
            let delta: Basic = ratio(&sub(&f.offset, &group.base.offset)?, &group.base.step)?;
            if let (true, Some(d)) = (same_step(&multiple), delta.as_rational()) {
                let residue: Rat = remainder(d, &Rat::ONE);
                if !group.residues.contains(&residue) {
                    group.residues.push(residue);
                }
                group.members.push(s.clone());
                group.names.push(f.variable.clone());
                placed = true;
                break;
            }
        }
        if !placed {
            groups.push(FamilyGroup {
                residues: vec![Rat::ZERO],
                members: vec![s.clone()],
                names: vec![f.variable.clone()],
                base: f,
            });
        }
    }
    let mut changed: bool = false;
    for group in groups {
        let base: &Family = &group.base;
        let variable: Basic = group
            .names
            .iter()
            .find(|v| **v != integers_variable())
            .unwrap_or(&base.variable)
            .clone();
        let mut left: Vec<Rat> = group.residues;
        left.sort();
        let mut joined: Vec<(i64, Rat)> = Vec::new();
        for size in (2..=left.len() as i64).rev() {
            for c in left.clone() {
                if !left.contains(&c) {
                    continue;
                }
                let coset: Vec<Rat> = (0..size)
                    .map(|j| remainder(&(&c + crate::numbers::rat(j, size)), &Rat::ONE))
                    .collect();
                if coset.iter().all(|r| left.contains(r)) {
                    left.retain(|r| !coset.contains(r));
                    joined.push((size, remainder(&c, &crate::numbers::rat(1, size))));
                }
            }
        }
        if joined.is_empty() {
            out.extend(group.members);
            continue;
        }
        changed = true;
        let offset_at = |c: &Rat| -> PolyResult<Basic> {
            let shift: Basic = div(
                &mul(&[base.step.clone(), Basic::integer(numer(c))])?,
                &Basic::integer(denom(c)),
            )?;
            add(&[base.offset.clone(), shift])
        };
        for (size, c) in &joined {
            out.push(family_set(
                &variable,
                &div(&base.step, &Basic::int(*size))?,
                &offset_at(c)?,
            )?);
        }
        for c in &left {
            out.push(family_set(&variable, &base.step, &offset_at(c)?)?);
        }
    }
    Ok(if changed { out } else { sets })
}

/// `whole - F` for `whole` the family `g` and `F` the family `f`: `whole` when
/// they are disjoint, the residues of the common part other than its own in
/// `whole` when it is a family whose step is a multiple of at most
/// [`MAX_RESIDUES`] of that of `g`, the complement of the common points when
/// they are finitely many (`_families_complement`).
fn families_complement(g: &Family, f: &Family, whole: &Basic) -> PolyResult<Option<Basic>> {
    let Some(meet) = families_meet(g, f)? else {
        return Ok(None);
    };
    if matches!(meet.head(), Head::EmptySet) {
        return Ok(Some(whole.clone()));
    }
    let Some(h) = family(&meet)? else {
        if matches!(meet.head(), Head::FiniteSet) {
            return complement(whole, &meet).map(Some);
        }
        return Ok(None);
    };
    let (size, start): (Basic, Basic) = (ratio(&h.step, &g.step)?, ratio(&sub(&h.offset, &g.offset)?, &g.step)?);
    let (Some(size), Some(start)) = (size.as_rational(), start.as_rational()) else {
        return Ok(None);
    };
    if !size.is_int() || !start.is_int() {
        return Ok(None);
    }
    let width: i64 = match i64::try_from(&crate::numbers::abs(&numer(size))) {
        Ok(width) if (2..=MAX_RESIDUES).contains(&width) => width,
        _ => return Ok(None),
    };
    let variable: Basic = variable_of(g, f);
    let step: Basic = mul(&[g.step.clone(), Basic::int(width)])?;
    let mut residues: Vec<Basic> = Vec::new();
    for j in 0..width {
        if !mod_floor(&(Int::from(j) - numer(start)), &Int::from(width)).is_zero() {
            let offset: Basic = add(&[g.offset.clone(), mul(&[g.step.clone(), Basic::int(j)])?])?;
            residues.push(family_set(&variable, &step, &offset)?);
        }
    }
    let found: Basic = union(&residues)?;
    if nonzero(&g.step)? != Some(true) {
        // (where the steps vanish, both families are the same point and nothing is left: (a*k + b) - (3*a*k + b) was
        // 3*a*k + a + b | 3*a*k + 2*a + b, {b} at a = 0)
        let moving: Basic = crate::core::relational::ne(&g.step, &Basic::zero())?;
        return where_holds(&moving, &found).map(Some);
    }
    Ok(Some(found))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::symbol::Symbol;

    fn family_of(step: i64, offset: i64) -> Basic {
        family_set(&Symbol::new("k", &[]).0, &Basic::int(step), &Basic::int(offset)).expect("a family")
    }

    #[test]
    fn the_operations_of_families() {
        // the intersections, unions and complements of two images of the integers were left as they were
        let integers: Basic = Basic::atom(Head::Integers);
        let pair = |a: Basic, b: Basic| [a, b];
        assert_eq!(
            intersection(&pair(family_of(2, 0), family_of(3, 0))),
            Ok(family_of(6, 0))
        );
        assert_eq!(intersection(&pair(family_of(2, 1), family_of(4, 0))), Ok(empty_set()));
        assert_eq!(
            union(&[family_of(3, 0), family_of(3, 1), family_of(3, 2)]),
            Ok(integers.clone())
        );
        assert_eq!(complement(&integers, &family_of(2, 0)), Ok(family_of(2, 1)));
        assert_eq!(contains(&family_of(2, 1), &Basic::int(7)), Ok(true_()));
        assert_eq!(contains(&family_of(2, 1), &Basic::int(8)), Ok(false_()));
    }

    #[test]
    fn the_remainders_of_fractions() {
        use crate::numbers::rat;
        assert_eq!(remainder(&rat(-1, 3), &Rat::ONE), rat(2, 3));
        assert_eq!(remainder(&rat(5, 6), &rat(1, 2)), rat(1, 3));
    }
}
