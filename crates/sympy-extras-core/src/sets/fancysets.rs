//! The named sets of numbers, ported from `sympy_extras.sets.fancysets`:
//! the singletons `Naturals`, `Naturals0`, `Integers`, `Rationals`,
//! `Complexes` (memberships decided from the assumptions) and the
//! unevaluated `ImageSet` (membership for a linear image of one set of
//! numbers, for an empty base set and for tuples which are no value), with
//! [`image_set`] evaluating as SymPy's constructor.

// PORTED FROM SYMPY: sympy/sets/fancysets.py (SymPy 1.14)
// Copyright (c) 2006-2023 SymPy Development Team. BSD 3-clause license,
// see sympy_extras/LICENSE-SymPy.

#![allow(clippy::mutable_key_type)]

use std::collections::{BTreeSet, HashMap};

use crate::core::assumptions::Predicate;
use crate::core::basic::{Basic, Head};
use crate::core::expr::is;
use crate::core::logic::{boolean, false_, true_};
use crate::error::{value_error, PolyError, PolyResult};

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
pub fn named_contains(s: &Basic, x: &Basic) -> Option<Basic> {
    match s.head() {
        Head::Naturals => {
            if is(x, Predicate::positive) == Some(true) && is(x, Predicate::integer) == Some(true) {
                return Some(true_());
            }
            if is(x, Predicate::integer) == Some(false) || is(x, Predicate::positive) == Some(false) {
                return Some(false_());
            }
            None
        }
        Head::Naturals0 => {
            if is(x, Predicate::integer) == Some(true) && is(x, Predicate::nonnegative) == Some(true) {
                return Some(true_());
            }
            if is(x, Predicate::integer) == Some(false) || is(x, Predicate::nonnegative) == Some(false) {
                return Some(false_());
            }
            None
        }
        Head::Integers => tfn(is(x, Predicate::integer)),
        Head::Rationals => tfn(is(x, Predicate::rational)),
        _ => tfn(is(x, Predicate::complex)),
    }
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

/// Whether an `ImageSet` is the image of an empty set (whether the image of
/// other sets is empty is not decided: the function may be undefined on them)
/// (`ImageSet.is_empty`).
pub(crate) fn image_set_is_empty(s: &Basic) -> PolyResult<Option<bool>> {
    let found: Option<bool> = any_is_empty(&s.args()[2..])?;
    Ok(found.filter(|empty| *empty))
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
/// decided (`ImageSet._contains`).
pub(crate) fn image_set_contains(s: &Basic, other: &Basic) -> PolyResult<Option<Basic>> {
    use crate::core::add::{add, sub};
    use crate::core::assumptions::is_number;
    use crate::core::function::xreplace_evaluated;
    use crate::core::mul::{div, mul};
    // nothing is in the image of an empty set (the bug in SymPy: 3 was in ImageSet(Lambda((x, y), x), Integers,
    // EmptySet), whose variable y does not occur in the image; sympy/sympy#32183 TI5)
    if image_set_is_empty(s)? == Some(true) {
        return Ok(Some(false_()));
    }
    // SymPy solves the equation of the image: not ported, but for an image p*k + q of one set with numbers p != 0 and
    // q, where the equation is linear: (other - q)/p in the set (0 and pi/2 in the families pi*k and 2*pi*k + pi/2
    // were left undecided)
    let (variables, image, base_sets): (&[Basic], &Basic, &[Basic]) = (s.args()[0].args(), &s.args()[1], &s.args()[2..]);
    if variables.len() != 1
        || base_sets.len() != 1
        || !crate::core::expr::is_expr(image)
        || !is_number(other)
        || !other.free_symbols().is_empty()
    {
        return Ok(None);
    }
    let k: &Basic = &variables[0];
    let at = |value: Basic| xreplace_evaluated(image, &HashMap::from([(k.clone(), value)]));
    let q: Basic = at(Basic::zero())?;
    let p: Basic = sub(&at(Basic::one())?, &q)?;
    if !(is_number(&p) && is_number(&q)) || is(&p, Predicate::zero) != Some(false) {
        return Ok(None);
    }
    let line: Basic = add(&[mul(&[p.clone(), k.clone()])?, q.clone()])?;
    if crate::core::function::expand_method(&sub(image, &line)?)? != Basic::zero() {
        return Ok(None);
    }
    let preimage: Basic = crate::polys::polytools::cancel(&div(&sub(other, &q)?, &p)?, &[])?;
    let found: Basic = crate::sets::sets::contains(&base_sets[0], &preimage)?;
    Ok(crate::core::logic::truth(&found).map(boolean))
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
    use crate::core::add::{add, sub};
    use crate::core::assumptions::is_number;
    use crate::core::expr::{is_comparable, polynomial_like, PolynomialKind};
    use crate::core::relational::{gt, le, lt};
    use crate::functions::elementary::miscellaneous::{max_, min_};
    use crate::sets::sets::{empty_set, interval, interval_parts};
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
    use crate::numbers::{Int, Rat};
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
/// {5, 6}` was the product itself, sympy/sympy#32183 TA3) (`image_set`,
/// `_image_set`).
pub fn image_set(variables: &Basic, image: &Basic, base_sets: &[Basic]) -> PolyResult<Basic> {
    use crate::sets::sets::{empty_set, finite_set, is_empty, point_set};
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
    use crate::sets::sets::{empty_set, finite_set, is_empty, point_set, union};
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
                return Err(value_error(format!(
                    "Incompatible signature: {} on {}",
                    unpacked, base
                )));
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
