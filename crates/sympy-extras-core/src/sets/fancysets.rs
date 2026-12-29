//! The named sets of numbers, ported from `sympy_extras.sets.fancysets`:
//! the singletons `Naturals`, `Naturals0`, `Integers`, `Rationals`,
//! `Complexes` (memberships decided from the assumptions) and the
//! unevaluated `ImageSet` (no membership rules), with [`image_set`]
//! evaluating as SymPy's constructor.

// PORTED FROM SYMPY: sympy/sets/fancysets.py (SymPy 1.14)
// Copyright (c) 2006-2023 SymPy Development Team. BSD 3-clause license,
// see sympy_extras/LICENSE-SymPy.

#![allow(clippy::mutable_key_type)]

use std::collections::BTreeSet;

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
/// ([`monotone_image`]). The variables are a tuple of symbols, or a symbol
/// (`image_set`).
pub fn image_set(variables: &Basic, image: &Basic, base_sets: &[Basic]) -> PolyResult<Basic> {
    use crate::sets::sets::{empty_set, finite_set, fuzzy_or, is_empty, point_set};
    if variables.is_symbol() {
        return image_set(&Basic::new(Head::Tuple, vec![variables.clone()]), image, base_sets);
    }
    if variables.args().len() != base_sets.len() {
        return Err(value_error("Incompatible signature".to_string()));
    }
    if base_sets.len() == 1 && variables.args() == std::slice::from_ref(image) {
        return Ok(base_sets[0].clone());
    }
    if base_sets.len() == 1 && variables.args()[0].is_symbol() && crate::core::expr::is_expr(image) {
        if let Some(monotone) = monotone_image(&variables.args()[0], image, &base_sets[0])? {
            return Ok(monotone);
        }
    }
    let free: BTreeSet<Basic> = image.free_symbols();
    if !variables.args().iter().any(|v| free.contains(v)) {
        let mut values: Vec<Option<bool>> = Vec::new();
        for s in base_sets {
            values.push(is_empty(s)?);
        }
        match fuzzy_or(values) {
            Some(true) => return Ok(empty_set()),
            Some(false) => {
                if matches!(image.head(), Head::Tuple) {
                    return point_set(std::slice::from_ref(image));
                }
                return Ok(finite_set(std::slice::from_ref(image)));
            }
            None => {}
        }
    }
    image_set_node(variables, image, base_sets)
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
