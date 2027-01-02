//! Port of the second part of `sympy_extras/functions/elementary/_series.py`:
//! the Taylor terms, series and leading terms of the inverse
//! trigonometric and hyperbolic functions (SymPy's `trigonometric.py` and
//! `hyperbolic.py`): the branch points by the rewrites in logarithms or by
//! the series in `t = sqrt(arg - a)`, the points on the branch cuts by the
//! direction `dir` of the argument. The operators of Python (`a - b`,
//! `-a`, `a*b`, `a/b`) are mirrored one at a time, since the order of the
//! two-argument products decides the printed forms.

#![allow(clippy::too_many_arguments)]

use super::basic::{Basic, Function, Head};
use super::series::{application_nseries, as_leading_term, dir, eval_as_leading_term, eval_nseries, nseries};
use crate::core::assumptions::Predicate;
use crate::core::expr::is;
use crate::core::order::{order, order_at_zero, remove_o};
use crate::error::{PolyError, PolyResult};

type R = PolyResult<Basic>;
type F = Function;

fn add(a: &Basic, b: &Basic) -> R {
    crate::core::add::add(&[a.clone(), b.clone()])
}
fn sub(a: &Basic, b: &Basic) -> R {
    crate::core::add::sub(a, b)
}
fn neg(a: &Basic) -> R {
    crate::core::mul::neg(a)
}
fn mul(a: &Basic, b: &Basic) -> R {
    crate::core::mul::mul(&[a.clone(), b.clone()])
}
fn div(a: &Basic, b: &Basic) -> R {
    crate::core::mul::div(a, b)
}
fn pow(b: &Basic, e: &Basic) -> R {
    crate::core::power::pow(b, e)
}
fn int(n: i64) -> Basic {
    Basic::int(n)
}
fn i() -> Basic {
    Basic::imaginary_unit()
}
fn pi() -> Basic {
    Basic::pi()
}
fn subs(e: &Basic, old: &Basic, new: &Basic) -> R {
    crate::core::subs::subs(e, old, new)
}
fn yes(e: &Basic, p: Predicate) -> bool {
    is(e, p) == Some(true)
}
fn sqrt(e: &Basic) -> R {
    pow(e, &Basic::half())
}
fn half_pi() -> R {
    mul(&pi(), &pow(&int(2), &Basic::negative_one())?)
}
fn factorial(n: i64) -> R {
    crate::functions::combinatorial::factorials::factorial(&int(n))
}
fn rf_half(k: i64) -> R {
    crate::functions::combinatorial::factorials::rf(&Basic::half(), &int(k))
}
fn log(e: &Basic) -> R {
    crate::functions::elementary::exponential::log(e)
}
fn im(e: &Basic) -> R {
    crate::functions::elementary::complexes::im(e)
}
fn re(e: &Basic) -> R {
    crate::functions::elementary::complexes::re(e)
}
fn lt(e: &Basic, x: &Basic) -> R {
    as_leading_term(e, std::slice::from_ref(x), None, &Basic::zero())
}
fn rebuilt(f: F, arg: &Basic) -> R {
    crate::functions::apply_function(f, std::slice::from_ref(arg))
}
fn is_number(e: &Basic, value: i64) -> bool {
    e.is_number_class() && *e == int(value)
}
fn rewrite_log(e: &Basic) -> R {
    crate::core::rewriting::rewrite(e, &[], "log", &crate::core::rewriting::RewriteHints::default())
}
fn expand(e: &Basic) -> R {
    crate::core::function::expand_method(e)
}
fn ndir(arg: &Basic, x: &Basic, cdir: &Basic) -> R {
    let c: Basic = if cdir.is_number_class() && *cdir == Basic::zero() {
        Basic::one()
    } else {
        cdir.clone()
    };
    dir(arg, x, &c)
}
/// The sign (`1`, `0` or `-1`) of the part `part` (`im` or `re`) of `arg`
/// near `x = 0` from the direction `cdir`, for an `arg` whose value at 0 has
/// none; `None` when it is not known (`approach_side`).
///
/// SymPy takes the sign from the direction `arg.dir(x, cdir)` alone, which is
/// real for an argument tangent to the cut: `acosh(1/2 + x - I*x**2)` runs
/// below the cut and was expanded from above.
pub(crate) fn approach_side(arg: &Basic, x: &Basic, cdir: &Basic, part: fn(&Basic) -> R) -> PolyResult<Option<i64>> {
    let first: Basic = part(&ndir(arg, x, cdir)?)?;
    if yes(&first, Predicate::positive) {
        return Ok(Some(1));
    }
    if yes(&first, Predicate::negative) {
        return Ok(Some(-1));
    }
    if !yes(&first, Predicate::zero) {
        return Ok(None);
    }
    let t: Basic = crate::core::symbol::Dummy::new("t", &[(Predicate::positive, true)]).0;
    let step: Basic = if is_number(cdir, 0) { Basic::one() } else { cdir.clone() };
    let e: Basic = expand(&part(&expand(&subs(arg, x, &mul(&step, &t)?)?)?)?)?;
    if yes(&e, Predicate::zero) {
        return Ok(Some(0));
    }
    if e.preorder()
        .iter()
        .any(|node| matches!(node.head(), Head::Function(F::Re | F::Im)))
    {
        return Ok(None);
    }
    let c: Basic = match lt(&e, &t).and_then(|leading| crate::solvers::solvers::as_coeff_exponent(&leading, &t)) {
        Ok((c, _)) => c,
        Err(PolyError::Pole(_) | PolyError::Value(_)) => return Ok(None),
        Err(PolyError::NotImplemented(m)) if !m.starts_with(crate::error::NOT_PORTED_PREFIX) => return Ok(None),
        Err(err) => return Err(err),
    };
    if c.has(&t) {
        return Ok(None);
    }
    Ok(if yes(&c, Predicate::positive) {
        Some(1)
    } else if yes(&c, Predicate::negative) {
        Some(-1)
    } else {
        None
    })
}

thread_local! {
    /// The sides of the arguments of integer parts being found inside one
    /// another (Gruntz's sign may expand `floor` again) (`_SIDE_DEPTH`).
    static SIDE_DEPTH: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// The depth put back at the end of the scope, a panic of a time limit
/// included.
struct SideDepth(usize);

impl SideDepth {
    fn deeper() -> SideDepth {
        let depth: usize = SIDE_DEPTH.with(|d| d.get());
        SIDE_DEPTH.with(|d| d.set(depth + 1));
        SideDepth(depth)
    }
}

impl Drop for SideDepth {
    fn drop(&mut self) {
        SIDE_DEPTH.with(|d| d.set(self.0));
    }
}

fn positive_dummy(name: &str) -> Basic {
    crate::core::symbol::Dummy::new(name, &[(Predicate::positive, true)]).0
}

/// `d` at `t = s/(1 + s)`, which is in `(0, 1)` for `s > 0`, with the
/// arguments of its functions in lowest terms (`sqrt(1 - t)` becomes
/// `sqrt(1/(s + 1))`, which is known positive) (`below_one`).
pub(crate) fn below_one(d: &Basic, t: &Basic, s: &Basic) -> R {
    let inside: Basic = div(s, &add(s, &Basic::one())?)?;
    let moved: Basic = subs(d, t, &inside)?;
    super::traversal::bottom_up(
        &moved,
        &|e| {
            if crate::core::expr::is_expr(e) {
                super::methods::normal(e)
            } else {
                Ok(e.clone())
            }
        },
        false,
    )
}

/// `d` with its `floor` and `ceiling` of an argument with a finite limit at `t
/// = 0+` replaced by their values next to 0 (constant there), `frac(a)` by `a -
/// floor(a)`: their derivatives are not known, and `sign(floor(x))` at 1/2 was 1
/// (`_steps_fixed`).
fn steps_fixed(d: &Basic, t: &Basic) -> R {
    let mut rules: std::collections::HashMap<Basic, Basic> = std::collections::HashMap::new();
    let steps = |n: &Basic| matches!(n.head(), Head::Function(F::Floor | F::Ceiling | F::Frac)) && n.has(t);
    for node in d.atoms(Some(&steps)) {
        let a: &Basic = &node.args()[0];
        let fractional: bool = node.is_function(F::Frac);
        let rounded: Basic = if fractional {
            crate::functions::elementary::integers::floor(a)?
        } else {
            node.clone()
        };
        let value: Basic = match super::series::as_leading_term(&rounded, std::slice::from_ref(t), None, &Basic::one())
        {
            Ok(value) => value,
            Err(err) if super::series::caught(&err, true, true, true, true) => continue,
            Err(err) => return Err(err),
        };
        if value.has(t) || !yes(&value, Predicate::finite) {
            continue;
        }
        let fixed: Basic = if fractional { sub(a, &value)? } else { value };
        rules.insert(node, fixed);
    }
    Ok(if rules.is_empty() {
        d.clone()
    } else {
        d.xreplace(&rules)
    })
}

/// The sign (`1`, `0` or `-1`) of the real `d` for `t > 0` next to 0, `0` when
/// `d` is 0 there; `None` when it is not known.
///
/// The assumptions first (also at `t = s/(1 + s)`, `s > 0`, which is below 1:
/// `cos(atan2(0, t - 1)/2)`, the real part of `sqrt(t - 1)`, is 0 there), then
/// the first derivative which does not vanish at 0 (among two), then Gruntz's
/// sign at `t = 1/u`, `u -> oo`, then the derivatives again (at most five). Not
/// SymPy's `dir`, which takes the derivatives alone: their loop has no end for
/// an argument flat at the point (`exp(-1/t)`, every derivative 0: the limit of
/// `floor(exp(-x))` at `oo` did not return), and a derivative which tends to an
/// infinity (`floor(x**x)` at 0) or the 0 of a constant argument
/// (`floor(cos(x)**2 + sin(x)**2)`) raised NotImplementedError
/// (sympy/sympy#32055 LG21, LF17) (`moving_side`).
pub fn moving_side(d: &Basic, t: &Basic) -> PolyResult<Option<i64>> {
    let known = |e: &Basic| -> Option<i64> {
        if yes(e, Predicate::zero) {
            Some(0)
        } else if yes(e, Predicate::extended_positive) {
            Some(1)
        } else if yes(e, Predicate::extended_negative) {
            Some(-1)
        } else {
            None
        }
    };
    if !d.has(t) {
        return Ok(if yes(d, Predicate::zero) { Some(0) } else { None });
    }
    let d: Basic = steps_fixed(d, t)?;
    if !d.has(t) {
        return Ok(known(&d));
    }
    let s: Basic = positive_dummy("s");
    let below: Basic = below_one(&d, t, &s)?;
    if let Some(side) = known(&d).or_else(|| known(&below)) {
        return Ok(Some(side));
    }
    if let Some(quick) = derivative_side(&d, t, 2)? {
        return Ok(Some(quick));
    }
    let parts: bool = d.preorder().iter().any(|n| {
        matches!(
            n.head(),
            Head::Function(F::Abs | F::Arg | F::Atan2 | F::Im | F::Re | F::Sign | F::Ceiling | F::Floor | F::Frac)
        )
    });
    if SIDE_DEPTH.with(|depth| depth.get()) < 2 && !parts {
        let u: Basic = positive_dummy("u");
        let found: PolyResult<Basic> = {
            let _depth: SideDepth = SideDepth::deeper();
            subs(&d, t, &pow(&u, &Basic::negative_one())?)
                .and_then(|far| super::limits::rewrite_tractable_at(&far, Some(&u), false))
                .and_then(|far| super::limits::gsign(&far, &u))
        };
        match found {
            Ok(v) if is_number(&v, 1) => return Ok(Some(1)),
            Ok(v) if is_number(&v, -1) => return Ok(Some(-1)),
            Ok(_) | Err(PolyError::ZeroDivision(_)) => {}
            Err(err) if super::series::caught(&err, true, true, true, true) => {}
            Err(err) => return Err(err),
        }
    }
    derivative_side(&d, t, 5)
}

/// The sign of `d` next to `t = 0+` from its first derivative which does not
/// vanish there (`0` when one is identically 0: `d` is constant); `None` when
/// the first `most` give none (`_derivative_side`).
fn derivative_side(d: &Basic, t: &Basic, most: i64) -> PolyResult<Option<i64>> {
    let direction: Basic = match super::series::dir_among(d, t, &Basic::one(), most) {
        Ok(found) => found,
        Err(err) if super::series::caught(&err, true, true, true, true) => return Ok(None),
        Err(err) => return Err(err),
    };
    Ok(if is_number(&direction, 0) {
        Some(0)
    } else if yes(&direction, Predicate::extended_positive) {
        Some(1)
    } else if yes(&direction, Predicate::extended_negative) {
        Some(-1)
    } else {
        None
    })
}

/// [`moving_side`] of `e`, which goes to 0 as `x` does, at `x = cdir*t`, `t >
/// 0` (no direction is the positive one); `None` when `e` is not real there or
/// its side is not known. (The lines common to `Sign._eval_as_leading_term` and
/// the rules of `sign` and `frac`.)
pub(crate) fn side_along(e: &Basic, x: &Basic, cdir: &Basic) -> PolyResult<Option<i64>> {
    let t: Basic = positive_dummy("t");
    let step: Basic = if is_number(cdir, 0) { Basic::one() } else { cdir.clone() };
    let moving: Basic = subs(e, x, &mul(&step, &t)?)?;
    if !yes(&moving, Predicate::extended_real) {
        return Ok(None);
    }
    moving_side(&moving, &t)
}

/// The limit of `floor(arg)` (`ceiling` with `up`) at `x = 0` from the side
/// `cdir` (real), `arg` tending to the finite `arg0`: each of the real and the
/// imaginary parts of `arg` which comes from below and may be an integer has
/// `ceiling(p0) - 1` (`floor` of the part from above, or constant, `floor(p0)`;
/// for `ceiling`, `floor(p0) + 1` from above and `ceiling(p0)` otherwise), where
/// `floor(a + b*I) = floor(a) + floor(b)*I`. `f_value` is the function at
/// `arg0`, which is the limit when no part needs another value; `None` when a
/// side is not known.
///
/// Not SymPy's, which compares `arg0` with its floor (an integer only when it is
/// a number) and takes `arg.dir` as a real sign: `floor(x)` at a symbolic `a` was
/// `a` and at a real `r` from the left `floor(r)` (`ceiling(r) - 1`),
/// `floor(log(x))` at -1 was `3*I` (`-1 + 3*I`) (sympy/sympy#32055 LF7, LF15)
/// (`rounded_one_sided`).
pub(crate) fn rounded_one_sided(
    f_value: &Basic,
    arg: &Basic,
    arg0: &Basic,
    x: &Basic,
    cdir: &Basic,
    up: bool,
) -> PolyResult<Option<Basic>> {
    use crate::functions::elementary::complexes::real_imag_parts;
    use crate::functions::elementary::integers::{ceiling, floor};
    let mut t: Basic = positive_dummy("t");
    let step: Basic = if is_number(cdir, 0) { Basic::one() } else { cdir.clone() };
    if !yes(&step, Predicate::extended_real) {
        return Ok(None);
    }
    let mut d: Basic = subs(&sub(arg, arg0)?, x, &mul(&step, &t)?)?;
    if !yes(&d, Predicate::extended_real) {
        // (in t = s/(1 + s) < 1 the parts of log(t - 1) are log(1 - t) and pi, not log(Abs(t - 1)) and arg(t - 1))
        let s: Basic = positive_dummy("s");
        d = below_one(&d, &t, &s)?;
        t = s;
    }
    let parts: Vec<(Basic, Basic, Basic)> = if yes(&d, Predicate::extended_real) {
        vec![(d, arg0.clone(), Basic::one())]
    } else {
        let (real, imaginary) = real_imag_parts(&d)?;
        vec![(real, re(arg0)?, Basic::one()), (imaginary, im(arg0)?, i())]
    };
    let mut pieces: Vec<Basic> = Vec::new();
    let mut changed: bool = false;
    for (moving, p0, unit) in &parts {
        let side: i64 = if is(p0, Predicate::integer) == Some(false) {
            0
        } else {
            match moving_side(moving, &t)? {
                Some(side) => side,
                None => return Ok(None),
            }
        };
        let value: Basic = match (up, side) {
            (true, 1) => add(&floor(p0)?, &Basic::one())?,
            (true, _) => ceiling(p0)?,
            (false, -1) => sub(&ceiling(p0)?, &Basic::one())?,
            (false, _) => floor(p0)?,
        };
        changed = changed || side == if up { 1 } else { -1 };
        pieces.push(mul(unit, &value)?);
    }
    Ok(Some(if changed {
        crate::core::add::add(&pieces)?
    } else {
        f_value.clone()
    }))
}

/// `1` for a vanishing `arg` which comes from the upper half plane or along
/// the positive axis, `-1` from the lower one or along the negative axis: the
/// two sides of a cut along the real axis through 0, with the values on it
/// (`asec(z) = asech(z)*I` on the first) (`_upper_half`).
fn upper_half(arg: &Basic, x: &Basic, cdir: &Basic) -> PolyResult<Option<i64>> {
    let side: Option<i64> = approach_side(arg, x, cdir, im)?;
    if side == Some(0) {
        return approach_side(arg, x, cdir, re);
    }
    Ok(side)
}

/// `1` for a vanishing `arg` which comes from the right half plane or along
/// the negative imaginary axis, `-1` for the others: the two sides of a cut
/// along the imaginary axis through 0, with the values on it (`acsch(z) =
/// log(2/z) + ...` on the first) (`_right_half`).
fn right_half(arg: &Basic, x: &Basic, cdir: &Basic) -> PolyResult<Option<i64>> {
    let side: Option<i64> = approach_side(arg, x, cdir, re)?;
    if side != Some(0) {
        return Ok(side);
    }
    Ok(approach_side(arg, x, cdir, im)?.map(|along| -along))
}

/// The node of `f`, not evaluated.
fn unevaluated(f: F, arg: &Basic) -> Basic {
    Basic::new(Head::Function(f), vec![arg.clone()])
}

/// The series of `-I*asin(arg)` (`_by_asin`).
fn by_asin(arg: &Basic, x: &Basic, n: i64, logx: Option<&Basic>, cdir: &Basic) -> R {
    let value: Basic = nseries_of(&unevaluated(F::Asin, arg), F::Asin, x, n, logx, cdir)?;
    expand(&mul(&neg(&i())?, &value)?)
}

/// `asec(z) = acos(1/z)` near 0 from the expansion `value` of `asech(z) =
/// acosh(1/z)`: `I*asech(z)` in the upper half plane and on the positive axis,
/// `-I*asech(z)` on the other `side` (SymPy has the first everywhere)
/// (`_asec_by_asech`).
fn asec_by_asech(side: i64, value: &Basic) -> R {
    expand(&mul(&mul(&int(side), &i())?, value)?)
}

/// The series of the expanded `node` when it is another node. The generic
/// expansion goes on with it by itself and finds the values on the side `cdir`
/// of the cut; the callers corrected them once more (SymPy: `atanh(2*(1 +
/// I*x)**2)` had `5*I*pi/2` for `I*pi/2`) (`_expanded_series`).
fn expanded_series(node: &Basic, x: &Basic, n: i64, logx: Option<&Basic>, cdir: &Basic) -> PolyResult<Option<Basic>> {
    let expanded: Basic = expand(node)?;
    if expanded == *node {
        return Ok(None);
    }
    Ok(Some(nseries(&expanded, x, n, logx, cdir)?))
}

/// `sqrt(u)/sqrt(f)` (`1` or `-1`) near `x = 0` for the leading term `f` of
/// `u`: `sqrt(-x**2 - I*x**3)` is `-I*x + ...` where `sqrt(-x**2)` is `I*x`,
/// the root has its cut there (`_root_sign`).
fn root_sign(u: &Basic, f: &Basic, x: &Basic, cdir: &Basic) -> PolyResult<i64> {
    let t: Basic = crate::core::symbol::Dummy::new("t", &[(Predicate::positive, true)]).0;
    let step: Basic = if is_number(cdir, 0) { Basic::one() } else { cdir.clone() };
    if !yes(&subs(f, x, &mul(&step, &t)?)?, Predicate::negative) {
        return Ok(1);
    }
    Ok(if approach_side(u, x, cdir, im)? == Some(-1) {
        -1
    } else {
        1
    })
}

/// The leading term of `sqrt(u)` from the direction `cdir` (`_signed_root`).
fn signed_root(u: &Basic, x: &Basic, cdir: &Basic) -> R {
    let f: Basic = lt(u, x)?;
    mul(&int(root_sign(u, &f, x, cdir)?), &sqrt(&f)?)
}

fn log_lt(node: &Basic, x: &Basic, logx: Option<&Basic>, cdir: &Basic, expanded: bool) -> R {
    let l: Basic = eval_as_leading_term(&rewrite_log(node)?, x, logx, cdir)?;
    if expanded {
        expand(&l)
    } else {
        Ok(l)
    }
}
fn log_ns(node: &Basic, x: &Basic, n: i64, logx: Option<&Basic>, cdir: &Basic) -> R {
    eval_nseries(&rewrite_log(node)?, x, n, logx, cdir)
}
fn generic_ns(node: &Basic, x: &Basic, n: i64, logx: Option<&Basic>) -> R {
    application_nseries(node, x, n, logx, &Basic::zero(), Some(true))
}
fn x0_of(arg: &Basic, x: &Basic, cdir: &Basic) -> R {
    crate::core::series::value_at_zero(arg, x, cdir)
}

/// Whether the class is one of this module's.
pub fn is_inverse(f: F) -> bool {
    matches!(
        f,
        F::Asin
            | F::Acos
            | F::Atan
            | F::Acot
            | F::Asec
            | F::Acsc
            | F::Asinh
            | F::Acosh
            | F::Atanh
            | F::Acoth
            | F::Asech
            | F::Acsch
    )
}

/// `R` and `F` of the Taylor terms of asec, acsc, asech, acsch.
fn half_rf_term(n: i64) -> PolyResult<(Basic, Basic)> {
    let k: i64 = n / 2;
    let r: Basic = mul(&rf_half(k)?, &int(n))?;
    let fk: Basic = factorial(k)?;
    let fkv: crate::numbers::Int = crate::numbers::numer(fk.as_rational().expect("an integer factorial"));
    let n_ = crate::numbers::Int::from(n);
    let two = crate::numbers::Int::from(2u8);
    let value = ((fkv * n_.clone()) / two.clone() * n_) / two;
    Ok((r, Basic::integer(value)))
}

/// The `n`-th Taylor term (the `taylor_term` of the classes).
pub fn taylor_term(f: F, n: i64, x: &Basic) -> R {
    let odd_zero = n < 0 || n % 2 == 0;
    let even_zero = n < 0 || n % 2 == 1;
    let xn = || pow(x, &int(n));
    match f {
        F::Asin | F::Acos => {
            if f == F::Acos && n == 0 {
                return half_pi();
            }
            if odd_zero {
                return Ok(Basic::zero());
            }
            let k: i64 = (n - 1) / 2;
            let t: Basic = div(&mul(&rf_half(k)?, &xn()?)?, &mul(&factorial(k)?, &int(n))?)?;
            if f == F::Acos {
                mul(&Basic::negative_one(), &t)
            } else {
                Ok(t)
            }
        }
        F::Atan => {
            if odd_zero {
                return Ok(Basic::zero());
            }
            let s: i64 = if ((n - 1) / 2) % 2 == 0 { 1 } else { -1 };
            div(&mul(&int(s), &xn()?)?, &int(n))
        }
        F::Acot => {
            if n == 0 {
                return half_pi();
            }
            if odd_zero {
                return Ok(Basic::zero());
            }
            let s: i64 = if ((n + 1) / 2) % 2 == 0 { 1 } else { -1 };
            div(&mul(&int(s), &xn()?)?, &int(n))
        }
        F::Asec => {
            if n == 0 {
                return mul(&i(), &log(&div(&int(2), x)?)?);
            }
            if even_zero {
                return Ok(Basic::zero());
            }
            let (r, fc) = half_rf_term(n)?;
            div(&mul(&div(&mul(&neg(&i())?, &r)?, &fc)?, &xn()?)?, &int(4))
        }
        F::Acsc => {
            if n == 0 {
                return add(&sub(&half_pi()?, &mul(&i(), &log(&int(2))?)?)?, &mul(&i(), &log(x)?)?);
            }
            if even_zero {
                return Ok(Basic::zero());
            }
            let (r, fc) = half_rf_term(n)?;
            div(&mul(&div(&mul(&i(), &r)?, &fc)?, &xn()?)?, &int(4))
        }
        F::Asinh => {
            if odd_zero {
                return Ok(Basic::zero());
            }
            let k: i64 = (n - 1) / 2;
            let s: i64 = if k % 2 == 0 { 1 } else { -1 };
            div(
                &mul(&div(&mul(&int(s), &rf_half(k)?)?, &factorial(k)?)?, &xn()?)?,
                &int(n),
            )
        }
        F::Acosh => {
            if n == 0 {
                return mul(&i(), &half_pi()?);
            }
            if odd_zero {
                return Ok(Basic::zero());
            }
            let k: i64 = (n - 1) / 2;
            div(
                &mul(&mul(&div(&neg(&rf_half(k)?)?, &factorial(k)?)?, &i())?, &xn()?)?,
                &int(n),
            )
        }
        F::Atanh | F::Acoth => {
            if f == F::Acoth && n == 0 {
                return mul(&neg(&i())?, &half_pi()?);
            }
            if odd_zero {
                return Ok(Basic::zero());
            }
            div(&xn()?, &int(n))
        }
        F::Asech | F::Acsch => {
            if n == 0 {
                return log(&div(&int(2), x)?);
            }
            if even_zero {
                return Ok(Basic::zero());
            }
            let (r, fc) = half_rf_term(n)?;
            let s: i64 = if f == F::Asech || (n / 2 + 1) % 2 == 1 { -1 } else { 1 };
            div(&mul(&div(&mul(&int(s), &r)?, &fc)?, &xn()?)?, &int(4))
        }
        _ => unreachable!("not an inverse function"),
    }
}

/// The series at a branch point (`branch_point_nseries`): `at(t)` the
/// argument in `t`, `arg1` the vanishing quantity, `not_meromorphic` the
/// value when it has no Laurent series (`None`: not checked).
fn branch_point_nseries(
    f: F,
    x: &Basic,
    n: i64,
    logx: Option<&Basic>,
    cdir: &Basic,
    at: &dyn Fn(&Basic) -> R,
    arg1: &Basic,
    not_meromorphic: Option<Basic>,
) -> R {
    let t: Basic = crate::core::symbol::Dummy::new("t", &[(Predicate::positive, true)]).0;
    let fl: Basic = lt(arg1, x)?;
    let mut terms: i64 = 2 * n;
    if matches!(f, F::Asin | F::Acos) {
        // t = sqrt(arg1) is of order x**(m/2): the series in t to t**(2*n/m) (not SymPy's, which goes to
        // t**(2*n), enough for m >= 1 only: asin(1 - x**(1/3)).series(x, 0, 3) stopped at x**(5/6))
        let m: Basic = crate::solvers::solvers::as_coeff_exponent(&fl, x)?.1;
        if matches!(m.head(), Head::Rational { .. })
            && yes(&m, Predicate::positive)
            && yes(&sub(&m, &Basic::one())?, Predicate::negative)
        {
            terms = crate::core::series::ceiling_int(&div(&int(2 * n), &m)?)?;
        }
    }
    let ser: Basic = nseries(&rewrite_log(&rebuilt(f, &at(&t)?)?)?, &t, terms, None, &Basic::zero())?;
    let g: Basic = div(&sub(arg1, &fl)?, &fl)?;
    if let Some(value) = not_meromorphic {
        if crate::core::meromorphic::is_meromorphic(&g, x, &Basic::zero())? != Some(true) {
            return if n == 0 {
                order(&Basic::one(), &[])
            } else {
                add(&value, &order(&sqrt(x)?, &[])?)
            };
        }
    }
    let res1: Basic = eval_nseries(&sqrt(&add(&Basic::one(), &g)?)?, x, n, logx, &Basic::zero())?;
    let sign: Basic = int(root_sign(arg1, &fl, x, cdir)?);
    let res: Basic = if matches!(f, F::Asin | F::Acos) {
        expand(&crate::core::mul::mul(&[remove_o(&res1)?, sign, sqrt(&fl)?])?)?
    } else {
        expand(&mul(&mul(&remove_o(&res1)?, &sign)?, &sqrt(&fl)?)?)?
    };
    let body: Basic = crate::simplify::powsimp::powsimp_default(&expand(&subs(&remove_o(&ser)?, &t, &res)?)?)?;
    add(&body, &order_at_zero(&pow(x, &int(n))?, x)?)
}

/// Whether the argument `arg` tends to infinity at `x = 0`: its value `arg0`
/// there is an infinity (`zoo` for `1/x`, `I/x`, `log(x)`), or `nan` (`1/x**2 +
/// 1/x`) for a leading term which is a negative power of `x`
/// (`_tends_to_infinity`).
fn tends_to_infinity(arg: &Basic, x: &Basic, arg0: &Basic) -> PolyResult<bool> {
    if matches!(
        arg0.head(),
        Head::ComplexInfinity | Head::Infinity | Head::NegativeInfinity
    ) || yes(arg0, Predicate::infinite)
    {
        return Ok(true);
    }
    if !matches!(arg0.head(), Head::NaN) {
        return Ok(false);
    }
    match lt(arg, x).and_then(|leading| crate::solvers::solvers::as_coeff_exponent(&leading, x)) {
        Ok((c, p)) => Ok(!c.has(x) && yes(&p, Predicate::negative)),
        Err(err) if super::series::caught(&err, true, true, true, true) => Ok(false),
        Err(err) => Err(err),
    }
}

/// The series of the inverse functions of an argument which tends to infinity.
/// Those of `asin`, `acos`, `asinh`, `acosh` and `atanh` from the logarithmic
/// form (`acosh(z) = log(z + sqrt(z + 1)*sqrt(z - 1))`, `asin(z) = -I*log(I*z +
/// sqrt(1 - z**2))`, ...), which is the principal value for every `z` and on the
/// cuts the value the functions take there (`asin(1/x)` is `pi/2 - I*log(2/x) +
/// ...` for `x > 0`, as `asin(2)` is `pi/2 - I*acosh(2)`); the others are those
/// of `1/z` (`asec(z) = acos(1/z)`), regular where `1/z` goes to 0. The classes
/// raised PoleError ("Asymptotic expansion of Acosh around [oo] is not
/// implemented"; SymPy 1.14 too): `acosh(x).series(x, oo)` is `log(2*x) -
/// 1/(4*x**2) + ...` (DLMF §4.38(i)); the logarithmic forms are DLMF §4.37(iv)
/// (`_at_infinity_by_log`).
fn at_infinity(node: &Basic, f: F, x: &Basic, n: i64, logx: Option<&Basic>, cdir: &Basic) -> R {
    let reciprocal: F = match f {
        F::Asec => F::Acos,
        F::Acsc => F::Asin,
        F::Acoth => F::Atanh,
        F::Asech => F::Acosh,
        F::Acsch => F::Asinh,
        _ => return log_ns(node, x, n, logx, cdir),
    };
    let inverse: Basic = pow(&node.args()[0], &Basic::negative_one())?;
    nseries_of(&unevaluated(reciprocal, &inverse), reciprocal, x, n, logx, cdir)
}

/// The series of the functions (`_eval_nseries`).
pub fn nseries_of(node: &Basic, f: F, x: &Basic, n: i64, logx: Option<&Basic>, cdir: &Basic) -> R {
    let arg: Basic = node.args()[0].clone();
    let arg0: Basic = subs(&arg, x, &Basic::zero())?;
    let zoo = |e: &Basic| matches!(e.head(), Head::ComplexInfinity);
    if !matches!(f, F::Atan | F::Acot) && tends_to_infinity(&arg, x, &arg0)? {
        return at_infinity(node, f, x, n, logx, cdir);
    }
    match f {
        F::Asin | F::Acos => {
            let is_acos: bool = f == F::Acos;
            for point in [1i64, -1] {
                if !is_number(&arg0, point) {
                    continue;
                }
                let at = |t: &Basic| add(&int(point), &mul(&int(-point), &pow(t, &int(2))?)?);
                let arg1: Basic = add(&Basic::one(), &mul(&int(-point), &arg)?)?;
                let value: Basic = if is_acos {
                    if point == 1 {
                        Basic::zero()
                    } else {
                        pi()
                    }
                } else {
                    mul(&int(point), &half_pi()?)?
                };
                return branch_point_nseries(f, x, n, logx, cdir, &at, &arg1, Some(value));
            }
            if let Some(again) = expanded_series(node, x, n, logx, cdir)? {
                return Ok(again);
            }
            let res: Basic = generic_ns(node, x, n, logx)?;
            if zoo(&arg0) {
                return Ok(res);
            }
            if yes(
                &add(&Basic::one(), &mul(&Basic::negative_one(), &pow(&arg0, &int(2))?)?)?,
                Predicate::negative,
            ) {
                let side: Option<i64> = approach_side(&arg, x, cdir, im)?;
                if side == Some(-1) {
                    if yes(&arg0, Predicate::negative) {
                        return if is_acos {
                            add(&mul(&int(2), &pi())?, &mul(&Basic::negative_one(), &res)?)
                        } else {
                            add(
                                &mul(&Basic::negative_one(), &pi())?,
                                &mul(&Basic::negative_one(), &res)?,
                            )
                        };
                    }
                } else if side == Some(1) {
                    if yes(&arg0, Predicate::positive) {
                        return if is_acos {
                            mul(&Basic::negative_one(), &res)
                        } else {
                            add(&pi(), &mul(&Basic::negative_one(), &res)?)
                        };
                    }
                } else {
                    return log_ns(node, x, n, logx, cdir);
                }
            }
            Ok(res)
        }
        F::Atan | F::Acot => {
            if arg0 == i() || arg0 == neg(&i())? {
                return log_ns(node, x, n, logx, cdir);
            }
            if let Some(again) = expanded_series(node, x, n, logx, cdir)? {
                return Ok(again);
            }
            let res: Basic = generic_ns(node, x, n, logx)?;
            if f == F::Atan {
                if zoo(&arg0) {
                    if super::series::less(&Basic::zero(), &re(&ndir(&arg, x, cdir)?)?)? {
                        return add(&res, &mul(&Basic::negative_one(), &pi())?);
                    }
                    return Ok(res);
                }
                if matches!(arg0.head(), Head::NaN)
                    && matches!(
                        super::series::limit_lite(&arg, x, &Basic::zero())?.head(),
                        Head::NegativeInfinity
                    )
                {
                    // an argument of several poles (1/x - 1/x**2, nan at 0) going to -oo: the asymptotic series is
                    // pi/2 - atan(1/arg) whatever the sign, and atan(1/x - 1/x**2) came out as pi/2 + x**2 + ... for
                    // -pi/2 + x**2 + ... (sympy/sympy#32055 LS11)
                    return add(&res, &mul(&Basic::negative_one(), &pi())?);
                }
                if yes(&add(&Basic::one(), &pow(&arg0, &int(2))?)?, Predicate::negative) {
                    let side: Option<i64> = approach_side(&arg, x, cdir, re)?;
                    if side == Some(-1) {
                        if yes(&im(&arg0)?, Predicate::positive) {
                            return add(&res, &mul(&Basic::negative_one(), &pi())?);
                        }
                    } else if side == Some(1) {
                        if yes(&im(&arg0)?, Predicate::negative) {
                            return add(&res, &pi());
                        }
                    } else {
                        return log_ns(node, x, n, logx, cdir);
                    }
                }
                return Ok(res);
            }
            if zoo(&arg0) {
                return Ok(res);
            }
            if yes(&arg0, Predicate::zero) {
                if right_half(&arg, x, cdir)? == Some(-1) {
                    return add(&res, &mul(&Basic::negative_one(), &pi())?);
                }
                return Ok(res);
            }
            if yes(&arg0, Predicate::imaginary) && yes(&add(&Basic::one(), &pow(&arg0, &int(2))?)?, Predicate::positive)
            {
                let side: Option<i64> = approach_side(&arg, x, cdir, re)?;
                if side == Some(1) {
                    if yes(&im(&arg0)?, Predicate::positive) {
                        return add(&res, &pi());
                    }
                } else if side == Some(-1) {
                    if yes(&im(&arg0)?, Predicate::negative) {
                        return add(&res, &mul(&Basic::negative_one(), &pi())?);
                    }
                } else {
                    return log_ns(node, x, n, logx, cdir);
                }
            }
            Ok(res)
        }
        F::Asec | F::Acsc => {
            if is_number(&arg0, 1) {
                let at = |t: &Basic| add(&Basic::one(), &pow(t, &int(2))?);
                return branch_point_nseries(f, x, n, logx, cdir, &at, &sub(&arg, &Basic::one())?, None);
            }
            if is_number(&arg0, -1) {
                let at = |t: &Basic| sub(&Basic::negative_one(), &pow(t, &int(2))?);
                return branch_point_nseries(f, x, n, logx, cdir, &at, &sub(&Basic::negative_one(), &arg)?, None);
            }
            if yes(&arg0, Predicate::zero) {
                if let Some(zero_side) = upper_half(&arg, x, cdir)? {
                    let value: Basic = nseries_of(&unevaluated(F::Asech, &arg), F::Asech, x, n, logx, cdir)?;
                    let found: Basic = asec_by_asech(zero_side, &value)?;
                    return if f == F::Asec {
                        Ok(found)
                    } else {
                        sub(&half_pi()?, &found)
                    };
                }
            }
            if let Some(again) = expanded_series(node, x, n, logx, cdir)? {
                return Ok(again);
            }
            let res: Basic = generic_ns(node, x, n, logx)?;
            if zoo(&arg0) {
                return Ok(res);
            }
            if yes(&arg0, Predicate::real) && yes(&sub(&Basic::one(), &pow(&arg0, &int(2))?)?, Predicate::positive) {
                let side: Option<i64> = approach_side(&arg, x, cdir, im)?;
                if side == Some(-1) {
                    if yes(&arg0, Predicate::positive) {
                        return if f == F::Asec { neg(&res) } else { sub(&pi(), &res) };
                    }
                } else if side == Some(1) {
                    if yes(&arg0, Predicate::negative) {
                        return if f == F::Asec {
                            sub(&mul(&int(2), &pi())?, &res)
                        } else {
                            sub(&neg(&pi())?, &res)
                        };
                    }
                } else {
                    return log_ns(node, x, n, logx, cdir);
                }
            }
            Ok(res)
        }
        F::Asinh => {
            if arg0 == i() || arg0 == neg(&i())? {
                // asinh(z) = -I*asin(I*z), whose square roots at the branch points keep the side of the cut
                return by_asin(&mul(&i(), &arg)?, x, n, logx, cdir);
            }
            if let Some(again) = expanded_series(node, x, n, logx, cdir)? {
                return Ok(again);
            }
            let res: Basic = generic_ns(node, x, n, logx)?;
            if zoo(&arg0) {
                return Ok(res);
            }
            if yes(&add(&Basic::one(), &pow(&arg0, &int(2))?)?, Predicate::negative) {
                let side: Option<i64> = approach_side(&arg, x, cdir, re)?;
                let ipi: Basic = mul(&i(), &pi())?;
                if side == Some(1) {
                    if yes(&im(&arg0)?, Predicate::negative) {
                        return sub(&neg(&res)?, &ipi);
                    }
                } else if side == Some(-1) {
                    if yes(&im(&arg0)?, Predicate::positive) {
                        return add(&neg(&res)?, &ipi);
                    }
                } else {
                    return log_ns(node, x, n, logx, cdir);
                }
            }
            Ok(res)
        }
        F::Acosh | F::Atanh | F::Acoth => {
            if f == F::Acosh && is_number(&arg0, -1) {
                // acosh(z) = I*acos(z) above the real axis and on it to the left of 1, -I*acos(z) below
                if let Some(side) = approach_side(&arg, x, cdir, im)? {
                    let value: Basic = nseries_of(&unevaluated(F::Acos, &arg), F::Acos, x, n, logx, cdir)?;
                    return expand(&mul(&mul(&int(if side == -1 { -1 } else { 1 }), &i())?, &value)?);
                }
            }
            if arg0 == Basic::one() || arg0 == Basic::negative_one() {
                return log_ns(node, x, n, logx, cdir);
            }
            if let Some(again) = expanded_series(node, x, n, logx, cdir)? {
                return Ok(again);
            }
            let res: Basic = generic_ns(node, x, n, logx)?;
            if zoo(&arg0) {
                return Ok(res);
            }
            let ipi: Basic = mul(&i(), &pi())?;
            match f {
                F::Acosh => {
                    if yes(&sub(&arg0, &Basic::one())?, Predicate::negative) {
                        let side: Option<i64> = approach_side(&arg, x, cdir, im)?;
                        if side == Some(-1) {
                            if yes(&add(&arg0, &Basic::one())?, Predicate::negative) {
                                return sub(&res, &mul(&mul(&int(2), &i())?, &pi())?);
                            }
                            return neg(&res);
                        } else if side != Some(1) {
                            return log_ns(node, x, n, logx, cdir);
                        }
                    }
                }
                F::Atanh => {
                    if yes(&sub(&Basic::one(), &pow(&arg0, &int(2))?)?, Predicate::negative) {
                        let side: Option<i64> = approach_side(&arg, x, cdir, im)?;
                        if side == Some(-1) {
                            if yes(&arg0, Predicate::negative) {
                                return sub(&res, &ipi);
                            }
                        } else if side == Some(1) {
                            if yes(&arg0, Predicate::positive) {
                                return add(&res, &ipi);
                            }
                        } else {
                            return log_ns(node, x, n, logx, cdir);
                        }
                    }
                }
                _ => {
                    if yes(&arg0, Predicate::zero) {
                        // the Taylor series has the value -I*pi/2 of the upper half plane (SymPy has it on both
                        // sides)
                        return if upper_half(&arg, x, cdir)? == Some(1) {
                            Ok(res)
                        } else {
                            add(&res, &ipi)
                        };
                    }
                    if yes(&arg0, Predicate::real)
                        && yes(&sub(&Basic::one(), &pow(&arg0, &int(2))?)?, Predicate::positive)
                    {
                        let side: Option<i64> = approach_side(&arg, x, cdir, im)?;
                        if side == Some(-1) {
                            if yes(&arg0, Predicate::positive) {
                                return add(&res, &ipi);
                            }
                        } else if side == Some(1) {
                            if yes(&arg0, Predicate::negative) {
                                return sub(&res, &ipi);
                            }
                        } else {
                            return log_ns(node, x, n, logx, cdir);
                        }
                    }
                }
            }
            Ok(res)
        }
        F::Asech => {
            if is_number(&arg0, 1) {
                let at = |t: &Basic| sub(&Basic::one(), &pow(t, &int(2))?);
                return branch_point_nseries(
                    f,
                    x,
                    n,
                    logx,
                    cdir,
                    &at,
                    &sub(&Basic::one(), &arg)?,
                    Some(Basic::zero()),
                );
            }
            if is_number(&arg0, -1) {
                // asech(z) = acosh(1/z) = -I*asec(z) above the real axis, I*asec(z) below it and on it (SymPy
                // expands along the cut, for t > 0, and has that value on both sides)
                let Some(side) = approach_side(&arg, x, cdir, im)? else {
                    return log_ns(node, x, n, logx, cdir);
                };
                let value: Basic = nseries_of(&unevaluated(F::Asec, &arg), F::Asec, x, n, logx, cdir)?;
                return expand(&mul(&mul(&int(if side == 1 { -1 } else { 1 }), &i())?, &value)?);
            }
            if let Some(again) = expanded_series(node, x, n, logx, cdir)? {
                return Ok(again);
            }
            let res: Basic = generic_ns(node, x, n, logx)?;
            if zoo(&arg0) {
                return Ok(res);
            }
            if yes(&arg0, Predicate::negative) || yes(&sub(&Basic::one(), &arg0)?, Predicate::negative) {
                let side: Option<i64> = approach_side(&arg, x, cdir, im)?;
                if side == Some(1) {
                    if yes(&arg0, Predicate::positive) || yes(&add(&arg0, &Basic::one())?, Predicate::negative) {
                        return neg(&res);
                    }
                    return sub(&res, &mul(&mul(&int(2), &i())?, &pi())?);
                } else if side != Some(-1) {
                    return log_ns(node, x, n, logx, cdir);
                }
            }
            Ok(res)
        }
        F::Acsch => {
            if arg0 == i() || arg0 == neg(&i())? {
                // acsch(z) = asinh(1/z) = -I*asin(I/z) (SymPy expands to the right of the cut and has that
                // series on both sides: acsch(I*exp(-x)) had the wrong sign of the square roots)
                return by_asin(&div(&i(), &arg)?, x, n, logx, cdir);
            }
            if yes(&arg0, Predicate::zero) && right_half(&arg, x, cdir)? == Some(-1) {
                return neg(&nseries_of(
                    &unevaluated(F::Acsch, &neg(&arg)?),
                    F::Acsch,
                    x,
                    n,
                    logx,
                    cdir,
                )?);
            }
            if let Some(again) = expanded_series(node, x, n, logx, cdir)? {
                return Ok(again);
            }
            let res: Basic = generic_ns(node, x, n, logx)?;
            if zoo(&arg0) {
                return Ok(res);
            }
            if yes(&arg0, Predicate::imaginary) && yes(&add(&Basic::one(), &pow(&arg0, &int(2))?)?, Predicate::positive)
            {
                let side: Option<i64> = approach_side(&arg, x, cdir, re)?;
                let ipi: Basic = mul(&i(), &pi())?;
                if side == Some(1) {
                    if yes(&im(&arg0)?, Predicate::positive) {
                        return sub(&neg(&res)?, &ipi);
                    }
                } else if side == Some(-1) {
                    if yes(&im(&arg0)?, Predicate::negative) {
                        return add(&neg(&res)?, &ipi);
                    }
                } else {
                    return log_ns(node, x, n, logx, cdir);
                }
            }
            Ok(res)
        }
        _ => unreachable!("not an inverse function"),
    }
}

fn nan_leading_term(node: &Basic, f: F, x: &Basic) -> R {
    let e: Basic = rebuilt(f, &lt(&node.args()[0], x)?)?;
    Ok(if yes(&e, Predicate::finite) { e } else { node.clone() })
}

/// The leading terms (`_eval_as_leading_term`).
pub fn leading_term(node: &Basic, f: F, x: &Basic, logx: Option<&Basic>, cdir: &Basic) -> R {
    let arg: Basic = node.args()[0].clone();
    let x0: Basic = x0_of(&arg, x, cdir)?;
    let nan: bool = matches!(x0.head(), Head::NaN);
    let zoo: bool = matches!(x0.head(), Head::ComplexInfinity);
    let fx0 = || rebuilt(f, &x0);
    let one: Basic = Basic::one();
    let m1: Basic = Basic::negative_one();
    let in_ = |vals: &[Basic]| vals.contains(&x0);
    match f {
        F::Asin | F::Acos => {
            let is_acos: bool = f == F::Acos;
            if nan {
                return rebuilt(f, &lt(&arg, x)?);
            }
            if !is_acos && yes(&x0, Predicate::zero) {
                return lt(&arg, x);
            }
            if is_acos && is_number(&x0, 1) {
                return mul(&sqrt(&int(2))?, &signed_root(&add(&one, &mul(&m1, &arg)?)?, x, cdir)?);
            }
            let branch: Vec<Basic> = if is_acos {
                vec![m1.clone(), Basic::zoo()]
            } else {
                vec![m1.clone(), one.clone(), Basic::zoo()]
            };
            if in_(&branch) {
                return log_lt(node, x, logx, cdir, !is_acos);
            }
            if yes(&add(&one, &mul(&m1, &pow(&x0, &int(2))?)?)?, Predicate::negative) {
                let side: Option<i64> = approach_side(&arg, x, cdir, im)?;
                if side == Some(-1) {
                    if yes(&x0, Predicate::negative) {
                        return if is_acos {
                            add(&mul(&int(2), &pi())?, &mul(&m1, &fx0()?)?)
                        } else {
                            add(&mul(&m1, &pi())?, &mul(&m1, &fx0()?)?)
                        };
                    }
                } else if side == Some(1) {
                    if yes(&x0, Predicate::positive) {
                        return if is_acos {
                            mul(&m1, &fx0()?)
                        } else {
                            add(&pi(), &mul(&m1, &fx0()?)?)
                        };
                    }
                } else {
                    return log_lt(node, x, logx, cdir, true);
                }
            }
            fx0()
        }
        F::Atan => {
            if nan {
                return rebuilt(f, &lt(&arg, x)?);
            }
            if yes(&x0, Predicate::zero) {
                return lt(&arg, x);
            }
            // the branch points; an argument which is infinite with a factor
            // whose sign is not known (zoo/a for 1/(a*x), a real: atan(zoo/a)
            // was the limit of atan(1/(a*x)) at 0, and is SymPy's) goes the
            // way of zoo
            if in_(&[mul(&m1, &i())?, i(), Basic::zoo()]) || x0.has(&Basic::zoo()) {
                return log_lt(node, x, logx, cdir, true);
            }
            if yes(&add(&one, &pow(&x0, &int(2))?)?, Predicate::negative) {
                let side: Option<i64> = approach_side(&arg, x, cdir, re)?;
                if side == Some(-1) {
                    if yes(&im(&x0)?, Predicate::positive) {
                        return add(&fx0()?, &mul(&m1, &pi())?);
                    }
                } else if side == Some(1) {
                    if yes(&im(&x0)?, Predicate::negative) {
                        return add(&fx0()?, &pi());
                    }
                } else {
                    return log_lt(node, x, logx, cdir, true);
                }
            }
            fx0()
        }
        F::Acot => {
            if nan {
                return rebuilt(f, &lt(&arg, x)?);
            }
            if x0.has(&Basic::zoo()) {
                // an infinite argument, with a factor whose sign is not known too (zoo/a for 1/(a*x) at 0:
                // acot(zoo/a) was the limit of acot(1/(a*x)), and is 0 for every a != 0)
                return lt(&pow(&arg, &m1)?, x);
            }
            if in_(&[mul(&m1, &i())?, i(), Basic::zero()]) {
                return log_lt(node, x, logx, cdir, true);
            }
            if yes(&x0, Predicate::imaginary) && yes(&add(&one, &pow(&x0, &int(2))?)?, Predicate::positive) {
                let side: Option<i64> = approach_side(&arg, x, cdir, re)?;
                if side == Some(1) {
                    if yes(&im(&x0)?, Predicate::positive) {
                        return add(&fx0()?, &pi());
                    }
                } else if side == Some(-1) {
                    if yes(&im(&x0)?, Predicate::negative) {
                        return add(&fx0()?, &mul(&m1, &pi())?);
                    }
                } else {
                    return log_lt(node, x, logx, cdir, true);
                }
            }
            fx0()
        }
        F::Asec | F::Acsc => {
            if nan {
                return rebuilt(f, &lt(&arg, x)?);
            }
            // asec(z) near 0 by asech(z)
            let at_zero = || -> PolyResult<Option<Basic>> {
                if !yes(&x0, Predicate::zero) {
                    return Ok(None);
                }
                let Some(zero_side) = upper_half(&arg, x, cdir)? else {
                    return Ok(None);
                };
                let value: Basic = leading_term(&unevaluated(F::Asech, &arg), F::Asech, x, logx, cdir)?;
                Ok(Some(asec_by_asech(zero_side, &value)?))
            };
            if f == F::Asec {
                if is_number(&x0, 1) {
                    return mul(&sqrt(&int(2))?, &signed_root(&sub(&arg, &one)?, x, cdir)?);
                }
                if let Some(found) = at_zero()? {
                    return Ok(found);
                }
                if in_(&[m1.clone(), Basic::zero()]) {
                    return log_lt(node, x, logx, cdir, false);
                }
            } else {
                if let Some(found) = at_zero()? {
                    return sub(&half_pi()?, &found);
                }
                if in_(&[m1.clone(), one.clone(), Basic::zero()]) {
                    return log_lt(node, x, logx, cdir, true);
                }
                if zoo {
                    return lt(&div(&one, &arg)?, x);
                }
            }
            if yes(&x0, Predicate::real) && yes(&sub(&one, &pow(&x0, &int(2))?)?, Predicate::positive) {
                let side: Option<i64> = approach_side(&arg, x, cdir, im)?;
                if side == Some(-1) {
                    if yes(&x0, Predicate::positive) {
                        return if f == F::Asec {
                            neg(&fx0()?)
                        } else {
                            sub(&pi(), &fx0()?)
                        };
                    }
                } else if side == Some(1) {
                    if yes(&x0, Predicate::negative) {
                        return if f == F::Asec {
                            sub(&mul(&int(2), &pi())?, &fx0()?)
                        } else {
                            sub(&neg(&pi())?, &fx0()?)
                        };
                    }
                } else {
                    return log_lt(node, x, logx, cdir, true);
                }
            }
            fx0()
        }
        F::Asinh => {
            if yes(&x0, Predicate::zero) {
                return lt(&arg, x);
            }
            if nan {
                return nan_leading_term(node, f, x);
            }
            if in_(&[neg(&i())?, i(), Basic::zoo()]) {
                return log_lt(node, x, logx, cdir, false);
            }
            if yes(&add(&one, &pow(&x0, &int(2))?)?, Predicate::negative) {
                let side: Option<i64> = approach_side(&arg, x, cdir, re)?;
                let ipi: Basic = mul(&i(), &pi())?;
                if side == Some(1) {
                    if yes(&im(&x0)?, Predicate::negative) {
                        return sub(&neg(&fx0()?)?, &ipi);
                    }
                } else if side == Some(-1) {
                    if yes(&im(&x0)?, Predicate::positive) {
                        return add(&neg(&fx0()?)?, &ipi);
                    }
                } else {
                    return log_lt(node, x, logx, cdir, false);
                }
            }
            fx0()
        }
        F::Acosh => {
            if is_number(&x0, 1) {
                // acosh(1 + u) = sqrt(2*u) + ...
                return mul(&sqrt(&int(2))?, &signed_root(&add(&arg, &m1)?, x, cdir)?);
            }
            if is_number(&x0, -1) {
                // the ends of the cut (-oo, -1): I*pi from above and on it, -I*pi from below
                if let Some(side) = approach_side(&arg, x, cdir, im)? {
                    return if side == -1 {
                        mul(&neg(&i())?, &pi())
                    } else {
                        mul(&i(), &pi())
                    };
                }
            }
            if in_(&[m1.clone(), Basic::zero(), Basic::zoo()]) {
                return log_lt(node, x, logx, cdir, false);
            }
            if nan {
                return nan_leading_term(node, f, x);
            }
            if yes(&sub(&x0, &one)?, Predicate::negative) {
                let side: Option<i64> = approach_side(&arg, x, cdir, im)?;
                if side == Some(-1) {
                    if yes(&add(&x0, &one)?, Predicate::negative) {
                        return sub(&fx0()?, &mul(&mul(&int(2), &i())?, &pi())?);
                    }
                    return neg(&fx0()?);
                } else if side != Some(1) {
                    return log_lt(node, x, logx, cdir, false);
                }
            }
            fx0()
        }
        F::Atanh => {
            if yes(&x0, Predicate::zero) {
                return lt(&arg, x);
            }
            if nan {
                return nan_leading_term(node, f, x);
            }
            if in_(&[m1.clone(), one.clone(), Basic::zoo()]) {
                return log_lt(node, x, logx, cdir, false);
            }
            if yes(&sub(&one, &pow(&x0, &int(2))?)?, Predicate::negative) {
                let side: Option<i64> = approach_side(&arg, x, cdir, im)?;
                let ipi: Basic = mul(&i(), &pi())?;
                if side == Some(-1) {
                    if yes(&x0, Predicate::negative) {
                        return sub(&fx0()?, &ipi);
                    }
                } else if side == Some(1) {
                    if yes(&x0, Predicate::positive) {
                        return add(&fx0()?, &ipi);
                    }
                } else {
                    return log_lt(node, x, logx, cdir, false);
                }
            }
            fx0()
        }
        F::Acoth => {
            if zoo {
                return lt(&div(&one, &arg)?, x);
            }
            if nan {
                return nan_leading_term(node, f, x);
            }
            if in_(&[m1.clone(), one.clone(), Basic::zero()]) {
                return log_lt(node, x, logx, cdir, false);
            }
            if yes(&x0, Predicate::real) && yes(&sub(&one, &pow(&x0, &int(2))?)?, Predicate::positive) {
                let side: Option<i64> = approach_side(&arg, x, cdir, im)?;
                let ipi: Basic = mul(&i(), &pi())?;
                if side == Some(-1) {
                    if yes(&x0, Predicate::positive) {
                        return add(&fx0()?, &ipi);
                    }
                } else if side == Some(1) {
                    if yes(&x0, Predicate::negative) {
                        return sub(&fx0()?, &ipi);
                    }
                } else {
                    return log_lt(node, x, logx, cdir, false);
                }
            }
            fx0()
        }
        F::Asech => {
            if is_number(&x0, 1) {
                // asech(1 - u) = sqrt(2*u) + ...
                return mul(&sqrt(&int(2))?, &signed_root(&add(&one, &mul(&m1, &arg)?)?, x, cdir)?);
            }
            if yes(&x0, Predicate::zero) {
                return eval_as_leading_term(&log(&div(&int(2), &arg)?)?, x, logx, cdir);
            }
            if is_number(&x0, -1) {
                // the end of the cut: -I*pi from above, I*pi from below and on it
                if let Some(side) = approach_side(&arg, x, cdir, im)? {
                    return if side == 1 {
                        mul(&neg(&i())?, &pi())
                    } else {
                        mul(&i(), &pi())
                    };
                }
            }
            if in_(&[m1.clone(), Basic::zoo()]) {
                return log_lt(node, x, logx, cdir, false);
            }
            if nan {
                return nan_leading_term(node, f, x);
            }
            if yes(&x0, Predicate::negative) || yes(&sub(&one, &x0)?, Predicate::negative) {
                let side: Option<i64> = approach_side(&arg, x, cdir, im)?;
                if side == Some(1) {
                    if yes(&x0, Predicate::positive) || yes(&add(&x0, &one)?, Predicate::negative) {
                        return neg(&fx0()?);
                    }
                    return sub(&fx0()?, &mul(&mul(&int(2), &i())?, &pi())?);
                } else if side != Some(-1) {
                    return log_lt(node, x, logx, cdir, false);
                }
            }
            fx0()
        }
        F::Acsch => {
            if yes(&x0, Predicate::zero) {
                // acsch(z) = log(2/z) + ... to the right of its cut, the odd function to the left (SymPy has the
                // logarithm on both sides)
                if let Some(zero_side) = right_half(&arg, x, cdir)? {
                    let logarithm: Basic = log(&div(&int(2 * zero_side), &arg)?)?;
                    return mul(&int(zero_side), &eval_as_leading_term(&logarithm, x, logx, cdir)?);
                }
            }
            if in_(&[neg(&i())?, i(), Basic::zero()]) {
                return log_lt(node, x, logx, cdir, false);
            }
            if nan {
                return nan_leading_term(node, f, x);
            }
            if zoo {
                return lt(&div(&one, &arg)?, x);
            }
            if yes(&x0, Predicate::imaginary) && yes(&add(&one, &pow(&x0, &int(2))?)?, Predicate::positive) {
                let side: Option<i64> = approach_side(&arg, x, cdir, re)?;
                let ipi: Basic = mul(&i(), &pi())?;
                if side == Some(1) {
                    if yes(&im(&x0)?, Predicate::positive) {
                        return sub(&neg(&fx0()?)?, &ipi);
                    }
                } else if side == Some(-1) {
                    if yes(&im(&x0)?, Predicate::negative) {
                        return add(&neg(&fx0()?)?, &ipi);
                    }
                } else {
                    return log_lt(node, x, logx, cdir, false);
                }
            }
            fx0()
        }
        _ => unreachable!("not an inverse function"),
    }
}

#[cfg(test)]
mod tests {
    use super::moving_side;
    use crate::core::assumptions::Predicate;
    use crate::core::basic::Basic;
    use crate::core::parsing::parse;
    use crate::core::symbol::Symbol;

    /// The side of functions flat at the point, constant near it or with an
    /// infinite derivative there (sympy/sympy#32055 LG21, LF17).
    #[test]
    fn sides_of_flat_and_constant_functions() {
        let t: Basic = Symbol::new("t", &[(Predicate::positive, true)]).0;
        let plain: Basic = Symbol::new("t", &[]).0;
        for (text, side) in [
            ("exp(-1/t)", Some(1)),
            ("-exp(-1/t)", Some(-1)),
            ("floor(t + 1/2)", Some(0)),
            ("t**t - 1", Some(-1)),
            ("cos(t) - 1", Some(-1)),
            ("a*t", None),
        ] {
            let d: Basic = crate::core::subs::subs(&parse(text, true).unwrap(), &plain, &t).unwrap();
            assert_eq!(moving_side(&d, &t).unwrap(), side, "{}", text);
        }
    }
}
