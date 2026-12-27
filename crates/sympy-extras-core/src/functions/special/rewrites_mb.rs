//! Port of `sympy_extras/functions/special/_rewrites_mb.py`: the `rewrite`
//! rules of the Struve, Anger-Weber, Lommel, Kelvin, Whittaker and parabolic
//! cylinder functions (in terms of `hyper`, `meijerg` and of each other), and
//! their `expand_func` rule.
//!
//! Every form holds for every value of the argument on its principal branch (a
//! `polar_lift` in the argument of a G-function continues it where its power
//! of the argument leaves the principal sheet) and for every value of the
//! parameters where the function is defined, with `Piecewise` cases at the
//! isolated values where the generic form is not defined (a `hyper` with a
//! lower parameter at a pole, a G-function with an upper and a lower parameter
//! at a positive integer distance); a case where no other form is known keeps
//! the node itself. The formulas, their references and their numerical checks
//! are in the docstrings of the modules of the functions.

use crate::core::assumptions::Predicate;
use crate::core::basic::{Basic, Function};
use crate::core::expr::is_true;
use crate::core::logic::or_;
use crate::core::rewriting::Rule;
use crate::error::PolyResult;
use crate::integrals::expression::{ex, E};

use super::kelvin::{k_by_first, kelvin_hyper_form};
use super::lommel::{lommel_bessel_part, lommel_hyper_form, lommels1};
use super::mb_common::{g_function, integer_condition, nonpositive_integer_condition, with_cases, Lazy};
use super::parabolic_cylinder::{pcfd, pcfd_hyper_parts, pcfv_hyper_form};
use super::struve::{
    anger_weber_hyper_form, bessel_of, cos_of, gamma_of, pi, q, sin_of, sqrt_of, struve_hyper_form, struveh,
};
use super::whittaker::{exp_of, whittaker_m_hyper_form, whittaker_w_by_m};

type R = PolyResult<Basic>;
type O = PolyResult<Option<Basic>>;

/// `-1` as a polar number (`exp_polar(I*pi)`).
fn minus_one() -> E {
    ex((pi() * Basic::imaginary_unit())
        .get()
        .and_then(|a| crate::functions::elementary::polar::exp_polar(&a)))
}

/// `polar_lift(z)`, `z` itself when it is positive.
fn polar(z: &Basic) -> E {
    if is_true(z, Predicate::positive) {
        return ex(z);
    }
    ex(crate::functions::elementary::polar::polar_lift(z))
}

/// [`g_function`] of formulas.
fn g_of(an: Vec<E>, aother: Vec<E>, bm: Vec<E>, bother: Vec<E>, z: E) -> E {
    let list = |v: Vec<E>| -> PolyResult<Vec<Basic>> { v.into_iter().map(E::get).collect() };
    let given = || -> R { g_function(&list(an)?, &list(aother)?, &list(bm)?, &list(bother)?, &z.get()?) };
    ex(given())
}

/// `nonpositive_integer_condition` of a formula.
fn nonpositive(e: E) -> R {
    nonpositive_integer_condition(&e.get()?)
}

fn quarter_square(z: &Basic) -> E {
    ex(z).pow(2) / 4
}

// ---------------------------------------------------------------------
// Struve, Anger, Weber
// ---------------------------------------------------------------------

fn struve_hyper(args: &[Basic], modified: bool) -> R {
    let (nu, z) = (&args[0], &args[1]);
    // struveh(-n - 1/2, z) = (-1)**n*besselj(n + 1/2, z), struvel(-n - 1/2, z) = besseli(n + 1/2, z)
    let special = || -> R {
        if modified {
            return bessel_of(Function::BesselI, -ex(nu), z).get();
        }
        (cos_of(pi() * (ex(nu) + Basic::half())) * bessel_of(Function::BesselJ, -ex(nu), z)).get()
    };
    with_cases(
        &|| struve_hyper_form(nu, z, modified),
        &[(&special, nonpositive(ex(nu) + q(3, 2))?)],
    )
}

fn struve_meijerg(args: &[Basic], modified: bool) -> R {
    let (nu, z) = (&args[0], &args[1]);
    let w: E = quarter_square(z);
    let half = || ex(Basic::half());
    ((ex(z) / 2).pow(ex(nu) + 1)
        * g_of(
            vec![ex(0)],
            vec![],
            vec![ex(0)],
            vec![-half(), -ex(nu) - half()],
            if modified { minus_one() * w } else { w },
        ))
    .get()
}

/// DLMF 11.10.8-11.10.11 with the integer orders as cases: there `angerj` is
/// `besselj` and one of the two parts of `webere` has a vanishing coefficient
/// and an undefined `hyper`, the other is defined.
fn anger_weber_hyper(args: &[Basic], weber: bool) -> R {
    let (nu, z) = (&args[0], &args[1]);
    let (first, second) = anger_weber_hyper_form(nu, z, weber)?;
    let generic = || (ex(&first) + &second).get();
    if weber {
        let (one, two) = (|| Ok(first.clone()), || Ok(second.clone()));
        let cases: [(Lazy<'_>, Basic); 2] = [
            (&one, integer_condition(&((ex(nu) - 1) / 2).get()?)?),
            (&two, integer_condition(&(ex(nu) / 2).get()?)?),
        ];
        return with_cases(&generic, &cases);
    }
    let bessel = || bessel_of(Function::BesselJ, ex(nu), z).get();
    with_cases(&generic, &[(&bessel, integer_condition(nu)?)])
}

/// `angerj = cos(nu*pi/2)*G1 + sin(nu*pi/2)*z/2*G2`, `webere =
/// sin(nu*pi/2)*G1 - cos(nu*pi/2)*z/2*G2` (DLMF 11.10.8-11.10.11 with `1F2(1; 1
/// - b2, 1 - b3; -w) = gamma(1 - b2)*gamma(1 - b3)*G(w | 0; 0, b2, b3)`).
fn anger_weber_meijerg(args: &[Basic], weber: bool) -> R {
    let (nu, z) = (&args[0], &args[1]);
    let half = || ex(Basic::half());
    let g1: E = g_of(
        vec![ex(0)],
        vec![],
        vec![ex(0)],
        vec![-ex(nu) / 2, ex(nu) / 2],
        quarter_square(z),
    );
    let g2: E = ex(z) / 2
        * g_of(
            vec![ex(0)],
            vec![],
            vec![ex(0)],
            vec![-half() - ex(nu) / 2, -half() + ex(nu) / 2],
            quarter_square(z),
        );
    let (c, s): (E, E) = (cos_of(pi() * nu / 2), sin_of(pi() * nu / 2));
    if weber {
        return (s * g1 - c * g2).get();
    }
    (c * g1 + s * g2).get()
}

// ---------------------------------------------------------------------
// Lommel
// ---------------------------------------------------------------------

fn lommel1_meijerg(args: &[Basic]) -> R {
    let (mu, nu, z) = (&args[0], &args[1], &args[2]);
    (ex(z).pow(ex(mu) + 1) * gamma_of((ex(mu) - nu + 1) / 2) * gamma_of((ex(mu) + nu + 1) / 2) / 4
        * g_of(
            vec![ex(0)],
            vec![],
            vec![ex(0)],
            vec![(ex(nu) - mu - 1) / 2, -(ex(nu) + mu + 1) / 2],
            quarter_square(z),
        ))
    .get()
}

/// `lommels1(nu, nu, z) = 2**(nu - 1)*sqrt(pi)*gamma(nu + 1/2)*struveh(nu, z)`
/// (from DLMF 11.2.1 and 11.9.3).
fn lommel1_struveh(args: &[Basic]) -> O {
    let (mu, nu, z) = (&args[0], &args[1], &args[2]);
    if mu != nu {
        return Ok(None);
    }
    (ex(2).pow(ex(nu) - 1) * sqrt_of(Basic::pi()) * gamma_of(ex(nu) + Basic::half()) * struveh(nu, z))
        .get()
        .map(Some)
}

/// Where the G-form of `lommels2` is not defined: `mu - nu` or `mu + nu` an odd
/// positive integer.
fn lommel2_cases(mu: &Basic, nu: &Basic) -> R {
    Ok(or_(&[
        nonpositive((ex(1) - mu + nu) / 2)?,
        nonpositive((ex(1) - mu - nu) / 2)?,
    ]))
}

fn lommel2_by_first(mu: &Basic, nu: &Basic, z: &Basic) -> R {
    (ex(lommels1(mu, nu, z)) + lommel_bessel_part(mu, nu, z)).get()
}

fn lommel2_meijerg(args: &[Basic]) -> R {
    let (mu, nu, z) = (&args[0], &args[1], &args[2]);
    let generic = || -> R {
        (ex(2).pow(ex(mu) - 1) / (gamma_of((ex(1) - mu + nu) / 2) * gamma_of((ex(1) - mu - nu) / 2))
            * g_of(
                vec![(ex(mu) + 1) / 2],
                vec![],
                vec![(ex(mu) + 1) / 2, ex(nu) / 2, -ex(nu) / 2],
                vec![],
                polar(z).pow(2) / 4,
            ))
        .get()
    };
    with_cases(&generic, &[(&|| lommel2_by_first(mu, nu, z), lommel2_cases(mu, nu)?)])
}

/// DLMF 11.9.5, not defined where `lommels1` is not (`mu - nu` or `mu + nu` an
/// odd negative integer): the node there.
fn lommel2_besselj(e: &Basic, args: &[Basic]) -> R {
    let (mu, nu, z) = (&args[0], &args[1], &args[2]);
    let undefined: Basic = or_(&[nonpositive((ex(mu) - nu + 1) / 2)?, nonpositive((ex(mu) + nu + 1) / 2)?]);
    with_cases(&|| lommel2_by_first(mu, nu, z), &[(&|| Ok(e.clone()), undefined)])
}

// ---------------------------------------------------------------------
// Kelvin
// ---------------------------------------------------------------------

fn kelvin_hyper(args: &[Basic], imaginary: bool) -> R {
    let (nu, x) = (&args[0], &args[1]);
    // f(-n, x) = (-1)**n*f(n, x) at the negative integers, where the hyper form is not defined
    let reflected = || -> R {
        let minus_nu: Basic = (-ex(nu)).get()?;
        (cos_of(pi() * nu) * kelvin_hyper_form(&minus_nu, x, imaginary)).get()
    };
    with_cases(
        &|| kelvin_hyper_form(nu, x, imaginary),
        &[(&reflected, nonpositive(ex(nu) + 1)?)],
    )
}

fn kelvin_meijerg(args: &[Basic], imaginary: bool) -> R {
    let (nu, x) = (&args[0], &args[1]);
    let w = || ex(x).pow(4) / 256;
    let half = || ex(Basic::half());
    let g1: E = g_of(
        vec![],
        vec![],
        vec![ex(0)],
        vec![half(), (ex(1) - nu) / 2, -ex(nu) / 2],
        w(),
    );
    let g2: E = (ex(x) / 4).pow(2)
        * g_of(
            vec![],
            vec![],
            vec![ex(0)],
            vec![-half(), -ex(nu) / 2, -(ex(nu) + 1) / 2],
            w(),
        );
    let angle = || ex(3) * nu * Basic::pi() / 4;
    let (c, s): (E, E) = (cos_of(angle()), sin_of(angle()));
    let front: E = pi() * (ex(x) / 4).pow(nu);
    if imaginary {
        return (front * (s * g1 + c * g2)).get();
    }
    (front * (c * g1 - s * g2)).get()
}

/// `ker = G/4`, `kei = -G'/4` with the G-functions of the Mellin transforms
/// `4**(s - 2)*gamma(s/4 + nu/4)*gamma(s/4 + (nu + 2)/4)*gamma(s/4 -
/// nu/4)*gamma(s/4 + (2 - nu)/4)/(gamma(s/4 + c)*gamma(1 - c - s/4))`, `c = (nu
/// + 1)/2` (`nu/2` for `kei`).
fn kelvin_k_meijerg(args: &[Basic], imaginary: bool) -> R {
    let (nu, x) = (&args[0], &args[1]);
    let c: Basic = if imaginary {
        (ex(nu) / 2).get()?
    } else {
        ((ex(nu) + 1) / 2).get()?
    };
    let g: E = g_of(
        vec![],
        vec![ex(&c)],
        vec![ex(nu) / 4, (ex(nu) + 2) / 4, -ex(nu) / 4, (ex(2) - nu) / 4],
        vec![ex(&c)],
        polar(x).pow(4) / 256,
    );
    if imaginary {
        return (-g / 4).get();
    }
    (g / 4).get()
}

/// `ker`, `kei` of a noninteger order by `ber`, `bei` of the orders `nu`, `-nu`
/// (the node at the integer orders, where the function has logarithmic terms).
fn kelvin_k_hyper(e: &Basic, args: &[Basic], imaginary: bool) -> R {
    let (nu, x) = (&args[0], &args[1]);
    with_cases(
        &|| k_by_first(nu, x, imaginary),
        &[(&|| Ok(e.clone()), integer_condition(nu)?)],
    )
}

// ---------------------------------------------------------------------
// Whittaker
// ---------------------------------------------------------------------

/// `gamma(2*m + 1)/gamma(m + k + 1/2)*exp(z/2)*G(z | 1 - k; m + 1/2, 1/2 - m)`;
/// where `m + k + 1/2` is an integer `<= 0`, the Kummer transform `gamma(2*m +
/// 1)/gamma(m - k + 1/2)*exp(-z/2)*z**(m + 1/2)*G(-z | k - m + 1/2; 0, -2*m)`
/// (an entire G-function: its argument may be on any sheet).
fn whitm_meijerg(args: &[Basic]) -> R {
    let (k, m, z) = (&args[0], &args[1], &args[2]);
    let half = || ex(Basic::half());
    let generic = || -> R {
        (gamma_of(ex(2) * m + 1) / gamma_of(ex(m) + k + half())
            * exp_of(ex(z) / 2)
            * g_of(vec![ex(1) - k], vec![], vec![ex(m) + half()], vec![half() - m], ex(z)))
        .get()
    };
    let special = || -> R {
        (gamma_of(ex(2) * m + 1) / gamma_of(ex(m) - k + half())
            * exp_of(-ex(z) / 2)
            * ex(z).pow(ex(m) + half())
            * g_of(
                vec![half() - m + k],
                vec![],
                vec![ex(0)],
                vec![ex(-2) * m],
                minus_one() * z,
            ))
        .get()
    };
    with_cases(&generic, &[(&special, nonpositive(ex(m) + k + half())?)])
}

fn whitw_meijerg(args: &[Basic]) -> R {
    let (k, m, z) = (&args[0], &args[1], &args[2]);
    let half = || ex(Basic::half());
    (exp_of(ex(z) / 2) * g_of(vec![], vec![ex(1) - k], vec![ex(m) + half(), half() - m], vec![], ex(z))).get()
}

fn whitw_by_m(e: &Basic, args: &[Basic], hyperform: bool) -> R {
    let (k, m, z) = (&args[0], &args[1], &args[2]);
    with_cases(
        &|| whittaker_w_by_m(k, m, z, hyperform),
        &[(&|| Ok(e.clone()), integer_condition(&(ex(2) * m).get()?)?)],
    )
}

// ---------------------------------------------------------------------
// parabolic cylinder functions
// ---------------------------------------------------------------------

fn pcfd_hyper(args: &[Basic]) -> R {
    let (even, odd) = pcfd_hyper_parts(&args[0], &args[1])?;
    (ex(even) + odd).get()
}

fn pcfd_meijerg(args: &[Basic]) -> R {
    let (nu, z) = (&args[0], &args[1]);
    let half = || ex(Basic::half());
    (ex(2).pow(ex(nu) / 2)
        * exp_of(ex(z).pow(2) / 4)
        * g_of(
            vec![],
            vec![half() - ex(nu) / 2],
            vec![ex(0), half()],
            vec![],
            polar(z).pow(2) / 2,
        ))
    .get()
}

fn pcfv_hyper(e: &Basic, args: &[Basic]) -> R {
    let (a, z) = (&args[0], &args[1]);
    with_cases(
        &|| pcfv_hyper_form(a, z),
        &[(&|| Ok(e.clone()), nonpositive(ex(a) + Basic::half())?)],
    )
}

fn pcfv_pcfd(e: &Basic, args: &[Basic]) -> R {
    let (a, z) = (&args[0], &args[1]);
    let nu: Basic = (-ex(a) - Basic::half()).get()?;
    let generic = || -> R {
        let minus_z: Basic = (-ex(z)).get()?;
        (gamma_of(ex(a) + Basic::half()) / pi() * (sin_of(pi() * a) * pcfd(&nu, z) + pcfd(&nu, &minus_z))).get()
    };
    with_cases(&generic, &[(&|| Ok(e.clone()), nonpositive(ex(a) + Basic::half())?)])
}

/// The rule of the function `f` for a target named as SymPy names it.
pub fn rule_for(f: Function, target: &str) -> Option<Rule> {
    use Function as F;
    let rule: Rule = match (f, target) {
        (F::StruveH, "hyper") => |_, a, _| struve_hyper(a, false).map(Some),
        (F::StruveL, "hyper") => |_, a, _| struve_hyper(a, true).map(Some),
        (F::StruveH, "meijerg") => |_, a, _| struve_meijerg(a, false).map(Some),
        (F::StruveL, "meijerg") => |_, a, _| struve_meijerg(a, true).map(Some),
        (F::AngerJ, "hyper") => |_, a, _| anger_weber_hyper(a, false).map(Some),
        (F::WeberE, "hyper") => |_, a, _| anger_weber_hyper(a, true).map(Some),
        (F::AngerJ, "meijerg") => |_, a, _| anger_weber_meijerg(a, false).map(Some),
        (F::WeberE, "meijerg") => |_, a, _| anger_weber_meijerg(a, true).map(Some),
        (F::LommelS1, "hyper") => |_, a, _| lommel_hyper_form(&a[0], &a[1], &a[2]).map(Some),
        (F::LommelS1, "meijerg") => |_, a, _| lommel1_meijerg(a).map(Some),
        (F::LommelS1, "struveh") => |_, a, _| lommel1_struveh(a),
        (F::LommelS2, "meijerg") => |_, a, _| lommel2_meijerg(a).map(Some),
        (F::LommelS2, "besselj" | "lommels1") => |e, a, _| lommel2_besselj(e, a).map(Some),
        (F::KelvinBer, "hyper") => |_, a, _| kelvin_hyper(a, false).map(Some),
        (F::KelvinBei, "hyper") => |_, a, _| kelvin_hyper(a, true).map(Some),
        (F::KelvinBer, "meijerg") => |_, a, _| kelvin_meijerg(a, false).map(Some),
        (F::KelvinBei, "meijerg") => |_, a, _| kelvin_meijerg(a, true).map(Some),
        (F::KelvinKer, "meijerg") => |_, a, _| kelvin_k_meijerg(a, false).map(Some),
        (F::KelvinKei, "meijerg") => |_, a, _| kelvin_k_meijerg(a, true).map(Some),
        (F::KelvinKer, "hyper") => |e, a, _| kelvin_k_hyper(e, a, false).map(Some),
        (F::KelvinKei, "hyper") => |e, a, _| kelvin_k_hyper(e, a, true).map(Some),
        (F::WhittakerM, "hyper") => |_, a, _| whittaker_m_hyper_form(&a[0], &a[1], &a[2]).map(Some),
        (F::WhittakerM, "meijerg") => |_, a, _| whitm_meijerg(a).map(Some),
        (F::WhittakerW, "meijerg") => |_, a, _| whitw_meijerg(a).map(Some),
        (F::WhittakerW, "hyper") => |e, a, _| whitw_by_m(e, a, true).map(Some),
        (F::WhittakerW, "whitm") => |e, a, _| whitw_by_m(e, a, false).map(Some),
        (F::ParabolicCylinderD, "hyper") => |_, a, _| pcfd_hyper(a).map(Some),
        (F::ParabolicCylinderD, "meijerg") => |_, a, _| pcfd_meijerg(a).map(Some),
        (F::ParabolicCylinderV, "hyper") => |e, a, _| pcfv_hyper(e, a).map(Some),
        (F::ParabolicCylinderV, "pcfd") => |e, a, _| pcfv_pcfd(e, a).map(Some),
        _ => return None,
    };
    Some(rule)
}

/// `expand_func`: `pcfd(-1, z) = sqrt(pi/2)*exp(z**2/4)*erfc(z/sqrt(2))` (DLMF
/// 12.7.5) (`_pcfd_expand`).
pub(crate) fn pcfd_expand(node: &Basic) -> O {
    let (nu, z) = (&node.args()[0], &node.args()[1]);
    if *nu != Basic::negative_one() {
        return Ok(None);
    }
    let argument: Basic = (ex(z) / sqrt_of(2)).get()?;
    (sqrt_of(pi() / 2) * exp_of(ex(z).pow(2) / 4) * super::error_functions::erfc(&argument))
        .get()
        .map(Some)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::rewriting::rewrite;
    use crate::core::rewriting::RewriteHints;

    fn s(name: &str) -> Basic {
        crate::core::symbol::Symbol::new(name, &[]).0
    }

    /// The example of the docstring of the Python module.
    #[test]
    fn the_g_form_of_the_anger_function() {
        let e: Basic = super::super::struve::angerj(&s("nu"), &s("z")).unwrap();
        let hints: RewriteHints = RewriteHints::default();
        assert_eq!(
            rewrite(&e, &[], "meijerg", &hints).unwrap().to_string(),
            "z*sin(pi*nu/2)*meijerg(((0,), ()), ((0,), (-nu/2 - 1/2, nu/2 - 1/2)), z**2/4)/2 + \
             cos(pi*nu/2)*meijerg(((0,), ()), ((0,), (-nu/2, nu/2)), z**2/4)"
        );
    }
}
