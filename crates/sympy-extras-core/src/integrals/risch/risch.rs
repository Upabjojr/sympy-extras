//! Port of `sympy_extras/integrals/risch/risch.py` (SymPy's
//! `sympy.integrals.risch` with Aaron Meurer's exp-log and hypertangent
//! cases), the transcendental Risch algorithm of Bronstein's *Symbolic
//! Integration I* on the typed polynomials of [`super::tower`]: the
//! differential extension of an integrand (`DifferentialExtension`), the
//! derivations, and the reductions and integrations of the cases.
//! The Risch differential equations (`rde`, `prde`, `cde`) follow.

#![allow(
    clippy::mutable_key_type,
    clippy::type_complexity,
    clippy::too_many_arguments,
    non_snake_case
)]

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU64, Ordering};

use super::algebraic_exponential::{integrate_algebraic_exponential, Stage};
use super::algebraic_primitive::integrate_primitive_over_curve;
use super::tower::{RationalFunction, TowerPoly};
use crate::core::basic::{Basic, Function, Head};
use crate::error::{PolyError, PolyResult};
use crate::numbers::{Int, Rat};

type R = PolyResult<Basic>;

/// The type of an extension of the tower (`exts[i]` describes `T[i + 1]`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Extension {
    Exp,
    Log,
    Tan,
    Atan,
}

impl Extension {
    pub fn name(self) -> &'static str {
        match self {
            Extension::Exp => "exp",
            Extension::Log => "log",
            Extension::Tan => "tan",
            Extension::Atan => "atan",
        }
    }
}

/// The case of a derivation (`get_case`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Case {
    Base,
    Primitive,
    Exp,
    Tan,
    OtherLinear,
    OtherNonlinear,
}

impl Case {
    pub fn name(self) -> &'static str {
        match self {
            Case::Base => "base",
            Case::Primitive => "primitive",
            Case::Exp => "exp",
            Case::Tan => "tan",
            Case::OtherLinear => "other_linear",
            Case::OtherNonlinear => "other_nonlinear",
        }
    }
}

/// A function of the generators for the back substitution: the body in
/// its variable (SymPy's `Lambda(i, func(arg.subs(x, i)))`).
#[derive(Clone, Debug)]
pub struct TFunc {
    pub var: Basic,
    pub body: Basic,
}

impl TFunc {
    pub fn apply(&self, value: &Basic) -> R {
        crate::core::subs::subs(&self.body, &self.var, value)
    }
}

/// An error of the algorithm proving that the integral is not elementary
/// (`NonElementaryIntegralException`).
pub fn non_elementary(message: &str) -> PolyError {
    PolyError::Value(format!("NonElementaryIntegral: {}", message))
}

/// Whether the error is [`non_elementary`].
pub fn is_non_elementary(e: &PolyError) -> bool {
    matches!(e, PolyError::Value(m) if m.starts_with("NonElementaryIntegral"))
}

static DUMMIES: AtomicU64 = AtomicU64::new(0);

/// A dummy with a name of its own (`unique_dummy`).
pub fn unique_dummy(name: &str) -> Basic {
    let k: u64 = DUMMIES.fetch_add(1, Ordering::Relaxed);
    crate::core::symbol::Dummy::new(&format!("{}_{}", name, k), &[]).0
}

pub(crate) fn int(n: i64) -> Basic {
    Basic::int(n)
}
/// The rational `p/q` of two small integers (`Rational(p, q)`).
pub(crate) fn small_rational(p: i64, q: i64) -> Basic {
    Basic::from_rational(Rat::from(Int::from(p)) / Rat::from(Int::from(q)))
}
pub(crate) fn add(v: &[Basic]) -> R {
    crate::core::add::add(v)
}
pub(crate) fn mul(v: &[Basic]) -> R {
    crate::core::mul::mul(v)
}
pub(crate) fn pw(a: &Basic, b: &Basic) -> R {
    crate::core::power::pow(a, b)
}
pub(crate) fn exp(e: &Basic) -> R {
    crate::functions::elementary::exponential::exp(e)
}
pub(crate) fn log(e: &Basic) -> R {
    crate::functions::elementary::exponential::log(e)
}
pub(crate) fn tan(e: &Basic) -> R {
    crate::functions::apply_function(Function::Tan, std::slice::from_ref(e))
}
pub(crate) fn atan(e: &Basic) -> R {
    crate::functions::apply_function(Function::Atan, std::slice::from_ref(e))
}
fn rat(r: &Rat) -> Basic {
    Basic::from_rational(r.clone())
}

pub(crate) fn element(e: &Basic) -> PolyResult<RationalFunction> {
    RationalFunction::from_expr(e)
}

pub(crate) fn xrep(e: &Basic, rule: &[(Basic, Basic)]) -> R {
    let map: std::collections::HashMap<Basic, Basic> = rule.iter().cloned().collect();
    crate::core::function::xreplace_evaluated(e, &map)
}

pub(crate) fn subs_seq(e: &Basic, pairs: &[(Basic, Basic)]) -> R {
    let mut out: Basic = e.clone();
    for (a, b) in pairs {
        out = crate::core::subs::subs(&out, a, b)?;
    }
    Ok(out)
}

pub(crate) fn is_rational_function(e: &Basic, t: &[Basic]) -> bool {
    crate::core::expr::polynomial_like(e, t, crate::core::expr::PolynomialKind::Rational) == Some(true)
}

pub(crate) fn has_any(e: &Basic, t: &[Basic]) -> bool {
    t.iter().any(|v| e.has(v))
}

pub(crate) fn unsupported_constant(e: &PolyError) -> bool {
    matches!(e, PolyError::NotImplemented(m) if !m.starts_with(crate::error::NOT_PORTED_PREFIX))
}

/// `a/b` when it is a rational number (`_ratio`).
pub(crate) fn ratio(a: &Basic, b: &Basic) -> PolyResult<Option<Rat>> {
    let (fa, fb) = match (element(a), element(b)) {
        (Ok(x), Ok(y)) => (x, y),
        (Err(e), _) | (_, Err(e)) if unsupported_constant(&e) => return Ok(None),
        (Err(e), _) | (_, Err(e)) => return Err(e),
    };
    if fb.is_zero() {
        return Ok(None);
    }
    Ok(fa.div(&fb)?.as_fraction())
}

fn fraction_of(e: &Basic) -> PolyResult<Rat> {
    match e.head() {
        Head::Rational { .. } => Ok(e.as_rational().expect("a rational").clone()),
        _ => Err(PolyError::Type(format!("a rational number is expected, got {}", e))),
    }
}

pub(crate) fn integer_lcm(a: &Int, b: &Int) -> Int {
    use dashu_base::Gcd;
    let g: Int = Int::from(a.gcd(b));
    (a / &g) * b
}

/// The expressions as integer multiples of common bases, the multiples of
/// content one (`integer_powers`).
pub fn integer_powers(exprs: &[Basic]) -> PolyResult<Vec<(Basic, Vec<(Basic, Basic)>)>> {
    let mut terms: Vec<(Basic, Vec<(Basic, Basic)>)> = Vec::new();
    'outer: for term in exprs {
        for (trm, list) in terms.iter_mut() {
            if let Some(a) = ratio(term, trm)? {
                list.push((term.clone(), rat(&a)));
                continue 'outer;
            }
        }
        terms.push((term.clone(), vec![(term.clone(), Basic::one())]));
    }
    let mut newterms: Vec<(Basic, Vec<(Basic, Basic)>)> = Vec::new();
    for (term, list) in terms {
        let mut common: Int = Int::ONE;
        for (_, i) in &list {
            if let Some(r) = i.as_rational() {
                common = integer_lcm(&common, &crate::numbers::denom(r));
            }
        }
        let newterm: Basic = mul(&[term, rat(&(Rat::ONE / Rat::from(common.clone())))])?;
        let mut multiples: Vec<(Basic, Basic)> = Vec::new();
        for (i, j) in list {
            multiples.push((i, rat(&(fraction_of(&j)? * Rat::from(common.clone())))));
        }
        newterms.push((newterm, multiples));
    }
    newterms.sort_by_cached_key(|(k, _)| crate::core::sorting::sort_key(k));
    Ok(newterms)
}

/// SymPy's `rewrite(tan)` of `sin`, `cos`, `sec`, `csc` (through the
/// tangent of the half angle) and `cot` (`_tan_form`).
fn tan_form(e: &Basic) -> R {
    let u: &Basic = &e.args()[0];
    let Head::Function(f) = e.head() else {
        return Ok(e.clone());
    };
    if *f == Function::Cot {
        return pw(&tan(u)?, &int(-1));
    }
    let h: Basic = tan(&mul(&[crate::core::mul::div(&int(1), &int(2))?, u.clone()])?)?;
    let h2: Basic = pw(&h, &int(2))?;
    let one: Basic = Basic::one();
    let h2p1: Basic = add(&[h2.clone(), one.clone()])?;
    let one_m_h2: Basic = add(&[one.clone(), mul(&[int(-1), h2.clone()])?])?;
    match f {
        Function::Sin => mul(&[int(2), h.clone(), pw(&h2p1, &int(-1))?]),
        Function::Cos => mul(&[one_m_h2, pw(&h2p1, &int(-1))?]),
        Function::Sec => mul(&[h2p1, pw(&one_m_h2, &int(-1))?]),
        _ => mul(&[h2p1, pw(&mul(&[int(2), h])?, &int(-1))?]),
    }
}

/// The differential extension of an integrand (`DifferentialExtension`):
/// the tower `T` of generators over `x` with their derivations `D`, the
/// integrand as a fraction `fa/fd` in the top generator, and the
/// functions and back substitutions to recover the expression.
#[derive(Clone, Debug)]
pub struct DifferentialExtension {
    pub f: Basic,
    pub origf: Basic,
    pub x: Basic,
    pub T: Vec<Basic>,
    pub D: Vec<TowerPoly>,
    pub fa: TowerPoly,
    pub fd: TowerPoly,
    pub Tfuncs: Vec<TFunc>,
    pub backsubs: Vec<(Basic, Basic)>,
    /// The branch constants `log(a**b) - b*log(a)` among the back substitutions
    /// (`rewrite_logs`).
    pub power_branches: Vec<Basic>,
    pub sincos_args: Vec<Basic>,
    /// The arguments of the hyperbolic functions (`sinh`, `cosh`, `tanh`,
    /// `coth`, `sech`, `csch`) that were rewritten through exponentials to
    /// build the tower; [`DifferentialExtension::restore_hyperbolic`] rewrites
    /// the exponentials of their multiples back through them.
    pub hyperbolic_args: Vec<Basic>,
    pub exts: Vec<Option<Extension>>,
    pub extargs: Vec<Option<Basic>>,
    pub cases: Vec<Case>,
    pub case: Case,
    pub t: Basic,
    pub d: TowerPoly,
    pub newf: Basic,
    pub level: i64,
    ts: u64,
    pub dummy: bool,
}

pub(crate) fn atoms(e: &Basic, p: &dyn Fn(&Basic) -> bool) -> Vec<Basic> {
    let mut out: Vec<Basic> = Vec::new();
    for n in e.preorder() {
        if p(&n) && !out.contains(&n) {
            out.push(n);
        }
    }
    out
}

pub(crate) fn is_fn(e: &Basic, fs: &[Function]) -> bool {
    matches!(e.head(), Head::Function(f) if fs.contains(f))
}

/// `update_sets`: the elements of `seq` still among `atoms`, and the new
/// atoms which satisfy `func`, the smaller first (the tower of `1/cosh(x)` was built on
/// `exp(x)` or on `exp(-x)` by the order of the set).
fn update_sets(seq: &[Basic], atoms_: &[Basic], func: &dyn Fn(&Basic) -> bool) -> Vec<Basic> {
    let mut out: Vec<Basic> = atoms_.iter().filter(|a| seq.contains(a)).cloned().collect();
    for a in atoms_ {
        if !seq.contains(a) && func(a) && !out.contains(a) {
            out.push(a.clone());
        }
    }
    smaller_first(out)
}

/// `nodes` by the number of operations, then by the sort key
/// (`smaller_first`).
pub(crate) fn smaller_first(mut nodes: Vec<Basic>) -> Vec<Basic> {
    nodes.sort_by_cached_key(|e| {
        (
            crate::core::function::count_ops(e).unwrap_or(i64::MAX),
            crate::core::sorting::sort_key(e),
        )
    });
    nodes
}

fn cancel_expr(e: &Basic) -> R {
    match element(e) {
        Ok(r) => r.as_expr(),
        Err(err) if unsupported_constant(&err) => crate::polys::polytools::cancel(e, &[]),
        Err(err) => Err(err),
    }
}

impl DifferentialExtension {
    /// The differential extension of `f` in `x` (`handle_first` `log` or
    /// `exp`).
    pub fn new(
        f: &Basic,
        x: &Basic,
        handle_first: &str,
        dummy: bool,
        rewrite_complex: Option<bool>,
    ) -> PolyResult<Self> {
        if handle_first != "log" && handle_first != "exp" {
            return Err(PolyError::Value(format!(
                "handle_first must be 'log' or 'exp', not {}.",
                handle_first
            )));
        }
        let mut de = DifferentialExtension {
            f: f.clone(),
            origf: f.clone(),
            x: x.clone(),
            T: Vec::new(),
            D: Vec::new(),
            fa: TowerPoly::zero(x),
            fd: TowerPoly::one(x),
            Tfuncs: Vec::new(),
            backsubs: Vec::new(),
            power_branches: Vec::new(),
            sincos_args: Vec::new(),
            hyperbolic_args: Vec::new(),
            exts: Vec::new(),
            extargs: Vec::new(),
            cases: Vec::new(),
            case: Case::Base,
            t: x.clone(),
            d: TowerPoly::one(x),
            newf: f.clone(),
            level: -1,
            ts: 0,
            dummy,
        };
        de.reset();
        let mut exp_new_extension: Option<bool> = Some(true);
        let mut log_new_extension: bool = true;
        let complex: bool = rewrite_complex.unwrap_or_else(|| de.f.has(&Basic::imaginary_unit()));
        if complex {
            let hints = crate::core::rewriting::RewriteHints::default();
            // the hyperbolic functions first, so that their arguments are
            // recorded
            de.rewrite_hyperbolic()?;
            let trig: [Function; 10] = [
                Function::Sin,
                Function::Cos,
                Function::Cot,
                Function::Tan,
                Function::Sec,
                Function::Csc,
                Function::Sinh,
                Function::Cosh,
                Function::Coth,
                Function::Tanh,
            ];
            de.newf = crate::core::rewriting::rewrite(&de.newf, &trig, "exp", &hints)?;
            let inverse: [Function; 4] = [Function::Asin, Function::Acos, Function::Acot, Function::Atan];
            de.newf = crate::core::rewriting::rewrite(&de.newf, &inverse, "log", &hints)?;
            de.newf = cancel_expr(&de.newf)?;
        } else {
            let bad = atoms(&de.f, &|n| is_fn(n, &[Function::Asin, Function::Acos]));
            if bad.iter().any(|i| i.has(x)) {
                return Err(PolyError::NotImplemented(
                    "Arc-sine and arc-cosine extensions are algebraic (their derivatives have square roots); the tower cannot be built from them."
                        .to_string(),
                ));
            }
            // sinh, cosh, tanh, coth, sech and csch as rational functions of
            // exponentials, exactly; atanh and acoth are logarithmic
            // generators of their own (atanh_part)
            de.rewrite_hyperbolic()?;
            de.rewrite_trig()?;
        }
        let mut exps: Vec<Basic> = Vec::new();
        let mut pows: Vec<Basic> = Vec::new();
        let mut numpows: Vec<Basic> = Vec::new();
        let mut sympows: Vec<Basic> = Vec::new();
        let mut logs: Vec<Basic> = Vec::new();
        let mut symlogs: Vec<Basic> = Vec::new();
        let mut tans: Vec<Basic> = Vec::new();
        let mut atans: Vec<Basic> = Vec::new();
        let mut atanhs: Vec<Basic> = Vec::new();
        let (mut tan_new_extension, mut atan_new_extension) = (true, true);
        // A pass without a new extension may still have rewritten the
        // integrand (exp(2*atanh(x)) becomes (1 + x)/(1 - x) in exp_part, after
        // the logarithms of the pass were collected): such a pass is followed
        // by another one, a bounded number of times
        let mut rewritten_passes: usize = 0;
        let mut last: Basic = de.newf.clone();
        loop {
            crate::timeout::check()?;
            if is_rational_function(&de.newf, &de.T) {
                break;
            }
            if !(exp_new_extension.unwrap_or(false) || log_new_extension || tan_new_extension || atan_new_extension) {
                if de.newf != last && rewritten_passes < 8 {
                    rewritten_passes += 1;
                } else {
                    return Err(PolyError::NotImplemented(format!(
                        "Couldn't find an elementary transcendental extension for {}.  Try using a manual extension with the extension flag.",
                        f
                    )));
                }
            } else {
                rewritten_passes = 0;
            }
            last = de.newf.clone();
            let r = de.rewrite_exps_pows(exps, pows, numpows, sympows, log_new_extension)?;
            exps = r.0;
            pows = r.1;
            numpows = r.2;
            sympows = r.3;
            log_new_extension = r.4;
            let (l, s) = de.rewrite_logs(logs, symlogs)?;
            logs = l;
            symlogs = s;
            if handle_first == "exp" || !log_new_extension {
                exp_new_extension = de.exp_part(&exps)?;
                if exp_new_extension.is_none() {
                    de.newf = subs_seq(&de.newf, &de.backsubs)?;
                    de.f = de.newf.clone();
                    de.reset();
                    de.rewrite_trig()?;
                    exp_new_extension = Some(true);
                    continue;
                }
            } else {
                // the exponentials were not looked at in this pass (the
                // logarithms come first and gave a new extension): they may
                // still give one, so the flag of an earlier pass must not end
                // the tower (with handle_first='log', exp(log(exp(x) + 1)**2)
                // raised NotImplementedError, sympy/sympy#32193 RD5; SymPy's
                // DifferentialExtension has the same stale flag)
                exp_new_extension = Some(true);
            }
            if handle_first == "log" || exp_new_extension == Some(false) {
                log_new_extension = de.log_part(&logs)?;
                let t_list: Vec<Basic> = de.T.clone();
                let generic = |i: &Basic| is_rational_function(&i.args()[0], &t_list) && has_any(&i.args()[0], &t_list);
                let found: Vec<Basic> = atoms(&de.newf, &|n| is_fn(n, &[Function::Atanh, Function::Acoth]));
                atanhs = update_sets(&atanhs, &found, &generic);
                if de.atanh_part(&atanhs)? {
                    log_new_extension = true;
                }
            }
            let t_list: Vec<Basic> = de.T.clone();
            let generic = |i: &Basic| is_rational_function(&i.args()[0], &t_list) && has_any(&i.args()[0], &t_list);
            tans = update_sets(&tans, &atoms(&de.newf, &|n| is_fn(n, &[Function::Tan])), &generic);
            tan_new_extension = de.tan_part(&tans)?;
            let t_list: Vec<Basic> = de.T.clone();
            let generic = |i: &Basic| is_rational_function(&i.args()[0], &t_list) && has_any(&i.args()[0], &t_list);
            atans = update_sets(&atans, &atoms(&de.newf, &|n| is_fn(n, &[Function::Atan])), &generic);
            atan_new_extension = de.atan_part(&atans)?;
        }
        // the hidden relations between the constants of a rational function (the
        // golden ratio next to sqrt(5)), or of those which the last pass took out of
        // its functions (constants)
        de.normalize_constants()?;
        let (fa, fd) = frac_in_expr(&de.newf, &de.t, false)?;
        de.fa = fa;
        de.fd = fd;
        de.auto_attrs();
        Ok(de)
    }

    /// A differential extension given by its derivations (`manual`).
    pub fn manual(
        D: Vec<TowerPoly>,
        exts: Vec<Option<Extension>>,
        extargs: Vec<Option<Basic>>,
        x: Option<Basic>,
        fa: Option<TowerPoly>,
        fd: Option<TowerPoly>,
    ) -> Self {
        let T: Vec<Basic> = D.iter().map(|d| d.gen.clone()).collect();
        let x: Basic = x.unwrap_or_else(|| T[0].clone());
        let top: Basic = T[T.len() - 1].clone();
        let mut de = DifferentialExtension {
            f: Basic::zero(),
            origf: Basic::zero(),
            x: x.clone(),
            T,
            D,
            fa: fa.unwrap_or_else(|| TowerPoly::zero(&top)),
            fd: fd.unwrap_or_else(|| TowerPoly::one(&top)),
            Tfuncs: Vec::new(),
            backsubs: Vec::new(),
            power_branches: Vec::new(),
            sincos_args: Vec::new(),
            hyperbolic_args: Vec::new(),
            exts,
            extargs,
            cases: Vec::new(),
            case: Case::Base,
            t: x.clone(),
            d: TowerPoly::one(&x),
            newf: Basic::zero(),
            level: -1,
            ts: 0,
            dummy: false,
        };
        de.auto_attrs();
        de
    }

    /// A copy of the extension with other derivations of its generators, at the same
    /// level.
    pub(crate) fn with_derivations(&self, D: Vec<TowerPoly>) -> PolyResult<Self> {
        let mut copy: DifferentialExtension = self.clone();
        copy.D = D;
        copy.auto_attrs();
        while copy.level > self.level {
            copy.decrement_level()?;
        }
        Ok(copy)
    }

    fn next_t(&mut self) -> Basic {
        let k: u64 = self.ts;
        self.ts += 1;
        let name: String = format!("t{}", k);
        if self.dummy {
            crate::core::symbol::Dummy::new(&name, &[]).0
        } else {
            crate::core::symbol::Symbol::new(&name, &[]).0
        }
    }

    fn rewrite_trig(&mut self) -> PolyResult<()> {
        let mut acots: Vec<(Basic, Basic)> = Vec::new();
        loop {
            let mut reps: Vec<(Basic, Basic)> = Vec::new();
            let trig: [Function; 5] = [
                Function::Sin,
                Function::Cos,
                Function::Sec,
                Function::Csc,
                Function::Cot,
            ];
            for i in atoms(&self.newf, &|n| is_fn(n, &trig)) {
                if i.has(&self.x) {
                    reps.push((i.clone(), tan_form(&i)?));
                    if !is_fn(&i, &[Function::Cot]) && !self.sincos_args.contains(&i.args()[0]) {
                        self.sincos_args.push(i.args()[0].clone());
                    }
                }
            }
            for i in atoms(&self.newf, &|n| is_fn(n, &[Function::Acot])) {
                if i.has(&self.x) {
                    let value: Basic = match acots.iter().find(|(k, _)| *k == i) {
                        Some((_, v)) => v.clone(),
                        None => {
                            let branch_const: Basic = unique_dummy("acot_branch");
                            let new: Basic = atan(&pw(&i.args()[0], &int(-1))?)?;
                            self.backsubs
                                .push((branch_const.clone(), add(&[i.clone(), mul(&[int(-1), new.clone()])?])?));
                            let v: Basic = add(&[new, branch_const])?;
                            acots.push((i.clone(), v.clone()));
                            v
                        }
                    };
                    reps.push((i, value));
                }
            }
            if reps.is_empty() {
                return Ok(());
            }
            self.newf = xrep(&self.newf, &reps)?;
        }
    }

    /// The hyperbolic functions of `x` (`sinh`, `cosh`, `tanh`, `coth`, `sech`
    /// and `csch`) as rational functions of exponentials: identities between
    /// meromorphic functions, true at every complex point, so the tower built
    /// from the rewritten integrand is the one of the integrand. Functions of
    /// constants are left alone. The arguments are recorded in
    /// `hyperbolic_args` for [`DifferentialExtension::restore_hyperbolic`]
    /// (`_rewrite_hyperbolic`).
    fn rewrite_hyperbolic(&mut self) -> PolyResult<()> {
        // the replacement does not descend into the replacements, so nested
        // functions (e.g. sinh(cosh(x))) take several passes.
        loop {
            let mut reps: Vec<(Basic, Basic)> = Vec::new();
            for i in atoms(&self.newf, &|n| is_fn(n, &super::hyperbolic::HYPERBOLIC)) {
                if i.has(&self.x) {
                    reps.push((i.clone(), super::hyperbolic::hyperbolic_exp_form(&i)?));
                    if !self.hyperbolic_args.contains(&i.args()[0]) {
                        self.hyperbolic_args.push(i.args()[0].clone());
                    }
                }
            }
            if reps.is_empty() {
                return Ok(());
            }
            self.newf = xrep(&self.newf, &reps)?;
        }
    }

    fn rewrite_exps_pows(
        &mut self,
        exps: Vec<Basic>,
        pows: Vec<Basic>,
        numpows: Vec<Basic>,
        sympows: Vec<Basic>,
        log_new_extension: bool,
    ) -> PolyResult<(Vec<Basic>, Vec<Basic>, Vec<Basic>, Vec<Basic>, bool)> {
        let mut log_new_extension = log_new_extension;
        let mut ratpows_repl: Vec<(Basic, Basic)> = Vec::new();
        for i in atoms(&self.newf, &|n| n.is_pow()) {
            let (base, e) = (&i.args()[0], &i.args()[1]);
            if is_fn(base, &[Function::Exp]) && matches!(e.head(), Head::Rational { .. }) {
                ratpows_repl.push((i.clone(), exp(&mul(&[e.clone(), base.args()[0].clone()])?)?));
            }
        }
        let mut subs_map: Vec<(Basic, Basic)> = Vec::new();
        for (i, j) in ratpows_repl {
            if matches!(
                i.args()[1].head(),
                Head::Rational {
                    integer_class: true,
                    ..
                }
            ) {
                self.backsubs.push((j.clone(), i.clone()));
                subs_map.push((i, j));
            } else if self.origf.has(&i) {
                let ratio_: Basic = unique_dummy("exp_branch");
                self.backsubs
                    .push((ratio_.clone(), mul(&[i.clone(), pw(&j, &int(-1))?])?));
                subs_map.push((i, mul(&[ratio_, j])?));
            } else {
                subs_map.push((i, j));
            }
        }
        self.newf = xrep(&self.newf, &subs_map)?;
        // the hidden relations between the numerical constants (E next to exp(1/2),
        // log(4) next to log(2)) removed before the field is built
        self.normalize_constants()?;
        let t_list: Vec<Basic> = self.T.clone();
        let mut exps = update_sets(&exps, &atoms(&self.newf, &|n| is_fn(n, &[Function::Exp])), &|i| {
            is_rational_function(&i.args()[0], &t_list) && has_any(&i.args()[0], &t_list)
        });
        let pows = update_sets(&pows, &atoms(&self.newf, &|n| n.is_pow()), &|i| {
            i.is_pow() && is_rational_function(&i.args()[1], &t_list) && has_any(&i.args()[1], &t_list)
        });
        let numpows = update_sets(&numpows, &pows, &|i| i.is_pow() && !has_any(&i.args()[0], &t_list));
        let rest: Vec<Basic> = pows.iter().filter(|p| !numpows.contains(p)).cloned().collect();
        let sympows = update_sets(&sympows, &rest, &|i| {
            i.is_pow()
                && is_rational_function(&i.args()[0], &t_list)
                && !matches!(
                    i.args()[1].head(),
                    Head::Rational {
                        integer_class: true,
                        ..
                    }
                )
        });
        for i in crate::core::sorting::ordered(pows.clone()) {
            if !i.is_pow() {
                continue;
            }
            let old: Basic = i.clone();
            let new: Basic = exp(&mul(&[i.args()[1].clone(), log(&i.args()[0])?])?)?;
            let newterm: Basic;
            if sympows.contains(&i) {
                if matches!(i.args()[1].head(), Head::Rational { .. }) {
                    return Err(PolyError::NotImplemented(format!(
                        "Algebraic extensions are not supported ({}).",
                        i
                    )));
                }
                let (basea, based) = frac_in_expr(&i.args()[0], &self.t, false)?;
                let found = crate::integrals::risch::prde::is_deriv_k(&basea, &based, self)?;
                let Some((_ans, u, constant)) = found else {
                    self.newf = xrep(&self.newf, &[(old.clone(), new.clone())])?;
                    self.backsubs.push((new.clone(), old.clone()));
                    log_new_extension = self.log_part(&[log(&i.args()[0])?])?;
                    let t_now: Vec<Basic> = self.T.clone();
                    exps = update_sets(&exps, &atoms(&self.newf, &|n| is_fn(n, &[Function::Exp])), &|e| {
                        is_rational_function(&e.args()[0], &t_now) && has_any(&e.args()[0], &t_now)
                    });
                    continue;
                };
                newterm = exp(&mul(&[i.args()[1].clone(), add(&[log(&constant)?, u])?])?)?;
                self.newf = xrep(&self.newf, &[(i.clone(), newterm.clone())])?;
            } else if !numpows.contains(&i) {
                continue;
            } else {
                newterm = new.clone();
            }
            self.backsubs.push((new, old.clone()));
            self.newf = xrep(&self.newf, &[(old, newterm.clone())])?;
            exps.push(newterm);
        }

        // Powers b**c of a function b of the tower with a constant exponent c which
        // is not a rational number (x**pi, x**log(2), x**sqrt(2), (x + 1)**y): b**c
        // == exp(c*log(b)), the definition of the principal power, a
        // hyperexponential monomial over the tower with log(b) in it (built by
        // exp_part on the next pass, which decides whether c is rational by the
        // structure theorem)
        // (log(b**c) is left to rewrite_logs, which writes it c*log(b))
        let mut constpows: Vec<Basic> = Vec::new();
        for p in smaller_first(atoms(&self.newf, &|n| n.is_pow())) {
            if self.constant_exponent(&p)? {
                constpows.push(p);
            }
        }
        for i in &constpows {
            if !self.outside_logs(i)?.has(i) {
                continue;
            }
            let (newterm, added) = self.power_through_log(i)?;
            if added {
                log_new_extension = true;
            }
            let protected: Vec<(Basic, Basic)> = self.logs_of(i);
            let back: Vec<(Basic, Basic)> = protected.iter().map(|(lg, d)| (d.clone(), lg.clone())).collect();
            let hidden: Basic = xrep(&self.newf, &protected)?;
            self.newf = xrep(&xrep(&hidden, &[(i.clone(), newterm)])?, &back)?;
        }
        // (the logarithms of numbers made by the powers of numbers: 4**x next to
        // log(2))
        if self.normalize_constants()? || !constpows.is_empty() {
            let t_now: Vec<Basic> = self.T.clone();
            exps = update_sets(&exps, &atoms(&self.newf, &|n| is_fn(n, &[Function::Exp])), &|e| {
                is_rational_function(&e.args()[0], &t_now) && has_any(&e.args()[0], &t_now)
            });
        }
        Ok((exps, pows, numpows, sympows, log_new_extension))
    }

    /// Rewrite the numerical constants of the integrand, of the arguments and of the
    /// derivations of the tower so that the generators of the field have no hidden
    /// algebraic relation ([`super::constants::constant_relations`]): related
    /// logarithms of rational numbers as sums of `log(p)` and `I*pi`, related
    /// exponentials of algebraic numbers as products of powers of
    /// [`super::constants::ExponentialAtom`], restored on backsubstitution. Whether
    /// anything was rewritten (`_normalize_constants`).
    fn normalize_constants(&mut self) -> PolyResult<bool> {
        use super::constants::{atom_exponent, constant_relations};
        let mut exprs: Vec<Basic> = vec![self.newf.clone()];
        exprs.extend(self.extargs.iter().flatten().cloned());
        let elements: Vec<RationalFunction> = self.D.iter().flat_map(|d| d.rep.iter().cloned()).collect();
        let rule: Vec<(Basic, Basic)> = constant_relations(&exprs, &elements, &self.T)?;
        if rule.is_empty() {
            return Ok(false);
        }
        let element_rule: Vec<(Basic, RationalFunction)> = rule
            .iter()
            .map(|(k, v)| Ok((k.clone(), element(v)?)))
            .collect::<PolyResult<_>>()?;
        self.newf = xrep(&self.newf, &rule)?;
        for arg in self.extargs.iter_mut().flatten() {
            *arg = xrep(arg, &rule)?;
        }
        for d in &mut self.D {
            let rep: Vec<RationalFunction> = d
                .rep
                .iter()
                .map(|c| c.xreplace(&element_rule))
                .collect::<PolyResult<_>>()?;
            *d = TowerPoly::new(rep, &d.gen);
        }
        for (_, value) in &rule {
            let mut symbols: Vec<Basic> = value.free_symbols().into_iter().collect();
            symbols.sort_by_cached_key(|s| s.to_string());
            for s in symbols {
                if let Some(exponent) = atom_exponent(&s) {
                    if !self.backsubs.iter().any(|(a, _)| *a == s) {
                        let number: Basic = exp(exponent)?;
                        self.backsubs.push((s, number));
                    }
                }
            }
        }
        Ok(true)
    }

    /// The logarithms `log(p)` of the integrand, each with a new dummy.
    fn logs_of(&self, p: &Basic) -> Vec<(Basic, Basic)> {
        atoms(&self.newf, &|n| is_fn(n, &[Function::Log]) && n.args()[0] == *p)
            .into_iter()
            .map(|lg| (lg, unique_dummy("log_of_power")))
            .collect()
    }

    /// The integrand with the logarithms `log(p)` replaced by dummies
    /// (`_outside_logs`).
    fn outside_logs(&self, p: &Basic) -> R {
        xrep(&self.newf, &self.logs_of(p))
    }

    /// Whether `p` is a power `b**c` of a rational function `b` of the tower with a
    /// constant exponent `c` which is not a rational number (a rational exponent
    /// makes an algebraic function, which the transcendental tower does not
    /// represent), and which the field represents (no floating point number)
    /// (`_constant_exponent`).
    fn constant_exponent(&self, p: &Basic) -> PolyResult<bool> {
        if !p.is_pow() || matches!(p.args()[1].head(), Head::Rational { .. }) {
            return Ok(false);
        }
        let (base, c) = (&p.args()[0], &p.args()[1]);
        if has_any(c, &self.T) || !has_any(base, &self.T) || !is_rational_function(base, &self.T) {
            return Ok(false);
        }
        if c.preorder().iter().any(Basic::is_float) {
            return Ok(false);
        }
        match element(c) {
            Ok(_) => Ok(true),
            Err(e) if unsupported_constant(&e) => Ok(false),
            Err(e) => Err(e),
        }
    }

    /// `i == b**c` (`c` free of the tower) as `exp(c*log(b))` over the tower, with
    /// `log(b)` written in it, and whether a new logarithmic monomial was added for
    /// it.
    ///
    /// When `Db/b` is not the derivative of an element of the tower (the structure
    /// theorem, [`super::prde::is_deriv_k`]), `log(b)` is a new logarithmic monomial
    /// `t` and `b**c == exp(c*t)` exactly. Otherwise `log(b) == u + log(const)` up to
    /// a locally constant term (`log(x**2) == 2*log(x)` only where `-pi/2 < arg(x) <=
    /// pi/2`): `b**c == r*exp(c*(u + log(const)))` with the ratio `r` an opaque
    /// constant, restored on backsubstitution, unless `u` is a logarithm of the tower
    /// with coefficient one and `const > 0` (then `log(b) == log(const) + u`
    /// everywhere, as in `log_part`) (`_power_through_log`).
    fn power_through_log(&mut self, i: &Basic) -> PolyResult<(Basic, bool)> {
        use super::prde::is_deriv_k;
        let (base, c): (Basic, Basic) = (i.args()[0].clone(), i.args()[1].clone());
        let mut added: bool = false;
        let (basea, based) = frac_in_expr(&base, &self.t, false)?;
        let mut found = is_deriv_k(&basea, &based, self)?;
        if found.is_none() {
            // log(b) is a new logarithmic monomial (the logarithm of x**x, of x**pi)
            added = self.log_part(&[log(&base)?])?;
            let (basea, based) = frac_in_expr(&base, &self.t, false)?;
            found = is_deriv_k(&basea, &based, self)?;
        }
        let Some((_, u, constant)) = found else {
            return Err(PolyError::NotImplemented(format!(
                "The logarithm of {} was not found in the tower.",
                base
            )));
        };
        let term: Basic = exp(&mul(&[c.clone(), add(&[log(&constant)?, u.clone()])?])?)?;
        let position: Option<usize> = if u.is_symbol() && u != self.x {
            self.T.iter().position(|t| *t == u)
        } else {
            None
        };
        let exact: bool = match position {
            Some(k) => {
                crate::core::expr::is(&constant, crate::core::assumptions::Predicate::positive) == Some(true)
                    && self.exts[k - 1] == Some(Extension::Log)
                    && is_fn(&self.Tfuncs[k - 1].apply(&self.x)?, &[Function::Log])
            }
            None => false,
        };
        let concrete: Vec<(Basic, Basic)> = self.concrete()?;
        let original: Basic = subs_seq(&subs_seq(i, &concrete)?, &self.backsubs)?;
        if exact {
            // (the notation of the integrand restored in the answer)
            let power: Basic = exp(&mul(&[c, log(&subs_seq(&base, &concrete)?)?])?)?;
            self.backsubs.push((power, original));
            return Ok((term, added));
        }
        let ratio: Basic = unique_dummy("pow_branch");
        let value: Basic = subs_seq(&subs_seq(&term, &concrete)?, &self.backsubs)?;
        self.backsubs
            .push((ratio.clone(), mul(&[original, pw(&value, &int(-1))?])?));
        Ok((mul(&[ratio, term])?, added))
    }

    fn rewrite_logs(&mut self, logs: Vec<Basic>, symlogs: Vec<Basic>) -> PolyResult<(Vec<Basic>, Vec<Basic>)> {
        let found: Vec<Basic> = atoms(&self.newf, &|n| is_fn(n, &[Function::Log]));
        let t_list: Vec<Basic> = self.T.clone();
        let mut logs = update_sets(&logs, &found, &|i| {
            is_rational_function(&i.args()[0], &t_list) && has_any(&i.args()[0], &t_list)
        });
        let symlogs = update_sets(&symlogs, &found, &|i| {
            let a: &Basic = &i.args()[0];
            has_any(i, &t_list)
                && a.is_pow()
                && is_rational_function(&a.args()[0], &t_list)
                && !matches!(
                    a.args()[1].head(),
                    Head::Rational {
                        integer_class: true,
                        ..
                    }
                )
        });
        for i in crate::core::sorting::ordered(symlogs.clone()) {
            let a: Basic = i.args()[0].clone();
            if !a.is_pow() {
                continue;
            }
            let lbase: Basic = log(&a.args()[0])?;
            logs.push(lbase.clone());
            let new: Basic = mul(&[a.args()[1].clone(), lbase])?;
            if exact_log_of_power(&a.args()[1]) {
                self.newf = xrep(&self.newf, &[(i.clone(), new.clone())])?;
                self.backsubs.push((new, i));
                continue;
            }
            // log(a**b) == b*log(a) + 2*pi*I*k with k an integer which is
            // locally constant (sympy/sympy#32193 RR4: the rewrite without
            // it was wrong for negative x in log(x)*log(x**(3/2))): an opaque
            // constant in its place, restored exactly on backsubstitution
            // (through the functions of x, as in log_part), where the
            // products in which it occurs are expanded
            // (substitute_back) so that the answer is written in log(a**b)
            let branch: Basic = unique_dummy("log_power_branch");
            let concrete: Vec<(Basic, Basic)> = self.concrete()?;
            let difference: Basic = add(&[i.clone(), mul(&[int(-1), new.clone()])?])?;
            let difference: Basic = subs_seq(&subs_seq(&difference, &concrete)?, &self.backsubs)?;
            self.backsubs.push((branch.clone(), difference));
            self.power_branches.push(branch.clone());
            self.newf = xrep(&self.newf, &[(i, add(&[new, branch])?)])?;
        }
        let mut unique: Vec<Basic> = Vec::new();
        for l in logs {
            if !unique.contains(&l) {
                unique.push(l);
            }
        }
        unique.sort_by_cached_key(crate::core::sorting::sort_key);
        Ok((unique, symlogs))
    }

    fn auto_attrs(&mut self) {
        // Dt = 1 above the base field is a primitive t = x + c, not the base
        // case t = x (whose integrands go to ratint in x)
        self.cases = self
            .D
            .iter()
            .zip(&self.T)
            .enumerate()
            .map(|(i, (d, t))| match get_case(d, t) {
                Case::Base if i > 0 => Case::Primitive,
                case => case,
            })
            .collect();
        self.level = -1;
        let n: usize = self.T.len();
        self.t = self.T[n - 1].clone();
        self.d = self.D[n - 1].clone();
        self.case = self.cases[n - 1];
    }

    fn darg(&self, arga: &TowerPoly, argd: &TowerPoly) -> PolyResult<RationalFunction> {
        let darga: TowerPoly = argd
            .mul(&derivation(arga, self, false)?)?
            .sub(&arga.mul(&derivation(argd, self, false)?)?)?;
        let dargd: TowerPoly = argd.pow(2);
        darga.as_element()?.div(&dargd.as_element()?)
    }

    fn exp_part(&mut self, exps: &[Basic]) -> PolyResult<Option<bool>> {
        let mut new_extension: bool = false;
        let expargs: Vec<Basic> = exps.iter().map(|i| i.args()[0].clone()).collect();
        for (arg, mut others) in integer_powers(&expargs)? {
            others.sort_by_key(|(_, k)| k.as_rational().cloned().unwrap_or(Rat::ZERO));
            let (arga, argd) = frac_in_expr(&arg, &self.t, false)?;
            if let Some((mut ans, mut u, mut n, mut constant)) =
                crate::integrals::risch::prde::is_log_deriv_k_t_radical(&arga, &argd, self)?
            {
                if n == -1 {
                    n = 1;
                    u = pw(&u, &int(-1))?;
                    constant = mul(&[int(-1), constant])?;
                    ans = ans
                        .into_iter()
                        .map(|(i, j)| Ok((i, mul(&[int(-1), j])?)))
                        .collect::<PolyResult<_>>()?;
                }
                let _ = u;
                if n == 1 {
                    // exp(c) times the u_**(power*p)
                    let product = |c: &Basic, p: &Basic| -> R {
                        let mut v: Vec<Basic> = vec![exp(c)?];
                        for (u_, power) in &ans {
                            v.push(pw(u_, &mul(&[power.clone(), p.clone()])?)?);
                        }
                        mul(&v)
                    };
                    self.newf = xrep(&self.newf, &[(exp(&arg)?, product(&constant, &int(1))?)])?;
                    // (exparg is p*arg; SymPy writes exp(p*exparg), and the
                    // product without the power p)
                    let mut rule: Vec<(Basic, Basic)> = Vec::new();
                    for (exparg, p) in &others {
                        rule.push((exp(exparg)?, product(&mul(&[constant.clone(), p.clone()])?, p)?));
                    }
                    self.newf = xrep(&self.newf, &rule)?;
                    continue;
                }
                let divide: Vec<(usize, Int)> =
                    crate::integrals::risch::prde::exp_radical_tangents(&arga, &argd, self)?;
                if !divide.is_empty() {
                    // a radical through the tangents of the tower (sqrt(-1) in
                    // the field): exp(2*I*a/m) is a rational function of
                    // tan(a/m), and tan(a) one of tan(a/m) (the multiple-angle
                    // formula); restart with tan(a/m) in the place of tan(a)
                    self.newf = subs_seq(&self.newf, &self.concrete()?)?;
                    let y: Basic = unique_dummy("y");
                    let mut reps: Vec<(Basic, Basic)> = Vec::new();
                    for (index, m) in divide {
                        let Some(a) = self.extargs[index - 1].clone() else {
                            return Err(PolyError::NotImplemented("a tangent without argument".to_string()));
                        };
                        let multiple: Basic =
                            expand_trig(&tan(&mul(&[Basic::from_rational(Rat::from(m.clone())), y.clone()])?)?)?;
                        let part: Basic = tan(&mul(&[a.clone(), rat(&(Rat::ONE / Rat::from(m)))])?)?;
                        reps.push((tan(&a)?, xrep(&multiple, &[(tan(&y)?, part)])?));
                    }
                    self.newf = xrep(&self.newf, &reps)?;
                    return Ok(None);
                }
                if constant != Basic::zero() || ans.len() > 1 {
                    let mut factors: Vec<Basic> = Vec::new();
                    for (term, power) in &ans {
                        factors.push(pw(
                            term,
                            &mul(&[power.clone(), rat(&(Rat::ONE / Rat::from(Int::from(n))))])?,
                        )?);
                    }
                    let rad: Basic = mul(&factors)?;
                    let mut rule: Vec<(Basic, Basic)> = Vec::new();
                    for (exparg, p) in &others {
                        rule.push((
                            exp(exparg)?,
                            mul(&[exp(&mul(&[constant.clone(), p.clone()])?)?, pw(&rad, p)?])?,
                        ));
                    }
                    self.newf = xrep(&self.newf, &rule)?;
                    let mut back: Vec<(Basic, Basic)> = Vec::new();
                    for (t, f) in self.T.iter().rev().zip(self.Tfuncs.iter().rev()) {
                        back.push((t.clone(), f.apply(&self.x)?));
                    }
                    // (from the top of the tower down, one after the
                    // other: exp(t0*x) stands for exp(x*log(x)); SymPy
                    // substitutes them at once and leaves t0)
                    self.newf = subs_seq(&self.newf, &back)?;
                    return Ok(None);
                }
                return Err(PolyError::NotImplemented(
                    "Cannot integrate over algebraic extensions.".to_string(),
                ));
            }
            let darg: RationalFunction = self.darg(&arga, &argd)?;
            let t_new: Basic = self.next_t();
            let D: TowerPoly = TowerPoly::from_element_strict(&darg, &t_new)?.mul(&TowerPoly::monomial(
                &t_new,
                1,
                &RationalFunction::one(),
            ))?;
            self.push(&arg, Extension::Exp, D, t_new, Function::Exp, None)?;
            let mut rule: Vec<(Basic, Basic)> = Vec::new();
            for (exparg, p) in &others {
                rule.push((exp(exparg)?, pw(&self.t, p)?));
            }
            self.newf = xrep(&self.newf, &rule)?;
            new_extension = true;
        }
        Ok(Some(new_extension))
    }

    /// Push the generator `t_new == func(arg)` with the derivation `D` (`body`,
    /// if given, is the function of `x` the generator stands for, instead of
    /// `func(arg)`) (`_push`).
    fn push(
        &mut self,
        arg: &Basic,
        ext: Extension,
        D: TowerPoly,
        t_new: Basic,
        func: Function,
        body: Option<&Basic>,
    ) -> PolyResult<()> {
        self.t = t_new.clone();
        self.T.push(t_new);
        self.extargs.push(Some(arg.clone()));
        self.exts.push(Some(ext));
        self.D.push(D);
        let i: Basic = if self.dummy {
            unique_dummy("i")
        } else {
            crate::core::symbol::Symbol::new("i", &[]).0
        };
        let body: Basic = match body {
            Some(body) => crate::core::subs::subs(body, &self.x, &i)?,
            None => crate::functions::apply_function(func, &[crate::core::subs::subs(arg, &self.x, &i)?])?,
        };
        self.Tfuncs.push(TFunc { var: i, body });
        Ok(())
    }

    fn concrete(&self) -> PolyResult<Vec<(Basic, Basic)>> {
        let mut out: Vec<(Basic, Basic)> = Vec::new();
        for (t, f) in self.T.iter().rev().zip(self.Tfuncs.iter().rev()) {
            out.push((t.clone(), f.apply(&self.x)?));
        }
        Ok(out)
    }

    fn log_part(&mut self, logs: &[Basic]) -> PolyResult<bool> {
        let mut new_extension: bool = false;
        let logargs: Vec<Basic> = logs.iter().map(|i| i.args()[0].clone()).collect();
        for arg in crate::core::sorting::ordered(logargs) {
            let (arga, argd) = frac_in_expr(&arg, &self.t, false)?;
            if let Some((_ans, u, constant)) = crate::integrals::risch::prde::is_deriv_k(&arga, &argd, self)? {
                // (a generator 2*atanh(u) of atanh_part() is labelled Log but is
                // not the logarithm of its argument)
                let position: Option<usize> = if u.is_symbol() && u != self.x {
                    self.T.iter().position(|t| *t == u)
                } else {
                    None
                };
                let is_log_generator: bool = match position {
                    Some(k) => {
                        crate::core::expr::is(&constant, crate::core::assumptions::Predicate::positive) == Some(true)
                            && self.exts[k - 1] == Some(Extension::Log)
                            && is_fn(&self.Tfuncs[k - 1].apply(&self.x)?, &[Function::Log])
                    }
                    None => false,
                };
                if is_log_generator {
                    self.newf = xrep(&self.newf, &[(log(&arg)?, add(&[log(&constant)?, u])?)])?;
                    continue;
                }
                let branch_const: Basic = unique_dummy("log_branch");
                let concrete: Vec<(Basic, Basic)> = self.concrete()?;
                let difference: Basic = add(&[
                    log(&subs_seq(&arg, &concrete)?)?,
                    mul(&[int(-1), subs_seq(&u, &concrete)?])?,
                ])?;
                self.backsubs
                    .push((branch_const.clone(), subs_seq(&difference, &self.backsubs)?));
                self.newf = xrep(&self.newf, &[(log(&arg)?, add(&[branch_const, u])?)])?;
                continue;
            }
            let darg: RationalFunction = self.darg(&arga, &argd)?;
            let t_new: Basic = self.next_t();
            let D: TowerPoly = TowerPoly::from_element_strict(&darg.div(&element(&arg)?)?, &t_new)?;
            self.push(&arg, Extension::Log, D, t_new, Function::Log, None)?;
            self.newf = xrep(&self.newf, &[(log(&arg)?, self.t.clone())])?;
            new_extension = true;
        }
        Ok(new_extension)
    }

    fn tan_part(&mut self, tans: &[Basic]) -> PolyResult<bool> {
        let mut new_extension: bool = false;
        let mut split: Vec<(Basic, Vec<(Basic, Basic)>)> = Vec::new();
        for ti in tans {
            let (c, g) = independent_terms(&ti.args()[0], &self.T)?;
            match split.iter_mut().find(|(k, _)| *k == g) {
                Some(entry) => entry.1.push((ti.clone(), c)),
                None => split.push((g, vec![(ti.clone(), c)])),
            }
        }
        let keys: Vec<Basic> = split.iter().map(|(k, _)| k.clone()).collect();
        for (g, others) in integer_powers(&keys)? {
            let (ga, gd) = frac_in_expr(&g, &self.t, false)?;
            let tang: Basic = match crate::integrals::risch::prde::tangent_terms(&ga, &gd, self)? {
                None => {
                    let darg: RationalFunction = self.darg(&ga, &gd)?;
                    let t_new: Basic = self.next_t();
                    let one: RationalFunction = RationalFunction::one();
                    let zero: RationalFunction = RationalFunction::zero();
                    let D: TowerPoly = TowerPoly::from_element_strict(&darg, &t_new)?
                        .mul(&TowerPoly::from_list(&[one.clone(), zero, one], &t_new))?;
                    self.push(&g, Extension::Tan, D, t_new, Function::Tan, None)?;
                    new_extension = true;
                    self.t.clone()
                }
                Some((terms, constant)) => {
                    // tan(g) == tan(Sum(ri*theta_i) + const), where each
                    // tan(theta_i) is in the field (a tangent generator, the
                    // argument of an arc-tangent generator, or, with sqrt(-1) in
                    // the field, -I*(u - 1)/(u + 1) for an exponential u)
                    let mut n: Int = Int::from(1);
                    for (_, r) in &terms {
                        n = integer_lcm(&n, &crate::numbers::denom(r));
                    }
                    if n != Int::from(1) {
                        return Err(PolyError::NotImplemented(format!(
                            "Cannot integrate over algebraic extensions (tan({}) is algebraic of degree {} over the tower).",
                            g, n
                        )));
                    }
                    let tanterms: Vec<(Basic, Basic)> = terms.into_iter().map(|(value, r)| (value, rat(&r))).collect();
                    tan_combination(&tanterms, &constant)?
                }
            };
            for (gi, p) in others {
                let entries: Vec<(Basic, Basic)> = split
                    .iter()
                    .find(|(k, _)| *k == gi)
                    .map(|(_, v)| v.clone())
                    .unwrap_or_default();
                for (tanatom, c) in entries {
                    let value: Basic = tan_combination(&[(tang.clone(), p.clone())], &c)?;
                    self.newf = xrep(&self.newf, &[(tanatom, value)])?;
                }
            }
        }
        Ok(new_extension)
    }

    fn atan_part(&mut self, atans: &[Basic]) -> PolyResult<bool> {
        let mut new_extension: bool = false;
        let mut args: Vec<Basic> = Vec::new();
        for i in atans {
            if !args.contains(&i.args()[0]) {
                args.push(i.args()[0].clone());
            }
        }
        for arg in crate::core::sorting::ordered(args) {
            let (arga, argd) = frac_in_expr(&arg, &self.t, false)?;
            if let Some((_ans, u)) = crate::integrals::risch::prde::is_deriv_k_atan(&arga, &argd, self)? {
                let branch_const: Basic = unique_dummy("atan_branch");
                let concrete: Vec<(Basic, Basic)> = self.concrete()?;
                let difference: Basic = add(&[
                    atan(&subs_seq(&arg, &concrete)?)?,
                    mul(&[int(-1), subs_seq(&u, &concrete)?])?,
                ])?;
                self.backsubs
                    .push((branch_const.clone(), subs_seq(&difference, &self.backsubs)?));
                self.newf = xrep(&self.newf, &[(atan(&arg)?, add(&[branch_const, u])?)])?;
                continue;
            }
            let darg: RationalFunction = self.darg(&arga, &argd)?;
            let t_new: Basic = self.next_t();
            let e: RationalFunction = element(&arg)?;
            let D: TowerPoly =
                TowerPoly::from_element_strict(&darg.div(&e.mul(&e)?.add(&RationalFunction::one())?)?, &t_new)?;
            self.push(&arg, Extension::Atan, D, t_new, Function::Atan, None)?;
            self.newf = xrep(&self.newf, &[(atan(&arg)?, self.t.clone())])?;
            new_extension = true;
        }
        Ok(new_extension)
    }

    /// The logarithmic extensions of the hyperbolic arc-tangents and
    /// arc-cotangents (`_atanh_part`).
    ///
    /// `atanh(u)` and `acoth(u)` have the derivative `Du/(1 - u**2)`, half the
    /// logarithmic derivative of `a == (1 + u)/(1 - u)` (for `acoth`, `a == (u +
    /// 1)/(u - 1)`): `2*atanh(u)` is a primitive over the tower with
    /// `D(2*atanh(u)) == Da/a`, a logarithmic monomial for the structure
    /// theorems (Bronstein, Theorem 9.3.1). The new generator `t` stands for
    /// `2*atanh(u)` (its `TFunc`), with the argument `a` and the type `Log`, and
    /// `atanh(u)` is replaced by `t/2`. The equality `t == log(a)` itself holds
    /// only off the cuts of `atanh` (for real `u < -1` they differ by
    /// `2*pi*I`), so it is not used: `log_part` does not identify a user's
    /// `log(a)` with `t`. If `2*atanh(u)` is already in the tower up to a
    /// constant, `atanh(u)` is replaced by half its expression there plus an
    /// opaque constant, restored exactly on backsubstitution.
    fn atanh_part(&mut self, atanhs: &[Basic]) -> PolyResult<bool> {
        let mut new_extension: bool = false;
        let half: Basic = small_rational(1, 2);
        for h in crate::core::sorting::ordered(atanhs.to_vec()) {
            if !self.newf.has(&h) {
                continue;
            }
            let u: Basic = h.args()[0].clone();
            let func: Function = if is_fn(&h, &[Function::Atanh]) {
                Function::Atanh
            } else {
                Function::Acoth
            };
            let below: Basic = if func == Function::Atanh {
                add(&[Basic::one(), mul(&[int(-1), u.clone()])?])?
            } else {
                add(&[u.clone(), int(-1)])?
            };
            let arg: Basic = cancel_expr(&mul(&[add(&[Basic::one(), u.clone()])?, pw(&below, &int(-1))?])?)?;
            let (arga, argd) = frac_in_expr(&arg, &self.t, false)?;
            if let Some((_, v, _)) = crate::integrals::risch::prde::is_deriv_k(&arga, &argd, self)? {
                // h - v/2 is locally constant wherever the functions are
                // defined: integrate with an opaque constant in its place
                let branch_const: Basic = unique_dummy("atanh_branch");
                let concrete: Vec<(Basic, Basic)> = self.concrete()?;
                let difference: Basic = add(&[
                    crate::functions::apply_function(func, &[subs_seq(&u, &concrete)?])?,
                    mul(&[small_rational(-1, 2), subs_seq(&v, &concrete)?])?,
                ])?;
                self.backsubs
                    .push((branch_const.clone(), subs_seq(&difference, &self.backsubs)?));
                self.newf = xrep(&self.newf, &[(h, add(&[mul(&[half.clone(), v])?, branch_const])?)])?;
                continue;
            }
            let darg: RationalFunction = self.darg(&arga, &argd)?;
            let t_new: Basic = self.next_t();
            let D: TowerPoly = TowerPoly::from_element_strict(&darg.div(&element(&arg)?)?, &t_new)?;
            // the generator is 2*atanh(u), not log(arg)
            let body: Basic = mul(&[int(2), crate::functions::apply_function(func, &[u])?])?;
            self.push(&arg, Extension::Log, D, t_new, Function::Log, Some(&body))?;
            self.newf = xrep(&self.newf, &[(h, mul(&[half.clone(), self.t.clone()])?)])?;
            new_extension = true;
        }
        Ok(new_extension)
    }

    /// `reset`: the tower back to `x` alone.
    pub fn reset(&mut self) {
        self.t = self.x.clone();
        self.T = vec![self.x.clone()];
        self.D = vec![TowerPoly::one(&self.x)];
        self.level = -1;
        self.exts = Vec::new();
        self.extargs = Vec::new();
        self.ts = 0;
        self.backsubs = Vec::new();
        // the branch constants log(a**b) - b*log(a) among them (rewrite_logs)
        self.power_branches = Vec::new();
        self.Tfuncs = Vec::new();
        self.newf = self.f.clone();
    }

    /// The indices (from 1) of the extensions of a type (`indices`).
    pub fn indices(&self, extension: Extension) -> Vec<usize> {
        self.exts
            .iter()
            .enumerate()
            .filter(|(_, e)| **e == Some(extension))
            .map(|(i, _)| i + 1)
            .collect()
    }

    fn at(&self, level: i64) -> usize {
        (self.T.len() as i64 + level) as usize
    }

    /// `increment_level`.
    pub fn increment_level(&mut self) -> PolyResult<()> {
        if self.level >= -1 {
            return Err(PolyError::Value(
                "The level of the differential extension cannot be incremented any further.".to_string(),
            ));
        }
        self.level += 1;
        let i: usize = self.at(self.level);
        self.t = self.T[i].clone();
        self.d = self.D[i].clone();
        self.case = self.cases[i];
        Ok(())
    }

    /// `decrement_level`.
    pub fn decrement_level(&mut self) -> PolyResult<()> {
        if self.level <= -(self.T.len() as i64) {
            return Err(PolyError::Value(
                "The level of the differential extension cannot be decremented any further.".to_string(),
            ));
        }
        self.level -= 1;
        let i: usize = self.at(self.level);
        self.t = self.T[i].clone();
        self.d = self.D[i].clone();
        self.case = self.cases[i];
        Ok(())
    }

    /// Move to the level `level` (between -1 and `-len(self.T)`) (`set_level`).
    pub fn set_level(&mut self, level: i64) -> PolyResult<()> {
        while self.level < level {
            self.increment_level()?;
        }
        while self.level > level {
            self.decrement_level()?;
        }
        Ok(())
    }

    /// The derivation of the `i`-th generator as an element of the field.
    pub fn derivation_of(&self, i: usize) -> PolyResult<RationalFunction> {
        self.D[i].as_element()
    }

    /// The back substitutions of the generators (`backsubstitutions`).
    pub fn backsubstitutions(&self) -> PolyResult<Vec<(Basic, Basic)>> {
        self.concrete()
    }

    /// `e` with the substitutions `backsubs` made in sequence; the terms with a branch
    /// constant `log(a**b) - b*log(a)` of `rewrite_logs` have their products expanded,
    /// when that makes the expression shorter, so that the `b*log(a)` of its value
    /// cancels against the other terms and the answer is written in the logarithm of
    /// the integrand: the integral of `log(x**(3/2))**2` is `x*log(x**(3/2))**2 -
    /// 3*x*log(x**(3/2)) + 9*x/2` (`substitute_back`).
    pub fn substitute_back(&self, e: &Basic) -> R {
        let mut e: Basic = e.clone();
        for (old, new) in &self.backsubs {
            let rule: [(Basic, Basic); 1] = [(old.clone(), new.clone())];
            let plain: Basic = subs_seq(&e, &rule)?;
            if !(self.power_branches.contains(old) && e.has(old)) {
                e = plain;
                continue;
            }
            let mut terms: Vec<Basic> = Vec::new();
            for term in crate::core::expr::terms_of(&e) {
                terms.push(if term.has(old) {
                    expand_products(&subs_seq(&term, &rule)?)?
                } else {
                    term
                });
            }
            let expanded: Basic = add(&terms)?;
            e = if ops(&expanded)? <= ops(&plain)? {
                expanded
            } else {
                plain
            };
        }
        Ok(e)
    }
}

/// Whether `log(a**b) == b*log(a)` for every `a` where both sides are defined: for a
/// rational `b` with `-1 < b <= 1` (`a**b` is `exp(b*log(a))` and `b*arg(a)` stays in
/// `(-pi, pi]`), not for `log(x**(3/2))` at `x == -1` (`_exact_log_of_power`).
fn exact_log_of_power(b: &Basic) -> bool {
    b.as_rational().is_some_and(|r| {
        let one: Rat = Rat::from(Int::from(1));
        -one.clone() < *r && *r <= one
    })
}

/// `e` with its products and positive integer powers of sums distributed, without
/// entering the arguments of functions (`_expand_products`).
fn expand_products(e: &Basic) -> R {
    let mut hints = crate::core::function::Hints::DEFAULT;
    hints.power_base = false;
    hints.power_exp = false;
    hints.log = false;
    let parts = || e.args().iter().map(expand_products).collect::<PolyResult<Vec<Basic>>>();
    if e.is_add() {
        return add(&parts()?);
    }
    if e.is_mul() {
        return crate::core::function::expand_with(&mul(&parts()?)?, false, hints);
    }
    if e.is_pow()
        && e.args()[1]
            .as_rational()
            .is_some_and(|n| n.is_int() && *n > Rat::from(Int::from(1)))
    {
        let power: Basic = pw(&expand_products(&e.args()[0])?, &e.args()[1])?;
        return crate::core::function::expand_with(&power, false, hints);
    }
    Ok(e.clone())
}

/// `e.as_independent(*T, as_Add=True)`: the terms free of the generators
/// and the others.
pub(crate) fn independent_terms(e: &Basic, t: &[Basic]) -> PolyResult<(Basic, Basic)> {
    let terms: Vec<Basic> = crate::core::expr::terms_of(e);
    let free: Vec<Basic> = terms.iter().filter(|a| !has_any(a, t)).cloned().collect();
    let dependent: Vec<Basic> = terms.iter().filter(|a| has_any(a, t)).cloned().collect();
    Ok((add(&free)?, add(&dependent)?))
}

/// The trigonometric functions of sums and multiples expanded (`expand_trig`).
pub(crate) fn expand_trig(e: &Basic) -> R {
    let mut hints = crate::core::function::Hints::DEFAULT;
    hints.mul = false;
    hints.multinomial = false;
    hints.power_base = false;
    hints.power_exp = false;
    hints.log = false;
    hints.trig = true;
    crate::core::function::expand_with(e, true, hints)
}

/// `tan(sum r_i y_i + c)` expanded, with `tan(y_i)` the given terms
/// (`_tan_combination`).
fn tan_combination(tanterms: &[(Basic, Basic)], c: &Basic) -> R {
    let ys: Vec<Basic> = tanterms.iter().map(|_| unique_dummy("y")).collect();
    let cd: Basic = unique_dummy("c");
    let mut parts: Vec<Basic> = Vec::new();
    for ((_, r), y) in tanterms.iter().zip(&ys) {
        parts.push(mul(&[r.clone(), y.clone()])?);
    }
    let mut arg: Basic = add(&parts)?;
    if *c != Basic::zero() {
        arg = add(&[arg, cd.clone()])?;
    }
    let new: Basic = expand_trig(&tan(&arg)?)?;
    let mut reps: Vec<(Basic, Basic)> = Vec::new();
    for ((i, _), y) in tanterms.iter().zip(&ys) {
        reps.push((tan(y)?, i.clone()));
    }
    reps.push((tan(&cd)?, tan(c)?));
    xrep(&new, &reps)
}

/// `s, t` with `s a + t b == c` and `deg s < deg b` (`gcdex_diophantine`).
pub fn gcdex_diophantine(a: &TowerPoly, b: &TowerPoly, c: &TowerPoly) -> PolyResult<(TowerPoly, TowerPoly)> {
    let (mut s, g) = a.half_gcdex(b)?;
    s = s.mul(&c.exquo(&g)?)?;
    if !s.is_zero() && s.degree(None) >= b.degree(None) {
        s = s.div(b)?.1;
    }
    let t: TowerPoly = c.sub(&s.mul(a)?)?.exquo(b)?;
    Ok((s, t))
}

/// `f` as a fraction of polynomials in `t` from an element (`frac_in`).
pub fn frac_in(g: &RationalFunction, t: &Basic, cancel: bool) -> PolyResult<(TowerPoly, TowerPoly)> {
    let fa = TowerPoly::from_element(&g.numerator()?, t)?;
    let fd = TowerPoly::from_element(&g.denominator()?, t)?;
    let (Some(fa), Some(fd)) = (fa, fd) else {
        return Err(PolyError::Value(format!(
            "Could not turn {} into a fraction in {}.",
            g, t
        )));
    };
    if cancel {
        return fa.cancel(&fd);
    }
    Ok((fa, fd))
}

/// [`frac_in`] of an expression.
pub fn frac_in_expr(f: &Basic, t: &Basic, cancel: bool) -> PolyResult<(TowerPoly, TowerPoly)> {
    let g: RationalFunction = element(f)?;
    if g.gens.iter().any(|v| v != t && v.has(t)) {
        return Err(PolyError::Value(format!(
            "Could not turn {} into a fraction in {}.",
            f, t
        )));
    }
    frac_in(&g, t, cancel)
}

/// [`frac_in`] of a fraction of polynomials.
pub fn frac_in_pair(fa: &TowerPoly, fd: &TowerPoly, t: &Basic, cancel: bool) -> PolyResult<(TowerPoly, TowerPoly)> {
    frac_in(&fa.as_element()?.div(&fd.as_element()?)?, t, cancel)
}

/// An element of `K[t, 1/t]` (`LaurentPolynomial`).
#[derive(Clone, Debug, PartialEq)]
pub struct LaurentPolynomial {
    pub coefficients: BTreeMap<i64, RationalFunction>,
    pub gen: Basic,
}

impl LaurentPolynomial {
    pub fn new(coefficients: BTreeMap<i64, RationalFunction>, gen: &Basic) -> Self {
        LaurentPolynomial {
            coefficients: coefficients.into_iter().filter(|(_, c)| !c.is_zero()).collect(),
            gen: gen.clone(),
        }
    }
    pub fn nth(&self, i: i64) -> RationalFunction {
        self.coefficients
            .get(&i)
            .cloned()
            .unwrap_or_else(RationalFunction::zero)
    }
    pub fn is_zero(&self) -> bool {
        self.coefficients.is_empty()
    }
    pub fn degree(&self) -> i64 {
        self.coefficients.keys().next_back().copied().unwrap_or(0)
    }
    pub fn low_degree(&self) -> i64 {
        self.coefficients.keys().next().copied().unwrap_or(0)
    }
    pub fn as_element(&self) -> PolyResult<RationalFunction> {
        let t: RationalFunction = RationalFunction::generator(&self.gen);
        let mut total: RationalFunction = RationalFunction::zero();
        for (i, c) in &self.coefficients {
            total = total.add(&c.mul(&t.pow(*i)?)?)?;
        }
        Ok(total)
    }
    pub fn as_expr(&self) -> R {
        self.as_element()?.as_expr()
    }
}

/// `p` as an element of `K[t, 1/t]` (`as_poly_1t`).
pub fn as_poly_1t(p: &RationalFunction, t: &Basic) -> PolyResult<LaurentPolynomial> {
    let (pa, pd) = frac_in(p, t, true)?;
    if !pd.is_monomial() {
        return Err(crate::error::polys_error(
            crate::error::PolysErrorKind::PolynomialError,
            format!("{} is not an element of K[{}, 1/{}].", p, t, t),
        ));
    }
    let k: i64 = pd.degree(None);
    let lc: RationalFunction = pd.LC().invert()?;
    let mut coefficients: BTreeMap<i64, RationalFunction> = BTreeMap::new();
    for (i, c) in pa.terms() {
        coefficients.insert(i as i64 - k, c.mul(&lc)?);
    }
    Ok(LaurentPolynomial::new(coefficients, t))
}

fn top(de: &DifferentialExtension, coefficient_d: bool) -> usize {
    let mut n: i64 = de.T.len() as i64 + de.level + 1;
    if coefficient_d {
        n -= 1;
    }
    n.max(0) as usize
}

/// The derivation of an element of the field (`derivation_element`).
pub fn derivation_element(
    a: &RationalFunction,
    de: &DifferentialExtension,
    coefficient_d: bool,
) -> PolyResult<RationalFunction> {
    let mut result: RationalFunction = RationalFunction::zero();
    for i in 0..top(de, coefficient_d) {
        let v: &Basic = &de.T[i];
        if !a.has(std::slice::from_ref(v)) {
            continue;
        }
        result = result.add(&de.derivation_of(i)?.mul(&a.diff(v)?)?)?;
    }
    Ok(result)
}

/// The derivation of a polynomial (`derivation`).
pub fn derivation(p: &TowerPoly, de: &DifferentialExtension, coefficient_d: bool) -> PolyResult<TowerPoly> {
    if coefficient_d && de.level <= -(de.T.len() as i64) {
        return Ok(TowerPoly::zero(&p.gen));
    }
    let n: usize = top(de, coefficient_d);
    let gen: Basic = p.gen.clone();
    let rep: Vec<RationalFunction> = p
        .rep
        .iter()
        .map(|c| {
            if c.is_zero() {
                Ok(c.clone())
            } else {
                derivation_element(c, de, coefficient_d)
            }
        })
        .collect::<PolyResult<_>>()?;
    let mut result: TowerPoly = TowerPoly::new(rep, &gen);
    if de.T[..n].contains(&gen) && p.degree(None) > 0 {
        let i: usize = de.T.iter().position(|t| *t == gen).expect("a generator");
        let mut d: TowerPoly = de.D[i].clone();
        if d.gen != gen {
            d = d.as_poly_strict(&gen)?;
        }
        result = result.add(&p.diff(None)?.mul(&d)?)?;
    }
    Ok(result)
}

/// The case of a derivation (`get_case`): `Base` for `Dt = 1` (`t = x`),
/// `Primitive` for `Dt` in `k`, `Exp` for `Dt = a*t` with `a` in `k`
/// (hyperexponential), `Tan` for `Dt = a*(t**2 + 1)` (hypertangent),
/// `OtherLinear` for `Dt = a*t + b` with `b != 0` and `OtherNonlinear` for `Dt`
/// of degree > 1 in `t` otherwise (Bronstein, Sections 5.1 and 5.10).
pub fn get_case(d: &TowerPoly, t: &Basic) -> Case {
    if !d.has(std::slice::from_ref(t)) {
        return if d.is_one() { Case::Base } else { Case::Primitive };
    }
    let d: TowerPoly = if d.gen != *t {
        d.as_poly_strict(t).unwrap_or_else(|_| d.clone())
    } else {
        d.clone()
    };
    let one: RationalFunction = RationalFunction::one();
    let zero: RationalFunction = RationalFunction::zero();
    // divisibility alone is not enough: t**2 is a multiple of t and
    // t*(t**2 + 1) of t**2 + 1 (they were Exp and Tan)
    let n: i64 = d.degree(Some(t));
    if n == 1 && d.rem(&TowerPoly::monomial(t, 1, &one)).is_ok_and(|r| r.is_zero()) {
        return Case::Exp;
    }
    if n == 2
        && d.rem(&TowerPoly::from_list(&[one.clone(), zero, one], t))
            .is_ok_and(|r| r.is_zero())
    {
        return Case::Tan;
    }
    if n > 1 {
        return Case::OtherNonlinear;
    }
    Case::OtherLinear
}

/// `p` as a polynomial in the current generator (`_in_t`).
pub fn in_t(p: &TowerPoly, de: &DifferentialExtension) -> PolyResult<TowerPoly> {
    if p.gen == de.t {
        Ok(p.clone())
    } else {
        p.as_poly_strict(&de.t)
    }
}

/// `(p_n, p_s)`: the normal and the special parts of `p` (`splitfactor`).
pub fn splitfactor(
    p: &TowerPoly,
    de: &DifferentialExtension,
    coefficient_d: bool,
) -> PolyResult<(TowerPoly, TowerPoly)> {
    let (p, gen): (TowerPoly, Basic) = if !de.T.contains(&p.gen) && !p.is_ground() {
        (p.clone(), p.gen.clone())
    } else {
        (in_t(p, de)?, de.t.clone())
    };
    let one: TowerPoly = TowerPoly::one(&gen);
    if p.is_zero() || p.degree(None) <= 0 {
        return Ok((p, one));
    }
    let dp: TowerPoly = derivation(&p, de, coefficient_d)?;
    if dp.is_zero() {
        return Ok((p, one));
    }
    let h: TowerPoly = p.gcd(&dp)?;
    let g: TowerPoly = p.gcd(&p.diff(None)?)?;
    let s: TowerPoly = h.exquo(&g)?;
    if s.degree(None) == 0 {
        return Ok((p, one));
    }
    let (q0, q1) = splitfactor(&p.exquo(&s)?, de, coefficient_d)?;
    Ok((q0, q1.mul(&s)?))
}

/// The square-free normal and special parts with their multiplicities
/// (`splitfactor_sqf`).
pub fn splitfactor_sqf(
    p: &TowerPoly,
    de: &DifferentialExtension,
    coefficient_d: bool,
) -> PolyResult<(Vec<(TowerPoly, usize)>, Vec<(TowerPoly, usize)>)> {
    let mut special: Vec<(TowerPoly, usize)> = Vec::new();
    let mut normal: Vec<(TowerPoly, usize)> = Vec::new();
    if p.is_zero() {
        return Ok((vec![(p.clone(), 1)], Vec::new()));
    }
    for (pi, i) in p.sqf_list_include() {
        let si: TowerPoly = pi.gcd(&derivation(&pi, de, coefficient_d)?)?;
        let ni: TowerPoly = pi.exquo(&si)?;
        if !si.is_one() {
            special.push((si, i));
        }
        if !ni.is_one() {
            normal.push((ni, i));
        }
    }
    Ok((normal, special))
}

/// `a/d = q + b/d_s + c/d_n` (`canonical_representation`).
pub fn canonical_representation(
    a: &TowerPoly,
    d: &TowerPoly,
    de: &DifferentialExtension,
) -> PolyResult<(TowerPoly, (TowerPoly, TowerPoly), (TowerPoly, TowerPoly))> {
    let l: RationalFunction = d.LC().invert()?;
    let (a, d) = (a.mul_ground(&l), d.mul_ground(&l));
    let (q, r) = a.div(&d)?;
    let (dn, ds) = splitfactor(&d, de, false)?;
    let (b, c) = gcdex_diophantine(&in_t(&dn, de)?, &in_t(&ds, de)?, &in_t(&r, de)?)?;
    Ok((q, (b, ds), (c, dn)))
}

/// Hermite's reduction (`hermite_reduce`): `((ga, gd), (r, d), (rra, rrd))`
/// with `a/d = D(ga/gd) + r/d + rra/rrd`, `d` square-free normal and
/// `rra/rrd` reduced.
pub fn hermite_reduce(
    a: &TowerPoly,
    d: &TowerPoly,
    de: &DifferentialExtension,
) -> PolyResult<((TowerPoly, TowerPoly), (TowerPoly, TowerPoly), (TowerPoly, TowerPoly))> {
    let (a, d) = (in_t(a, de)?, in_t(d, de)?);
    let l: RationalFunction = d.LC().invert()?;
    let (a, d) = (a.mul_ground(&l), d.mul_ground(&l));
    let (fp, fs, fn_) = canonical_representation(&a, &d, de)?;
    let (a, d) = fn_;
    let l: RationalFunction = d.LC().invert()?;
    let (mut a, d) = (a.mul_ground(&l), d.mul_ground(&l));
    let mut ga: TowerPoly = TowerPoly::zero(&de.t);
    let mut gd: TowerPoly = TowerPoly::one(&de.t);
    let dd: TowerPoly = derivation(&d, de, false)?;
    let mut dm: TowerPoly = d.gcd(&dd)?;
    let (ds, _) = d.div(&dm)?;
    while dm.degree(Some(&de.t)) > 0 {
        crate::timeout::check()?;
        let ddm: TowerPoly = derivation(&dm, de, false)?;
        let dm2: TowerPoly = dm.gcd(&ddm)?;
        let (dms, _) = dm.div(&dm2)?;
        let ds_ddm: TowerPoly = ds.mul(&ddm)?;
        let (ds_ddm_dm, _) = ds_ddm.div(&dm)?;
        let (b, c) = gcdex_diophantine(&ds_ddm_dm.neg(), &dms, &a)?;
        let db: TowerPoly = derivation(&b, de, false)?;
        let (ds_dms, _) = ds.div(&dms)?;
        a = c.sub(&db.mul(&ds_dms)?)?;
        ga = ga.mul(&dm)?.add(&b.mul(&gd)?)?;
        gd = gd.mul(&dm)?;
        let (x, y) = ga.cancel(&gd)?;
        ga = x;
        gd = y;
        dm = dm2;
    }
    let (q, r) = a.div(&ds)?;
    let (ga, gd) = ga.cancel(&gd)?;
    let (r, d) = r.cancel(&ds)?;
    let rra: TowerPoly = q.mul(&fs.1)?.add(&fp.mul(&fs.1)?)?.add(&fs.0)?;
    let (rra, rrd) = rra.cancel(&fs.1)?;
    Ok(((ga, gd), (r, d), (rra, rrd)))
}

/// `(q, r)` with `p = Dq + r` and `deg r < deg Dt` (`polynomial_reduce`).
pub fn polynomial_reduce(p: &TowerPoly, de: &DifferentialExtension) -> PolyResult<(TowerPoly, TowerPoly)> {
    let mut p: TowerPoly = in_t(p, de)?;
    let mut q: TowerPoly = TowerPoly::zero(&de.t);
    let t: &Basic = &de.t;
    while p.degree(Some(t)) >= de.d.degree(Some(t)) {
        crate::timeout::check()?;
        let m: i64 = p.degree(Some(t)) - de.d.degree(Some(t)) + 1;
        let c: RationalFunction = p
            .LC()
            .div(&de.d.LC().mul(&RationalFunction::from_int(&Int::from(m)))?)?;
        let q0: TowerPoly = TowerPoly::monomial(t, m as usize, &c);
        q = q.add(&q0)?;
        p = p.sub(&derivation(&q0, de, false)?)?;
    }
    Ok((q, p))
}

fn unique_symbols(name: &str, n: usize) -> Vec<Basic> {
    (0..n).map(|i| unique_dummy(&format!("{}{}", name, i))).collect()
}

/// The principal parts of the Laurent series of `a/d` at all the zeros of a
/// factor `F` of multiplicity `n` of `d` (`laurent_series`): `(delta_a,
/// delta_d, H)`, `delta_a/delta_d` the sum of the principal parts (the part
/// `B/F**n` of the partial fraction decomposition `A/D == B/F**n + C/E` over
/// `k`, `D == E*F**n`) and `H` the polynomials `[H_1, ..., H_n]` of Theorem
/// 2.7.1: at each zero `alpha` of `F`, `H_j(alpha)` is the coefficient of `1/(t -
/// alpha)**(n - j + 1)`.
///
/// The Laurent series are the expansions in powers of `t - alpha` at the zeros
/// of `F` (algebraic over the field `k` below the top of the tower), an
/// algebraic notion in which the elements of `k` are constants. The derivative
/// of the algorithm is therefore the formal derivative `d/dt` of `k[t]`, not
/// the derivation `D` of the tower, and the zeros of special polynomials are
/// treated as the others.
///
/// `ValueError` when `F` is not square-free, or `F**n` does not divide `D`
/// exactly. This is `LaurentSeries` from Section 2.7 of Bronstein's book, over
/// the field `k` with the derivative `d/dt`.
pub fn laurent_series(
    a: &TowerPoly,
    d: &TowerPoly,
    big_f: &TowerPoly,
    n: usize,
    de: &DifferentialExtension,
) -> PolyResult<(TowerPoly, TowerPoly, Vec<TowerPoly>)> {
    // The algorithm of the book over K == k, x == t, ' == d/dt: every
    // derivative below is the formal one (TowerPoly::diff), which treats the
    // coefficients in k as constants.
    let (a, d, big_f) = (in_t(a, de)?, in_t(d, de)?, in_t(big_f, de)?);
    if big_f.degree(None) == 0 {
        return Ok((TowerPoly::zero(&de.t), TowerPoly::one(&de.t), Vec::new()));
    }
    let one: TowerPoly = TowerPoly::one(&de.t);
    let df: TowerPoly = big_f.diff(None)?;
    if big_f.gcd(&df)?.degree(None) > 0 {
        return Err(PolyError::Value(format!(
            "laurent_series() needs a square-free F, got {}.",
            big_f
        )));
    }
    let f_n: TowerPoly = big_f.pow(n);
    let (e, remainder) = d.div(&f_n)?;
    if !remainder.is_zero() || e.gcd(&big_f)?.degree(None) > 0 {
        return Err(PolyError::Value(format!(
            "{} is not the factor of multiplicity {} of {}.",
            big_f, n, d
        )));
    }
    let mut z_list: Vec<Basic> = unique_symbols("z", n);
    let z: Basic = unique_dummy("z");
    z_list.insert(0, z.clone());
    let zf: RationalFunction = RationalFunction::generator(&z);

    // the whole principal part B/F**n: B*E + C*F**n == A, deg(B) < deg(F**n)
    let (delta_a, _) = gcdex_diophantine(&e, &f_n, &a)?;

    let (mut ha, mut hd) = (a.clone(), e.mul_ground(&zf.pow(n as i64)?));
    let (b, _) = gcdex_diophantine(&e, &big_f, &one)?;
    let (c, _) = gcdex_diophantine(&df, &big_f, &one)?;
    let mut f_store: TowerPoly = big_f.clone();
    let mut v: Vec<RationalFunction> = Vec::new();
    let mut de_d_list: Vec<TowerPoly> = Vec::new();
    let mut h_list: Vec<TowerPoly> = Vec::new();
    for j in 0..n {
        // the jth derivative of z is substituted with (d**(j + 1)F/dt**(j + 1))/(j + 1)
        f_store = f_store.diff(None)?;
        v.push(
            f_store
                .as_element()?
                .div(&RationalFunction::from_int(&Int::from(j as i64 + 1)))?,
        );
        de_d_list.push(TowerPoly::ground(
            &RationalFunction::generator(&z_list[j + 1]),
            &z_list[j],
        )?);
    }
    let de_new: DifferentialExtension =
        DifferentialExtension::manual(de_d_list, Vec::new(), Vec::new(), None, None, None);
    for j in 0..n {
        crate::timeout::check()?;
        let z_e_ha: TowerPoly = e.pow(j + 1).mul(&ha)?.mul_ground(&zf.pow((n + j) as i64)?);
        let (pa, pd) = z_e_ha.cancel(&hd)?;
        let mut q: TowerPoly = pa.quo(&pd)?;
        for i in 0..=j {
            q = q.subs(&z_list[i], &v[i])?;
        }
        // ha/hd == h**(j)/j!; differentiate once more (in t and the
        // differential indeterminate z) and divide by j + 1, using the
        // quotient rule: (ha/hd)' == (hd*ha' - ha*hd')/hd**2.
        let dha: TowerPoly = hd
            .mul(&ha.diff(None)?)?
            .sub(&ha.mul(&hd.diff(None)?)?)?
            .add(&hd.mul(&derivation(&ha, &de_new, false)?)?)?
            .sub(&ha.mul(&derivation(&hd, &de_new, false)?)?)?;
        let dhd: TowerPoly = hd
            .pow(2)
            .mul_ground(&RationalFunction::from_int(&Int::from(j as i64 + 1)));
        ha = dha;
        hd = dhd;
        h_list.push(q.mul(&b.pow(1 + j))?.mul(&c.pow(n + j))?);
    }
    let (delta_a, delta_d) = delta_a.cancel(&f_n)?;
    Ok((delta_a, delta_d, h_list))
}

/// Whether `f == a/d` is a derivative in `k(t)` up to a polynomial: whether
/// there is `g` in `k(t)` with `f - Dg` in `k[t]` (`recognize_derivative`).
///
/// For `t == x` over the constants every polynomial is a derivative, and this
/// is the criterion of Section 2.9 of Bronstein's book. Over a monomial
/// extension the polynomial part of `f` is not examined: `tan(x)` gives true.
/// The answer is a decision in both directions:
///
/// 1. Hermite reduction (Section 5.3) gives `f == Dg + h + r` with `h` simple
///    and `r` reduced. If the proper part of `h` is not 0, `f` has a simple pole
///    at a normal prime `p` and the answer is false: if `w` has a pole at a
///    normal `p`, `Dw` has a pole of order at least 2 there.
/// 2. The special part of `r` is decided prime by prime, from the highest order
///    of the pole down. At a special `p` the derivative keeps the order of a
///    pole, so the leading coefficient of `w` solves a differential equation
///    over `k` whose homogeneous equation only has the solution 0: its solution
///    is unique, and when there is none `f` is not a derivative. For `t == exp`
///    these are Risch differential equations; for `t == tan` with `sqrt(-1)` not
///    in `k` the coupled systems of `IntegrateHypertangentReduced`, and with
///    `sqrt(-1)` in `k` the Risch differential equations at the two primes `t -+
///    sqrt(-1)`.
///
/// For the other monomials the special primes are those of
/// [`super::specials::special_primes_and_others`] (all of the first kind), with
/// the Risch differential equations `Db - m*u(beta)*b == a_m`, `u == Dp/p`, at
/// each `p == t - beta`, and in the residue field at a special polynomial of
/// higher degree with constant coefficients (`t**3 - 2`).
///
/// `NotImplementedError` when the special polynomials of the monomial are not
/// known, and when the solver of the Risch differential equation raises it.
pub fn recognize_derivative(a: &TowerPoly, d: &TowerPoly, de: &mut DifferentialExtension) -> PolyResult<bool> {
    let (a, d) = (in_t(a, de)?, in_t(d, de)?);
    let (a, d) = a.cancel(&d)?;
    let (_, (ha, _), (ra, rd)) = hermite_reduce(&a, &d, de)?;
    if !ha.is_zero() {
        // a simple pole at a normal prime: see 1. above
        return Ok(false);
    }
    let (_, sa) = ra.div(&rd)?;
    special_part_is_derivative(&sa, &rd, de)
}

/// Whether there is `w` in `k(t)` with `sa/sd - Dw` in `k[t]`, for a proper
/// `sa/sd` with a special denominator `sd` (step 2 of [`recognize_derivative`])
/// (`_special_part_is_derivative`).
fn special_part_is_derivative(sa: &TowerPoly, sd: &TowerPoly, de: &mut DifferentialExtension) -> PolyResult<bool> {
    if sa.is_zero() {
        return Ok(true);
    }
    let (mut ra, mut rd) = (sa.clone(), sd.clone());
    let betas: Vec<RationalFunction> = match de.case {
        Case::Exp => {
            let power: TowerPoly = TowerPoly::monomial(&de.t, sd.degree(None) as usize, &RationalFunction::one());
            if !sd.monic()?.sub(&power)?.is_zero() {
                // Sirr == {t} for a hyperexponential monomial (Theorem 5.1.2 of
                // Bronstein's book): another special factor t - beta, beta != 0,
                // has D(beta)/beta == Dt/t and makes t/beta a new constant
                return Err(PolyError::Value(format!(
                    "{} is a special polynomial of the hyperexponential monomial {} other than t: {} is not a monomial",
                    sd, de.t, de.t
                )));
            }
            vec![RationalFunction::zero()]
        }
        Case::Tan => {
            if !sqrt_minus_one_in_field(de, &[sa, sd]) {
                // sqrt(-1) not in k: the coupled systems of Section 5.10,
                // whose solutions are unique (see recognize_derivative)
                return Ok(integrate_hypertangent_reduced(sa, sd, de)?.2);
            }
            // sqrt(-1) in k: the special primes are t - I and t + I
            let i: RationalFunction = RationalFunction::imaginary_unit();
            vec![i.clone(), i.neg()]
        }
        _ => {
            // the other monomials: Sirr, all of the first kind
            // (NotImplementedError when it is not known); those of degree 2 or
            // more with constant coefficients in their residue field
            let (primes, others) = super::specials::special_primes_and_others(de, &[sa, sd])?;
            for other in &others {
                let Some((qa, qd, _)) = super::nonlinear::reduce_at_other_special(&ra, &rd, other, de)? else {
                    return Ok(false);
                };
                ra = qa;
                rd = qd;
            }
            primes.into_iter().map(|prime| prime.alpha).collect()
        }
    };
    for beta in &betas {
        let Some((qa, qd, _)) = reduce_at_linear_special_prime(&ra, &rd, beta, de)? else {
            return Ok(false);
        };
        ra = qa;
        rd = qd;
    }
    if !ra.rem(&rd)?.is_zero() {
        return Err(PolyError::Value(format!(
            "{}/{} has poles at primes other than the special ones of {}",
            sa, sd, de.t
        )));
    }
    Ok(true)
}

/// Whether `I` is in the field generated by the coefficients of the derivations
/// of the tower (up to the current level) and of `polys`: the field `k` of the
/// algorithms (the constants of the tower are those of the expressions it was
/// made of) (`_sqrt_minus_one_in_field`).
pub(crate) fn sqrt_minus_one_in_field(de: &DifferentialExtension, polys: &[&TowerPoly]) -> bool {
    super::cancellation::field_has_i(de, polys)
}

/// `(qa, qd, w)` with `ra/rd - Dw == qa/qd` without a pole at the special prime
/// `p == t - beta` (`beta` in `k` with `D(beta) == Dt(beta)`, so that `Dp == u*p`),
/// `w` a sum of terms `b/p**m` with `b` in `k`, or `None` when there is no such `w`
/// (also step 3 of [`super::nonlinear::integrate_other_monomial`])
/// (`_reduce_at_linear_special_prime`).
///
/// `D(b/p**m) == (Db - m*u*b)/p**m`, so the coefficient of `p**-m` of `Dw` at the
/// highest order `m` of its pole is `Db - m*u(beta)*b`: the Risch differential
/// equation `Db - m*u(beta)*b == c` over `k` for the coefficient `c` of `ra/rd`
/// is solved for each order from the highest down. Its homogeneous equation has
/// only the solution 0 when `t` is a monomial over `k` and `beta` is `0` for `t
/// == exp` or `+-sqrt(-1)` for `t == tan`: a solution `b != 0` would make `t`
/// algebraic over `k`. For the other monomials it has only 0 when `p` is of the
/// first kind (no nonzero multiple of `u(beta)` is a logarithmic derivative in `k`),
/// which [`super::specials::degree_one_special_primes`] guarantees. So the solution
/// is unique, and a missing one is
/// conclusive: no `w` in `k(t)` (nor over an algebraic extension of `k` by
/// constants) makes `ra/rd - Dw` free of the pole at `p`.
pub(crate) fn reduce_at_linear_special_prime(
    ra: &TowerPoly,
    rd: &TowerPoly,
    beta: &RationalFunction,
    de: &mut DifferentialExtension,
) -> PolyResult<Option<(TowerPoly, TowerPoly, RationalFunction)>> {
    let p: TowerPoly = TowerPoly::from_list(&[RationalFunction::one(), beta.neg()], &de.t);
    // Dp/p (Dp == Dt - D(beta)): beta is a constant or any element of k with
    // D(beta) == Dt(beta) (a special point of a Riccati monomial)
    let (u, remainder) = derivation(&p, de, false)?.div(&p)?;
    if !remainder.is_zero() {
        return Err(PolyError::Value(format!(
            "{} is not a special polynomial of {}",
            p, de.t
        )));
    }
    let u_beta: RationalFunction = u.eval(beta);
    let (mut ra, mut rd) = ra.cancel(rd)?;
    let mut w: RationalFunction = RationalFunction::zero();
    loop {
        crate::timeout::check()?;
        let mut m: i64 = 0;
        let mut rest: TowerPoly = rd.clone();
        while rest.degree(None) > 0 {
            let (q, r) = rest.div(&p)?;
            if !r.is_zero() {
                break;
            }
            rest = q;
            m += 1;
        }
        if m == 0 {
            return Ok(Some((ra, rd, w)));
        }
        // the coefficient of p**-m in the expansion of ra/rd at beta (ra and p
        // are coprime)
        let c: RationalFunction = ra.eval(beta).div(&rest.eval(beta))?;
        let slope: RationalFunction = u_beta.mul(&RationalFunction::from_int(&Int::from(-m)))?;
        let solved = super::rde::below(de, |de| {
            let (fa, fd) = frac_in(&slope, &de.t, true)?;
            let (ga, gd) = frac_in(&c, &de.t, true)?;
            match super::rde::risch_de(&fa, &fd, &ga, &gd, de) {
                Ok((ba, bd)) => Ok(Some(quotient(&ba, &bd)?)),
                Err(e) if is_non_elementary(&e) => Ok(None),
                Err(e) => Err(e),
            }
        })?;
        let Some(b) = solved else { return Ok(None) };
        // ra/rd -= D(b/p**m)
        let ba: TowerPoly = TowerPoly::ground(&b, &de.t)?;
        let bd: TowerPoly = p.pow(m as usize);
        w = w.add(&quotient(&ba, &bd)?)?;
        let dba: TowerPoly = bd
            .mul(&derivation(&ba, de, false)?)?
            .sub(&ba.mul(&derivation(&bd, de, false)?)?)?;
        let dbd: TowerPoly = bd.pow(2);
        let (na, nd) = ra.mul(&dbd)?.sub(&dba.mul(&rd)?)?.cancel(&rd.mul(&dbd)?)?;
        ra = na;
        rd = nd;
    }
}

/// [`integrate_hypertangent_reduced`] when `sqrt(-1)` is in `k`: `t**2 + 1 ==
/// (t - I)*(t + I)` splits into two special primes, and the principal part at
/// each is removed by the Risch differential equations of
/// [`reduce_at_linear_special_prime`] (the coupled systems of the book need
/// `sqrt(-1)` not in `k`). When one of them has no solution, `p - Dq` has no
/// elementary integral over `k(t)`: by Liouville's theorem an elementary
/// integral would write it `Dv + sum c_j Du_j/u_j` over `K(t)`, `K` an algebraic
/// extension of `k` by constants, where the logarithmic derivatives have no
/// pole at a special prime, so `v` would remove the principal part there
/// (`_hypertangent_reduced_split`).
fn hypertangent_reduced_split(
    pa: &TowerPoly,
    pd: &TowerPoly,
    de: &mut DifferentialExtension,
) -> PolyResult<(TowerPoly, TowerPoly, bool)> {
    let (mut ra, mut rd) = (pa.clone(), pd.clone());
    let mut q: RationalFunction = RationalFunction::zero();
    let i: RationalFunction = RationalFunction::imaginary_unit();
    for beta in [i.clone(), i.neg()] {
        let Some((na, nd, w)) = reduce_at_linear_special_prime(&ra, &rd, &beta, de)? else {
            let (qa, qd) = frac_in(&q, &de.t, true)?;
            return Ok((qa, qd, false));
        };
        ra = na;
        rd = nd;
        q = q.add(&w)?;
    }
    if rd.degree(None) > 0 {
        return Err(PolyError::Value(format!(
            "{}/{} is not reduced (the denominator must divide a power of t**2 + 1).",
            pa, pd
        )));
    }
    let (qa, qd) = frac_in(&q, &de.t, true)?;
    Ok((qa, qd, true))
}

/// Whether `f == a/d` is `Dv/v` for some `v` in `k(t)*`: false is conclusive,
/// true is in the cases listed below (`recognize_log_derivative`).
///
/// If `f == Dv/v`, then `f` is simple and all the roots of its Rothstein-Trager
/// resultant are integers (Section 5.12 of Bronstein's book). Then `v == w*prod
/// S_e**e*s` with `w` in `k*`, `S_e == gcd(d, a - e*Dd)` the factor of `d` where
/// the residue is `e`, and `s` a product of powers of special polynomials, so `g
/// == f - sum e*DS_e/S_e` is a polynomial which must be `Dw/w + Ds/s`:
///
/// - `t == x` over the constants: `g == 0`;
/// - `t` primitive: `g` in `k` and the logarithmic derivative of an element of
///   `k*` (decided by the recursion into `k`);
/// - `t` hypertangent, `sqrt(-1)` not in `k`: `g == 2*m*eta*t + Dw/w`, so the
///   coefficient of `t` over `2*eta` must be an integer and the constant term a
///   logarithmic derivative in `k` (the recursion);
/// - `t` hyperexponential: `g` must be in `k`, and then `g == Dw/w + m*eta` is
///   the parametric problem of Section 7.3, not decided here: true;
/// - `t` hypertangent with `sqrt(-1)` in `k`: `g` of degree at most 1 with the
///   coefficient of `t` an integer multiple of `eta`, then the parametric
///   problem: true;
/// - other monomials: true after the residue conditions.
pub fn recognize_log_derivative(a: &TowerPoly, d: &TowerPoly, de: &mut DifferentialExtension) -> PolyResult<bool> {
    let z: Basic = unique_dummy("z");
    let (a, d) = (in_t(a, de)?, in_t(d, de)?);
    let (a, d) = a.cancel(&d)?;
    let (polynomial, a) = a.div(&d)?;
    let pz: RationalFunction = RationalFunction::generator(&z);
    let dd: TowerPoly = derivation(&d, de, false)?;
    if d.gcd(&dd)?.degree(Some(&de.t)) > 0 {
        return Ok(false);
    }
    let q: TowerPoly = a.sub(&dd.mul_ground(&pz))?;
    let (res, _) = d.resultant_prs(&q)?;
    let r: TowerPoly = TowerPoly::from_element_strict(&res, &z)?;
    let (np, sp) = splitfactor_sqf(&r, de, true)?;
    if np.iter().any(|(s, _)| s.degree(None) > 0) {
        return Ok(false);
    }
    let mut residues: Vec<RationalFunction> = Vec::new();
    for (s, _) in sp {
        let found: Vec<RationalFunction> = super::rde::rational_roots(&s)?;
        if found.len() as i64 != s.degree(None) || !found.iter().all(|j| j.is_integer()) {
            return Ok(false);
        }
        residues.extend(found);
    }
    // g == f - sum e*D(S_e)/S_e, a polynomial (the proper parts agree: they
    // are simple with the same residues)
    let mut g: RationalFunction = polynomial.as_element()?.add(&quotient(&a, &d)?)?;
    for e in &residues {
        let s: TowerPoly = d.gcd(&a.sub(&dd.mul_ground(e))?)?;
        if s.degree(None) > 0 {
            g = g.sub(&quotient(&derivation(&s, de, false)?, &s)?.mul(e)?)?;
        }
    }
    let Some(p) = TowerPoly::from_element(&g, &de.t)? else {
        // not reached (see above); true is the safe answer of a filter
        return Ok(true);
    };
    match de.case {
        // v == w*prod S_e**e with w a constant: g == 0
        Case::Base => Ok(p.is_zero()),
        Case::Primitive => {
            if p.degree(None) > 0 {
                return Ok(false);
            }
            log_derivative_below(&p.nth(0), de)
        }
        Case::Exp => Ok(p.degree(None) <= 0),
        Case::Tan => {
            if p.degree(None) > 1 {
                return Ok(false);
            }
            let eta: RationalFunction = de.d.exquo(&t2_plus_1(&de.t))?.as_element()?;
            if sqrt_minus_one_in_field(de, &[&a, &d, &polynomial]) {
                // g == (e1 + e2)*eta*t + sqrt(-1)*(e1 - e2)*eta + Dw/w
                return Ok(p.nth(1).div(&eta)?.is_integer());
            }
            // g == 2*m*eta*t + Dw/w
            let twice: RationalFunction = eta.mul(&RationalFunction::from_int(&Int::from(2)))?;
            if !p.nth(1).div(&twice)?.is_integer() {
                return Ok(false);
            }
            log_derivative_below(&p.nth(0), de)
        }
        Case::OtherLinear | Case::OtherNonlinear => Ok(true),
    }
}

/// [`recognize_log_derivative`] of `g` in the field `k` below the current level
/// (`_log_derivative_below`).
fn log_derivative_below(g: &RationalFunction, de: &mut DifferentialExtension) -> PolyResult<bool> {
    if g.is_zero() {
        return Ok(true);
    }
    super::rde::below(de, |de| {
        let (ga, gd) = frac_in(g, &de.t, true)?;
        recognize_log_derivative(&ga, &gd, de)
    })
}

/// The Lazard-Rioboo-Rothstein-Trager resultant reduction
/// (`residue_reduce`): the pairs `(s, h)` of the logarithmic part
/// `sum_{s(a) = 0} a log(h(a, t))` and whether the rest is in the field.
pub fn residue_reduce(
    a: &TowerPoly,
    d: &TowerPoly,
    de: &DifferentialExtension,
    z: Option<&Basic>,
    invert: bool,
) -> PolyResult<(Vec<(TowerPoly, TowerPoly)>, bool)> {
    let z: Basic = z.cloned().unwrap_or_else(|| unique_dummy("z"));
    let (a, d) = (in_t(a, de)?, in_t(d, de)?);
    let (a, d) = a.cancel(&d)?;
    let lc: RationalFunction = d.LC().invert()?;
    let (a, d) = (a.mul_ground(&lc), d.mul_ground(&lc));
    if a.is_zero() {
        return Ok((Vec::new(), true));
    }
    let (_, a) = a.div(&d)?;
    let pz: RationalFunction = RationalFunction::generator(&z);
    let dd: TowerPoly = derivation(&d, de, false)?;
    let q: TowerPoly = a.sub(&dd.mul_ground(&pz))?;
    let (res, prs) = if dd.degree(Some(&de.t)) <= d.degree(Some(&de.t)) {
        d.resultant_prs(&q)?
    } else {
        q.resultant_prs(&d)?
    };
    let mut r_map: BTreeMap<i64, TowerPoly> = BTreeMap::new();
    for element in prs {
        r_map.insert(element.degree(None), element);
    }
    let mut h_list: Vec<(TowerPoly, TowerPoly)> = Vec::new();
    let r: TowerPoly = TowerPoly::from_element_strict(&res, &z)?;
    let (np, sp) = splitfactor_sqf(&r, de, true)?;
    for (s, i) in sp {
        if i as i64 == d.degree(Some(&de.t)) {
            h_list.push((s.monic()?, d.clone()));
            continue;
        }
        let Some(found) = r_map.get(&(i as i64)) else { continue };
        let mut h: TowerPoly = found.clone();
        let s: TowerPoly = s.monic()?;
        let h_lc: TowerPoly = TowerPoly::from_element_strict(&h.LC(), &z)?;
        for (a_, j) in h_lc.sqf_list_include() {
            let g: TowerPoly = a_.gcd(&s)?;
            h = h.exquo(&TowerPoly::ground(&g.as_element()?.pow(j as i64)?, &de.t)?)?;
        }
        if invert {
            let h_lc_z: TowerPoly = TowerPoly::from_element_strict(&h.LC(), &z)?;
            let inv: TowerPoly = h_lc_z.invert(&s)?;
            let mut coeffs: Vec<RationalFunction> = vec![RationalFunction::one()];
            for coeff in &h.rep[1..] {
                if coeff.is_zero() {
                    coeffs.push(coeff.clone());
                    continue;
                }
                coeffs.push(modulo(coeff, &s, &z, Some(&inv))?.as_element()?);
            }
            h = TowerPoly::new(coeffs, &de.t);
        }
        h_list.push((s, h));
    }
    let b: bool = !np.iter().any(|(i, _)| i.has(&[de.t.clone(), z.clone()]));
    Ok((h_list, b))
}

/// `e mod s` in `z`, times `factor` (`_mod`).
fn modulo(e: &RationalFunction, s: &TowerPoly, z: &Basic, factor: Option<&TowerPoly>) -> PolyResult<TowerPoly> {
    let (n, d) = frac_in(e, z, false)?;
    let mut value: TowerPoly = if d.is_ground() {
        n.mul_ground(&d.LC().invert()?)
    } else {
        n.mul(&d.invert(s)?)?
    };
    if let Some(f) = factor {
        value = value.mul(f)?;
    }
    value.rem(s)
}

/// The logarithmic part as an expression: real logarithms and arc-tangents
/// by Rioboo's conversion where the tower is real, sums over the roots
/// otherwise (`residue_reduce_to_basic`).
pub fn residue_reduce_to_basic(h_list: &[(TowerPoly, TowerPoly)], de: &DifferentialExtension, z: &Basic) -> R {
    let i: Basic = crate::core::symbol::Dummy::new("i", &[]).0;
    let s: Vec<(Basic, Basic)> = de.backsubstitutions()?;
    let imaginary: Basic = Basic::imaginary_unit();
    let mut real_tower: bool = true;
    for f in &de.Tfuncs {
        if f.apply(&de.x)?.has(&imaginary) {
            real_tower = false;
        }
    }
    let mut result: Basic = Basic::zero();
    for (sa, h) in h_list {
        let mut real: Option<Basic> = None;
        let i_list: [Basic; 1] = [imaginary.clone()];
        if real_tower && !(sa.has(&i_list) || h.has(&i_list)) {
            real = super::rationaltools::log_to_real(&h.as_expr()?, &sa.as_expr()?, &de.t, z, false)?;
        }
        match real {
            Some(value) => result = add(&[result, subs_seq(&value, &s)?])?,
            None => {
                let body: Basic = subs_seq(
                    &xrep(&mul(&[i.clone(), log(&h.as_expr()?)?])?, &[(z.clone(), i.clone())])?,
                    &s,
                )?;
                let f: Basic = crate::core::subs::subs(&sa.as_expr()?, z, &i)?;
                result = add(&[
                    result,
                    crate::polys::rootoftools::root_sum(&f, Some((&i, &body)), Some(&i), true, false)?,
                ])?;
            }
        }
    }
    Ok(result)
}

/// `ValueError` unless the polynomials `s_i` of a result `H` of
/// [`residue_reduce`] have constant coefficients (once monic), that is constant
/// roots: only then is `D(a*log(S(a, t)))` equal to `a*DS(a, t)/S(a, t)` at a
/// root `a` (`_check_constant_roots`).
fn check_constant_roots(h_list: &[(TowerPoly, TowerPoly)], de: &DifferentialExtension) -> PolyResult<()> {
    for (sa, _) in h_list {
        let s: TowerPoly = sa.monic()?;
        if !derivation(&s, de, false)?.is_zero() {
            return Err(PolyError::Value(format!(
                "the roots of {} are not constants: {} is not a term of residue_reduce()",
                s, sa
            )));
        }
    }
    Ok(())
}

/// The derivative of the logarithmic part as a sum over the roots
/// (`residue_reduce_derivation`). A pair `(s, S)` where `s` has a coefficient
/// which is not a constant raises `ValueError`.
pub fn residue_reduce_derivation(h_list: &[(TowerPoly, TowerPoly)], de: &DifferentialExtension, z: &Basic) -> R {
    check_constant_roots(h_list, de)?;
    let i: Basic = crate::core::symbol::Dummy::new("i", &[]).0;
    let mut terms: Vec<Basic> = Vec::new();
    for (sa, h) in h_list {
        let ratio_: Basic = mul(&[derivation(h, de, false)?.as_expr()?, pw(&h.as_expr()?, &int(-1))?])?;
        let body: Basic = mul(&[i.clone(), xrep(&ratio_, &[(z.clone(), i.clone())])?])?;
        let f: Basic = crate::core::subs::subs(&sa.as_expr()?, z, &i)?;
        terms.push(crate::polys::rootoftools::root_sum(
            &f,
            Some((&i, &body)),
            Some(&i),
            true,
            false,
        )?);
    }
    add(&terms)
}

/// The derivative of the logarithmic part as an element of the field
/// (`_residue_derivation_element`).
pub fn residue_derivation_element(
    h_list: &[(TowerPoly, TowerPoly)],
    de: &DifferentialExtension,
    z: &Basic,
) -> PolyResult<RationalFunction> {
    check_constant_roots(h_list, de)?;
    let mut total: RationalFunction = RationalFunction::zero();
    for (sa, h) in h_list {
        total = total.add(&trace(sa, &derivation(h, de, false)?, h, z)?)?;
    }
    Ok(total)
}

/// `sum_{s(a) = 0} a num(a)/den(a)` by Newton's sums, through the inverse of
/// the denominator of `z*num/den` (in lowest terms) modulo `s` (`_trace`).
///
/// For a term `(s, S)` of [`residue_reduce`] (`num == DS`, `den == S`) the
/// summand has no pole at a root `a` of `s`: `s` has constant coefficients
/// (checked by [`check_constant_roots`]), so a factor `g(z)` of `s` dividing the
/// coefficients of `S` is a constant, `D(g*S1)/(g*S1) == DS1/S1` and the lowest
/// terms cancel it, and what remains of `S` is not 0 at `z == a`. A pole means
/// that `(s, S)` is not such a term: `ValueError`.
fn trace(sa: &TowerPoly, num: &TowerPoly, den: &TowerPoly, z: &Basic) -> PolyResult<RationalFunction> {
    let s: TowerPoly = sa.monic()?;
    let n: i64 = s.degree(None);
    if n <= 0 {
        return Ok(RationalFunction::zero());
    }
    let zf: RationalFunction = RationalFunction::generator(z);
    let s_t: TowerPoly = TowerPoly::new(s.rep.clone(), z);
    let summand: RationalFunction = num.as_element()?.mul(&zf)?.div(&den.as_element()?)?;
    let value: TowerPoly = match modulo(&summand, &s_t, z, None) {
        Ok(v) => v,
        Err(PolyError::Value(_)) => {
            return Err(PolyError::Value(format!(
                "the sum over the roots of {} of {} has a pole at a root: ({}, {}) is not a term of residue_reduce()",
                s, summand, sa, den
            )));
        }
        Err(e) => return Err(e),
    };
    let c: Vec<RationalFunction> = (0..=n).map(|k| s_t.nth(n - k)).collect();
    let mut p: Vec<RationalFunction> = vec![RationalFunction::from_int(&Int::from(n))];
    for k in 1..n {
        let mut acc: RationalFunction = c[k as usize].mul(&RationalFunction::from_int(&Int::from(k)))?;
        for j in 1..k {
            acc = acc.add(&c[j as usize].mul(&p[(k - j) as usize])?)?;
        }
        p.push(acc.neg());
    }
    let mut total: RationalFunction = RationalFunction::zero();
    for k in 0..n.min(value.degree(None) + 1) {
        total = total.add(&value.nth(k).mul(&p[k as usize])?)?;
    }
    Ok(total)
}

/// The integral of a polynomial in a primitive monomial
/// (`integrate_primitive_polynomial`): `(q, r, b)` with `p = Dq + r`, `b`
/// whether `r` is in the base field.
pub fn integrate_primitive_polynomial(
    p: &TowerPoly,
    de: &mut DifferentialExtension,
) -> PolyResult<(TowerPoly, TowerPoly, bool)> {
    let mut p: TowerPoly = in_t(p, de)?;
    let zero: TowerPoly = TowerPoly::zero(&de.t);
    let mut q: TowerPoly = TowerPoly::zero(&de.t);
    if !p.has(std::slice::from_ref(&de.t)) {
        return Ok((zero, p, true));
    }
    loop {
        crate::timeout::check()?;
        if !p.has(std::slice::from_ref(&de.t)) {
            return Ok((q, p, true));
        }
        let below: Basic = de.T[de.at(de.level - 1)].clone();
        let (dta, dtb) = frac_in_pair(&de.d, &TowerPoly::one(&de.d.gen), &below, false)?;
        de.decrement_level()?;
        let a: RationalFunction = p.LC();
        let outcome = (|| -> PolyResult<Option<((TowerPoly, TowerPoly), Vec<RationalFunction>)>> {
            let (aa, ad) = frac_in(&a, &de.t, false)?;
            super::prde::limited_integrate(&aa, &ad, &[(dta.clone(), dtb.clone())], de)
        })();
        de.increment_level()?;
        let ((ba, bd), c) = match outcome {
            Ok(Some(v)) => v,
            Ok(None) => return Ok((q, p, false)),
            Err(e) if is_non_elementary(&e) => return Ok((q, p, false)),
            Err(e) => return Err(e),
        };
        let m: i64 = p.degree(Some(&de.t));
        let q0: TowerPoly = TowerPoly::monomial(
            &de.t,
            (m + 1) as usize,
            &c[0].div(&RationalFunction::from_int(&Int::from(m + 1)))?,
        )
        .add(&TowerPoly::monomial(
            &de.t,
            m as usize,
            &ba.as_element()?.div(&bd.as_element()?)?,
        ))?;
        p = p.sub(&derivation(&q0, de, false)?)?;
        q = q.add(&q0)?;
    }
}

pub(crate) fn back(e: &RationalFunction, s: &[(Basic, Basic)]) -> R {
    subs_seq(&e.as_expr()?, s)
}

pub(crate) fn fraction_expr(a: &TowerPoly, d: &TowerPoly) -> R {
    if d.is_one() {
        return a.as_expr();
    }
    mul(&[a.as_expr()?, pw(&d.as_expr()?, &int(-1))?])
}

pub(crate) fn quotient(a: &TowerPoly, d: &TowerPoly) -> PolyResult<RationalFunction> {
    a.as_element()?.div(&d.as_element()?)
}

pub(crate) fn derivative_of_fraction(
    ga: &TowerPoly,
    gd: &TowerPoly,
    de: &DifferentialExtension,
) -> PolyResult<RationalFunction> {
    let top: TowerPoly = gd
        .mul(&derivation(ga, de, false)?)?
        .sub(&ga.mul(&derivation(gd, de, false)?)?)?;
    top.as_element()?.div(&gd.pow(2).as_element()?)
}

/// The integral of the rational function `p/q` of `x` (`ratint` of a pair).
pub(crate) fn ratint_pair(p: &Basic, q: &Basic, x: &Basic) -> R {
    let t: Basic = crate::core::symbol::Symbol::new("t", &[]).0;
    super::rationaltools::ratint(&super::rationaltools::Integrand::pair(p, q), x, &t, None)
}

pub(crate) fn non_elementary_integral(f: &Basic, x: &Basic) -> R {
    crate::integrals::integral::non_elementary(f, x)
}

/// The integral of an element of `k(t)` with `t` primitive
/// (`integrate_primitive`): `(ans, i, b)`, `i` the part left (a
/// `NonElementaryIntegral` when `b` is false).
pub fn integrate_primitive(
    a: &TowerPoly,
    d: &TowerPoly,
    de: &mut DifferentialExtension,
) -> PolyResult<(Basic, Basic, bool)> {
    let z: Basic = unique_dummy("z");
    let s: Vec<(Basic, Basic)> = de.backsubstitutions()?;
    let (g1, h, r) = hermite_reduce(a, d, de)?;
    let (g2, b) = residue_reduce(&h.0, &h.1, de, Some(&z), true)?;
    if !b {
        let ie: RationalFunction = quotient(a, d)?
            .sub(&derivative_of_fraction(&g1.0, &g1.1, de)?)?
            .sub(&residue_derivation_element(&g2, de, &z)?)?;
        let i: Basic = non_elementary_integral(&back(&ie, &s)?, &de.x)?;
        let ans: Basic = add(&[
            subs_seq(&fraction_expr(&g1.0, &g1.1)?, &s)?,
            residue_reduce_to_basic(&g2, de, &z)?,
        ])?;
        return Ok((ans, i, b));
    }
    let pe: RationalFunction = quotient(&h.0, &h.1)?
        .sub(&residue_derivation_element(&g2, de, &z)?)?
        .add(&quotient(&r.0, &r.1)?)?;
    let p: TowerPoly = TowerPoly::from_element_strict(&pe, &de.t)?;
    let (q, ip, b) = integrate_primitive_polynomial(&p, de)?;
    let ret: Basic = add(&[
        subs_seq(&add(&[fraction_expr(&g1.0, &g1.1)?, q.as_expr()?])?, &s)?,
        residue_reduce_to_basic(&g2, de, &z)?,
    ])?;
    let i: Basic = if !b {
        non_elementary_integral(&back(&ip.as_element()?, &s)?, &de.x)?
    } else {
        ip.as_element()?.as_expr()?
    };
    Ok((ret, i, b))
}

/// The terms `(i, v_i)` of the integral of a Laurent polynomial in a
/// hyperexponential monomial, by Risch differential equations
/// (`_hyperexponential_terms`).
fn hyperexponential_terms(
    p: &LaurentPolynomial,
    de: &mut DifferentialExtension,
) -> PolyResult<(Vec<(i64, RationalFunction)>, bool)> {
    let dtt: TowerPoly = de.d.exquo(&TowerPoly::monomial(&de.t, 1, &RationalFunction::one()))?;
    let mut terms: Vec<(i64, RationalFunction)> = Vec::new();
    let mut b: bool = true;
    if p.is_zero() {
        return Ok((terms, b));
    }
    de.decrement_level()?;
    let outcome = (|| -> PolyResult<()> {
        for i in p.low_degree()..=p.degree() {
            if i == 0 {
                continue;
            }
            crate::timeout::check()?;
            let a: RationalFunction = p.nth(i);
            let (aa, ad) = frac_in(&a, &de.t, true)?;
            let (ida, idd) = frac_in(
                &dtt.as_element()?.mul(&RationalFunction::from_int(&Int::from(i)))?,
                &de.t,
                true,
            )?;
            match super::rde::risch_de(&ida, &idd, &aa, &ad, de) {
                Ok((va, vd)) => {
                    let v: RationalFunction = quotient(&va, &vd)?;
                    if !v.is_zero() {
                        terms.push((i, v));
                    }
                }
                Err(e) if is_non_elementary(&e) => b = false,
                Err(e) => return Err(e),
            }
        }
        Ok(())
    })();
    de.increment_level()?;
    outcome?;
    Ok((terms, b))
}

/// The integral of a Laurent polynomial in a hyperexponential monomial
/// (`integrate_hyperexponential_polynomial`).
pub fn integrate_hyperexponential_polynomial(
    p: &LaurentPolynomial,
    de: &mut DifferentialExtension,
) -> PolyResult<(TowerPoly, TowerPoly, bool)> {
    let (terms, b) = hyperexponential_terms(p, de)?;
    let t1f: RationalFunction = RationalFunction::generator(&de.t);
    let mut q: RationalFunction = RationalFunction::zero();
    for (i, v) in terms {
        q = q.add(&v.mul(&t1f.pow(i)?)?)?;
    }
    let (qa, qd) = frac_in(&q, &de.t, false)?;
    Ok((qa, qd, b))
}

/// `sum v_k t**k` with one common denominator (`_laurent_expr`).
fn laurent_expr(terms: &[(i64, RationalFunction)], t: &Basic) -> PolyResult<(Basic, Basic)> {
    if terms.is_empty() {
        return Ok((Basic::zero(), Basic::one()));
    }
    let values: Vec<RationalFunction> = terms.iter().map(|(_, v)| v.clone()).collect();
    let (numerators, denominator) = super::tower::integral_pair(&values, &[RationalFunction::one()])?;
    let d: &RationalFunction = &denominator[0];
    let mut parts: Vec<Basic> = Vec::new();
    for ((k, _), n) in terms.iter().zip(&numerators) {
        parts.push(mul(&[n.as_expr()?, pw(t, &int(*k))?])?);
    }
    let total: Basic = add(&parts)?;
    if d.is_one() {
        return Ok((total, Basic::one()));
    }
    Ok((mul(&[total, pw(&d.as_expr()?, &int(-1))?])?, d.as_expr()?))
}

/// The integral of an element of `k(t)` with `t` hyperexponential
/// (`integrate_hyperexponential`), the special case of a vanishing
/// denominator as a `Piecewise` with `conds == "piecewise"`.
pub fn integrate_hyperexponential(
    a: &TowerPoly,
    d: &TowerPoly,
    de: &mut DifferentialExtension,
    conds: &str,
) -> PolyResult<(Basic, Basic, bool)> {
    let z: Basic = unique_dummy("z");
    let s: Vec<(Basic, Basic)> = de.backsubstitutions()?;
    let (g1, h, r) = hermite_reduce(a, d, de)?;
    let (g2, b) = residue_reduce(&h.0, &h.1, de, Some(&z), true)?;
    if !b {
        let ie: RationalFunction = quotient(a, d)?
            .sub(&derivative_of_fraction(&g1.0, &g1.1, de)?)?
            .sub(&residue_derivation_element(&g2, de, &z)?)?;
        let i: Basic = non_elementary_integral(&cancel_expr(&back(&ie, &s)?)?, &de.x)?;
        let ans: Basic = add(&[
            subs_seq(&fraction_expr(&g1.0, &g1.1)?, &s)?,
            residue_reduce_to_basic(&g2, de, &z)?,
        ])?;
        return Ok((ans, i, b));
    }
    let pe: RationalFunction = quotient(&h.0, &h.1)?
        .sub(&residue_derivation_element(&g2, de, &z)?)?
        .add(&quotient(&r.0, &r.1)?)?;
    let pp: LaurentPolynomial = as_poly_1t(&pe, &de.t)?;
    let (terms, b) = hyperexponential_terms(&pp, de)?;
    let t1f: RationalFunction = RationalFunction::generator(&de.t);
    let mut q: RationalFunction = RationalFunction::zero();
    for (k, v) in &terms {
        q = q.add(&v.mul(&t1f.pow(*k)?)?)?;
    }
    let (qa, qd) = frac_in(&q, &de.t, false)?;
    let i0: RationalFunction = pp.nth(0);
    let mut ret: Basic = add(&[
        subs_seq(&fraction_expr(&g1.0, &g1.1)?, &s)?,
        residue_reduce_to_basic(&g2, de, &z)?,
    ])?;
    let (qexpr, qd_expr) = laurent_expr(&terms, &de.t)?;
    let qexpr: Basic = subs_seq(&qexpr, &s)?;
    let qds: Basic = subs_seq(&qd_expr, &s)?;
    if conds == "piecewise"
        && !qds.free_symbols().contains(&de.x)
        && crate::core::expr::is(&qds, crate::core::assumptions::Predicate::zero) != Some(false)
        && exponent_vanishes(&qds, &subs_seq(&dtt(de)?.as_expr()?, &s)?)?
    {
        let inner: Basic = subs_seq(&pe.sub(&i0)?.subs(&de.t, &RationalFunction::one())?.as_expr()?, &s)?;
        let x: Basic = de.x.clone();
        let piece: Basic = crate::functions::elementary::piecewise::piecewise(&[
            (qexpr, crate::core::relational::ne(&qds, &Basic::zero())?),
            (
                risch_integrate(&inner, &x, None, "log", None, "piecewise")?,
                crate::core::logic::true_(),
            ),
        ])?;
        ret = add(&[ret, piece])?;
    } else {
        ret = add(&[ret, qexpr])?;
    }
    let i: Basic = if !b {
        let ie: RationalFunction = pe.sub(&derivative_of_fraction(&qa, &qd, de)?)?;
        non_elementary_integral(&back(&ie, &s)?, &de.x)?
    } else {
        i0.as_expr()?
    };
    Ok((ret, i, b))
}

/// `Dt/t` for the hyperexponential monomial `t`, in the field below
/// (`_dtt`).
fn dtt(de: &DifferentialExtension) -> PolyResult<RationalFunction> {
    de.d.exquo(&TowerPoly::monomial(&de.t, 1, &RationalFunction::one()))?
        .as_element()
}

/// Whether `Dt/t` vanishes wherever the denominator `qds` of the terms of
/// [`integrate_hyperexponential`] does: each irreducible factor of `qds`
/// divides the numerator of `Dt/t`. Only then is the exponential `t` (a
/// constant) taken for `1` where `qds` is zero (`exp(a*x)` at `a = 0`); a
/// denominator which vanishes for another reason (`exp(x)*exp(-a*x)`, `t =
/// exp(-a*x)` over `exp(x)`, with the denominator `a - 1`, where `t =
/// exp(-x)`) gets no case here (the bug: the case `exp(x)` at `a = 1`, where
/// the antiderivative is `x`) (`_exponent_vanishes`).
fn exponent_vanishes(qds: &Basic, dtt: &Basic) -> PolyResult<bool> {
    use crate::polys::polytools::{cancel, factor_list};
    use crate::simplify::radsimp::fraction;
    let (numerator, _) = fraction(&cancel(dtt, &[])?)?;
    if numerator == Basic::zero() {
        return Ok(true);
    }
    let (_, factors) = factor_list(qds, &[])?;
    for (f, _) in &factors {
        if f.free_symbols().is_empty() {
            continue;
        }
        let (_, d) = fraction(&cancel(&crate::core::mul::div(&numerator, f)?, &[])?)?;
        if !d.free_symbols().is_empty() {
            return Ok(false);
        }
    }
    Ok(true)
}

pub(crate) fn t2_plus_1(t: &Basic) -> TowerPoly {
    TowerPoly::from_list(
        &[
            RationalFunction::one(),
            RationalFunction::zero(),
            RationalFunction::one(),
        ],
        t,
    )
}

/// The integral of a polynomial in a hypertangent monomial
/// (`integrate_hypertangent_polynomial`): `(q, c)` with `p - Dq - c Dt/(t**2 + 1)`
/// in the base field.
///
/// `p - Dq` does not have an elementary integral over `k(t)` if `Dc != 0`,
/// whether `sqrt(-1)` is in `k` or not: the coefficients of `t` give `r1 ==
/// 2*c_1*eta` or, with the two special primes `t -+ sqrt(-1)`, `r1 == (c_1 +
/// c_2)*eta` with constants `c_1`, `c_2`, so `c` is a constant.
pub fn integrate_hypertangent_polynomial(
    p: &TowerPoly,
    de: &DifferentialExtension,
) -> PolyResult<(TowerPoly, TowerPoly)> {
    let (q, r) = polynomial_reduce(p, de)?;
    let a: TowerPoly = de.d.exquo(&t2_plus_1(&de.t))?;
    let c: TowerPoly = TowerPoly::ground(
        &r.nth(1)
            .div(&a.as_element()?.mul(&RationalFunction::from_int(&Int::from(2)))?)?,
        &de.t,
    )?;
    Ok((q, c))
}

/// The integral of a reduced element with a power of `t**2 + 1` as the
/// denominator (`integrate_hypertangent_reduced`), by coupled systems. When
/// `sqrt(-1)` is in `k`, `t**2 + 1` splits and `pd` may be any product of powers
/// of `t - I` and `t + I`: the principal parts at the two primes are removed one
/// at a time by Risch differential equations over `k`
/// ([`hypertangent_reduced_split`]).
pub fn integrate_hypertangent_reduced(
    pa: &TowerPoly,
    pd: &TowerPoly,
    de: &mut DifferentialExtension,
) -> PolyResult<(TowerPoly, TowerPoly, bool)> {
    let h2: TowerPoly = t2_plus_1(&de.t);
    let eta: RationalFunction = de.d.exquo(&h2)?.as_element()?;
    let (mut qa, mut qd) = (TowerPoly::zero(&de.t), TowerPoly::one(&de.t));
    let (pa, pd) = (in_t(pa, de)?, in_t(pd, de)?);
    let (mut pa, mut pd) = pa.cancel(&pd)?;
    if sqrt_minus_one_in_field(de, &[&pa, &pd]) {
        // t**2 + 1 splits: the primes t - I and t + I one at a time
        return hypertangent_reduced_split(&pa, &pd, de);
    }
    let tf: RationalFunction = RationalFunction::generator(&de.t);
    loop {
        crate::timeout::check()?;
        let m: i64 = super::rde::order_at(&pd, &h2, &de.t)?;
        if pd.degree(Some(&de.t)) != 2 * m {
            return Err(PolyError::Value(format!(
                "{}/{} is not reduced (the denominator must be a power of t**2 + 1).",
                pa, pd
            )));
        }
        if m <= 0 {
            return Ok((qa, qd, true));
        }
        let h: TowerPoly = pa.mul(&h2.pow(m as usize))?.exquo(&pd)?;
        let r: TowerPoly = h.rem(&h2)?;
        let (a, b) = (r.nth(1), r.nth(0));
        de.decrement_level()?;
        let outcome = (|| -> PolyResult<((TowerPoly, TowerPoly), (TowerPoly, TowerPoly))> {
            let f2 = frac_in(&eta.mul(&RationalFunction::from_int(&Int::from(2 * m)))?, &de.t, false)?;
            let g1 = frac_in(&a, &de.t, false)?;
            let g2 = frac_in(&b, &de.t, false)?;
            let zero = (TowerPoly::zero(&de.t), TowerPoly::one(&de.t));
            super::cde::coupled_de_system(&zero, &f2, &g1, &g2, de)
        })();
        de.increment_level()?;
        let ((ca, cd), (da, dd)) = match outcome {
            Ok(v) => v,
            Err(e) if is_non_elementary(&e) => return Ok((qa, qd, false)),
            Err(e) => return Err(e),
        };
        let c: RationalFunction = quotient(&ca, &cd)?;
        let d: RationalFunction = quotient(&da, &dd)?;
        let (q0a, q0d) = frac_in(&c.mul(&tf)?.add(&d)?.div(&h2.as_element()?.pow(m)?)?, &de.t, true)?;
        let dq0a: TowerPoly = q0d
            .mul(&derivation(&q0a, de, false)?)?
            .sub(&q0a.mul(&derivation(&q0d, de, false)?)?)?;
        let dq0d: TowerPoly = q0d.pow(2);
        let (npa, npd) = pa.mul(&dq0d)?.sub(&dq0a.mul(&pd)?)?.cancel(&pd.mul(&dq0d)?)?;
        pa = npa;
        pd = npd;
        let (nqa, nqd) = qa.mul(&q0d)?.add(&q0a.mul(&qd)?)?.cancel(&qd.mul(&q0d)?)?;
        qa = nqa;
        qd = nqd;
    }
}

/// The integral of an element of `k(t)` with `t` hypertangent
/// (`integrate_hypertangent`).
pub fn integrate_hypertangent(
    a: &TowerPoly,
    d: &TowerPoly,
    de: &mut DifferentialExtension,
) -> PolyResult<(Basic, Basic, bool)> {
    let z: Basic = unique_dummy("z");
    let s: Vec<(Basic, Basic)> = de.backsubstitutions()?;
    let (g1, h, r) = hermite_reduce(a, d, de)?;
    let (g2, b) = residue_reduce(&h.0, &h.1, de, Some(&z), true)?;
    if !b {
        let ie: RationalFunction = quotient(a, d)?
            .sub(&derivative_of_fraction(&g1.0, &g1.1, de)?)?
            .sub(&residue_derivation_element(&g2, de, &z)?)?;
        let i: Basic = non_elementary_integral(&back(&ie, &s)?, &de.x)?;
        let ans: Basic = add(&[
            subs_seq(&fraction_expr(&g1.0, &g1.1)?, &s)?,
            residue_reduce_to_basic(&g2, de, &z)?,
        ])?;
        return Ok((ans, i, b));
    }
    let mut pe: RationalFunction = quotient(&h.0, &h.1)?
        .sub(&residue_derivation_element(&g2, de, &z)?)?
        .add(&quotient(&r.0, &r.1)?)?;
    let (pa, pd) = frac_in(&pe, &de.t, true)?;
    let (q1a, q1d, b) = integrate_hypertangent_reduced(&pa, &pd, de)?;
    let mut ret: Basic = add(&[
        subs_seq(&add(&[fraction_expr(&g1.0, &g1.1)?, fraction_expr(&q1a, &q1d)?])?, &s)?,
        residue_reduce_to_basic(&g2, de, &z)?,
    ])?;
    pe = pe.sub(&derivative_of_fraction(&q1a, &q1d, de)?)?;
    if !b {
        return Ok((ret, non_elementary_integral(&back(&pe, &s)?, &de.x)?, b));
    }
    let pp: TowerPoly = TowerPoly::from_element_strict(&pe, &de.t)?;
    let (q2, c) = integrate_hypertangent_polynomial(&pp, de)?;
    ret = add(&[ret, subs_seq(&q2.as_expr()?, &s)?])?;
    let p: TowerPoly = pp.sub(&derivation(&q2, de, false)?)?;
    if derivation(&c, de, false)?.is_zero() {
        let c_elem: RationalFunction = c.as_element()?;
        let eta: RationalFunction = de.d.exquo(&t2_plus_1(&de.t))?.as_element()?;
        let logarithm: Basic = subs_seq(&log(&add(&[pw(&de.t, &int(2))?, Basic::one()])?)?, &s)?;
        ret = add(&[ret, mul(&[c_elem.as_expr()?, logarithm])?])?;
        let two: RationalFunction = RationalFunction::from_int(&Int::from(2));
        let i: Basic = p
            .as_element()?
            .sub(&c_elem.mul(&eta)?.mul(&RationalFunction::generator(&de.t))?.mul(&two)?)?
            .as_expr()?;
        return Ok((ret, i, true));
    }
    Ok((
        ret,
        non_elementary_integral(&back(&p.as_element()?, &s)?, &de.x)?,
        false,
    ))
}

/// The integral of an element of `k(t)` with `t` nonlinear and no special
/// polynomials (`integrate_nonlinear_no_specials`).
pub fn integrate_nonlinear_no_specials(
    a: &TowerPoly,
    d: &TowerPoly,
    de: &mut DifferentialExtension,
) -> PolyResult<(Basic, bool)> {
    let z: Basic = unique_dummy("z");
    let s: Vec<(Basic, Basic)> = de.backsubstitutions()?;
    let (g1, h, r) = hermite_reduce(a, d, de)?;
    let (g2, b) = residue_reduce(&h.0, &h.1, de, Some(&z), true)?;
    if !b {
        return Ok((
            add(&[
                subs_seq(&fraction_expr(&g1.0, &g1.1)?, &s)?,
                residue_reduce_to_basic(&g2, de, &z)?,
            ])?,
            b,
        ));
    }
    let pe: RationalFunction = quotient(&h.0, &h.1)?
        .sub(&residue_derivation_element(&g2, de, &z)?)?
        .add(&quotient(&r.0, &r.1)?)?;
    let p: TowerPoly = TowerPoly::from_element_strict(&pe, &de.t)?;
    let (q1, q2) = polynomial_reduce(&p, de)?;
    let b: bool = !q2.has(std::slice::from_ref(&de.t));
    let ret: Basic = add(&[
        back(&quotient(&g1.0, &g1.1)?.add(&q1.as_element()?)?, &s)?,
        residue_reduce_to_basic(&g2, de, &z)?,
    ])?;
    Ok((ret, b))
}

// ---------------------------------------------------------------------
// the half-angle tangents back to sines and cosines

pub(crate) fn sincos_unsupported(e: &PolyError) -> bool {
    unsupported_constant(e)
        || matches!(e, PolyError::ZeroDivision(_))
        || matches!(e, PolyError::Polys(crate::error::PolysErrorKind::PolynomialError, _))
}

/// A polynomial in `s` and `c` over the tower field, the monomials as
/// `(deg s, deg c)` (SymPy's `PolyRing(TOWER, ['s', 'c'])`, lex).
type Bivariate = BTreeMap<(usize, usize), RationalFunction>;

fn bivariate(e: &Basic, s: &Basic, c: &Basic) -> PolyResult<Bivariate> {
    let mut terms: Bivariate = BTreeMap::new();
    let p: TowerPoly = TowerPoly::from_expr(e, s)?;
    for (i, cs) in p.terms() {
        let q: TowerPoly = TowerPoly::from_element_strict(&cs, c)?;
        for (j, cc) in q.terms() {
            terms.insert((i, j), cc);
        }
    }
    Ok(terms)
}

fn bivariate_expr(f: &Bivariate, s: &Basic, c: &Basic) -> R {
    let mut summands: Vec<Basic> = Vec::new();
    for ((i, j), v) in f {
        summands.push(mul(&[
            v.as_expr()?,
            pw(s, &Basic::int(*i as i64))?,
            pw(c, &Basic::int(*j as i64))?,
        ])?);
    }
    add(&summands)
}

/// The division of `p` by `d` in the lex order (`PolyElement.div` by one
/// divisor): `(quotient, remainder)`.
fn bivariate_div(p: &Bivariate, d: &Bivariate) -> PolyResult<(Bivariate, Bivariate)> {
    let (&(ds, dc), dlc) = d
        .iter()
        .next_back()
        .ok_or_else(|| PolyError::ZeroDivision("polynomial division".to_string()))?;
    let mut p: Bivariate = p.clone();
    let mut q: Bivariate = BTreeMap::new();
    let mut r: Bivariate = BTreeMap::new();
    while let Some((&(ps, pc), plc)) = p.iter().next_back() {
        crate::timeout::check()?;
        let plc: RationalFunction = plc.clone();
        if ps >= ds && pc >= dc {
            let k: (usize, usize) = (ps - ds, pc - dc);
            let coeff: RationalFunction = plc.div(dlc)?;
            let entry: RationalFunction = q.get(&k).cloned().unwrap_or_else(RationalFunction::zero).add(&coeff)?;
            q.insert(k, entry);
            for (&(a, b), v) in d {
                let m: (usize, usize) = (a + k.0, b + k.1);
                let value: RationalFunction = p
                    .get(&m)
                    .cloned()
                    .unwrap_or_else(RationalFunction::zero)
                    .sub(&v.mul(&coeff)?)?;
                if value.is_zero() {
                    p.remove(&m);
                } else {
                    p.insert(m, value);
                }
            }
            p.remove(&(ps, pc));
        } else {
            r.insert((ps, pc), plc);
            p.remove(&(ps, pc));
        }
    }
    q.retain(|_, v| !v.is_zero());
    Ok((q, r))
}

fn ops(e: &Basic) -> PolyResult<i64> {
    crate::core::function::count_ops(e)
}

/// The first shortest sine/cosine form, unless the tangent form (the last
/// candidate) is strictly shorter.
fn pick<T: Clone>(cands: &[T], key: &dyn Fn(&T) -> PolyResult<i64>) -> PolyResult<T> {
    let n: usize = cands.len() - 1;
    let mut best: usize = 0;
    let mut best_key: i64 = key(&cands[0])?;
    for (i, c) in cands.iter().enumerate().take(n).skip(1) {
        let k: i64 = key(c)?;
        if k < best_key {
            best = i;
            best_key = k;
        }
    }
    if key(&cands[n])? < best_key {
        return Ok(cands[n].clone());
    }
    Ok(cands[best].clone())
}

struct HalfAngle<'a> {
    big_t: Basic,
    s: Basic,
    c: Basic,
    sincos: Vec<(Basic, Basic)>,
    tang: &'a Basic,
    x: Option<&'a Basic>,
}

impl HalfAngle<'_> {
    fn dropconst(&self, e: &Basic) -> R {
        match self.x {
            None => Ok(e.clone()),
            Some(x) => add(&crate::core::expr::terms_of(e)
                .into_iter()
                .filter(|i| i.has(x))
                .collect::<Vec<_>>()),
        }
    }

    fn poly_in(e: &Basic, gen: &Basic) -> PolyResult<TowerPoly> {
        TowerPoly::from_expr(e, gen)
    }

    /// The candidate forms of the rational function `e` of `T`: the
    /// sine/cosine forms, then the tangent form.
    fn forms(&self, e: &Basic, top: bool) -> PolyResult<Vec<Basic>> {
        let (big_t, s, c) = (&self.big_t, &self.s, &self.c);
        let fe: RationalFunction = element(e)?;
        let n0: TowerPoly = Self::poly_in(&fe.numerator()?.as_expr()?, big_t)?;
        let d0: TowerPoly = Self::poly_in(&fe.denominator()?.as_expr()?, big_t)?;
        let m: i64 = n0.degree(None).max(d0.degree(None));
        let one_c: Basic = add(&[Basic::one(), c.clone()])?;
        let cleared = |p: &TowerPoly| -> R {
            let mut summands: Vec<Basic> = Vec::new();
            for (k, coeff) in p.terms() {
                summands.push(mul(&[
                    coeff.as_expr()?,
                    pw(s, &Basic::int(k as i64))?,
                    pw(&one_c, &Basic::int(m - k as i64))?,
                ])?);
            }
            add(&summands)
        };
        let (n, d) = (cleared(&n0)?, cleared(&d0)?);
        let mut cands: Vec<Basic> = Vec::new();
        for (lin, other) in [(s, c), (c, s)] {
            let g: TowerPoly = Self::poly_in(
                &add(&[pw(lin, &Basic::int(2))?, pw(other, &Basic::int(2))?, Basic::int(-1)])?,
                lin,
            )?;
            let mut nl: TowerPoly = Self::poly_in(&n, lin)?.rem(&g)?;
            let mut dl: TowerPoly = Self::poly_in(&d, lin)?.rem(&g)?;
            cands.push(mul(&[nl.as_expr()?, pw(&dl.as_expr()?, &Basic::int(-1))?])?);
            if dl.degree(Some(lin)) == 1 {
                let (d1, d0_) = (dl.nth(1), dl.nth(0));
                let conj: Basic = add(&[d0_.as_expr()?, mul(&[Basic::int(-1), d1.as_expr()?, lin.clone()])?])?;
                nl = Self::poly_in(&mul(&[nl.as_expr()?, conj.clone()])?, lin)?.rem(&g)?;
                dl = Self::poly_in(&mul(&[dl.as_expr()?, conj])?, lin)?.rem(&g)?;
                cands.push(mul(&[nl.as_expr()?, pw(&dl.as_expr()?, &Basic::int(-1))?])?);
            }
        }
        let sc: [Basic; 2] = [s.clone(), c.clone()];
        let mut out: Vec<Basic> = Vec::new();
        for i in cands {
            let fi: RationalFunction = element(&i)?;
            let (ni, di) = (fi.numerator()?, fi.denominator()?);
            let mut i: Basic = if !di.has(&sc) {
                crate::core::function::expand_default(&fi.as_expr()?)?
            } else if top {
                let pn: Bivariate = bivariate(&ni.as_expr()?, s, c)?;
                let pd: Bivariate = bivariate(&di.as_expr()?, s, c)?;
                let (q, r) = bivariate_div(&pn, &pd)?;
                add(&[
                    crate::core::function::expand_default(&bivariate_expr(&q, s, c)?)?,
                    mul(&[bivariate_expr(&r, s, c)?, pw(&di.as_expr()?, &Basic::int(-1))?])?,
                ])?
            } else {
                mul(&[ni.as_expr()?, pw(&di.as_expr()?, &Basic::int(-1))?])?
            };
            i = xrep(&i, &self.sincos)?;
            if top {
                i = self.dropconst(&i)?;
            }
            out.push(i);
        }
        out.push(xrep(e, &[(big_t.clone(), self.tang.clone())])?);
        Ok(out)
    }

    fn rational(&self, e: &Basic, top: bool) -> R {
        pick(&self.forms(e, top)?, &|i: &Basic| ops(i))
    }

    /// `coeff*log(p)` up to a constant: a constant factor and a constant
    /// numerator are pulled out of `p`.
    fn logterm(&self, coeff: &Basic, p: &Basic) -> R {
        let strip = |q: &Basic| -> PolyResult<(Basic, Basic)> {
            let (n0, d0) = crate::core::expr::as_numer_denom(q)?;
            let mut n: Basic = crate::core::expr::primitive(&n0)?.1;
            let mut d: Basic = crate::core::expr::primitive(&d0)?.1;
            if let Some(x) = self.x {
                n = crate::core::expr::as_independent(
                    &crate::core::exprtools::factor_terms(&n, false, false, false, true)?,
                    x,
                    false,
                )?
                .1;
                d = crate::core::expr::as_independent(
                    &crate::core::exprtools::factor_terms(&d, false, false, false, true)?,
                    x,
                    false,
                )?
                .1;
                if !n.has(x) {
                    return Ok((Basic::int(-1), d));
                }
            }
            Ok((Basic::one(), mul(&[n, pw(&d, &Basic::int(-1))?])?))
        };
        let stripped: Vec<(Basic, Basic)> = self.forms(p, false)?.iter().map(strip).collect::<PolyResult<_>>()?;
        let (sgn, arg) = pick(&stripped, &|i: &(Basic, Basic)| ops(&i.1))?;
        mul(&[sgn, coeff.clone(), log(&arg)?])
    }

    fn rw(&self, e: &Basic) -> R {
        let big_t: &Basic = &self.big_t;
        if !e.has(big_t) {
            return Ok(e.clone());
        }
        let tl: [Basic; 1] = [big_t.clone()];
        if is_rational_function(e, &tl) {
            return self.rational(e, false);
        }
        let args: Vec<Basic> = e.args().to_vec();
        if e.is_add() || e.is_mul() {
            let mut rat: Vec<Basic> = Vec::new();
            let mut rest: Vec<Basic> = Vec::new();
            for i in args {
                if i.has(big_t) && is_rational_function(&i, &tl) {
                    rat.push(i);
                } else {
                    rest.push(self.rw(&i)?);
                }
            }
            if !rat.is_empty() {
                rest.push(self.rational(&if e.is_add() { add(&rat)? } else { mul(&rat)? }, false)?);
            }
            return if e.is_add() { add(&rest) } else { mul(&rest) };
        }
        if is_fn(e, &[Function::Atan])
            && crate::core::expr::polynomial_like(&args[0], &tl, crate::core::expr::PolynomialKind::Polynomial)
                == Some(true)
        {
            return xrep(e, &[(big_t.clone(), self.tang.clone())]);
        }
        let new: Vec<Basic> = args.iter().map(|i| self.rw(i)).collect::<PolyResult<_>>()?;
        crate::core::function::rebuild_evaluated(e, new)
    }

    fn top_level(&self, e: &Basic, x: &Basic) -> R {
        let big_t: &Basic = &self.big_t;
        let tl: [Basic; 1] = [big_t.clone()];
        let mut rats: Vec<Basic> = Vec::new();
        let mut logs: Vec<(Basic, Basic)> = Vec::new();
        let mut rest: Vec<Basic> = Vec::new();
        for i in crate::core::expr::terms_of(e) {
            let (coeff, l) = crate::core::expr::as_independent(&i, big_t, i.is_add())?;
            if !i.has(big_t) {
                rest.push(i);
            } else if is_rational_function(&i, &tl) {
                rats.push(i);
            } else if is_fn(&l, &[Function::Log])
                && crate::core::expr::polynomial_like(&l.args()[0], &tl, crate::core::expr::PolynomialKind::Polynomial)
                    == Some(true)
                && !coeff.has(x)
            {
                logs.push((coeff, l.args()[0].clone()));
            } else {
                rest.push(self.rw(&i)?);
            }
        }
        if !rats.is_empty() {
            rest.push(self.rational(&add(&rats)?, true)?);
        }
        let mut groups: Vec<(Basic, Vec<(Rat, Basic)>)> = Vec::new();
        'logs: for (coeff, p) in logs {
            for group in groups.iter_mut() {
                if let Some(r) = ratio(&coeff, &group.0)? {
                    group.1.push((r, p));
                    continue 'logs;
                }
            }
            if crate::core::printing::could_extract_minus_sign(&coeff) {
                groups.push((mul(&[Basic::int(-1), coeff])?, vec![(-Rat::ONE, p)]));
            } else {
                groups.push((coeff, vec![(Rat::ONE, p)]));
            }
        }
        for (r, items) in &groups {
            let mut separate_terms: Vec<Basic> = Vec::new();
            for (n, p) in items {
                separate_terms.push(self.logterm(&mul(&[r.clone(), rat(n)])?, p)?);
            }
            let separate: Basic = add(&separate_terms)?;
            let mut l: Int = Int::ONE;
            for (n, _) in items {
                l = integer_lcm(&l, &crate::numbers::denom(n));
            }
            let lr: Rat = Rat::from(l.clone());
            let mut factors: Vec<Basic> = Vec::new();
            for (n, p) in items {
                factors.push(pw(p, &rat(&(n * &lr)))?);
            }
            let combined: Basic = self.logterm(&mul(&[r.clone(), rat(&(Rat::ONE / lr))])?, &mul(&factors)?)?;
            if ops(&combined)? <= ops(&separate)? {
                rest.push(combined);
            } else {
                rest.push(separate);
            }
        }
        add(&rest)
    }
}

/// The rational functions of `tang == tan(theta/2)` in `expr` as rational
/// functions of `sin(theta)` and `cos(theta)` (`_half_angle_to_sincos`);
/// with `x`, `expr` is an antiderivative and may change by a constant.
fn half_angle_to_sincos(expr: &Basic, tang: &Basic, theta: &Basic, x: Option<&Basic>) -> R {
    let big_t: Basic = unique_dummy("T");
    let (s, c) = (unique_dummy("s"), unique_dummy("c"));
    let sincos: Vec<(Basic, Basic)> = vec![
        (
            s.clone(),
            crate::functions::apply_function(Function::Sin, std::slice::from_ref(theta))?,
        ),
        (
            c.clone(),
            crate::functions::apply_function(Function::Cos, std::slice::from_ref(theta))?,
        ),
    ];
    let h: HalfAngle = HalfAngle {
        big_t: big_t.clone(),
        s,
        c,
        sincos,
        tang,
        x,
    };
    let e: Basic = xrep(expr, &[(tang.clone(), big_t.clone())])?;
    let result = match x {
        None => h.rw(&e),
        Some(x) => h.top_level(&e, x),
    };
    match result {
        Err(err) if sincos_unsupported(&err) => xrep(&e, &[(big_t, tang.clone())]),
        other => other,
    }
}

impl DifferentialExtension {
    /// The half-angle tangents that `rewrite_trig` introduced back through
    /// the sines and cosines of the original angles (`restore_sincos`).
    pub fn restore_sincos(&self, expr: &Basic, drop_constants: bool) -> R {
        if self.sincos_args.is_empty() {
            return Ok(expr.clone());
        }
        let x: &Basic = &self.x;
        let mut s: Vec<(Basic, Basic)> = Vec::new();
        for (t, f) in self.T.iter().rev().zip(self.Tfuncs.iter().rev()) {
            s.push((t.clone(), f.apply(x)?));
        }
        let mut usertans: Vec<Basic> = atoms(&self.origf, &|e| is_fn(e, &[Function::Tan]));
        for i in atoms(&self.origf, &|e| is_fn(e, &[Function::Cot])) {
            usertans.push(tan(&i.args()[0])?);
        }
        let mut done: Vec<(Basic, Basic)> = Vec::new();
        let mut expr: Basic = expr.clone();
        for i in self.indices(Extension::Tan) {
            let Some(extarg) = &self.extargs[i - 1] else { continue };
            let mut g: Basic = subs_seq(extarg, &s)?;
            for (tang, theta) in &done {
                g = half_angle_to_sincos(&g, tang, theta, None)?;
            }
            let tang: Basic = tan(&g)?;
            let theta: Basic = mul(&[Basic::int(2), g])?;
            let mut matches: bool = false;
            for u in &self.sincos_args {
                let diff: Basic =
                    crate::core::function::expand_default(&add(&[u.clone(), mul(&[Basic::int(-1), theta.clone()])?])?)?;
                if !diff.has(x) {
                    matches = true;
                    break;
                }
            }
            if usertans.contains(&tang) || !matches {
                continue;
            }
            expr = half_angle_to_sincos(&expr, &tang, &theta, if drop_constants { Some(x) } else { None })?;
            done.push((tang, theta));
        }
        if drop_constants {
            expr = add(&crate::core::expr::terms_of(&expr)
                .into_iter()
                .filter(|i| i.has(x))
                .collect::<Vec<_>>())?;
        }
        Ok(expr)
    }
}

impl DifferentialExtension {
    /// The exponentials that `rewrite_hyperbolic` introduced back through the
    /// hyperbolic functions of the original arguments (`restore_hyperbolic`),
    /// wherever that is shorter (an identity). If `drop_constants`, `expr` is an
    /// antiderivative: its additive constants are dropped, and its logarithms
    /// with constant coefficients are centred (`log(exp(2*x) + 1) - x` becomes
    /// `log(cosh(x))`), which changes it by a locally constant function. `expr`
    /// must already be back-substituted.
    pub fn restore_hyperbolic(&self, expr: &Basic, drop_constants: bool) -> R {
        if self.hyperbolic_args.is_empty() {
            return Ok(expr.clone());
        }
        super::hyperbolic::exp_to_hyperbolic(expr, &self.hyperbolic_args, &self.x, drop_constants)
    }
}

/// `risch_integrate`: the antiderivative, with a `NonElementaryIntegral`
/// for the part proved not elementary.
///
/// `extension`, a [`DifferentialExtension`] of `f` built by the caller, is used instead
/// of a new one (a copy of it: the caller's stays at its level).
///
/// A logarithm of a power, `log(a**b)`, is `b*log(a) + c` in the tower with `c` a
/// constant which is locally constant (`2*pi*I` times an integer), restored exactly in
/// the answer, except for a rational `-1 < b <= 1` where `log(a**b) == b*log(a)`
/// (`docs/conventions.md`, "The logarithm of a power in the Risch algorithm"): the
/// verdict "nonelementary" is then the one for the regions where `c != 0`.
pub fn risch_integrate(
    f: &Basic,
    x: &Basic,
    extension: Option<DifferentialExtension>,
    handle_first: &str,
    rewrite_complex: Option<bool>,
    conds: &str,
) -> R {
    let _evaluating = crate::core::parameters::evaluating();
    let (result, i) = risch_integrate_separate(f, x, extension, handle_first, rewrite_complex, conds)?;
    add(&[result, i])
}

/// `e` with its floats replaced by their decimal values (`_rationalized`).
fn rationalized(e: &Basic) -> R {
    let mut rule: std::collections::HashMap<Basic, Basic> = std::collections::HashMap::new();
    for node in e.preorder() {
        if let (Some(value), Some(prec)) = (node.exact_value(), node.float_precision()) {
            let digits: usize = crate::core::float::prec_to_dps(prec).max(1) as usize;
            let (decimal, _) = crate::integrals::recognize::decimal_digits(value, digits);
            rule.insert(node.clone(), Basic::from_rational(decimal));
        }
    }
    crate::core::function::xreplace_evaluated(e, &rule)
}

/// The numeric coefficients of the terms of `e` as floats (`_floated`).
fn floated(e: &Basic) -> R {
    let mut terms: Vec<Basic> = Vec::new();
    for term in crate::core::expr::terms_of(e) {
        let (c, rest) = crate::core::expr::as_coeff_mul(&term);
        terms.push(match c.as_rational() {
            Some(value) => crate::core::mul::mul(&[Basic::float(value, 53), rest])?,
            None => term.clone(),
        });
    }
    add(&terms)
}

/// `f` with the exponentials and the powers `b**u` of a positive number `b` of
/// each product joined into one exponential: `2**x*exp(x)` is `exp(x*(1 +
/// log(2)))`, one monomial, where the exponents `x*log(2)` and `x` are two whose
/// ratio is not rational (not implemented) (`_joined_exponentials`).
fn joined_exponentials(f: &Basic, x: &Basic) -> R {
    use crate::core::assumptions::{is_number, Predicate};
    use crate::core::function::expand_default as expand;
    use crate::functions::elementary::exponential::{exp, log};
    let mut terms: Vec<Basic> = Vec::new();
    for term in crate::core::expr::terms_of(&expand(f)?) {
        let mut exponents: Vec<Basic> = Vec::new();
        let mut others: Vec<Basic> = Vec::new();
        for factor in crate::core::expr::factors_of(&term) {
            if factor.is_function(Function::Exp) && factor.has(x) {
                exponents.push(factor.args()[0].clone());
            } else if factor.is_pow()
                && factor.args()[1].has(x)
                && is_number(&factor.args()[0])
                && crate::core::expr::is(&factor.args()[0], Predicate::positive) == Some(true)
            {
                exponents.push(mul(&[factor.args()[1].clone(), log(&factor.args()[0])?])?);
            } else {
                others.push(factor);
            }
        }
        if exponents.len() < 2 {
            terms.push(term);
            continue;
        }
        let by_power: Basic =
            crate::simplify::radsimp::collect(&expand(&add(&exponents)?)?, std::slice::from_ref(x), None, None)?;
        others.push(exp(&by_power)?);
        terms.push(mul(&others)?);
    }
    add(&terms)
}

/// `risch_integrate_separate`: `(result, i)`, the elementary part and the
/// part proved not elementary.
pub fn risch_integrate_separate(
    f: &Basic,
    x: &Basic,
    extension: Option<DifferentialExtension>,
    handle_first: &str,
    rewrite_complex: Option<bool>,
    conds: &str,
) -> PolyResult<(Basic, Basic)> {
    if extension.is_none() && crate::settings::settings().assume_schanuel {
        // the antiderivatives found with Schanuel's conjecture are checked by
        // differentiation (constants): only the verdicts "nonelementary" depend on it
        let uses: u64 = super::constants::schanuel_uses();
        let (ans, rest) = integrate_separate(f, x, extension, handle_first, rewrite_complex, conds)?;
        super::constants::check_under_schanuel(f, x, Some(uses), &ans, &rest)?;
        return Ok((ans, rest));
    }
    integrate_separate(f, x, extension, handle_first, rewrite_complex, conds)
}

/// `_risch_integrate_separate`.
fn integrate_separate(
    f: &Basic,
    x: &Basic,
    extension: Option<DifferentialExtension>,
    handle_first: &str,
    rewrite_complex: Option<bool>,
    conds: &str,
) -> PolyResult<(Basic, Basic)> {
    if extension.is_none() && f.preorder().iter().any(|node| node.is_float()) {
        // SymPy's domain RR: the floats as their decimal rationals, the
        // coefficients of the answer as floats again
        let (exact, mut rest) =
            risch_integrate_separate(&rationalized(f)?, x, None, handle_first, rewrite_complex, conds)?;
        if matches!(rest.head(), Head::NonElementaryIntegral) {
            let function: Basic = if exact == Basic::zero() {
                f.clone()
            } else {
                floated(&rest.args()[0])?
            };
            rest = non_elementary_integral(&function, x)?;
        }
        return Ok((floated(&exact)?, rest));
    }
    if extension.is_none() && super::arcs::has_arcs(f, x) {
        // asin, acos, asinh, acosh (asec, ...) have algebraic derivatives:
        // integrated in the parameter of their conic
        return super::arcs::integrate_by_conic(f, x, handle_first, rewrite_complex, conds);
    }
    let by_hand: bool = extension.is_some();
    let mut de: DifferentialExtension = match extension {
        Some(e) => e,
        None => match DifferentialExtension::new(f, x, handle_first, true, rewrite_complex) {
            Err(error) if unsupported_constant(&error) => {
                let joined: Basic = joined_exponentials(f, x)?;
                if joined == *f {
                    // exponentials and tangents of algebraic functions: the
                    // Risch algorithm on the curve of the radicals
                    // (algebraic_exponential), before the changes of variable for
                    // one plain radicand (a cheap curve), after them otherwise
                    let mut found: Option<(Basic, Basic)> = integrate_algebraic_exponential(f, x, Stage::First)?;
                    if found.is_none() {
                        // roots of functions of x: a change of variable which
                        // makes the tower transcendental, or Trager's algorithm
                        found = super::algebraic::integrate_algebraic(f, x, handle_first, rewrite_complex, conds)?;
                    }
                    if found.is_none() {
                        found = integrate_algebraic_exponential(f, x, Stage::Last)?;
                    }
                    if found.is_none() {
                        // polynomials in logarithms (arcs) of algebraic functions
                        // over the curve of the radicals (algebraic_primitive)
                        found = integrate_primitive_over_curve(f, x, handle_first, conds)?;
                    }
                    return found.ok_or(error);
                }
                return risch_integrate_separate(&joined, x, None, handle_first, rewrite_complex, conds);
            }
            found => found?,
        },
    };
    if by_hand
        && !de
            .cases
            .iter()
            .any(|c| matches!(c, Case::OtherLinear | Case::OtherNonlinear))
        && super::parametric::has_unlabeled_monomials(&de)
    {
        // a tower given by hand, with primitive, hyperexponential or hypertangent
        // monomials which are not labeled (nonelementary ones such as erf or Ei):
        // parametric; towers with monomials of other kinds (Riccati, Airy) go to
        // nonlinear through the loop below
        return super::parametric::integrate_unlabeled(f, &mut de, conds);
    }
    integrate_tower(f, x, &mut de, by_hand, conds, false)
}

/// The part of the integral of `f` which the Risch algorithm finds elementary when the
/// whole is not: `(g, h)` with `f == D(g) + h`, `g` elementary and not 0, and `h` an
/// integrand with no elementary integral, the parts of `f` at which the algorithm failed,
/// level by level, in the tower of `f` (exponentials, logarithms, tangents and
/// arc-tangents). `None` when the integral of `f` is elementary ([`risch_integrate`] gives
/// it), when no elementary part is split off, when the tower of `f` is not transcendental,
/// or when the algorithm refuses.
///
/// At each level whose integral is not elementary, the remainder is split into the part
/// proved nonelementary there (non-constant residues, the coefficients `p_i*t**i` whose
/// Risch differential equations have no solution, the leading coefficients of a primitive
/// polynomial which fail the limited integration problem) and the part in the field below,
/// which is integrated on (see [`split_level`]). Then `h` has no elementary integral, since
/// `f` has none. The split is not canonical: `h` may take any derivative of the tower. `g`
/// is checked by differentiation.
///
/// `exp(x)*log(x) + exp(x)/x + exp(exp(x**2))` gives `(exp(x)*log(x), exp(exp(x**2)))`,
/// `x*exp(x) + exp(x)/x` gives `((x - 1)*exp(x), exp(x)/x)`, `exp(x**2)` and `x*exp(x)`
/// give `None` (`risch_integrate_partial`).
pub fn risch_integrate_partial(f: &Basic, x: &Basic) -> PolyResult<Option<(Basic, Basic)>> {
    let found: PolyResult<(Basic, Basic)> = DifferentialExtension::new(f, x, "log", true, None)
        .and_then(|mut de| integrate_tower(f, x, &mut de, false, "piecewise", true));
    let (ans, rest) = match found {
        Ok(found) => found,
        Err(e) if unsupported_constant(&e) => return Ok(None),
        Err(e) => return Err(e),
    };
    if !matches!(rest.head(), Head::NonElementaryIntegral) || ans == Basic::zero() {
        return Ok(None);
    }
    let h: Basic = rest.args()[0].clone();
    let integrand: Basic = add(&[f.clone(), mul(&[int(-1), h.clone()])?])?;
    if crate::integrals::indefinite::is_antiderivative(&ans, &integrand, x, &[])? != Some(true) {
        return Ok(None);
    }
    Ok(Some((ans, h)))
}

/// Whether the monomial `DE.T[index]` is labeled in `DE.exts`.
fn labeled_at(de: &DifferentialExtension, index: i64) -> bool {
    0 < index && index <= de.exts.len() as i64 && de.exts[index as usize - 1].is_some()
}

/// Whether the monomial of the current level is labeled in `DE.exts` (the exponential,
/// logarithm, tangent or arc-tangent of an element of the field below). Then by
/// Liouville's theorem an integrand of `k` has an elementary integral over `k(t)` if and
/// only if it has one over `k`: the level may be skipped (`_labeled_level`).
fn labeled_level(de: &DifferentialExtension) -> bool {
    labeled_at(de, de.T.len() as i64 + de.level)
}

/// Whether the case is `other_linear` or `other_nonlinear`.
fn is_other(case: Case) -> bool {
    matches!(case, Case::OtherLinear | Case::OtherNonlinear)
}

/// Whether the levels from the current one down are primitive, hyperexponential or
/// hypertangent (no `other_linear` or `other_nonlinear` monomial) with one of them not
/// labeled: the integration of [`super::parametric`] applies to the rest of the tower,
/// which finds the constants `c` of the terms `c*Dt` of the unlabeled monomials
/// (`_unlabeled_below`).
fn unlabeled_below(de: &DifferentialExtension) -> bool {
    let top: i64 = de.T.len() as i64 + de.level;
    if de.cases[1..=top as usize].iter().any(|c| is_other(*c)) {
        return false;
    }
    (1..=top).any(|i| !labeled_at(de, i))
}

/// The loop over the levels of [`risch_integrate_separate`], from the top down
/// (Bronstein's Section 5.2). A level whose monomial does not appear in the integrand is
/// skipped when that is exact: the labeled monomials (Liouville's theorem), the base field,
/// and the `other_linear` and `other_nonlinear` monomials just above `C(x)`, over which
/// every integrand has an elementary integral. Above another field the integrand of `k` is
/// integrated over `k(t)` all the same ([`super::nonlinear::integrate_other_monomial`]),
/// for the free directions of the monomial: `exp(x**2)` is `D(exp(x**2)*t)` with `Dt ==
/// -2*x*t + 1`. In a tower given by hand, the levels below an `other_*` one go to
/// [`super::parametric`] when they are primitive, hyperexponential or hypertangent with
/// one not labeled (whose constant `c` of `c*Dt` matters). A nonelementary verdict reached
/// past a level which could not be decided so (an unlabeled monomial with an `other_*` one
/// below it, an `other_*` one whose special polynomials are not known) proves nothing:
/// `NotImplementedError`.
///
/// With `partial` the levels where the integral is proved not elementary are split
/// ([`split_level`]): the part proved nonelementary is kept and the part in `k` integrated
/// further down, so that the elementary part returned is as large as the algorithm finds;
/// `f` is `D(ans)` plus the integrand of the nonelementary part either way
/// (`_integrate_tower`).
fn integrate_tower(
    f: &Basic,
    x: &Basic,
    de: &mut DifferentialExtension,
    manual: bool,
    conds: &str,
    partial: bool,
) -> PolyResult<(Basic, Basic)> {
    let (mut fa, mut fd) = (de.fa.clone(), de.fd.clone());
    let mut result: Basic = Basic::zero();
    // the parts of the integrand proved nonelementary at the levels above (partial), in
    // the functions of x
    let mut kept: Vec<Basic> = Vec::new();
    let mut unproved: Option<String> = None;
    let cases: Vec<Case> = de.cases.iter().rev().copied().collect();
    let some_other: bool = cases.iter().any(|c| is_other(*c));
    for case in cases {
        crate::timeout::check()?;
        if manual && case != Case::Base && kept.is_empty() && unlabeled_below(de) && some_other {
            // an 'other_*' monomial above unlabeled ones: the rest of the tower by the
            // parametric integration, which hands the remainders down with the constants
            // of the unlabeled monomials
            let (lower, i) = super::parametric::integrate(&fa, &fd, de, conds)?;
            let result: Basic = add(&[result, lower])?;
            return tower_answer(f, x, de, result, &i, &kept, unproved);
        }
        let others: bool = is_other(case);
        let t_list: [Basic; 1] = [de.t.clone()];
        let involved: bool = fa.has(&t_list) || fd.has(&t_list);
        if !involved && case != Case::Base && (!others || super::specials::is_base_level(de)) {
            if !labeled_level(de) && !others {
                unproved.get_or_insert_with(|| format!("the unlabeled monomial {}", de.t));
            }
            de.decrement_level()?;
            (fa, fd) = frac_in_pair(&fa, &fd, &de.t, false)?;
            continue;
        }
        (fa, fd) = fa.cancel(&fd)?;
        let (mut ans, mut i, mut b): (Basic, Basic, bool) = match case {
            Case::Exp => integrate_hyperexponential(&fa, &fd, de, conds)?,
            Case::Primitive => integrate_primitive(&fa, &fd, de)?,
            Case::Tan => integrate_hypertangent(&fa, &fd, de)?,
            // the other monomials of manual towers (Section 5 of the module nonlinear;
            // NotImplementedError when their special polynomials are not known)
            Case::OtherLinear | Case::OtherNonlinear => {
                let t_list: [Basic; 1] = [de.t.clone()];
                match super::nonlinear::integrate_other_monomial(&fa, &fd, de, None) {
                    Err(error) if unsupported_constant(&error) && !fa.has(&t_list) && !fd.has(&t_list) => {
                        // the free directions of t are not known: the level is skipped,
                        // and a nonelementary verdict below proves nothing
                        unproved.get_or_insert_with(|| error.to_string());
                        de.decrement_level()?;
                        (fa, fd) = frac_in_pair(&fa, &fd, &de.t, false)?;
                        continue;
                    }
                    found => found?,
                }
            }
            Case::Base => {
                let (pe, qe) = (fa.as_expr()?, fd.as_expr()?);
                (ratint_pair(&pe, &qe, &de.x)?, Basic::zero(), false)
            }
        };
        if !b
            && partial
            && matches!(i.head(), Head::NonElementaryIntegral)
            && matches!(case, Case::Exp | Case::Primitive | Case::Tan)
        {
            if let Some((elementary, nonelementary, below)) = split_level(&fa, &fd, de, conds)? {
                ans = elementary;
                if nonelementary != Basic::zero() {
                    kept.push(nonelementary);
                }
                b = true;
                i = below.as_expr()?;
            }
        }
        result = add(&[result, ans])?;
        if !b {
            return tower_answer(f, x, de, result, &i, &kept, unproved);
        }
        if case != Case::Base && !labeled_level(de) && !others {
            // the remainder handed down past an unlabeled monomial without its constant c
            // of c*Dt (parametric)
            unproved.get_or_insert_with(|| format!("the unlabeled monomial {}", de.t));
        }
        de.decrement_level()?;
        (fa, fd) = frac_in_expr(&i, &de.t, false)?;
    }
    // Not reached: the cases end with the 'base' case, which returns
    Err(PolyError::NotImplemented(
        "The differential extension has no base case.".to_string(),
    ))
}

/// For `f == fa/fd` in `k(t)` with no elementary integral over `k(t)` (`t` primitive,
/// hyperexponential or hypertangent), `(ans, N, B)` with `f == D(ans) + N + B`, `ans`
/// elementary, `N` (in the functions of x) a part of the remainder in which `t` appears,
/// and `B` in `k`, to be integrated over `k`; `None` when the remainder is not split (the
/// exponent of an exponential which may vanish for some value of a parameter). The steps
/// of the integration over `k(t)` act on the parts of `f` separately (Bronstein, Chapter
/// 5):
///
/// * a simple part `h` whose residues are not all constants ([`residue_reduce`] failing)
///   has no elementary integral even after adding any reduced element (Theorem 5.6.1): `h -
///   Dg2` is kept in `N` and the reduced part `r` integrated alone;
/// * in the hyperexponential case each coefficient `p_i*t**i` (`i != 0`) of the Laurent
///   polynomial left is `D(v_i*t**i)` for the solution `v_i` of its own Risch differential
///   equation, or goes to `N`; `B` is the coefficient of `t**0` (Section 5.9);
/// * in the primitive case the leading coefficient whose limited integration problem has
///   no solution goes to `N` with its power of `t`, and the polynomial below it is
///   integrated on (Section 5.8);
/// * in the hypertangent case a reduced part left over by the coupled differential system
///   goes to `N` (its polynomial part is integrated on), and of the polynomial `r1*t + r0`
///   left, `r1*t` when `r1/(2*eta)` is not a constant (Section 5.10).
///
/// The split is not canonical (`N` may take any derivative of `k(t)`), but `N + B` is `f -
/// D(ans)` and `N` keeps the terms which make the integral not elementary (`_split_level`).
fn split_level(
    fa: &TowerPoly,
    fd: &TowerPoly,
    de: &mut DifferentialExtension,
    conds: &str,
) -> PolyResult<Option<(Basic, Basic, RationalFunction)>> {
    let z: Basic = unique_dummy("z");
    let s: Vec<(Basic, Basic)> = de.backsubstitutions()?;
    let t: Basic = de.t.clone();
    let (g1, h, r) = hermite_reduce(fa, fd, de)?;
    let (g2, ok) = residue_reduce(&h.0, &h.1, de, Some(&z), true)?;
    let mut ans: Basic = add(&[
        subs_seq(&fraction_expr(&g1.0, &g1.1)?, &s)?,
        residue_reduce_to_basic(&g2, de, &z)?,
    ])?;
    let simple: RationalFunction = quotient(&h.0, &h.1)?.sub(&residue_derivation_element(&g2, de, &z)?)?;
    // the parts kept, in the symbols of the tower
    let mut kept: Vec<Basic> = Vec::new();
    let mut pe: RationalFunction = quotient(&r.0, &r.1)?;
    if ok {
        pe = simple.add(&pe)?;
    } else {
        kept.push(simple.as_expr()?);
    }
    let below: RationalFunction = match de.case {
        Case::Exp => {
            let pp: LaurentPolynomial = as_poly_1t(&pe, &t)?;
            let mut terms: Vec<(i64, RationalFunction)> = Vec::new();
            let exponent: RationalFunction = dtt(de)?;
            super::rde::below(de, |de| {
                for n in pp.low_degree()..=pp.degree() {
                    crate::timeout::check()?;
                    let a: RationalFunction = pp.nth(n);
                    if n == 0 || a.is_zero() {
                        continue;
                    }
                    let (da, dd) = frac_in(&exponent.mul(&RationalFunction::from_int(&Int::from(n)))?, &de.t, true)?;
                    let (v, failed) = rde_pieces(&da, &dd, &a, de)?;
                    for piece in failed {
                        kept.push(mul(&[piece.as_expr()?, pw(&t, &int(n))?])?);
                    }
                    if !v.is_zero() {
                        terms.push((n, v));
                    }
                }
                Ok(())
            })?;
            let (qexpr, qd_expr) = laurent_expr(&terms, &t)?;
            let qds: Basic = subs_seq(&qd_expr, &s)?;
            if conds == "piecewise"
                && !qds.free_symbols().contains(&de.x)
                && crate::core::expr::is(&qds, crate::core::assumptions::Predicate::zero) != Some(false)
                && exponent_vanishes(&qds, &subs_seq(&dtt(de)?.as_expr()?, &s)?)?
            {
                return Ok(None);
            }
            ans = add(&[ans, subs_seq(&qexpr, &s)?])?;
            pp.nth(0)
        }
        Case::Primitive => {
            let mut p: TowerPoly = TowerPoly::from_element_strict(&pe, &t)?;
            loop {
                let (q, rest, done) = integrate_primitive_polynomial(&p, de)?;
                ans = add(&[ans, subs_seq(&q.as_expr()?, &s)?])?;
                if done {
                    break rest.as_element()?;
                }
                let top: TowerPoly = TowerPoly::monomial(&t, rest.degree(None) as usize, &rest.LC());
                kept.push(top.as_expr()?);
                p = rest.sub(&top)?;
            }
        }
        Case::Tan => {
            let (pa, pd) = frac_in(&pe, &t, true)?;
            let (q1a, q1d, done) = integrate_hypertangent_reduced(&pa, &pd, de)?;
            if !done {
                // the coupled system of the whole reduced part has no solution: it is not
                // split (its parts mix sines and cosines)
                return Ok(None);
            }
            ans = add(&[ans, subs_seq(&fraction_expr(&q1a, &q1d)?, &s)?])?;
            pe = pe.sub(&derivative_of_fraction(&q1a, &q1d, de)?)?;
            let polynomial: TowerPoly = TowerPoly::from_element_strict(&pe, &t)?;
            let (q2, c) = integrate_hypertangent_polynomial(&polynomial, de)?;
            ans = add(&[ans, subs_seq(&q2.as_expr()?, &s)?])?;
            let p: TowerPoly = polynomial.sub(&derivation(&q2, de, false)?)?;
            let eta: RationalFunction = de.d.exquo(&t2_plus_1(&t))?.as_element()?;
            if derivation(&c, de, false)?.is_zero() {
                let c_elem: RationalFunction = c.as_element()?;
                let logarithm: Basic = subs_seq(&log(&add(&[pw(&t, &int(2))?, Basic::one()])?)?, &s)?;
                ans = add(&[ans, mul(&[c_elem.as_expr()?, logarithm])?])?;
                let two: RationalFunction = RationalFunction::from_int(&Int::from(2));
                p.as_element()?
                    .sub(&c_elem.mul(&eta)?.mul(&RationalFunction::generator(&t))?.mul(&two)?)?
            } else {
                kept.push(TowerPoly::monomial(&t, 1, &p.nth(1)).as_expr()?);
                p.nth(0)
            }
        }
        _ => return Ok(None),
    };
    if below.has(std::slice::from_ref(&t)) {
        // a RuntimeError in Python
        return Err(PolyError::Arithmetic(
            "_split_level(): the part handed down is not in k".to_string(),
        ));
    }
    let nonelementary: Basic = if kept.is_empty() {
        Basic::zero()
    } else {
        subs_seq(&add(&kept)?, &s)?
    };
    Ok(Some((ans, nonelementary, below)))
}

/// `(v, failed)` with `Dv + f*v == g - Sum(failed)` (`f == fa/fd`), for [`split_level`]:
/// `failed == []` when the Risch differential equation of `g` has a solution in `k`;
/// otherwise the equations of the terms of `g` (its expanded sum, at most eight terms) are
/// solved one by one, `failed` lists those which have no solution, and is `[g]` when `g`
/// has a single term or too many. The equation is linear, so the solutions add up; which
/// terms fail depends on how `g` is written, which is not canonical (`_rde_pieces`).
fn rde_pieces(
    fa: &TowerPoly,
    fd: &TowerPoly,
    g: &RationalFunction,
    de: &mut DifferentialExtension,
) -> PolyResult<(RationalFunction, Vec<RationalFunction>)> {
    let mut solve = |e: &RationalFunction| -> PolyResult<Option<RationalFunction>> {
        let (ga, gd) = frac_in(e, &de.t, true)?;
        match super::rde::risch_de(fa, fd, &ga, &gd, de) {
            Ok((va, vd)) => Ok(Some(quotient(&va, &vd)?)),
            Err(e) if is_non_elementary(&e) => Ok(None),
            Err(e) => Err(e),
        }
    };
    if let Some(whole) = solve(g)? {
        return Ok((whole, Vec::new()));
    }
    let pieces: Vec<Basic> = crate::core::expr::terms_of(&crate::core::function::expand_default(&g.as_expr()?)?);
    let alone = || (RationalFunction::zero(), vec![g.clone()]);
    if pieces.len() < 2 || pieces.len() > 8 {
        return Ok(alone());
    }
    let mut v: RationalFunction = RationalFunction::zero();
    let mut failed: Vec<RationalFunction> = Vec::new();
    for piece in &pieces {
        let e: RationalFunction = RationalFunction::from_expr(piece)?;
        match solve(&e)? {
            None => failed.push(e),
            Some(found) => v = v.add(&found)?,
        }
    }
    if failed.len() == pieces.len() {
        return Ok(alone());
    }
    Ok((v, failed))
}

/// The answer `(ans, i)` of [`integrate_tower`], written back in the functions of the
/// integrand: `i` the nonelementary integral of the remainder and of the parts `kept` (or
/// `0`) (`_tower_answer`).
fn tower_answer(
    f: &Basic,
    x: &Basic,
    de: &DifferentialExtension,
    result: Basic,
    i: &Basic,
    kept: &[Basic],
    unproved: Option<String>,
) -> PolyResult<(Basic, Basic)> {
    let mut result: Basic = result;
    if !de.Tfuncs.is_empty() {
        // the generators left by parametric (the integral of the direction of an unlabeled
        // monomial is the monomial itself)
        result = subs_seq(&result, &de.backsubstitutions()?)?;
    }
    result = de.restore_hyperbolic(&de.restore_sincos(&de.substitute_back(&result)?, true)?, true)?;
    let mut rest: Basic = if kept.is_empty() { Basic::zero() } else { add(kept)? };
    if matches!(i.head(), Head::NonElementaryIntegral) {
        rest = add(&[rest, i.args()[0].clone()])?;
    } else if *i != Basic::zero() {
        rest = add(&[rest, i.clone()])?;
    }
    if rest == Basic::zero() {
        return Ok((result, Basic::zero()));
    }
    if let Some(why) = unproved {
        return Err(PolyError::NotImplemented(format!(
            "The integral of {} over the tower was not decided: a level was passed without the constants of its free \
             directions ({}).",
            rest, why
        )));
    }
    if result == Basic::zero() && kept.is_empty() {
        // Nothing was integrated, so i is f itself: show it as the user wrote it
        return Ok((result, non_elementary_integral(f, x)?));
    }
    let function: Basic = de.restore_hyperbolic(&de.restore_sincos(&de.substitute_back(&rest)?, false)?, false)?;
    Ok((result, non_elementary_integral(&function, x)?))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(e: &str) -> PolyResult<Basic> {
        crate::core::parsing::parse(e, true)
    }

    fn poly(e: &str) -> TowerPoly {
        TowerPoly::from_expr(&parse(e).unwrap(), &parse("t").unwrap()).unwrap()
    }

    /// `Q(x, t)` with `Dt == dt`.
    fn tower(dt: &str) -> DifferentialExtension {
        let x: Basic = parse("x").unwrap();
        let dx: TowerPoly = TowerPoly::from_expr(&Basic::one(), &x).unwrap();
        DifferentialExtension::manual(vec![dx, poly(dt)], Vec::new(), Vec::new(), None, None, None)
    }

    // (the answers of `integrals/risch/tests/test_risch_task2.py`)
    #[test]
    fn derivatives_at_special_primes() {
        for (dt, a, d, expected) in [
            ("t", "1", "t**2", true),
            ("t", "1", "x*t**3", false),
            ("2*x*t", "1 - 2*x**2", "t", true),
            ("2*x*t", "1", "t", false),
            ("t**2 + 1", "1", "(t**2 + 1)**2", true),
            ("t**2 + 1", "t", "x*(t**2 + 1)", false),
            ("t**2 + 1", "x", "t - I", true),
            ("t**2 + 1", "1", "x*(t - I)", false),
        ] {
            let found = recognize_derivative(&poly(a), &poly(d), &mut tower(dt));
            assert_eq!(found, Ok(expected), "{} {} {}", dt, a, d);
        }
    }

    #[test]
    fn a_special_factor_making_the_monomial_algebraic() {
        let found = special_part_is_derivative(&poly("1"), &poly("t - 1"), &mut tower("t"));
        assert!(matches!(found, Err(PolyError::Value(_))));
    }

    #[test]
    fn principal_parts_use_the_formal_derivative() {
        let (da, dd, h) = laurent_series(&poly("t"), &poly("(t - 2)**2"), &poly("t - 2"), 2, &tower("1/x")).unwrap();
        assert_eq!((da, dd, h), (poly("t"), poly("(t - 2)**2"), vec![poly("t"), poly("1")]));
    }

    #[test]
    fn equations_over_linear_and_riccati_monomials() {
        use crate::integrals::risch::rde::risch_de;
        for (dt, f, g, ya, yd) in [
            ("t + 1", "t**2", "t - 1", "1", "t + 1"),
            ("t + 1", "1", "t", "t**2/2", "t + 1"),
            ("1 - t**2", "t**2 + t + 2", "t + 1", "1", "t + 1"),
        ] {
            let found = risch_de(&poly(f), &poly("1"), &poly(g), &poly("1"), &mut tower(dt)).unwrap();
            assert_eq!(found, (poly(ya), poly(yd)), "{} {} {}", dt, f, g);
        }
    }

    #[test]
    fn integrands_which_were_refused() {
        let x: Basic = parse("x").unwrap();
        for (f, expected) in [
            ("x*sinh(x)", "x*cosh(x) - sinh(x)"),
            ("tanh(x)", "log(cosh(x))"),
            ("sech(x)**2", "tanh(x)"),
            ("atanh(x)/(1 - x**2)", "atanh(x)**2/2"),
            ("exp(x)*sqrt(exp(x) + 1)", "2*(exp(x) + 1)**(3/2)/3"),
            ("log(x)/sqrt(x)", "2*sqrt(x)*log(x) - 4*sqrt(x)"),
            ("sqrt(log(x))/x", "2*log(x)**(3/2)/3"),
            ("exp(x)/sqrt(x)", "Integral(exp(x)/sqrt(x), x)"),
        ] {
            let found = risch_integrate(&parse(f).unwrap(), &x, None, "log", None, "piecewise").unwrap();
            assert_eq!(found.to_string(), expected);
        }
    }

    // (the answers of the Python for `integrals/risch/tests/test_round29_R2.py`)
    #[test]
    fn constants_and_tangents_through_exponentials() {
        let x: Basic = parse("x").unwrap();
        let mut wrong: Vec<String> = Vec::new();
        for (f, rewrite_complex, first, expected) in [
            ("2**x + 3**x", None, "log", "2**x/log(2) + 3**x/log(3)"),
            (
                "tan(atan(x)/2)",
                None,
                "log",
                "sqrt(x**2 + 1) - log(sqrt(x**2 + 1) + 1)",
            ),
            (
                "exp(x*log(2))/(exp(x*log(2)) + exp(x*log(3)))",
                None,
                "log",
                "-x*log(3)/(-log(3) + log(2)) + log(exp(x*log(2)) + exp(x*log(3)))/(-log(3) + log(2))",
            ),
            (
                "exp(x*log(2)) + exp(I*pi*x)",
                None,
                "log",
                "exp(x*log(2))/log(2) - I*exp(I*pi*x)/pi",
            ),
            (
                "exp(pi*x) + exp(x*log(2))",
                None,
                "log",
                "exp(pi*x)/pi + exp(x*log(2))/log(2)",
            ),
            (
                "exp(x/log(2)) + exp(x/log(3))",
                None,
                "log",
                "exp(x/log(2))*log(2) + exp(x/log(3))*log(3)",
            ),
            (
                "exp(E*x) + exp(x*exp(1/2))",
                None,
                "log",
                "exp(-1)*exp(E*x) + exp(-1/2)*exp(x*exp(1/2))",
            ),
            (
                "exp(x) + exp(2**(sqrt(2))*x)",
                None,
                "log",
                "exp(x) + exp(2**(sqrt(2))*x)/2**(sqrt(2))",
            ),
            ("exp(x) + exp(x*exp(y))", None, "log", "exp(x) + exp(-y)*exp(x*exp(y))"),
            (
                "exp(I*x)*tan(x)",
                Some(false),
                "log",
                "-exp(I*x) + RootSum(_i**2 + 1, Lambda(_i, _i*log(_i + exp(I*x))))",
            ),
            (
                "exp(I*x)*tan(x)",
                Some(false),
                "exp",
                "-exp(I*x) + RootSum(_i**2 + 1, Lambda(_i, _i*log(_i + exp(I*x))))",
            ),
            (
                "exp(I*x)*tan(x)**2",
                Some(false),
                "log",
                "I*exp(I*x) - log(exp(I*x) - I) + log(exp(I*x) + I) + 2*I*exp(I*x)/(exp(2*I*x) + 1)",
            ),
            (
                "exp(I*x)*tan(x)**2",
                Some(false),
                "exp",
                "I*exp(I*x) - log(exp(I*x) - I) + log(exp(I*x) + I) + 2*I*exp(I*x)/(exp(2*I*x) + 1)",
            ),
            (
                "exp(I*x) + tan(x)",
                Some(false),
                "log",
                "I*x - I*exp(I*x) - log(exp(2*I*x) + 1)",
            ),
            (
                "exp(I*x) + tan(x)",
                Some(false),
                "exp",
                "I*x - I*exp(I*x) - log(exp(2*I*x) + 1)",
            ),
            (
                "exp(I*x/2)*tan(x)",
                Some(false),
                "log",
                "-2*exp(I*x/2) + RootSum(_i**4 + 1, Lambda(_i, _i*log(_i + exp(I*x/2))))",
            ),
            (
                "exp(I*x/2)*tan(x)",
                Some(false),
                "exp",
                "-2*exp(I*x/2) + RootSum(_i**4 + 1, Lambda(_i, _i*log(_i + exp(I*x/2))))",
            ),
            (
                "exp(I*x)*tan(2*x)",
                Some(false),
                "log",
                "-exp(I*x) + RootSum(16*_i**4 + 1, Lambda(_i, _i*log(2*_i + exp(I*x))))",
            ),
            (
                "exp(I*x)*tan(2*x)",
                Some(false),
                "exp",
                "-exp(I*x) + RootSum(16*_i**4 + 1, Lambda(_i, _i*log(2*_i + exp(I*x))))",
            ),
        ] {
            let found = risch_integrate(&parse(f).unwrap(), &x, None, first, rewrite_complex, "piecewise");
            let text: String = found.map_or_else(|e| format!("{:?}", e), |e| e.to_string());
            if text != expected {
                wrong.push(format!("{}: {}", f, text));
            }
        }
        let found = risch_integrate(
            &parse("exp(pi*x) + exp(E*x)").unwrap(),
            &x,
            None,
            "log",
            None,
            "piecewise",
        );
        assert_eq!(found.unwrap().to_string(), "exp(-1)*exp(E*x) + exp(pi*x)/pi");
        let _off = crate::settings::configure(&crate::settings::Changes {
            assume_schanuel: Some(false),
            ..Default::default()
        })
        .unwrap();
        for f in ["exp(pi*x) + exp(E*x)", "exp(EulerGamma*x) + exp(x)"] {
            let found = risch_integrate(&parse(f).unwrap(), &x, None, "log", None, "piecewise");
            assert!(matches!(found, Err(PolyError::NotImplemented(_))), "{}", f);
        }
        assert!(wrong.is_empty(), "{}", wrong.join("\n"));
    }
}
