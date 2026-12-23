//! The sequences and the series as nodes of the core. In Python they are
//! classes of the core (`SeqBase` a `Basic`, `SeriesBase` an `Expr`): the
//! sum of a Fourier series and `x` is an `Add` with the series among its
//! terms. The structures of [`super::sequences`], [`super::fourier`] and
//! [`super::formal`] are converted to nodes with the head
//! [`Head::Series`] and the arguments of the Python class (`as_basic`), and
//! back (`from_basic`); here are the rules of these nodes which the core
//! asks for: the evaluated rebuild, the bound and the free symbols, the
//! substitution, the derivative, the leading term, the printed form.

// PORTED FROM SYMPY: sympy/series/sequences.py, sympy/series/fourier.py, sympy/series/formal.py (args,
// free_symbols, _eval_subs, _eval_derivative, _eval_as_leading_term) (SymPy 1.14)
// Copyright (c) 2006-2023 SymPy Development Team. BSD 3-clause license,
// see sympy_extras/LICENSE-SymPy.

// the nodes are immutable: their cached facts do not change the order
#![allow(clippy::mutable_key_type)]

use std::collections::BTreeSet;

use crate::core::basic::{Basic, Head, SeriesClass};
use crate::error::{PolyError, PolyResult};

use super::formal::{FiniteFps, FormalPowerSeries, Fps};
use super::fourier::{FiniteFourierSeries, Fourier, FourierBase, FourierLimits, FourierSeries};
use super::sequences::{seq_add, seq_mul, RecursiveSeq, Seq, SeqFormula, SeqLimits, SeqPer};

fn node(class: SeriesClass, args: Vec<Basic>) -> Basic {
    Basic::new(Head::Series(class), args)
}

fn tuple(args: Vec<Basic>) -> Basic {
    Basic::new(Head::Tuple, args)
}

/// The class of a sequence, of a series or of a `Dict`.
pub fn class_of(e: &Basic) -> Option<SeriesClass> {
    match e.head() {
        Head::Series(class) => Some(*class),
        _ => None,
    }
}

/// Whether `e` is a sequence or a `Dict`: a node which is no expression.
pub fn is_basic_only(e: &Basic) -> bool {
    class_of(e).is_some_and(|c| !c.is_expr())
}

fn invalid(class: &str, args: &[Basic]) -> PolyError {
    PolyError::Type(format!("invalid arguments of a {}: {}", class, tuple(args.to_vec())))
}

/// The elements of a `Tuple` argument.
fn elements<'a>(e: &'a Basic, class: &str) -> PolyResult<&'a [Basic]> {
    if matches!(e.head(), Head::Tuple) {
        return Ok(e.args());
    }
    Err(invalid(class, std::slice::from_ref(e)))
}

// ---------------------------------------------------------------------
// Dict

/// The node `Dict(*pairs)`: the pairs as `Tuple` nodes, the last value of a
/// repeated key at the place of the first.
pub fn dict(pairs: &[(Basic, Basic)]) -> Basic {
    let mut kept: Vec<(Basic, Basic)> = Vec::new();
    for (k, v) in pairs {
        match kept.iter_mut().find(|(key, _)| key == k) {
            Some(entry) => entry.1 = v.clone(),
            None => kept.push((k.clone(), v.clone())),
        }
    }
    node(
        SeriesClass::Dict,
        kept.into_iter().map(|(k, v)| tuple(vec![k, v])).collect(),
    )
}

/// The pairs of a `Dict`.
pub fn pairs_of(e: &Basic) -> PolyResult<Vec<(Basic, Basic)>> {
    if class_of(e) != Some(SeriesClass::Dict) {
        return Err(PolyError::Type(
            "the coefficients of a finite Fourier series are dictionaries".to_string(),
        ));
    }
    e.args()
        .iter()
        .map(|p| match (p.head(), p.args()) {
            (Head::Tuple, [k, v]) => Ok((k.clone(), v.clone())),
            _ => Err(PolyError::Type(format!("a pair is expected, got {}", p))),
        })
        .collect()
}

// ---------------------------------------------------------------------
// the sequences

/// The limits of a sequence from their `Tuple` (`_parse_limits`).
fn seq_limits(e: &Basic, class: &str) -> PolyResult<SeqLimits> {
    match elements(e, class)? {
        [v, a, b] => Ok(SeqLimits::Variable(v.clone(), a.clone(), b.clone())),
        [a, b] => Ok(SeqLimits::Range(a.clone(), b.clone())),
        _ => Err(crate::error::value_error(format!("Invalid limits given: {}", e))),
    }
}

impl SeqFormula {
    /// The node `SeqFormula(formula, (variable, start, stop))`.
    pub fn as_basic(&self) -> Basic {
        let limits: Basic = tuple(vec![self.variable.clone(), self.start.clone(), self.stop.clone()]);
        node(SeriesClass::SeqFormula, vec![self.formula.clone(), limits])
    }

    /// The sequence of a node `SeqFormula`; `TypeError` for another node
    /// (`_as_seq`).
    pub fn from_basic(e: &Basic) -> PolyResult<SeqFormula> {
        match (class_of(e), e.args()) {
            (Some(SeriesClass::SeqFormula), [formula, limits]) => {
                SeqFormula::new(formula, Some(&seq_limits(limits, "SeqFormula")?))
            }
            _ => Err(PolyError::Type(format!(
                "a sequence of a formula is expected, got {}",
                e
            ))),
        }
    }
}

impl Seq {
    /// The node of the sequence.
    pub fn as_basic(&self) -> Basic {
        match self {
            Seq::Empty => node(SeriesClass::EmptySequence, Vec::new()),
            Seq::Formula(f) => f.as_basic(),
            Seq::Per(p) => {
                let limits: Basic = tuple(vec![p.variable.clone(), p.start.clone(), p.stop.clone()]);
                node(SeriesClass::SeqPer, vec![tuple(p.periodical.clone()), limits])
            }
            Seq::Recursive(r) => node(
                SeriesClass::RecursiveSeq,
                vec![
                    r.recurrence.clone(),
                    r.yn.clone(),
                    r.n.clone(),
                    tuple(r.initial.clone()),
                    r.start.clone(),
                ],
            ),
            Seq::Add(s) => node(SeriesClass::SeqAdd, s.iter().map(Seq::as_basic).collect()),
            Seq::Mul(s) => node(SeriesClass::SeqMul, s.iter().map(Seq::as_basic).collect()),
        }
    }

    /// The sequence of a node, the sums and the products unevaluated;
    /// `TypeError` for a node which is no sequence (`_checked`).
    pub fn from_basic(e: &Basic) -> PolyResult<Seq> {
        let all = |args: &[Basic]| -> PolyResult<Vec<Seq>> { args.iter().map(Seq::from_basic).collect() };
        let Some(class) = class_of(e).filter(|c| c.is_sequence()) else {
            return Err(PolyError::Type("Input must be Sequences".to_string()));
        };
        match (class, e.args()) {
            (SeriesClass::EmptySequence, _) => Ok(Seq::Empty),
            (SeriesClass::SeqFormula, _) => SeqFormula::from_basic(e).map(Seq::Formula),
            (SeriesClass::SeqPer, [periodical, limits]) => {
                SeqPer::new(elements(periodical, "SeqPer")?, Some(&seq_limits(limits, "SeqPer")?)).map(Seq::Per)
            }
            (SeriesClass::RecursiveSeq, [recurrence, yn, n, initial, start]) => {
                RecursiveSeq::new(recurrence, yn, n, Some(elements(initial, "RecursiveSeq")?), start)
                    .map(Seq::Recursive)
            }
            (SeriesClass::SeqAdd, args) if !args.is_empty() => all(args).map(Seq::Add),
            (SeriesClass::SeqMul, args) if !args.is_empty() => all(args).map(Seq::Mul),
            (class, args) => Err(invalid(class.name(), args)),
        }
    }

    /// The free symbols: those of the arguments but the variable of the
    /// sequence; the variable of one sequence of a sum may be a parameter
    /// of another (`free_symbols`).
    pub fn free_symbols(&self) -> BTreeSet<Basic> {
        self.as_basic().free_symbols()
    }

    /// The sequence with `new` for `old` (`subs`): the variable and the
    /// index are bound, replaced by a symbol only, and renamed where `new`
    /// has them; the terms of a sum or of a product substituted each on its
    /// own, and added or multiplied again.
    pub fn subs(&self, old: &Basic, new: &Basic) -> PolyResult<Seq> {
        Seq::from_basic(&crate::core::subs::subs(&self.as_basic(), old, new)?)
    }
}

// ---------------------------------------------------------------------
// the Fourier series

impl FourierLimits {
    /// The node `(x, start, stop)`.
    pub fn as_basic(&self) -> Basic {
        tuple(vec![self.x.clone(), self.start.clone(), self.stop.clone()])
    }

    /// The limits of their node (`_limits_of`).
    pub fn from_basic(e: &Basic) -> PolyResult<FourierLimits> {
        match elements(e, "FourierSeries")? {
            [x, start, stop] if x.is_symbol() => Ok(FourierLimits {
                x: x.clone(),
                start: start.clone(),
                stop: stop.clone(),
            }),
            [_, _, _] => Err(PolyError::Type("the variable of the limits is a symbol".to_string())),
            args => Err(invalid("FourierSeries", args)),
        }
    }
}

fn three_coefficients(e: &Basic) -> PolyResult<(&Basic, &Basic, &Basic)> {
    match elements(e, "FourierSeries")? {
        [a0, an, bn] => Ok((a0, an, bn)),
        _ => Err(PolyError::Type(
            "the coefficients of a Fourier series are (a0, an, bn)".to_string(),
        )),
    }
}

impl FourierSeries {
    /// The node `FourierSeries(function, limits, (a0, an, bn))`.
    pub fn as_basic(&self) -> Basic {
        node(
            SeriesClass::FourierSeries,
            vec![
                self.function.clone(),
                self.limits.as_basic(),
                tuple(vec![self.a0.clone(), self.an.as_basic(), self.bn.as_basic()]),
            ],
        )
    }

    /// The series of a node `FourierSeries`.
    pub fn from_basic(e: &Basic) -> PolyResult<FourierSeries> {
        match (class_of(e), e.args()) {
            (Some(SeriesClass::FourierSeries), [function, limits, coefficients]) => {
                let (a0, an, bn) = three_coefficients(coefficients)?;
                Ok(FourierSeries {
                    function: function.clone(),
                    limits: FourierLimits::from_basic(limits)?,
                    a0: a0.clone(),
                    an: SeqFormula::from_basic(an)?,
                    bn: SeqFormula::from_basic(bn)?,
                })
            }
            _ => Err(invalid("FourierSeries", e.args())),
        }
    }
}

impl FiniteFourierSeries {
    /// The node `FiniteFourierSeries(function, limits, (a0, an, bn))`, `an`
    /// and `bn` `Dict` nodes.
    pub fn as_basic(&self) -> Basic {
        node(
            SeriesClass::FiniteFourierSeries,
            vec![
                self.function.clone(),
                self.limits.as_basic(),
                tuple(vec![self.a0.clone(), dict(&self.an), dict(&self.bn)]),
            ],
        )
    }

    /// The series of a node `FiniteFourierSeries`.
    pub fn from_basic(e: &Basic) -> PolyResult<FiniteFourierSeries> {
        match (class_of(e), e.args()) {
            (Some(SeriesClass::FiniteFourierSeries), [function, limits, coefficients]) => {
                let (a0, an, bn) = three_coefficients(coefficients)?;
                Ok(FiniteFourierSeries {
                    function: function.clone(),
                    limits: FourierLimits::from_basic(limits)?,
                    a0: a0.clone(),
                    an: pairs_of(an)?,
                    bn: pairs_of(bn)?,
                })
            }
            _ => Err(invalid("FiniteFourierSeries", e.args())),
        }
    }
}

impl Fourier {
    /// The expression: the node of a series.
    pub fn as_basic(&self) -> Basic {
        match self {
            Fourier::Expr(e) => e.clone(),
            Fourier::Series(s) => s.as_basic(),
            Fourier::Finite(s) => s.as_basic(),
        }
    }

    /// The series of a node, any other expression as it is.
    pub fn from_basic(e: &Basic) -> PolyResult<Fourier> {
        Ok(match class_of(e) {
            Some(SeriesClass::FourierSeries) => Fourier::Series(FourierSeries::from_basic(e)?),
            Some(SeriesClass::FiniteFourierSeries) => Fourier::Finite(FiniteFourierSeries::from_basic(e)?),
            _ => Fourier::Expr(e.clone()),
        })
    }
}

// ---------------------------------------------------------------------
// the formal power series

impl FormalPowerSeries {
    /// The node `FormalPowerSeries(function, x, x0, dir, (ak, xk, ind))`.
    pub fn as_basic(&self) -> Basic {
        node(
            SeriesClass::FormalPowerSeries,
            vec![
                self.function.clone(),
                self.x.clone(),
                self.x0.clone(),
                self.direction.clone(),
                tuple(vec![self.ak.as_basic(), self.xk.as_basic(), self.ind.clone()]),
            ],
        )
    }

    /// The series of a node `FormalPowerSeries`.
    pub fn from_basic(e: &Basic) -> PolyResult<FormalPowerSeries> {
        match (class_of(e), e.args()) {
            (Some(SeriesClass::FormalPowerSeries), [function, x, x0, direction, terms]) if x.is_symbol() => {
                let [ak, xk, ind] = elements(terms, "FormalPowerSeries")? else {
                    return Err(PolyError::Type("the terms of a series are (ak, xk, ind)".to_string()));
                };
                Ok(FormalPowerSeries {
                    function: function.clone(),
                    x: x.clone(),
                    x0: x0.clone(),
                    direction: direction.clone(),
                    ak: SeqFormula::from_basic(ak)?,
                    xk: SeqFormula::from_basic(xk)?,
                    ind: ind.clone(),
                })
            }
            _ => Err(invalid("FormalPowerSeries", e.args())),
        }
    }
}

impl Fps {
    /// The expression: the node of a series.
    pub fn as_basic(&self) -> Basic {
        match self {
            Fps::Expr(e) => e.clone(),
            Fps::Series(s) => s.as_basic(),
        }
    }

    /// The series of a node `FormalPowerSeries`, any other expression as it
    /// is.
    pub fn from_basic(e: &Basic) -> PolyResult<Fps> {
        Ok(match class_of(e) {
            Some(SeriesClass::FormalPowerSeries) => Fps::Series(FormalPowerSeries::from_basic(e)?),
            _ => Fps::Expr(e.clone()),
        })
    }
}

impl FiniteFps {
    /// The node of the product, of the composition or of the inverse of
    /// formal power series.
    pub fn as_basic(&self) -> Basic {
        match self {
            FiniteFps::Product(f, g) => node(SeriesClass::FormalPowerSeriesProduct, vec![f.as_basic(), g.as_basic()]),
            FiniteFps::Compose(f, g) => node(SeriesClass::FormalPowerSeriesCompose, vec![f.as_basic(), g.as_basic()]),
            FiniteFps::Inverse(f) => node(SeriesClass::FormalPowerSeriesInverse, vec![f.as_basic()]),
        }
    }

    /// The series of its node.
    pub fn from_basic(e: &Basic) -> PolyResult<FiniteFps> {
        let one = |a: &Basic| -> PolyResult<Box<FormalPowerSeries>> { FormalPowerSeries::from_basic(a).map(Box::new) };
        match (class_of(e), e.args()) {
            (Some(SeriesClass::FormalPowerSeriesProduct), [f, g]) => Ok(FiniteFps::Product(*one(f)?, *one(g)?)),
            (Some(SeriesClass::FormalPowerSeriesCompose), [f, g]) => Ok(FiniteFps::Compose(*one(f)?, *one(g)?)),
            (Some(SeriesClass::FormalPowerSeriesInverse), [f]) => Ok(FiniteFps::Inverse(*one(f)?)),
            _ => Err(invalid("FiniteFormalPowerSeries", e.args())),
        }
    }
}

// ---------------------------------------------------------------------
// the rules of the nodes

/// The node of the class with other arguments, checked (`_rebuild`); a sum
/// or a product of sequences evaluated (`_evaluated`).
pub fn evaluated(class: SeriesClass, args: &[Basic]) -> PolyResult<Basic> {
    let e: Basic = node(class, args.to_vec());
    let sequences = || -> PolyResult<Vec<Seq>> { args.iter().map(Seq::from_basic).collect() };
    Ok(match class {
        SeriesClass::Dict => dict(&pairs_of(&e)?),
        SeriesClass::SeqAdd => seq_add(&sequences()?)?.as_basic(),
        SeriesClass::SeqMul => seq_mul(&sequences()?)?.as_basic(),
        SeriesClass::EmptySequence | SeriesClass::SeqFormula | SeriesClass::SeqPer | SeriesClass::RecursiveSeq => {
            Seq::from_basic(&e)?.as_basic()
        }
        SeriesClass::FourierSeries => FourierSeries::from_basic(&e)?.as_basic(),
        SeriesClass::FiniteFourierSeries => FiniteFourierSeries::from_basic(&e)?.as_basic(),
        SeriesClass::FormalPowerSeries => FormalPowerSeries::from_basic(&e)?.as_basic(),
        SeriesClass::FormalPowerSeriesProduct
        | SeriesClass::FormalPowerSeriesCompose
        | SeriesClass::FormalPowerSeriesInverse => FiniteFps::from_basic(&e)?.as_basic(),
    })
}

/// The variable of a sequence on a range (`_SeqExpr.variables`).
fn variable(e: &Basic) -> Option<&Basic> {
    match class_of(e) {
        Some(SeriesClass::SeqFormula | SeriesClass::SeqPer) => e.args().get(1).and_then(|limits| limits.args().first()),
        _ => None,
    }
}

/// The bound symbols of the node: the variables of a sequence
/// (`bound_symbols`).
pub fn bound_symbols(e: &Basic) -> Vec<Basic> {
    match class_of(e) {
        Some(SeriesClass::SeqAdd | SeriesClass::SeqMul) => e.args().iter().flat_map(bound_symbols).collect(),
        _ => variable(e).into_iter().cloned().collect(),
    }
}

/// The free symbols of the node (`free_symbols`).
pub fn free_symbols(e: &Basic) -> BTreeSet<Basic> {
    let mut result: BTreeSet<Basic> = BTreeSet::new();
    for a in e.args() {
        result.extend(a.free_symbols());
    }
    if let Some(v) = variable(e) {
        result.remove(v);
    }
    result
}

/// Whether the substitution of `new` for `old` leaves the node alone
/// (`_subs`): the variable of a sequence is bound, and so is the index of a
/// recurrence unless `new` is a symbol; `old` with the variable of a series
/// is not replaced in it.
pub fn is_left_alone(e: &Basic, old: &Basic, new: &Basic) -> bool {
    let (Some(class), args) = (class_of(e), e.args()) else {
        return false;
    };
    match class {
        SeriesClass::SeqFormula | SeriesClass::SeqPer => variable(e) == Some(old),
        SeriesClass::RecursiveSeq => args.get(2) == Some(old) && !new.is_symbol(),
        SeriesClass::FourierSeries | SeriesClass::FiniteFourierSeries => args
            .get(1)
            .and_then(|limits| limits.args().first())
            .is_some_and(|x| old.has(x)),
        SeriesClass::FormalPowerSeries => args.get(1).is_some_and(|x| old.has(x)),
        SeriesClass::FormalPowerSeriesProduct
        | SeriesClass::FormalPowerSeriesCompose
        | SeriesClass::FormalPowerSeriesInverse => {
            args.first().and_then(|f| f.args().get(1)).is_some_and(|x| old.has(x))
        }
        SeriesClass::Dict | SeriesClass::EmptySequence | SeriesClass::SeqAdd | SeriesClass::SeqMul => false,
    }
}

/// The derivative of a formal power series, `None` for the other nodes,
/// whose derivative is a `Derivative` (`_eval_derivative_node`).
pub fn derivative(e: &Basic, s: &Basic) -> PolyResult<Option<Basic>> {
    if class_of(e) != Some(SeriesClass::FormalPowerSeries) {
        return Ok(None);
    }
    Ok(Some(FormalPowerSeries::from_basic(e)?.derivative(s)?.as_basic()))
}

/// The leading term: the first nonzero term of the series, the node itself
/// for a product, a composition or an inverse of formal power series
/// (`_eval_as_leading_term`).
pub fn leading_term(e: &Basic, x: &Basic, logx: Option<&Basic>, cdir: &Basic) -> PolyResult<Basic> {
    match class_of(e) {
        Some(SeriesClass::FourierSeries) => FourierSeries::from_basic(e)?.leading_term(),
        Some(SeriesClass::FiniteFourierSeries) => FiniteFourierSeries::from_basic(e)?.leading_term(),
        Some(SeriesClass::FormalPowerSeries) => FormalPowerSeries::from_basic(e)?.leading_term(x, logx, cdir),
        _ => Ok(e.clone()),
    }
}

/// The printed form (`str`): the class with its arguments, `{k: v}` for a
/// `Dict`.
pub fn print(e: &Basic, show: &dyn Fn(&Basic) -> String) -> String {
    match class_of(e) {
        Some(SeriesClass::EmptySequence) => "EmptySequence".to_string(),
        Some(SeriesClass::Dict) => {
            let items: Vec<String> = e
                .args()
                .iter()
                .map(|p| p.args().iter().map(show).collect::<Vec<String>>().join(": "))
                .collect();
            format!("{{{}}}", items.join(", "))
        }
        _ => {
            let args: Vec<String> = e.args().iter().map(show).collect();
            format!("{}({})", e.class_name(), args.join(", "))
        }
    }
}
