//! What the LaTeX and the pretty printer take beside the nodes of the core
//! (`LatexInput` of `latex.py`, `Printable` of `pretty.py`): the Python
//! values (numbers, strings, containers), the matrices, the polynomials,
//! and the sequences and the series, which are no nodes in the Rust core.
//! The rules of these values: `_python_value`, `_tuple`, `_matrix` and
//! `_poly` of `latex.py`, the sequences and the series of
//! `_latex_objects.py`; `_printable` of `pretty.py` and the sequences and
//! the series of `rules_other.py`.
//!
//! The elements of a set are written in the order of their sort keys; the
//! Python sorts the texts of the keys, an order which has no meaning here.

// PORTED FROM SYMPY: sympy/printing/latex.py:LatexPrinter._print_MatrixBase, _print_Poly, _print_tuple,
// _print_SeqFormula, _print_FourierSeries, _print_FormalPowerSeries; sympy/printing/pretty/pretty.py:
// PrettyPrinter._print_matrix_contents, _print_Poly, _print_SeqFormula, _print_FourierSeries (SymPy 1.14,
// BSD license; through sympy_extras/printing/latex.py, _latex_objects.py, pretty/pretty.py and
// pretty/rules_other.py)

use super::framework::{Binding, ChildOptions, Context, Position, PrintResult, TreePrinter};
use super::latex::{LatexPrinter, LatexSettings};
use super::latex_names::{name_latex, text};
use super::pretty::engine::{PrettyPrinter, PrettySettings};
use super::pretty::layout::{Picture, PrettyContext, PrettyResult};
use crate::core::basic::{Basic, Head};
use crate::error::{PolyError, PolyResult};
use crate::matrices::dense::ExprMatrix;
use crate::numbers::{Int, Rat};
use crate::polys::polytools::Poly;
use crate::series::formal::{FiniteFps, FormalPowerSeries};
use crate::series::fourier::{FiniteFourierSeries, FourierBase, FourierSeries};
use crate::series::sequences::Seq;

/// A value which the printers take.
#[derive(Debug, Clone)]
pub enum Printable {
    Node(Basic),
    Matrix(ExprMatrix),
    Poly(Poly),
    Sequence(Seq),
    Fourier(FourierSeries),
    FiniteFourier(FiniteFourierSeries),
    FormalSeries(FormalPowerSeries),
    FiniteFormalSeries(FiniteFps),
    None,
    Bool(bool),
    Integer(Int),
    Fraction(Rat),
    Float(f64),
    Str(String),
    Tuple(Vec<Printable>),
    List(Vec<Printable>),
    /// a set, frozen or not
    Set {
        elements: Vec<Printable>,
        frozen: bool,
    },
    Mapping(Vec<(Printable, Printable)>),
}

/// `repr` of a Python float.
pub fn float_repr(v: f64) -> String {
    if v.is_nan() {
        return "nan".to_string();
    }
    if v.is_infinite() {
        return if v > 0.0 { "inf" } else { "-inf" }.to_string();
    }
    let digits: String = format!("{:?}", v);
    match digits.split_once('e') {
        // 1e-7 is 1e-07 and 1e16 is 1e+16 in Python
        Some((mantissa, exponent)) => {
            let (sign, magnitude): (&str, &str) = match exponent.strip_prefix('-') {
                Some(m) => ("-", m),
                None => ("+", exponent),
            };
            let mantissa: &str = mantissa.strip_suffix(".0").unwrap_or(mantissa);
            format!("{}e{}{:0>2}", mantissa, sign, magnitude)
        }
        None => digits,
    }
}

/// `str` of a Python value which is no node (the keys of the order of a
/// set).
fn value_text(e: &Printable) -> String {
    match e {
        Printable::Node(b) => b.to_string(),
        Printable::None => "None".to_string(),
        Printable::Bool(v) => if *v { "True" } else { "False" }.to_string(),
        Printable::Integer(n) => n.to_string(),
        Printable::Fraction(q) => q.to_string(),
        Printable::Float(v) => float_repr(*v),
        Printable::Str(s) => s.clone(),
        Printable::Tuple(items) | Printable::List(items) | Printable::Set { elements: items, .. } => {
            items.iter().map(value_text).collect::<Vec<String>>().join(", ")
        }
        other => format!("{:?}", other),
    }
}

/// The elements of a set in the order in which they are printed: the nodes
/// by their sort keys, then the other values by their texts
/// (`_element_key`, `_sort_key`).
fn sorted_elements(elements: &[Printable]) -> Vec<&Printable> {
    let mut nodes: Vec<(&Printable, &Basic)> = Vec::new();
    let mut others: Vec<&Printable> = Vec::new();
    for e in elements {
        match e {
            Printable::Node(b) => nodes.push((e, b)),
            other => others.push(other),
        }
    }
    nodes.sort_by_cached_key(|(_, b)| crate::core::sorting::sort_key(b));
    others.sort_by_cached_key(|e| value_text(e));
    nodes.into_iter().map(|(e, _)| e).chain(others).collect()
}

/// The pairs of a mapping by the order of their keys.
fn sorted_pairs(pairs: &[(Printable, Printable)]) -> Vec<&(Printable, Printable)> {
    let keys: Vec<Printable> = pairs.iter().map(|(k, _)| k.clone()).collect();
    sorted_elements(&keys)
        .into_iter()
        .filter_map(|k| {
            let place: usize = keys.iter().position(|other| std::ptr::eq(other, k))?;
            pairs.get(place)
        })
        .collect()
}

// ----------------------------------------------------------------------
// LaTeX

type Ctx = Context<String>;
type Res = PrintResult<String>;
type R = PolyResult<Res>;

fn atom(tex: String) -> Res {
    PrintResult::new(tex, Binding::Atom)
}

/// The LaTeX of a value with the settings (`latex`).
pub fn latex_value(value: &Printable, settings: LatexSettings) -> PolyResult<String> {
    let printer: LatexPrinter = LatexPrinter::new(settings)?;
    let context: Ctx = printer.top();
    let printed: Res = latex_rule(&printer, value, &context)?;
    Ok(printer.in_mode(&printer.enclose(printed, &context).output))
}

/// A value printed where its parent delimits it (`inside`).
fn latex_inside(p: &LatexPrinter, value: &Printable, ctx: &Ctx) -> PolyResult<String> {
    let c: Ctx = ctx.delimited();
    let printed: Res = latex_rule(p, value, &c)?;
    Ok(p.enclose(printed, &c).output)
}

fn latex_join(p: &LatexPrinter, items: &[Printable], ctx: &Ctx, separator: &str) -> PolyResult<String> {
    let parts: Vec<String> = items
        .iter()
        .map(|e| latex_inside(p, e, ctx))
        .collect::<PolyResult<_>>()?;
    Ok(parts.join(separator))
}

/// The rule of a value (`_python_value`).
fn latex_rule(p: &LatexPrinter, value: &Printable, ctx: &Ctx) -> R {
    let spaced: String = format!(r"{} \  ", p.comma());
    Ok(match value {
        Printable::Node(e) => p.rule(e, ctx)?,
        Printable::None => atom(r"\text{None}".to_string()),
        Printable::Bool(v) => atom(format!(r"\text{{{}}}", if *v { "True" } else { "False" })),
        Printable::Integer(n) => p.rule(&Basic::integer(n.clone()), ctx)?,
        Printable::Fraction(q) => p.rule(&Basic::from_rational(q.clone()), ctx)?,
        Printable::Float(v) => p.rule(&crate::core::sympify::from_f64(*v)?, ctx)?,
        Printable::Str(s) => atom(text(s)),
        Printable::Matrix(m) => latex_matrix(p, m, ctx)?,
        Printable::Poly(f) => latex_poly(p, f, ctx)?,
        Printable::Sequence(s) => latex_sequence(p, s, ctx)?,
        Printable::Fourier(s) => {
            let zero = |e: &Basic| {
                crate::core::expr::is_true(e, crate::core::assumptions::Predicate::zero)
            };
            if zero(&s.an.formula) && zero(&s.bn.formula) {
                return p.rule(&s.a0, &ctx.same());
            }
            let partial: Res = p.rule(&s.truncate(Some(3))?, &ctx.delimited())?;
            PrintResult::new(format!(r"{} + \ldots", partial.output), Binding::Sum)
        }
        Printable::FiniteFourier(s) => p.rule(&s.truncate(Some(3))?, &ctx.same())?,
        Printable::FormalSeries(s) => p.rule(&s.infinite()?, &ctx.same())?,
        Printable::FiniteFormalSeries(_) => {
            return Err(PolyError::NotImplemented(
                "No infinite version for an object of FiniteFormalPowerSeries class.".to_string(),
            ))
        }
        Printable::Mapping(pairs) => {
            let mut items: Vec<String> = Vec::new();
            for (k, v) in sorted_pairs(pairs) {
                items.push(format!("{} : {}", latex_inside(p, k, ctx)?, latex_inside(p, v, ctx)?));
            }
            atom(format!(r"\left\{{ {}\right\}}", items.join(&spaced)))
        }
        Printable::Set { elements, .. } => {
            let sorted: Vec<Printable> = sorted_elements(elements).into_iter().cloned().collect();
            atom(format!(
                r"\left\{{{}\right\}}",
                latex_join(p, &sorted, ctx, &format!("{} ", p.comma()))?
            ))
        }
        Printable::Tuple(items) if items.len() == 1 => atom(format!(
            r"\left( {}{}\right)",
            latex_inside(p, &items[0], ctx)?,
            p.comma()
        )),
        Printable::Tuple(items) => atom(format!(r"\left( {}\right)", latex_join(p, items, ctx, &spaced)?)),
        Printable::List(items) => atom(format!(r"\left[ {}\right]", latex_join(p, items, ctx, &spaced)?)),
    })
}

/// A matrix in the environment and between the delimiters of the settings
/// (`_matrix`).
fn latex_matrix(p: &LatexPrinter, m: &ExprMatrix, ctx: &Ctx) -> R {
    let (rows, cols) = m.shape();
    let mut lines: Vec<String> = Vec::new();
    for i in 0..rows {
        lines.push(p.join(m.row(i), ctx, Some(" & "))?);
    }
    let environment: String = match &p.settings.mat_str {
        Some(given) => given.clone(),
        None if ctx.inline => "smallmatrix".to_string(),
        None => if cols <= 10 { "matrix" } else { "array" }.to_string(),
    };
    let columns: String = if environment == "array" {
        format!("{{{}}}", "c".repeat(cols))
    } else {
        String::new()
    };
    let tex: String = format!(
        r"\begin{{{}}}{}{}\end{{{}}}",
        environment,
        columns,
        lines.join(r"\\"),
        environment
    );
    let (left, right): (&str, &str) = match p.settings.mat_delim.as_deref() {
        Some("(") => ("(", ")"),
        Some("[") => ("[", "]"),
        _ => return Ok(PrintResult::new(tex, Binding::Block)),
    };
    Ok(atom(format!(r"\left{}{}\right{}", left, tex, right)))
}

/// The LaTeX of the name of a domain: `ZZ`, `QQ[a,b]`, `ZZ(a)` (`_domain`).
fn domain(name: &str) -> String {
    let compact: String = name.replace(' ', "");
    let (ground, rest): (&str, &str) = match compact.find(['[', '(']) {
        Some(i) => compact.split_at(i),
        None => (compact.as_str(), ""),
    };
    let ground_tex: &str = match ground {
        "ZZ" => r"\mathbb{Z}",
        "QQ" => r"\mathbb{Q}",
        "RR" => r"\mathbb{R}",
        "CC" => r"\mathbb{C}",
        "ZZ_I" => r"\mathbb{Z}\left[i\right]",
        "QQ_I" => r"\mathbb{Q}\left(i\right)",
        _ => return text(name),
    };
    if rest.is_empty() {
        return ground_tex.to_string();
    }
    if rest.len() < 2 || !rest.ends_with([']', ')']) {
        return text(name);
    }
    let symbols: Vec<String> = rest[1..rest.len() - 1].split(',').map(|s| name_latex(s).0).collect();
    if rest.starts_with('[') {
        format!(r"{}\left[{}\right]", ground_tex, symbols.join(", "))
    } else {
        format!(r"{}\left({}\right)", ground_tex, symbols.join(", "))
    }
}

/// `- r` as a negation (`_signed`).
fn negated(r: Res) -> Res {
    let mut out: Res = PrintResult::new(format!("- {}", r.output), Binding::Negation);
    out.unsigned = Some(r.output);
    out.open_ended = r.open_ended;
    out.applies = r.applies;
    out
}

/// `Poly(...)` with its terms in the decreasing order, its generators and
/// its domain (`_poly`).
fn latex_poly(p: &LatexPrinter, poly: &Poly, ctx: &Ctx) -> R {
    let mut tex: String = String::new();
    let last: Ctx = ctx.factor(false);
    let monomial = |coefficient: &str, factors: &[Basic]| -> R {
        let placed: Res = p.enclose(p.product(factors, ctx, &last)?, &last);
        Ok(PrintResult::new(
            format!("{} {}", coefficient, placed.output),
            Binding::Product,
        ))
    };
    for (exponents, coefficient) in poly.terms()? {
        crate::timeout::check()?;
        let mut factors: Vec<Basic> = Vec::new();
        for (gen, exponent) in poly.gens.iter().zip(exponents.iter()) {
            if *exponent == 1 {
                factors.push(gen.clone());
            } else if *exponent > 1 {
                factors.push(Basic::new(
                    Head::Pow,
                    vec![gen.clone(), Basic::int(i64::from(*exponent))],
                ));
            }
        }
        let r: Res = if factors.is_empty() {
            p.print(&coefficient, &ctx.term())?
        } else if coefficient == Basic::one() {
            p.product(&factors, ctx, &last)?
        } else if coefficient == Basic::negative_one() {
            negated(p.enclose(p.product(&factors, ctx, &last)?, &last))
        } else {
            let c: Res = p.rule(&coefficient, &ctx.term())?;
            match &c.unsigned {
                Some(magnitude) => negated(monomial(magnitude, &factors)?),
                None => {
                    let placed: String = p.enclose(c, &ctx.factor(true)).output;
                    monomial(&placed, &factors)?
                }
            }
        };
        if tex.is_empty() {
            tex = r.output;
        } else if let Some(magnitude) = &r.unsigned {
            tex.push_str(&format!(" - {}", magnitude));
        } else {
            tex.push_str(&format!(" + {}", r.output));
        }
    }
    let mut arguments: Vec<String> = vec![if tex.is_empty() { "0".to_string() } else { tex }];
    for g in &poly.gens {
        arguments.push(p.inside(g, ctx)?);
    }
    arguments.push(format!("domain={}", domain(&poly.domain.name())));
    let mut r: Res = PrintResult::new(
        format!(r"\operatorname{{Poly}}{{\left( {} \right)}}", arguments.join(", ")),
        Binding::Application,
    );
    r.applies = true;
    Ok(r)
}

/// The first terms of a sequence; a formula with symbolic bounds with its
/// bounds (`_sequence`, `_empty_sequence`, `_recursive_sequence`).
fn latex_sequence(p: &LatexPrinter, s: &Seq, ctx: &Ctx) -> R {
    let separator: String = format!("{} ", p.comma());
    if matches!(s, Seq::Empty) {
        return Ok(atom(r"\left[\right]".to_string()));
    }
    if let Seq::Recursive(r) = s {
        let mut conditions: Vec<String> = vec![p.inside(&r.recurrence, ctx)?];
        for c in &r.initial {
            conditions.push(p.inside(c, ctx)?);
        }
        return Ok(atom(format!(
            r"\left\{{{}\; \middle|\; {}\right\}}",
            p.inside(&r.yn, ctx)?,
            conditions.join(&separator)
        )));
    }
    let (start, stop) = (s.start()?, s.stop()?);
    if let Seq::Formula(f) = s {
        if !start.free_symbols().is_empty() || !stop.free_symbols().is_empty() {
            let mut r: Res = atom(format!(
                r"\left\{{{}\right\}}_{{{}={}}}^{{{}}}",
                p.inside(&f.formula, ctx)?,
                p.print(&f.variable, &ctx.subscript())?.output,
                p.print(&start, &ctx.subscript())?.output,
                p.print(&stop, &ctx.superscript())?.output
            ));
            r.scripted = true;
            return Ok(r);
        }
    }
    let dots: String = r"\ldots".to_string();
    let mut shown: Vec<String> = Vec::new();
    if matches!(start.head(), Head::NegativeInfinity) {
        shown.push(dots);
        for e in last_terms(s, &stop)? {
            shown.push(p.inside(&e, ctx)?);
        }
    } else {
        let length: Basic = s.length()?;
        let long: bool = matches!(stop.head(), Head::Infinity)
            || !crate::core::assumptions::is_number(&length)
            || decided_greater(&length, 4)?;
        let terms: Vec<Basic> = s.slice(None, if long { Some(4) } else { None }, None)?;
        for e in &terms {
            shown.push(p.inside(e, ctx)?);
        }
        if long {
            shown.push(dots);
        }
    }
    Ok(atom(format!(r"\left[{}\right]", shown.join(&separator))))
}

/// The terms at `stop - 3`, ..., `stop`.
fn last_terms(s: &Seq, stop: &Basic) -> PolyResult<Vec<Basic>> {
    (0..4)
        .rev()
        .map(|k| s.coeff(&crate::core::add::sub(stop, &Basic::int(k))?))
        .collect()
}

/// `length > n` for a number.
fn decided_greater(length: &Basic, n: i64) -> PolyResult<bool> {
    let relation: Basic = crate::core::relational::gt(length, &Basic::int(n))?;
    match relation.head() {
        Head::BooleanTrue => Ok(true),
        Head::BooleanFalse => Ok(false),
        _ => Err(PolyError::Type("cannot determine truth value of Relational".to_string())),
    }
}

// ----------------------------------------------------------------------
// the pretty printer

/// The picture of a value, not cut into screens (`pretty_picture`).
pub fn pretty_picture_value(value: &Printable, settings: PrettySettings) -> PolyResult<Picture> {
    let printer: PrettyPrinter = PrettyPrinter::new(settings)?;
    Ok(printable(&printer, value, &Context::default())?.output)
}

/// A value as two-dimensional text (`pretty`).
pub fn pretty_value(value: &Printable, settings: PrettySettings) -> PolyResult<String> {
    let (wrap_line, num_columns, unicode) = (settings.wrap_line, settings.num_columns, settings.use_unicode);
    Ok(pretty_picture_value(value, settings)?.render(wrap_line, num_columns, unicode))
}

/// The cells in a grid: the columns two spaces apart, the rows one row
/// apart, each cell centred in its column (`matrix_picture`).
pub fn matrix_picture(p: &PrettyPrinter, rows: &[Vec<Picture>]) -> Picture {
    let columns: usize = rows.first().map_or(0, Vec::len);
    let widths: Vec<usize> = (0..columns)
        .map(|j| rows.iter().map(|row| row[j].width()).max().unwrap_or(0))
        .collect();
    let mut grid: Option<Picture> = None;
    for row in rows.iter().filter(|_| columns > 0) {
        let mut cells: Vec<Picture> = Vec::new();
        for (cell, width) in row.iter().zip(&widths) {
            let delta: usize = width - cell.width();
            let left: usize = delta / 2;
            cells.push(Picture::beside(&[
                &Picture::blank(left, 1),
                cell,
                &Picture::blank(delta - left, 1),
            ]));
        }
        let line: Picture = p.join(&cells, "  ");
        grid = Some(match grid {
            None => line,
            Some(above) => above.below(&[&Picture::of(" "), &line]),
        });
    }
    match grid {
        None => Picture::of(""),
        Some(g) => {
            let middle: i64 = (g.height() / 2) as i64;
            g.with_baseline(middle)
        }
    }
}

/// A value inside its container (`_closed`).
fn closed(p: &PrettyPrinter, value: &Printable, ctx: &PrettyContext) -> PolyResult<Picture> {
    let c: PrettyContext = ctx.delimited();
    Ok(p.enclose(printable(p, value, &c)?, &c).output)
}

fn closed_row(p: &PrettyPrinter, values: &[Printable], ctx: &PrettyContext) -> PolyResult<Picture> {
    let pictures: Vec<Picture> = values
        .iter()
        .map(|v| closed(p, v, ctx))
        .collect::<PolyResult<_>>()?;
    Ok(p.join(&pictures, ", "))
}

/// The rule of a value (`_printable`).
fn printable(p: &PrettyPrinter, value: &Printable, ctx: &PrettyContext) -> PolyResult<PrettyResult> {
    let bracketed =
        |inside: &Picture, left: &str, right: &str| PrintResult::new(p.parens(inside, left, right, true), Binding::Atom);
    Ok(match value {
        Printable::Node(e) => p.rule(e, ctx)?,
        Printable::Matrix(m) => {
            let (rows, cols) = m.shape();
            if rows == 0 || cols == 0 {
                return Ok(p.atom("[]"));
            }
            let mut cells: Vec<Vec<Picture>> = Vec::new();
            for i in 0..rows {
                cells.push(
                    m.row(i)
                        .iter()
                        .map(|e| p.operand(e, &ctx.delimited()))
                        .collect::<PolyResult<_>>()?,
                );
            }
            PrintResult::new(p.parens(&matrix_picture(p, &cells), "[", "]", false), Binding::Atom)
        }
        Printable::Poly(f) => {
            let mut parts: Vec<Picture> = vec![p.operand(&f.as_expr()?, &ctx.delimited())?];
            for g in &f.gens {
                parts.push(p.operand(g, &ctx.delimited())?);
            }
            parts.push(Picture::of(&format!("domain='{}'", f.domain.name())));
            p.applied(&Picture::of("Poly"), &p.join(&parts, ", "), ctx)
        }
        Printable::Sequence(s) => pretty_sequence(p, s, ctx)?,
        Printable::Fourier(s) => {
            let zero: Basic = Basic::zero();
            if s.an.formula == zero && s.bn.formula == zero {
                return p.rule(&s.a0, ctx);
            }
            let c: PrettyContext = ctx.at(Position::Term, Binding::Sum, ChildOptions::default());
            let partial: Picture = p.enclose(p.rule(&s.truncate(Some(3))?, &c)?, &c).output;
            let dots: String = p.symbology.atom("Dots", "...");
            PrintResult::new(partial.rtext(&format!(" + {}", dots)), Binding::Sum)
        }
        Printable::FiniteFourier(s) => p.rule(&s.truncate(None)?, ctx)?,
        Printable::FormalSeries(s) => p.rule(&s.infinite()?, ctx)?,
        // a product, a composition or an inverse of series has no closed
        // form: its first terms with the order term
        Printable::FiniteFormalSeries(s) => p.rule(&s.truncate(6)?, ctx)?,
        Printable::None => p.atom("None"),
        Printable::Bool(v) => p.atom(if *v { "True" } else { "False" }),
        Printable::Integer(n) => super::pretty::rules::integer_result(n),
        // (the infinity sign and nan of the nodes, as SymPy)
        Printable::Float(v) if !v.is_finite() => p.rule(&crate::core::sympify::from_f64(*v)?, ctx)?,
        Printable::Float(v) => p.opaque(&float_repr(*v)),
        // (as the LaTeX printer: the rational number)
        Printable::Fraction(q) => p.rule(&Basic::from_rational(q.clone()), ctx)?,
        Printable::Str(s) => {
            // (as SymPy: a string is printed as it is)
            let word: bool = !s.is_empty() && s.chars().all(char::is_alphanumeric);
            PrintResult::new(Picture::of(s), if word { Binding::Atom } else { Binding::Lowest })
        }
        Printable::Mapping(pairs) => {
            let mut items: Vec<Picture> = Vec::new();
            for (k, v) in sorted_pairs(pairs) {
                items.push(Picture::beside(&[
                    &closed(p, k, ctx)?,
                    &Picture::of(": "),
                    &closed(p, v, ctx)?,
                ]));
            }
            bracketed(&p.join(&items, ", "), "{", "}")
        }
        Printable::Set { elements, frozen } => {
            if elements.is_empty() {
                return Ok(p.atom(if *frozen { "frozenset()" } else { "set()" }));
            }
            let sorted: Vec<Printable> = sorted_elements(elements).into_iter().cloned().collect();
            let inside: Picture = p.parens(&closed_row(p, &sorted, ctx)?, "{", "}", true);
            if *frozen {
                return Ok(PrintResult::new(
                    p.parens(&inside, "(", ")", true).ltext("frozenset"),
                    Binding::Application,
                ));
            }
            PrintResult::new(inside, Binding::Atom)
        }
        Printable::Tuple(items) if items.len() == 1 => bracketed(&closed(p, &items[0], ctx)?.rtext(","), "(", ")"),
        Printable::Tuple(items) => bracketed(&closed_row(p, items, ctx)?, "(", ")"),
        Printable::List(items) => bracketed(&closed_row(p, items, ctx)?, "[", "]"),
    })
}

/// The first terms of a sequence, its constructor form for a recurrence and
/// for symbolic or no bounds (`_sequence`, `_empty_sequence`).
fn pretty_sequence(p: &PrettyPrinter, s: &Seq, ctx: &PrettyContext) -> PolyResult<PrettyResult> {
    if matches!(s, Seq::Empty) {
        return Ok(p.atom("EmptySequence"));
    }
    let (start, stop) = (s.start()?, s.stop()?);
    if matches!(s, Seq::Recursive(_)) || !start.free_symbols().is_empty() || !stop.free_symbols().is_empty() {
        // (SymPy raises NotImplementedError for symbolic bounds)
        return Ok(p.opaque(&s.to_string()));
    }
    let from_minus_infinity: bool = matches!(start.head(), Head::NegativeInfinity);
    let to_infinity: bool = matches!(stop.head(), Head::Infinity);
    if from_minus_infinity && to_infinity {
        return Ok(p.opaque(&s.to_string()));
    }
    let dots: Picture = Picture::of(&p.symbology.atom("Dots", "..."));
    let trailing: bool =
        !from_minus_infinity && (to_infinity || s.length()?.as_rational().is_some_and(|n| n.is_int() && *n > Rat::from(4)));
    let items: Vec<Basic> = if from_minus_infinity {
        last_terms(s, &stop)?
    } else {
        s.slice(None, if trailing { Some(4) } else { None }, None)?
    };
    let mut pictures: Vec<Picture> = Vec::new();
    if from_minus_infinity {
        pictures.push(dots.clone());
    }
    for item in &items {
        pictures.push(p.operand(item, &ctx.delimited())?);
    }
    if trailing {
        pictures.push(dots);
    }
    Ok(PrintResult::new(
        p.parens(&p.join(&pictures, ", "), "[", "]", true),
        Binding::Atom,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::Symbol;

    #[test]
    fn python_values() {
        let x: Basic = Symbol::new("x", &[]).0;
        let show = |v: &Printable| latex_value(v, LatexSettings::default()).unwrap();
        assert_eq!(float_repr(1e-7), "1e-07");
        assert_eq!(float_repr(1e16), "1e+16");
        assert_eq!(float_repr(2.5), "2.5");
        assert_eq!(show(&Printable::None), r"\text{None}");
        let one: Printable = Printable::Integer(Int::ONE);
        assert_eq!(show(&Printable::Tuple(vec![one.clone()])), r"\left( 1,\right)");
        assert_eq!(
            show(&Printable::Mapping(vec![(Printable::Node(x.clone()), one.clone())])),
            r"\left\{ x : 1\right\}"
        );
        let m: ExprMatrix = ExprMatrix::from_rows(&[vec![Basic::one(), x.clone()]]).unwrap();
        assert_eq!(
            show(&Printable::Matrix(m.clone())),
            r"\left[\begin{matrix}1 & x\end{matrix}\right]"
        );
        let plain = |v: &Printable| pretty_value(v, PrettySettings::default()).unwrap();
        assert_eq!(plain(&Printable::Matrix(m)), "[1  x]");
        assert_eq!(plain(&Printable::List(vec![one, Printable::Node(x)])), "[1, x]");
        assert_eq!(domain("QQ[a,b]"), r"\mathbb{Q}\left[a, b\right]");
    }
}
