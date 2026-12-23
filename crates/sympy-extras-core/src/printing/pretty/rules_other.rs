//! Port of the parts of `sympy_extras/printing/pretty/rules_other.py` on
//! the nodes of the core: the quantifiers, the non-elementary integrals,
//! the roots of polynomials, the sequences and the series.

// PORTED FROM SYMPY: sympy/printing/pretty/pretty.py:PrettyPrinter._print_ComplexRootOf, _print_RootSum,
// _print_Lambda, _print_SeqFormula, _print_FourierSeries, _print_FormalPowerSeries (SymPy 1.14, BSD license; through sympy_extras/printing/pretty/rules_other.py; the
// quantifiers are original)

use super::engine::PrettyPrinter;
use super::layout::{Picture, PrettyContext, PrettyResult};
use crate::core::basic::{Basic, Head, SeriesClass};
use crate::error::PolyResult;
use crate::printing::framework::{Binding, ChildOptions, Position, PrintResult, TreePrinter};

/// The rule of a quantifier or a non-elementary integral, `None` for the
/// other nodes.
pub fn other_rule(p: &PrettyPrinter, e: &Basic, ctx: &PrettyContext) -> PolyResult<Option<PrettyResult>> {
    Ok(Some(match e.head() {
        Head::ForAll | Head::Exists => quantifier(p, e, ctx)?,
        Head::NonElementaryIntegral => {
            // an integral proved not to be elementary is written as an integral
            let integral: Basic = crate::integrals::integral::integral(&e.args()[0], &e.args()[1], None)?;
            p.rule(&integral, ctx)?
        }
        Head::ComplexRootOf(_) => {
            let index: usize = crate::polys::complexrootof::index_of_node(e);
            let inside: Picture = p.join(
                &[
                    p.operand(&e.args()[0], &ctx.delimited())?,
                    Picture::of(&index.to_string()),
                ],
                ", ",
            );
            p.applied(&Picture::of("CRootOf"), &inside, ctx)
        }
        Head::RootSum => {
            let (f, var, body, _) = crate::polys::rootoftools::parts(e);
            // the function is a Lambda of one variable (`_lambda`)
            let arrow: String = format!(" {} ", p.symbology.atom("ArrowFromBar", "->"));
            let fun: Picture = Picture::beside(&[
                &p.operand(var, &ctx.delimited())?,
                &Picture::of(&arrow),
                &p.operand(body, &ctx.at(Position::Body, Binding::Lowest, ChildOptions::default()))?,
            ]);
            let inside: Picture = p.join(&[p.operand(f, &ctx.delimited())?, fun], ", ");
            p.applied(&Picture::of("RootSum"), &inside, ctx)
        }
        Head::Series(class) => series(p, e, *class, ctx)?,
        Head::IndexedRoot => {
            let (f, t, k) = crate::polys::cad::indexedroot::shown_parts(e);
            let inside: Picture = p.join(
                &[
                    p.operand(&f, &ctx.delimited())?,
                    p.operand(&t, &ctx.delimited())?,
                    Picture::of(&k.to_string()),
                ],
                ", ",
            );
            p.applied(&Picture::of("IndexedRoot"), &inside, ctx)
        }
        // no notation of its own: its string form (`generic`)
        Head::TranscendentalRoot => p.generic(e),
        _ => return Ok(None),
    }))
}

/// A sequence, a series or a `Dict` (`_sequence`, `_empty_sequence`,
/// `_formal_power_series`, `_finite_formal_power_series`,
/// `_finite_fourier_series`, `_fourier_series`, `_dict`).
fn series(p: &PrettyPrinter, e: &Basic, class: SeriesClass, ctx: &PrettyContext) -> PolyResult<PrettyResult> {
    use crate::series::formal::{FiniteFps, FormalPowerSeries};
    use crate::series::fourier::{FiniteFourierSeries, FourierBase, FourierSeries};
    use crate::series::sequences::Seq;
    let dots: String = p.symbology.atom("Dots", "...");
    let listed = |pictures: &[Picture], left: &str, right: &str| {
        PrintResult::new(p.parens(&p.join(pictures, ", "), left, right, true), Binding::Atom)
    };
    Ok(match class {
        SeriesClass::Dict => {
            let mut pairs: Vec<(Basic, Basic)> = crate::series::nodes::pairs_of(e)?;
            pairs.sort_by_cached_key(|(k, _)| crate::core::sorting::sort_key(k));
            let mut items: Vec<Picture> = Vec::new();
            for (k, v) in &pairs {
                items.push(Picture::beside(&[
                    &p.operand(k, &ctx.delimited())?,
                    &Picture::of(": "),
                    &p.operand(v, &ctx.delimited())?,
                ]));
            }
            listed(&items, "{", "}")
        }
        SeriesClass::EmptySequence => p.atom("EmptySequence"),
        SeriesClass::RecursiveSeq => p.generic(e),
        SeriesClass::SeqFormula | SeriesClass::SeqPer | SeriesClass::SeqAdd | SeriesClass::SeqMul => {
            let s: Seq = Seq::from_basic(e)?;
            let (start, stop) = (s.start()?, s.stop()?);
            let infinite: bool = matches!(stop.head(), Head::Infinity);
            let backwards: bool = matches!(start.head(), Head::NegativeInfinity);
            if !start.free_symbols().is_empty() || !stop.free_symbols().is_empty() || (backwards && infinite) {
                // (SymPy raises NotImplementedError for symbolic bounds)
                return Ok(p.generic(e));
            }
            let (items, trailing): (Vec<Basic>, bool) = if backwards {
                let mut last: Vec<Basic> = Vec::new();
                for k in [3, 2, 1, 0] {
                    last.push(s.coeff(&crate::core::add::sub(&stop, &Basic::int(k))?)?);
                }
                (last, false)
            } else {
                let long: bool = s
                    .length()?
                    .as_rational()
                    .is_some_and(|v| v.is_int() && *v > crate::numbers::rat(4, 1));
                if infinite || long {
                    (s.slice(Some(0), Some(4), None)?, true)
                } else {
                    (s.slice(None, None, None)?, false)
                }
            };
            let mut pictures: Vec<Picture> = Vec::new();
            if backwards {
                pictures.push(Picture::of(&dots));
            }
            for item in &items {
                pictures.push(p.operand(item, &ctx.delimited())?);
            }
            if trailing {
                pictures.push(Picture::of(&dots));
            }
            listed(&pictures, "[", "]")
        }
        SeriesClass::FourierSeries => {
            let s: FourierSeries = FourierSeries::from_basic(e)?;
            let is_zero_number = |f: &Basic| f.is_number_class() && *f == Basic::zero();
            if is_zero_number(&s.an.formula) && is_zero_number(&s.bn.formula) {
                return p.rule(&s.a0, ctx);
            }
            let c: PrettyContext = ctx.at(Position::Term, Binding::Sum, ChildOptions::default());
            let partial: PrettyResult = p.enclose(p.rule(&s.truncate(Some(3))?, &c)?, &c);
            PrintResult::new(partial.output.rtext(&format!(" + {}", dots)), Binding::Sum)
        }
        SeriesClass::FiniteFourierSeries => p.rule(&FiniteFourierSeries::from_basic(e)?.truncate(None)?, ctx)?,
        SeriesClass::FormalPowerSeries => p.rule(&FormalPowerSeries::from_basic(e)?.infinite()?, ctx)?,
        // a product, a composition or an inverse of series has no closed
        // form: its first terms with the order term
        SeriesClass::FormalPowerSeriesProduct
        | SeriesClass::FormalPowerSeriesCompose
        | SeriesClass::FormalPowerSeriesInverse => p.rule(&FiniteFps::from_basic(e)?.truncate(6)?, ctx)?,
    })
}

fn quantifier(p: &PrettyPrinter, e: &Basic, ctx: &PrettyContext) -> PolyResult<PrettyResult> {
    let name: &str = if matches!(e.head(), Head::ForAll) {
        "ForAll"
    } else {
        "Exists"
    };
    let variables: &[Basic] = e.args()[0].args();
    let formula: &Basic = &e.args()[1];
    if !p.unicode() {
        let first: Picture = if variables.len() == 1 {
            p.operand(&variables[0], &ctx.delimited())?
        } else {
            p.sequence(variables, ctx, "(", ")", ", ")?.output
        };
        let inside: Picture = p.join(&[first, p.operand(formula, &ctx.delimited())?], ", ");
        return Ok(p.applied(&Picture::of(name), &inside, ctx));
    }
    let sign: String = p.symbology.atom(name, name);
    let head: Picture = p.arguments(variables, ctx, ", ")?.ltext(&sign);
    // a prefix operator: its operand is bracketed unless it is an atom, an
    // application, a negation or another quantified formula
    let body: Picture = p.operand(
        formula,
        &ctx.at(Position::Operand, Binding::Affix, ChildOptions::default()),
    )?;
    Ok(PrintResult::new(
        Picture::beside(&[&head, &Picture::of(" "), &body]),
        Binding::Affix,
    ))
}
