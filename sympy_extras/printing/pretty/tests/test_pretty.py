"""The pretty printer: its settings, the objects which are not nodes,
the pictures, the symbology and the coverage of the node classes."""
from __future__ import annotations

import pytest

from sympy_extras.assumptions.quantifiers import Exists, ForAll
from sympy_extras.concrete.expr_with_limits import ExprWithLimits
from sympy_extras.core import Add, And, I, Integer, Pow, Q, Rational, Symbol, expand, oo, pi, sqrt
from sympy_extras.core.basic import Atom, Basic
from sympy_extras.core.expr import AtomicExpr, Expr
from sympy_extras.core.function import Function
from sympy_extras.core.logic import Boolean
from sympy_extras.core.numbers import Number
from sympy_extras.core.operations import AssocOp, LatticeOp
from sympy_extras.core.symbol import Dummy, Wild
from sympy_extras.functions.elementary.trigonometric import cos, sin
from sympy_extras.integrals.integral import Integral
from sympy_extras.integrals.regions import IntegralByRanges
from sympy_extras.matrices.dense import ExprMatrix
from sympy_extras.polys.complexrootof import ComplexRootOf
from sympy_extras.polys.polytools import Poly
from sympy_extras.printing.pretty import (RULES, TOP, Binding, Picture, Position, PrettyPrinter,
    PrettyResult, PrettySettings, Symbology, needs_brackets, pprint, pretty, pretty_picture, pretty_repr, rule_table,
    pretty_use_unicode)
from sympy_extras.printing.pretty.rules_core import CORE_RULES
from sympy_extras.printing.pretty.symbology import line_width, split_super_sub
from sympy_extras.series.formal import fps
from sympy_extras.series.fourier import fourier_series
from sympy_extras.series.sequences import SeqBase, SeqFormula, SeqPer
from sympy_extras.series.series_class import SeriesBase
from sympy_extras.sets.sets import Set
from sympy_extras.solvers.isolation import TranscendentalRoot

x, y, z, n = (Symbol(name) for name in 'xyzn')


def _u(*rows: str) -> str:
    return '\n'.join(rows)


# ----------------------------------------------------------------------
# the settings

def test_unicode_and_ascii() -> None:
    assert pretty(pi*x**2) == _u('    2', 'pi*x ')
    assert pretty(pi*x**2, use_unicode=True) == _u('   2', 'π⋅x ')
    assert pretty(x <= y) == 'x <= y' and pretty(x <= y, use_unicode=True) == 'x ≤ y'


def test_the_default_of_use_unicode() -> None:
    previous = pretty_use_unicode()
    try:
        assert pretty_use_unicode(True) == previous
        assert pretty(pi) == 'π'
        assert pretty(pi, use_unicode=False) == 'pi'
        pretty_use_unicode(False)
        assert pretty(pi) == 'pi'
    finally:
        pretty_use_unicode(previous)


def test_wrap_line_and_num_columns() -> None:
    e = expand((x + y)**7)
    wrapped = pretty(e, num_columns=40)
    assert wrapped == _u(' 7      6         5  2       4  3      >',
                         'x  + 7*x *y + 21*x *y  + 35*x *y  + 35 >',
                         '',
                         '>   3  4       2  5        6    7',
                         '> *x *y  + 21*x *y  + 7*x*y  + y ')
    assert all(len(row) <= 40 for row in wrapped.split('\n'))
    assert pretty(e, num_columns=40, use_unicode=True).split('\n')[0].endswith(' ↪')
    assert len(pretty(e, num_columns=40, wrap_line=False).split('\n')) == 2
    assert pretty(e, num_columns=200) == pretty(e, wrap_line=False)


def test_order() -> None:
    # 'none' keeps the order of the arguments, the default is the printing order
    e = Add(Integer(1), x, x**2)
    assert pretty(e) == _u(' 2        ', 'x  + x + 1')
    assert pretty(e, order='none') == _u('         2', '1 + x + x ')
    # the orders of SymPy's printers (the pretty printer took None, 'lex' and 'none' only, and this test asserted
    # the ValueError of 'grevlex')
    p = x**2 + x*y + y**3
    assert pretty(p, order='grevlex') == pretty(p, order='grlex') == _u(' 3    2      ', 'y  + x  + x*y')
    assert pretty(p, order='rev-lex') == _u(' 3          2', 'y  + x*y + x ')
    assert pretty(p, order='old') == _u('       2    3', 'x*y + x  + y ')
    assert pretty(1 - x) == '1 - x' and pretty(1 - x, order='lex') == '-x + 1'
    with pytest.raises(ValueError):
        pretty(e, order='degree')


def test_root_notation() -> None:
    assert pretty(x**Rational(1, 3)) == _u('3 ___', '\\/ x ')
    assert pretty(x**Rational(1, 3), root_notation=False) == _u(' 1/3', 'x   ')
    assert pretty(sqrt(x), use_unicode=True) == '√x'
    assert pretty(sqrt(x), use_unicode=True, use_unicode_sqrt_char=False) == _u('  ___', '╲╱ x ')
    assert pretty(Pow(x, 1/n), use_unicode=True) == _u('n ___', '╲╱ x ')


def test_imaginary_unit() -> None:
    assert pretty(I*x + 1, use_unicode=True) == 'ⅈ⋅x + 1'
    assert pretty(I*x + 1, use_unicode=True, imaginary_unit='j') == 'ⅉ⋅x + 1'
    assert pretty(I*x + 1) == 'I*x + 1'
    with pytest.raises(ValueError):
        pretty(I, imaginary_unit='k')


def test_a_float_alone_has_all_its_digits() -> None:
    from sympy_extras.core import Float
    assert pretty(Float(2.5)) == '2.50000000000000'
    assert pretty(Float(2.5)*x) == '2.5*x'


# ----------------------------------------------------------------------
# known pictures (SymPy's tutorial on printing)

def test_known_integral_of_a_root() -> None:
    e = Integral(Pow(Pow(x, Integer(-1)), Rational(1, 2)), x)
    assert pretty(e, use_unicode=True) == _u('⌠           ',
                                             '⎮     ___   ',
                                             '⎮    ╱ 1    ',
                                             '⎮   ╱  ─  dx',
                                             '⎮ ╲╱   x    ',
                                             '⌡           ')
    assert pretty(e) == _u('  /          ',
                           ' |           ',
                           ' |     ___   ',
                           ' |    / 1    ',
                           ' |   /  -  dx',
                           ' | \\/   x    ',
                           ' |           ',
                           '/            ')


def test_known_fraction_and_power() -> None:
    assert pretty((x**2 + 1)/(y - 1)) == _u(' 2    ', 'x  + 1', '------', 'y - 1 ')
    assert pretty(1/(1 + 1/x), use_unicode=True) == _u('  1  ', '─────', '    1', '1 + ─', '    x')


# ----------------------------------------------------------------------
# what is not a node

def test_python_containers() -> None:
    assert pretty([x, 1, (x**2,), ()]) == _u('         2       ', '[x, 1, (x ,), ()]')
    assert pretty({'a': [x, 1], (x, 2): x**2}) == _u('                     2 ', '{a: [x, 1], (x, 2): x }')
    assert pretty({x, y}) == '{x, y}' and pretty(set()) == 'set()'
    assert pretty(frozenset([x])) == 'frozenset({x})' and pretty(frozenset()) == 'frozenset()'
    assert pretty(-3) == '-3' and pretty(None) == 'None' and pretty(True) == 'True' and pretty('text') == 'text'


def test_a_matrix() -> None:
    m = ExprMatrix.from_rows([[1, x], [y**2, 1/z]])
    assert pretty(m, use_unicode=True) == _u('⎡1   x⎤', '⎢     ⎥', '⎢ 2  1⎥', '⎢y   ─⎥', '⎣    z⎦')
    assert pretty(ExprMatrix.column([x, y])) == _u('[x]', '[ ]', '[y]')
    assert pretty([m]).count('\n') == 4


def test_a_polynomial() -> None:
    assert pretty(Poly(x**2 + 1, x)) == _u('    / 2                    \\', "Poly\\x  + 1, x, domain='ZZ'/")
    assert pretty(Poly(x + 1, x), use_unicode=True) == "Poly(x + 1, x, domain='ZZ')"


def test_pprint_prints(capsys: pytest.CaptureFixture[str]) -> None:
    pprint(x**2, use_unicode=False)
    assert capsys.readouterr().out == ' 2\nx \n'


class _Sink:
    def __init__(self) -> None:
        self.written: list[str] = []

    def text(self, s: str) -> None:
        self.written.append(s)


def test_pretty_repr() -> None:
    # what init_printing installs as _repr_pretty_: a tall picture starts on a new line
    sink = _Sink()
    pretty_repr(x + 1, sink, False, PrettySettings())
    pretty_repr(x**2, sink, False, PrettySettings(use_unicode=True))
    pretty_repr(x**2, sink, True)
    assert sink.written == ['x + 1', '\n 2\nx ', '...']


# ----------------------------------------------------------------------
# pictures

def test_pictures() -> None:
    half = Picture.text('1').below(Picture.text('-'), Picture.text('2')).with_baseline(1)
    row = Picture.beside(Picture.text('10'), Picture.text(' + '), half)
    assert row.rows == ('     1', '10 + -', '     2') and row.baseline == 1
    assert row.height() == 3 and row.width() == 6
    assert Picture.text('a').above(Picture.text('bcd')).rows == ('bcd', ' a ')
    assert Picture.text('a').above(Picture.text('bcd')).baseline == 1
    assert Picture.text('ab\nc').rows == ('ab', 'c ')
    ascii, unicode = Symbology(False), Symbology(True)
    assert half.parens(ascii).rows == ('/1\\', '|-|', '\\2/')
    assert half.parens(unicode, '[', ']').rows == ('⎡1⎤', '⎢-⎥', '⎣2⎦')
    assert half.parens(ascii, '{', '}', one_row_in_ascii=True).rows == (' 1 ', '{-}', ' 2 ')
    assert half == Picture(['1', '-', '2'], 1) and half != Picture(['1', '-', '2'], 0)
    assert pretty_picture(x/y, PrettySettings()).baseline == 1


def test_the_binding_decides_the_brackets() -> None:
    printer = PrettyPrinter(PrettySettings(), RULES)
    assert printer.rule(-x*y, TOP).binding is Binding.NEGATION
    assert printer.rule(x/y, TOP).binding is Binding.FRACTION and printer.rule(x/y, TOP).stacked
    assert printer.rule(Rational(1, 2), TOP).binding is Binding.QUOTIENT
    assert printer.rule(sin(x), TOP).binding is Binding.APPLICATION
    assert printer.rule(sin(x)**2, TOP).binding is Binding.POWER
    assert printer.rule(x, TOP).binding is Binding.ATOM
    base = TOP.at(Position.BASE, Binding.POWER, strict=True)
    assert needs_brackets(PrettyResult(Picture.text('x**y'), Binding.POWER), base)
    assert not needs_brackets(PrettyResult(Picture.text('f(x)'), Binding.APPLICATION), base)
    # an operand which is open to the right is bracketed when something follows it
    factor = TOP.factor(followed=True)
    assert needs_brackets(PrettyResult(Picture.text('lim x'), Binding.PRODUCT, open_ended=True), factor)
    assert not needs_brackets(PrettyResult(Picture.text('lim x'), Binding.PRODUCT, open_ended=True),
                              TOP.factor(followed=False))
    # the contexts are immutable and know whether they are the top one
    child = TOP.at(Position.EXPONENT, Binding.LOWEST)
    assert child.position is not Position.TOP and child.in_exponent and child.delimited().in_exponent \
        and not TOP.in_exponent


# ----------------------------------------------------------------------
# symbology

def test_symbol_names() -> None:
    unicode, ascii = Symbology(True), Symbology(False)
    assert unicode.symbol('alpha') == 'α' and ascii.symbol('alpha') == 'alpha'
    assert unicode.symbol('x_1') == 'x₁' and unicode.symbol('x1') == 'x₁' and unicode.symbol('x_1^2') == 'x²₁'
    assert unicode.symbol('Lambda_beta') == 'Λᵦ' and unicode.symbol('x_y') == 'x_y'
    assert line_width(unicode.symbol('xdot')) == 1 and unicode.symbol('xprime') == 'x′'
    assert split_super_sub('a_x^1') == ('a', ['1'], ['x'])
    assert pretty(Symbol('theta_0') + 1, use_unicode=True) == 'θ₀ + 1'
    assert pretty(Dummy('t'), use_unicode=True) == 't' and pretty(Wild('w')) == 'w_'


def test_extensible_objects() -> None:
    unicode, ascii = Symbology(True), Symbology(False)
    assert ascii.vobj('(', 3) == '/\n|\n\\' and ascii.vobj('(', 1) == '('
    assert unicode.xobj('{', 4) == ['⎧', '⎪', '⎨', '⎪', '⎩']
    assert unicode.hobj('-', 3) == '───' and ascii.hobj('-', 3) == '---'
    assert unicode.xsym('*') == '⋅' and ascii.xsym('!=') == '!='
    with pytest.raises(ValueError):
        ascii.xobj('(', 0)


# ----------------------------------------------------------------------
# the other nodes

def test_quantified_formulas() -> None:
    assert pretty(ForAll(x, Exists(y, x < y)), use_unicode=True) == '∀x ∃y (x < y)'
    assert pretty(ForAll((x, y), And(x < y, y < 1)), use_unicode=True) == '∀x, y (x < y ∧ y < 1)'
    assert pretty(ForAll(x, x < 1)) == 'ForAll(x, x < 1)'
    assert pretty(Q.positive(x)) == 'Q.positive(x)'


def test_sequences_and_series() -> None:
    assert pretty(SeqFormula(n**2, (n, 0, oo)), use_unicode=True) == '[0, 1, 4, 9, …]'
    assert pretty(SeqFormula(n**2, (n, 0, 3))) == '[0, 1, 4, 9]'
    assert pretty(SeqPer((1, 2, 3), (n, 0, oo))) == '[1, 2, 3, 1, ...]'
    # symbolic bounds: SymPy raises NotImplementedError
    assert pretty(SeqFormula(n, (n, 0, x))) == 'SeqFormula(n, (n, 0, x))'
    series = pretty(fourier_series(x, (x, -pi, pi)))
    assert series.split('\n')[1] == '2*sin(x) - sin(2*x) + ---------- + ...'
    assert 'oo' in pretty(fps(cos(x), x))


def test_roots() -> None:
    assert pretty(ComplexRootOf(x**3 - x - 1, 0), use_unicode=True) == _u('       ⎛ 3           ⎞',
                                                                          'CRootOf⎝x  - x - 1, 0⎠')


def test_every_node_class_is_printed_by_a_rule() -> None:
    # every class of nodes has a rule, except the abstract ones and those
    # printed in their constructor form on purpose
    generic: set[type[Basic]] = {Atom, AtomicExpr, Expr, Boolean, Number, AssocOp, LatticeOp, Set, SeriesBase,
                                 ExprWithLimits, TranscendentalRoot, IntegralByRanges}
    printer = PrettyPrinter(PrettySettings(), RULES)
    missing: list[str] = []
    pending: list[type[Basic]] = [Basic]
    seen: set[type[Basic]] = set()
    while pending:
        cls = pending.pop()
        for sub in cls.__subclasses__():
            if sub in seen:
                continue
            seen.add(sub)
            pending.append(sub)
            if not printer.has_rule(sub) and sub not in generic and not sub.__name__.startswith('_') \
                    and not sub.__module__.startswith('sympy_extras.interop'):
                missing.append(sub.__name__)
    assert len(seen) > 250
    assert missing == []
    assert issubclass(SeqFormula, SeqBase) and printer.has_rule(SeqFormula)


def test_a_node_without_a_rule_is_printed_in_its_string_form() -> None:
    printer = PrettyPrinter(PrettySettings(), rule_table(CORE_RULES[:3]))
    f = Function('f')
    result = printer.rule(f(x, x), TOP)
    assert str(result.output) == 'f(x, x)' and result.binding is Binding.APPLICATION
    # a string of unknown structure is bracketed everywhere
    assert printer.opaque('a + b').binding is Binding.LOWEST and printer.opaque('ab').binding is Binding.ATOM
    assert printer.opaque('f(x) + g(y)').binding is Binding.LOWEST \
        and printer.opaque('f((x), y)').binding is Binding.APPLICATION
    rows = pretty(Pow(TranscendentalRoot(cos(x) - x, x, 0, 1), Integer(2))).split('\n')
    assert rows[0].strip() == '2' and rows[1] == 'TranscendentalRoot(-x + cos(x), x, 0, 1) '


def test_the_sign_of_a_negated_fraction_is_not_glued_to_its_bar() -> None:
    from sympy_extras.core import Mul
    from sympy_extras.functions.elementary.complexes import Conjugate
    # -(x/y) and -conjugate(1/x) (unevaluated) printed their minus sign
    # against the fraction bar, '--': a longer bar of x/y, the sign lost
    for e in (Mul(Integer(-1), Mul(x, Pow(y, Integer(-1)))), Mul(Integer(-1), Conjugate(Pow(x, Integer(-1))))):
        picture = pretty_picture(e, PrettySettings(use_unicode=False))
        assert picture.rows[picture.baseline] == '- -'
    # as SymPy: the Unicode bar differs from the minus sign
    picture = pretty_picture(Mul(Integer(-1), Mul(x, Pow(y, Integer(-1)))), PrettySettings(use_unicode=True))
    assert picture.rows == (' x', '-─', ' y')


def test_a_negative_exponent_is_not_written_after_a_function_name() -> None:
    from sympy_extras.core import Float
    # sin(x)**(-1.0) was printed with the exponent between the name and the argument, sin^(-1.0)(x), which
    # reads as the arc sine; the application is bracketed instead
    assert pretty(Pow(sin(x), Float(-1.0)), use_unicode=False) == _u('        -1.0', '(sin(x))    ')
    assert pretty(Pow(sin(x), -y), use_unicode=False) == _u('        -y', '(sin(x))  ')
    # (a positive exponent still goes after the name)
    assert pretty(Pow(sin(x), 2), use_unicode=False) == _u('   2   ', 'sin (x)')


def test_the_empty_sum_product_and_connectives_print_their_identity() -> None:
    from sympy_extras.core import Mul
    from sympy_extras.core.logic import Equivalent, Or, Xor
    # Add() printed as an empty picture, Mul() raised IndexError, And(), Or(), Xor() and Equivalent() printed as
    # nothing in Unicode; Equivalent(a), which is true, printed as a
    for unicode in (True, False):
        assert pretty(Add(), use_unicode=unicode) == '0' and pretty(Mul(), use_unicode=unicode) == '1'
        assert pretty(Add(x, Add()), use_unicode=unicode) == 'x + 0'
        assert pretty(And(), use_unicode=unicode) == 'True' and pretty(Equivalent(), use_unicode=unicode) == 'True'
        assert pretty(Or(), use_unicode=unicode) == 'False' and pretty(Xor(), use_unicode=unicode) == 'False'
        assert pretty(Equivalent(x < 1), use_unicode=unicode) == 'Equivalent(x < 1)'
