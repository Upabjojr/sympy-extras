"""sympy/sympy#32051 (parse_expr, sympify and kernS): the items which our
sympify of strings shared, through its native parser or through SymPy's
parser behind it (the bridge of sympy_extras.interop). The expected values
are Python's evaluation of the same text where it is valid Python, and
nodes built by hand."""
from __future__ import annotations

import cmath
from fractions import Fraction

import pytest

from sympy_extras.core import (Add, Basic, Expr, Float, Function, I, Integer, Lambda, Mod, Mul, Pow, Rational, Symbol,
    SympifyError, evaluate, pi, srepr, sstr, sympify)
from sympy_extras.core.parsing import ParseUnsupported, parse
from sympy_extras.functions import Abs, Max, Sin, factorial
# the bridge (SymPy's parser behind sympify) is registered by importing the interop
from sympy_extras.interop.parsing import parse_with_sympy

x, y = Symbol('x'), Symbol('y')


def _complex(e: Basic) -> complex:
    assert isinstance(e, Expr)
    value = e.doit().evalf(30)
    assert isinstance(value, Expr)
    return complex(value)


def test_sympy_issue_32051_ps1_an_imaginary_literal_is_one_number() -> None:
    # 1/2j was I/2 and 2j**2 was -2 (2*I without parentheses: 1/2*I, 2*I**2), with the bridge;
    # the native parser refused 2j
    for text in ['1/2j', '2j**2', '2j/2j', '-2j**2', '2j**-1', '1/2.5j', '2J*3', '1e3j', '.5j', '3 - 2j']:
        expected = complex(eval(text))
        for found in (parse(text), parse(text, evaluate=False), sympify(text)):
            assert cmath.isclose(_complex(found), expected, rel_tol=1e-12), (text, found)
    assert parse('1/2j') == -I/2 and parse('2j**2') == Integer(-4) and parse('-2j**2') == 4
    assert parse('x**2j') == Pow(x, Mul(Integer(2), I))
    assert srepr(parse('2j', evaluate=False)) == 'Mul(Integer(2), I)'
    # outside the native grammar the bridge keeps the literal whole too: 2j! was 2*factorial(I)
    assert sympify('2j!') == factorial(Mul(Integer(2), I))


def test_sympy_issue_32051_ps2_lambda_with_a_dict_is_refused() -> None:
    # every ':' of a lambda became ',': {1: x} was the set {1, x}, and len({1: x}) was 2
    for text in ['lambda x: {1: x}', 'lambda x: len({1: x})', 'lambda x: len({x: 1, 2: 3})', 'lambda x: x[0:1]',
                 'lambda x: lambda y: x + y']:
        with pytest.raises(SympifyError):
            sympify(text)
    assert sympify('lambda x: x + 1') == Lambda(x, x + 1)


def test_sympy_issue_32051_ps3_newlines_separate_tokens() -> None:
    # SymPy deleted the newlines ('1\n2' was 12); here they are white space between tokens, and
    # two expressions in a row are no expression in either mode
    for text in ['1\n2', '2*x\n3', 'not\nx']:
        for flag in (True, False):
            with evaluate(flag), pytest.raises(SympifyError):
                sympify(text)
    assert sympify('x +\ny') == x + y


def test_sympy_issue_32051_ps5_the_operand_of_a_factorial() -> None:
    # 'not pi!' was factorial(False): the keyword was taken for the function of a call
    with pytest.raises(SympifyError):
        sympify('not pi!')  # not factorial(pi) is Python's False, no expression
    assert sympify('2*pi!') == 2*factorial(pi)
    assert sympify('-x!') == -factorial(x) and sympify('2**3!') == Integer(64)
    # Python's conditional, as parse_expr evaluates it (a symbol is true), no SyntaxError
    assert sympify('1 if x else (y)!') == Integer(1)


def test_sympy_issue_32051_ps11_modulo_and_floor_division() -> None:
    # without evaluation the operands of % and // were evaluated (Mod(2*x, y) for (x + x) % y)
    assert parse('(x + x) % y', evaluate=False) == Mod(Add(x, x), y)
    assert parse('(2 + 3) % x', evaluate=False).args == (Add(Integer(2), Integer(3)), x)
    with evaluate(False):
        assert sympify('(x + x) % y') == Mod(Add(x, x), y)
        assert sstr(sympify('sin((1 + 1) % 3)')) == 'sin(Mod(1 + 1, 3))'
    assert parse('(x + x) % y') == Mod(2*x, y)
    # the values are Python's, with its precedence (% and // bind as * and /, from the left)
    for text in ['7 % 3', '-7 % 3', '7 % -3', '7 // 2', '-7 // 2', '(1 + 2)//3', '2*7 % 4', '7 % 4 * 2',
                 '7 // 2 // 2', '2**5 % 7', '-2**3 % 5', '7.5 % 2', '7.5 // 2']:
        expected = eval(text)
        for found in (parse(text), parse(text, evaluate=False).doit()):
            assert abs(_complex(found) - expected) < 1e-12, (text, found)
    with pytest.raises(SympifyError):
        sympify('x % 0')


def test_sympy_issue_32051_ps12_matrix_powers_without_evaluation() -> None:
    # parse_expr(evaluate=False) built the scalar Pow(MatrixSymbol, 2): refused here
    for text in ["MatrixSymbol('A', 2, 2)**2", 'Matrix([[1, 2], [3, 4]])**2', "2**MatrixSymbol('A', 2, 2)"]:
        with evaluate(False), pytest.raises(SympifyError):
            sympify(text)
    # and an error of the evaluated code is a SympifyError (NotImplementedError escaped)
    with pytest.raises(SympifyError):
        sympify("2**MatrixSymbol('A', 2, 2)")


def test_sympy_issue_32051_ps15_ps31_repeated_decimals() -> None:
    # a repetend of zeros raised TypeError; without evaluation the number was the sum 0 + 0 + 1/3
    def value(pre: str, post: str, repetend: str) -> Fraction:
        n, m = len(post), len(repetend)
        return Fraction(int(pre or '0')) + Fraction(int(post or '0'), 10**n) \
            + Fraction(int(repetend), 10**n*(10**m - 1))
    for text, parts in [('0.[0]', ('0', '', '0')), ('1.5[0]', ('1', '5', '0')), ('0.3[00]', ('0', '3', '00')),
                        ('0.[3]', ('0', '', '3')), ('1.2[34]', ('1', '2', '34')), ('.[1]', ('', '', '1')),
                        ('2.[9]', ('2', '', '9'))]:
        expected = value(*parts)
        for found in (parse(text), parse(text, evaluate=False), sympify(text)):
            assert isinstance(found, Rational) and found.as_fraction() == expected, (text, found)
    assert parse('0.[3]') == Rational(1, 3) and parse('1.2[34]') == Rational(611, 495) and parse('2.[9]') == 3
    with evaluate(False):
        assert sympify('0.[3]') == Rational(1, 3)


def test_sympy_issue_32051_ps16_long_unevaluated_chains() -> None:
    # 500 terms with evaluate=False: RecursionError (binary nodes nested 500 deep)
    text = '+'.join(['x']*500)
    e = parse(text, evaluate=False)
    assert isinstance(e, Add) and len(e.args) == 500 and len(sstr(e)) > 1000
    assert e.doit() == 500*x
    p = parse('*'.join(['x']*500) + '/y', evaluate=False)
    assert isinstance(p, Mul) and len(p.args) == 501 and p.doit() == x**500/y
    with evaluate(False):
        assert len(sympify(text).args) == 500
    # a chain is one node, a group in parentheses stays a group
    assert parse('x + y - x', evaluate=False).args == (x, y, Mul(Integer(-1), x))
    assert parse('x + (y + x)', evaluate=False).args == (x, Add(y, x))
    # and parentheses nested too deep are an error, not a RecursionError
    with pytest.raises(SympifyError):
        sympify('(' * 400 + 'x' + ')' * 400)


def test_sympy_issue_32051_ps17_the_evaluate_keyword() -> None:
    # 'keyword argument repeated' with evaluate=False; the caller's keyword is kept
    assert parse('sin(0, evaluate=False)') == Sin(Integer(0)) and parse('sin(0, evaluate=True)', evaluate=False) == 0
    assert parse('sqrt(4, evaluate=False)') == Pow(Integer(4), Rational(1, 2))
    assert parse('Abs(x, evaluate=False)', evaluate=False) == Abs(x)
    with evaluate(False):
        assert sympify('sin(0, evaluate=False)') == Sin(Integer(0))
    for text in ['sin(x, evaluate=1)', 'sin(evaluate=False, x)', 'Rational(1, 2, evaluate=False)', 'abs(x, evaluate=False)']:
        with pytest.raises(ParseUnsupported):
            parse(text)


def test_sympy_issue_32051_ps18_factorial_of_calls_attributes_subscripts() -> None:
    # SyntaxError or an AttributeError which escaped sympify
    f = Function('f')
    assert sympify('f(x)!') == factorial(f(x))
    assert sympify('Lambda(x, x)(3)!') == 6 and sympify('x.subs(x, 3)!') == 6 and sympify('[3][0]!') == 6
    assert sympify('S.Half!') == factorial(Rational(1, 2)) and sympify('(x).subs(x, 4)!') == 24
    assert sympify('5!!') == 15 and sympify('x!*y!') == factorial(x)*factorial(y)
    for text in ['x!!!', '!x', 'x.foo']:
        with pytest.raises(SympifyError):
            sympify(text)


def test_sympy_issue_32051_ps24_double_negation_kept() -> None:
    # with the bridge and evaluate(False), -(-x) was x and -(-(2*3)) was 2*3
    with evaluate(False):
        assert sympify('-(-x)') == Mul(Integer(-1), Mul(Integer(-1), x))
        assert sympify('-(-(2*3))').args[1] == Mul(Integer(-1), Mul(Integer(2), Integer(3)))
        assert sstr(sympify('x - -y')) == 'x - (-y)'


def test_sympy_issue_32051_ps26_python_builtins() -> None:
    # the names are symbols; called, they are Python's functions as parse_expr has them (abs(x) was
    # the undefined function abs, not Abs(x)), or outside the native grammar
    for name in ['id', 'sum', 'len', 'input', 'open', 'abs', 'max', 'pow']:
        assert parse(name) == Symbol(name)
        with evaluate(False):
            assert sympify(name) == Symbol(name)  # SympifyError through the bridge
    assert parse('sum + 1') == Symbol('sum') + 1
    assert parse('abs(x)') == Abs(x) and parse('abs(-2)') == 2 and parse('max(x, y)') == Max(x, y)
    assert parse('max(1, 2)') == 2 == max(1, 2) and parse('pow(x, 2)') == x**2 and parse('pow(2, -1)') == Rational(1, 2)
    for text in ['round(x)', 'len(x)', 'id(x)', 'sum(x)', 'pow(x, 2, 3)', 'divmod(7, 2)']:
        with pytest.raises(ParseUnsupported):
            parse(text)
    assert sympify('round(2.5)') == 2 == round(2.5)  # Python's, by the bridge


def test_sympy_issue_32051_ps27_statements_are_no_expression() -> None:
    # with the bridge and evaluate(False), 'x[0] = 5' was 5 and 'x + x; y' was x + x
    for text in ['x[0] = 5', 'a.b += 1', 'return x', 'x + x; y', 'x + 1\ny', 'assert x', '1\n2']:
        for flag in (True, False):
            with evaluate(flag), pytest.raises(SympifyError):
                sympify(text)
        with pytest.raises(SyntaxError):
            parse_with_sympy(text, False)


def test_sympy_issue_32051_floats_and_names_unchanged() -> None:
    # what the native parser read before keeps its value
    assert parse('2.5*x') == Float('2.5')*x and parse('x - y - z', evaluate=False).doit() == x - y - Symbol('z')
    assert parse('3 % 2 + 1') == 2 and parse('x*y % 3') == Mod(x*y, 3)
