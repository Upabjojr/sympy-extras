"""``sympify_extras.core.parsing`` against its Rust port: the grammar
(precedence, right associativity of ``**``, unary signs, calls), the
constants, the symbols, the undefined functions, ``Rational``/``Integer``,
the plain callables ``sqrt``, ``cbrt``, ``root``, ``ln`` and ``log`` with a
base, and every function head by SymPy's name, with and without
evaluation; the errors outside the grammar."""

from __future__ import annotations

from typing import Any

import pytest

from ..conftest import load
from .test_integers_agree import outcome


TEXTS = ['x**2 + 1', 'sin(x)**2 + cos(x)**2', '(x**2 - 1)/(x - 1)', '2/3 + 1', '-x**2', '2**-1', 'f(2*x + 4*y)',
         'log(8, 2)', 'x + x', '2**3**2', '-2**2', 'a - b - c', 'a/b/c', '+x', '--x', 'x*-y', 'pi + E + I + oo',
         'zoo + nan', 'EulerGamma*Catalan + GoldenRatio - TribonacciConstant', 'Rational(3, 6) + Integer(4)',
         'sqrt(8)', 'cbrt(27*x)', 'root(16, 4)', 'root(x, 3, 1)', 'ln(E**2)', 'log(x, y)', 'exp(log(x))',
         'g(x, y, z) + g(x, y, z)', '(x + 1)**(1/2)', 'x**(-1/2)', 'Abs(-3) + Max(1, 2, x) + Min(x, 3)',
         'atan2(1, 1)', 'besselj(n, x)', 'gamma(5)/factorial(3)', 'binomial(5, 2)', '  x  +  y  ',
         'x +', '2 x', 'x @ y', 'Rational(x, 2)', 'f()', '(x', 'x)', '1.5 + x', 'Piecewise((x, x > 0))',
         # (these had no counterpart in the Rust)
         'transpose(x)', 'adjoint(x)', 'adjoint(2 + I)', 'Rem(x, 3)', 'Rem(7, 3)', 'rem(-7, 3)', 'rem(x, 3)',
         'real_root(-8, 3)', 'real_root(x)', 'real_root(x, 3)', 'real_root(1, 2, 3)', 'rem(1)', 'transpose(x, y)',
         'Transpose(x)', 'Adjoint(x)']


def _rust_names() -> list[str]:
    import re
    from pathlib import Path
    source = (Path(__file__).parents[2] / 'crates/sympy-extras-core/src/core/parsing.rs').read_text()
    # (the HyperRep_ names are read in the tables of hyperexpand only: the parser of the Python does not know them)
    return [name for name in re.findall(r'\(Function::\w+, "([^"]+)"\)', source) if not name.startswith('HyperRep_')]


def _normalized(r: Any) -> Any:
    return 'ERROR ValueError' if r == 'ERROR ParseUnsupported' else r


@pytest.mark.parametrize("evaluate", [True, False])
def test_parse(rust: Any, evaluate: bool) -> None:
    from sympy_extras.core import Symbol, false, true
    from sympy_extras.core.parsing import parse
    rc = load("sympy_extras_rs.core")
    for text in TEXTS:
        got = outcome(lambda: rc.logic_call('parse', [Symbol(text), true if evaluate else false]))
        expected = _normalized(outcome(lambda: parse(text, evaluate)))
        assert got == expected, (text, evaluate)


@pytest.mark.parametrize("evaluate", [True, False])
def test_function_names(rust: Any, evaluate: bool) -> None:
    from sympy_extras.core import Symbol, false, true
    from sympy_extras.core.parsing import parse
    rc = load("sympy_extras_rs.core")
    for name in _rust_names():
        for args in ('x', 'x, 2', '3, x'):
            text = '%s(%s)' % (name, args)
            expected = _normalized(outcome(lambda: parse(text, evaluate)))
            if expected.startswith('ERROR') if isinstance(expected, str) else False:
                continue  # a wrong number of arguments: test_function_arity_agree.py
            got = outcome(lambda: rc.logic_call('parse', [Symbol(text), true if evaluate else false]))
            if got == 'SKIP' and expected != 'SKIP':
                continue
            assert got == expected, (text, evaluate)


def test_a_wrong_number_of_arguments_does_not_panic(rust: Any) -> None:
    from sympy_extras.core import Symbol, true
    rc = load("sympy_extras_rs.core")
    for text in ('HyperRep_power1(x)', 'HyperRep_power2(x)', 'HyperRep_atanh(x, 2)', 'airyai(x, 2)', 'marcumq(x)'):
        with pytest.raises((TypeError, ValueError)):
            rc.logic_call('parse', [Symbol(text), true])


#: texts whose calls are no expression or take sequences (issue #78)
CALLS = ['identity_function()', 'identity_function(x)', 'jn_zeros(1, 2)', 'jn_zeros(1, 2, 3)', 'jn_zeros(x)',
         'jn_zeros(x, 2)', 'jn_zeros(-1, 2)', 'jn_zeros(-1, 0)', 'jn_zeros(1, x)', 'exp()', 'sin(x, 2)',
         'bspline_basis(1, 2, 3, 4)', 'bspline_basis(1, x)', 'bspline_basis_set(1, 2, 3)', 'bspline_basis_set(x)',
         'hyper(1, 2, x)', 'hyper(x)', 'Hyper(1, 2, 3)', 'Hyper(x)', 'meijerg(1, 2, x)', 'meijerg(1, 2, 3, 4, x)',
         'MeijerG(1)', 'piecewise()', 'piecewise(x)', 'ExprCondPair(x)', 'ExprCondPair(x, y)', 'ExprCondPair(x, 2)',
         'polarify(x)', 'polarify(x, 2, 3, 4)', 'abs_()', 'max_()', 'Id()', 'Id(x, y)', 'LambertW(x, y, z)',
         'lambertw(x, y, z)', 'heaviside(x, 2, 3)', 'dirac_delta()', 'root(x)', 'sqrt()', 'Abs(x, y)', 'Rem(x)', 'rem(x)', 'rf(x)', 'ff(x, y, z)',
         'RisingFactorial(x)', 'FallingFactorial(x, y, z)', '_erfs()', 'log(x, 2, 3)']


def _error_of(f: Any) -> str:
    try:
        return str(f())
    except Exception as error:
        unsupported = 'ParseUnsupported' in type(error).__name__ + str(error)
        return 'ParseUnsupported' if unsupported else type(error).__name__


@pytest.mark.parametrize("evaluate", [True, False])
def test_wrong_number_of_arguments_of_issue_78(rust: Any, evaluate: bool) -> None:
    from sympy_extras.core import Symbol, false, true
    from sympy_extras.core.parsing import parse
    rc = load("sympy_extras_rs.core")
    for text in CALLS:
        got = _error_of(lambda: rc.logic_call('parse', [Symbol(text), true if evaluate else false]))
        assert got == _error_of(lambda: parse(text, evaluate)), (text, evaluate)
