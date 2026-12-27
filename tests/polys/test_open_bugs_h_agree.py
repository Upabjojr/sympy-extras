"""The fixes of the open bugs of group H in the Rust port, against the Python
(``polys/tests/test_open_bugs_h.py``, ``integrals/tests/test_open_bugs_h.py``):
``Poly`` over a number field, polynomials in different generators, and the
kinks of an integrand as nodes of the quadrature."""
from __future__ import annotations

import operator
from typing import Any, Callable, Optional, Sequence

import mpmath
import pytest

from sympy_extras.core import I, Integer, Rational, Symbol, Tuple, pi, true
from sympy_extras.core.basic import Basic
from sympy_extras.core.expr import Expr
from sympy_extras.core.function import expand
from sympy_extras.functions import cos, sin, sqrt
from sympy_extras.integrals.definite import _numeric_kinks, _quadrature
from sympy_extras.polys.polytools import Extension, Poly
from sympy_extras.printing import latex

from ..conftest import load
from .test_poly_agree import failed, python_report

rc = load("sympy_extras_rs.core")
x, y, a = Symbol('x'), Symbol('y'), Symbol('a')
s2, s3 = sqrt(Integer(2)), sqrt(Integer(3))
cube = Integer(2)**Rational(1, 3)


def _option(extension: Extension) -> Optional[Basic]:
    if extension is True:
        return true
    if isinstance(extension, Expr):
        return Tuple(extension)
    assert isinstance(extension, (list, tuple))
    return Tuple(*extension)


CASES: list[tuple[Expr, Expr, list[Expr], Extension]] = [
    (x**2 - 2, x - s2, [x], s2),
    (x**2 - s2*x, x + 1, [x], True),
    (x**2 - 2, x + 1, [x], True),
    (x**4 - 5*x**2 + 6, x**2 - s2*x, [x], [s2, s3]),
    (x**2 + 1, x - s2*I, [x], s2*I),
    (3*x**2 - 6, 2*x - 2*s2, [x], s2),
    ((x - s2)**2*(x + 1), x - s2, [x], True),
    (x**4 + 1, x**2 + s2*x + 1, [x], s2),
    (x**3 - 2, x - cube, [x], cube),
    (x**3 - s2*x, x, [x], True),
    (x**2 - 2*y**2, x - s2*y, [x, y], s2),
    (x*y - s2, y + s2*x + 1, [x, y], True),
    ((x - s2*y)**2*(x + y), (x - s2*y)*(y + 1), [x, y], True),
    (x**2 + y, x, [x], s2),
    (x - s3, y*x, [x], s2),
    (Integer(0), x - s2, [x], s2),
    (s2, x - s2, [x], s2),
    (x**2 - 2, x, [x], pi),
    (x**2 - s2, x + s2, [], True),
]


@pytest.mark.parametrize('case', range(len(CASES)))
def test_poly_over_a_number_field(case: int) -> None:
    e, other, gens, extension = CASES[case]
    expected = python_report(e, other, gens, extension)
    got = dict(rc.poly_report(e, other, gens, _option(extension)))
    assert {k: str(got.get(k)) for k in expected} == {k: str(v) for k, v in expected.items()}


PAIRS: list[tuple[Expr, Expr, Sequence[Expr], Sequence[Expr], Extension]] = [
    (x + 1, a*y + 1, [x], [y], None),
    (x, pi*y, [x], [y], None),
    (x, s2*y, [x], [y], None),
    (s2*y, x, [y], [x], None),
    (a*x + 1, pi*y + 1, [x], [y], None),
    (x/a + 1, y, [x], [y], None),
    (a*x, a, [x], [a], None),
    (a*x, a*y, [x], [y], None),
    (x - s2, y - s2, [x], [y], s2),
    (x - s2, x - s3, [x], [x], True),
    (x - s2, a*x + 1, [x], [x], None),
    (x**2 - 2, x**2 - 2, [x], [x], s2),
]


@pytest.mark.parametrize('case', range(len(PAIRS)))
def test_two_polynomials(case: int) -> None:
    e, other, first, second, extension = PAIRS[case]
    f, g = Poly(e, *first, extension=extension), Poly(other, *second, extension=extension)
    args = [e, other, Tuple(*first), Tuple(*second)] + ([] if extension is None else [_option(extension)])
    operations: dict[str, Callable[[Any, Any], Any]] = {'poly_add': operator.add, 'poly_mul': operator.mul,
                                                        'poly_gcd': Poly.gcd, 'poly_eq': operator.eq}
    for name, operation in operations.items():
        found = failed(lambda: str(rc.polytools_call(name, args, [])))
        assert found == failed(lambda: str(operation(f, g))), name
    # the value, whatever the domain
    assert expand((f * g).as_expr() - e*other) == 0


def test_a_number_field_and_other_operands() -> None:
    over = Tuple(s2)
    p = Poly(x**2 - 2, x, extension=s2)
    for operand in (Integer(1), s3, y, s2*x, y*x + s3):
        assert str(rc.polytools_call('poly_add_expr', [p.as_expr(), operand, Tuple(x), over], [])) == str(p + operand)
    e = x**2 - s2*y
    for gens in ((y, x), (x,), (y,)):
        expected = str(Poly(Poly(e, x, y, extension=True), *gens))
        assert str(rc.polytools_call('poly_with_gens', [e, Tuple(x, y), Tuple(*gens), true], [])) == expected


def test_kinks_and_the_quadrature() -> None:
    def op(name: str, *args: Basic) -> Any:
        return rc.logic_call('definite', [Symbol(name), *args])
    for f, lo, hi, mlo, mhi in ((sqrt(2 + 2*sin(x)), Integer(0), 2*pi, mpmath.mpf(0), 2*mpmath.pi),
                                (abs(cos(x)) + x, Integer(-1), Integer(5), mpmath.mpf(-1), mpmath.mpf(5)),
                                (sqrt(3 + sin(x)), Integer(0), Integer(7), mpmath.mpf(0), mpmath.mpf(7))):
        found = [float(k) for k in op('kinks', f, x, lo, hi).args]
        with mpmath.workdps(30):
            expected = [float(k) for k in _numeric_kinks(f, x, mlo, +mhi)]
        assert len(found) == len(expected) and all(abs(u - v) < 1e-11 for u, v in zip(found, expected))
    value = _quadrature(sqrt(1 + sin(x)), x, Integer(-2), Integer(5))
    pair = op('quadrature', sqrt(1 + sin(x)), x, Integer(-2), Integer(5), Tuple())
    assert value is not None
    assert abs(complex(*(float(part) for part in pair.args)) - value) < 1e-12


@pytest.mark.parametrize('f, hi, expected', [(sqrt(2 + 2*sin(x)), 2*pi, Integer(8)),
                                             (sqrt(1 - sin(2*x)), pi, 2*s2)])
def test_integrals_with_a_kink(f: Expr, hi: Expr, expected: Expr) -> None:
    found = rc.logic_call('definite', [Symbol('integral'), f, x, Integer(0), hi, Tuple(), Tuple()])
    assert found == expected


def test_printing_over_a_number_field() -> None:
    p = Poly(x**2 - 2, x, extension=s2)
    assert rc.latex(p) == latex(p)
