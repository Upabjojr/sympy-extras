"""The linear equations of the ODE round in the Rust port: the special
function solutions (:mod:`sympy_extras.solvers.special`), their proofs
(:mod:`~sympy_extras.solvers.special_check`), the real forms and the
Hermite reduction of :mod:`~sympy_extras.solvers.linear_ode`, and the
series solutions (:mod:`~sympy_extras.solvers.series_ode`), on the cases of
``test_ode_round_OD.py``, ``test_ode_round_OG.py``, ``test_special.py`` and
``test_linear_ode_native.py``, compared with the Python functions by their
printed values (the numbers of the dummies are not compared)."""
from __future__ import annotations

import re
from typing import Callable, Optional

import pytest

from sympy_extras.core import Function, Integer, Rational, Symbol, Tuple, oo
from sympy_extras.core.basic import Basic
from sympy_extras.core.expr import Expr
from sympy_extras.core.function import Derivative, Subs
from sympy_extras.functions import (airyai, assoc_laguerre, assoc_legendre, besseli, besselj, chebyshevt, chebyshevu,
                                    elliptic_e, elliptic_k, exp, gegenbauer, hermite, hyper, jacobi, laguerre, legendre,
                                    log, meijerg, sin, sqrt)
from sympy_extras.functions.elementary.piecewise import piecewise
from sympy_extras.settings import configure
from sympy_extras.solvers import linear_ode, series_ode, special, special_check

from ..conftest import load

rc = load("sympy_extras_rs.core")
NONE, YES, NO = Symbol('NONE'), Symbol('yes'), Symbol('no')
x, t = Symbol('x'), Symbol('t')
y = Function('y')(x)
a, b, c, k, m, n, nu = (Symbol(name) for name in ('a', 'b', 'c', 'k', 'm', 'n', 'nu'))
ZERO, ONE = Integer(0), Integer(1)
C1 = Symbol('C1')


def norm(value: object) -> str:
    """The printed value without the numbers of the dummies."""
    return re.sub(r'\b_?([a-zA-Z]+)(_\d+)?\b', r'\1', str(value))


def call(op: str, *args: Basic) -> Basic:
    found = rc.logic_call('ode', [Symbol(op), *args])
    assert isinstance(found, Basic)
    return found


def flag(value: bool) -> Symbol:
    return YES if value else NO


def shown(found: Optional[list[Expr]]) -> Basic:
    return NONE if found is None else Tuple(*found)


# ---------------------------------------------------------------------------
# special functions

LEGENDRE = (1 - x**2)*y.diff(x, 2) - 2*x*y.diff(x) + n*(n + 1)*y
KUMMER = x*y.diff(x, 2) + (b - x)*y.diff(x) - a*y
GAUSS = x*(1 - x)*y.diff(x, 2) + (c - (a + b + 1)*x)*y.diff(x) - a*b*y
ELLIPTIC_K = x*(1 - x**2)*y.diff(x, 2) + (1 - 3*x**2)*y.diff(x) - x*y

SPECIAL: list[Expr] = [
    LEGENDRE,
    ELLIPTIC_K,
    x*(1 - x**2)*y.diff(x, 2) + (1 - x**2)*y.diff(x) + x*y,
    x*(1 - x)*y.diff(x, 2) + (1 - 2*x)*y.diff(x) - y/4,
    x*y.diff(x, 2) + (1 - x)*y.diff(x) - y/3,
    x*y.diff(x, 2) + (2 - x)*y.diff(x) - y/3,
    x*y.diff(x, 2) + (1 - x)*y.diff(x) + n*y,
    y.diff(x, 2) - 2*x*y.diff(x) + 2*n*y,
    x*(1 - x)*y.diff(x, 2) + (1 - (Rational(1, 4) + Rational(1, 3) + 1)*x)*y.diff(x) - y/12,
    GAUSS,
    (1 - x**2)*y.diff(x, 2) - x*y.diff(x) + n**2*y,
    x*(1 - x**2)*y.diff(x, 2) + (Rational(1, 2) - Rational(5, 2)*x**2)*y.diff(x) - x*y/3,
    # test_special.py
    y.diff(x, 2) + x*y,
    y.diff(x, 2) + a*y.diff(x) + (-b**2*x**2 - c)*y,
    KUMMER,
    y.diff(x, 2) + x*y.diff(x) + (n + 1)*y,
    x*y.diff(x, 2) + (a + x)*y,
    x*(x - 1)*y.diff(x, 2) + (2*x - 1)*y.diff(x) + a*y,
    4*x**2*(x - 1)**2*(x - 2)**2*y.diff(x, 2) - y,
    # the families of two and three parameters
    (1 - x**2)*y.diff(x, 2) - (2*a + 1)*x*y.diff(x) + n*(n + 2*a)*y,
    (1 - x**2)*y.diff(x, 2) + (b - a - (a + b + 2)*x)*y.diff(x) + n*(n + a + b + 1)*y,
    # not recognised: four singular points without a symmetry
    y.diff(x, 2) + y/(x*(x - 1)*(x - 3)),
]


@pytest.mark.parametrize('case', range(len(SPECIAL)))
def test_special_solutions(case: int) -> None:
    equation = SPECIAL[case]
    assert norm(call('special_solutions', equation, y)) == norm(shown(special.special_solutions(equation, y)))


INVARIANTS: list[Expr] = [
    -x,
    x,
    ZERO,
    -1/(4*x**2) - 1/(4*(x - 1)**2) + 1/(x*(x - 1)),
    x**2 + a,
    Rational(1, 4) - k/x + (m**2 - Rational(1, 4))/x**2,
    (nu**2 - Rational(1, 4))/x**2 - 1,
    -a**2,
]


@pytest.mark.parametrize('case', range(len(INVARIANTS)))
def test_normal_forms(case: int) -> None:
    r = INVARIANTS[case]
    functions: list[tuple[str, Callable[[Expr, Symbol], Optional[list[Expr]]]]] = [
        ('bessel_solutions', special.bessel_solutions), ('whittaker_solutions', special.whittaker_solutions),
        ('hypergeometric_solutions', special.hypergeometric_solutions)]
    for name, function in functions:
        assert norm(call(name, r, x)) == norm(shown(function(r, x))), (name, r)


def test_whittaker_functions() -> None:
    for kappa, mu in ((k, m), (ZERO, Rational(1, 2)), (Rational(1, 3), Rational(1, 2))):
        assert call('whittaker_m', kappa, mu, t) == special.whittaker_m(kappa, mu, t)
        assert call('whittaker_w', kappa, mu, t) == special.whittaker_w(kappa, mu, t)


NODES: list[Expr] = [
    besselj(n, x**2), besseli(n, x), airyai(x), hyper((a, b), (c,), x), hyper((a,), (b,), x), hyper((), (b,), x),
    hyper((a, b), (c, n), x), legendre(n, x), assoc_legendre(n, m, x), jacobi(n, a, b, x), gegenbauer(n, a, x),
    chebyshevt(n, x), chebyshevu(n, x), hermite(n, x), laguerre(n, x), assoc_laguerre(n, a, x), elliptic_k(x**2),
    elliptic_e(x), meijerg([], [1 - k], [m + Rational(1, 2), Rational(1, 2) - m], [], x), sin(x), x**2,
]


def test_second_order_equations() -> None:
    for node in NODES:
        expected = special_check.second_order_equation(node, t)
        found = call('second_order_equation', node, t)
        assert norm(found) == norm(NONE if expected is None else Tuple(*expected)), node


PROOFS: list[tuple[Expr, Expr, bool]] = [
    (KUMMER, hyper((a,), (b,), x), True),
    (KUMMER, x**(1 - b)*hyper((a - b + 1,), (2 - b,), x), True),
    (KUMMER, hyper((a,), (b,), 2*x), False),
    (KUMMER, hyper((a,), (b + 1,), x), False),
    (ELLIPTIC_K, elliptic_k(x**2), True),
    (ELLIPTIC_K, elliptic_e(x**2), False),
    (LEGENDRE, legendre(n, x), True),
    (LEGENDRE, legendre(n + 1, x), False),
    (LEGENDRE, piecewise((legendre(n, x), a > 0), (2*legendre(n, x), True)), True),
    (LEGENDRE, x**2, False),
    (x*y.diff(x, 2) + (Rational(1, 2) - x)*y.diff(x) - y/3,
     sqrt(x)*hyper((Rational(5, 6),), (Rational(3, 2),), x), True),
]


@pytest.mark.parametrize('case', range(len(PROOFS)))
def test_proofs_by_special_equations(case: int) -> None:
    equation, value, expected = PROOFS[case]
    assert special_check.solves_by_special_odes(equation, y, value) is expected
    assert call('solves_by_special_odes', equation, y, value) == flag(expected)


# ---------------------------------------------------------------------------
# linear_ode

LINEAR: list[Expr] = [
    # the reduction of order by the Hermite reduction
    y.diff(x, 2) - 2*x*y.diff(x) + 6*y,
    x*y.diff(x, 2) + (1 - x)*y.diff(x) + 3*y,
    (1 - x**2)*y.diff(x, 2) - 2*x*y.diff(x) + 12*y,
    # the real forms
    y.diff(x, 2) + 2*y.diff(x)/x + y,
    y.diff(x, 2) + 2*y.diff(x)/x + k**2*y,
    # the named functions before Kovacic's algorithm
    (1 - x**2)*y.diff(x, 2) - x*y.diff(x) + n**2*y,
    ELLIPTIC_K,
    # the powers of a first order equation without a RootSum
    (x**3 + x + 1)*y.diff(x) - (3*x**2 + 1)*y,
    (x**2 + 1)*y.diff(x) - (2*a*x + 1)*y,
    x*y.diff(x) - (a - 1)*y,
]


@pytest.mark.parametrize('case', range(len(LINEAR)))
def test_dsolve_linear(case: int) -> None:
    equation = LINEAR[case]
    expected = linear_ode.dsolve_linear(equation, y, special_values=False)
    assert norm(call('dsolve_linear', equation, y, YES, YES, NO)) == norm(Tuple(*expected))


def test_hermite_split() -> None:
    cases: list[tuple[Expr, Expr]] = [
        (exp(x**2)/(x**2 - Rational(1, 2))**2, ONE),
        (exp(x)/(x*(x**2 - 4*x + 2)**2), x),
        (exp(x)/x**2, x),
        (exp(x)/x**2, ONE),
        (log(x), ONE),
        (ONE, ONE),
    ]
    for v, leading in cases:
        expected = linear_ode._hermite_split(v, leading, x)
        found = call('hermite_split', v, leading, x)
        assert norm(found) == norm(NONE if expected is None else Tuple(*expected)), v


# ---------------------------------------------------------------------------
# series solutions

BESSEL = x**2*y.diff(x, 2) + x*y.diff(x) + x**2*y
AIRY = y.diff(x, 2) - x*y
LANE_EMDEN = y.diff(x, 2) + 2*y.diff(x)/x + y**5


def _solution(s: series_ode.SeriesSolution, closed: bool) -> Basic:
    ratio = None if s.recurrence is None else s.recurrence.ratio
    summed = s.closed_form() if closed else None
    return Tuple(Symbol(s.kind), s.series, s.truncated, Tuple(*s.constants), Tuple(*s.basis), s.particular,
                 Tuple(*[Tuple(rho, Integer(count)) for rho, count in s.exponents]),
                 NONE if s.recurrence is None else Symbol(repr(s.recurrence)), NONE if ratio is None else ratio,
                 flag(s.complete), NONE if summed is None else summed)


def _python_series(equation: Expr, x0: Optional[Expr], order: int, ics: Optional[dict[Basic, Expr]], closed: bool,
                   checks: bool) -> str:
    try:
        with configure(numerical_checks=checks):
            found = series_ode.series_solution(equation, y, x0, order, ics)
            return norm(Tuple(*[_solution(s, closed) for s in found]))
    except ValueError:
        return 'ValueError'


def _rust_series(equation: Expr, x0: Optional[Expr], order: int, ics: Optional[dict[Basic, Expr]], closed: bool,
                 checks: bool) -> str:
    values = Tuple(*[Tuple(key, value) for key, value in (ics or {}).items()])
    try:
        return norm(call('series_solution', equation, y, NONE if x0 is None else x0, Integer(order), values, YES,
                         flag(closed), flag(checks)))
    except ValueError:
        return 'ValueError'


def same_series(equation: Expr, x0: Optional[Expr] = None, order: int = 6, ics: Optional[dict[Basic, Expr]] = None,
                closed: bool = False, checks: bool = True) -> str:
    found = _rust_series(equation, x0, order, ics, closed, checks)
    assert found == _python_series(equation, x0, order, ics, closed, checks), equation
    return found


SERIES: list[tuple[Expr, Optional[Expr], int]] = [
    (y.diff(x, 2) + y, None, 6),
    (AIRY, None, 9),
    (AIRY, ONE, 4),
    (y.diff(x, 2) + exp(x)*y, None, 6),
    (y.diff(x, 2) + y, a, 4),
    (BESSEL, None, 6),
    # exponents which differ by an integer, without and with a logarithm
    (x**2*y.diff(x, 2) + x*y.diff(x) + (x**2 - Rational(1, 4))*y, None, 6),
    (x**2*y.diff(x, 2) + x*y.diff(x) + (x**2 - 1)*y, None, 6),
    # a triple exponent, a resonant forcing
    (x**3*y.diff(x, 3) + x*y.diff(x) - y, None, 6),
    (x**2*y.diff(x, 2) + 3*x*y.diff(x) + y - 1/x, None, 4),
    # complex exponents: a relative truncation
    (x**2*y.diff(x, 2) + x*y.diff(x) + y, None, 4),
    ((1 - x**2)*y.diff(x, 2) - 2*x*y.diff(x) + 6*y, oo, 5),
    ((1 - x**2)*y.diff(x, 2) - 2*x*y.diff(x) + 2*y, -oo, 4),
    ((1 - x**2)*y.diff(x, 2) - 2*x*y.diff(x) + 2*y, ONE, 3),
    # an irregular singular point
    (x**2*y.diff(x) + y - x, None, 6),
    # the cases of a parameter
    (x**2*y.diff(x, 2) + x*y.diff(x) + (x**2 - nu**2)*y, None, 4),
    # nonlinear equations: ordinary points, two branches, singular points
    (y.diff(x) - x - y**2, None, 4),
    (y.diff(x)**2 - 4*y, None, 4),
    (y.diff(x, 2) + sin(y), None, 5),
    (LANE_EMDEN, None, 6),
    (x*y.diff(x, 2) + y.diff(x) + y**2, None, 5),
]


@pytest.mark.parametrize('case', range(len(SERIES)))
def test_series_solution(case: int) -> None:
    equation, x0, order = SERIES[case]
    assert same_series(equation, x0, order) != 'ValueError'


def _at(order: int, point: Expr) -> Basic:
    return y.func(point) if order == 0 else Subs(Derivative(y, (x, order)), x, point)


def test_initial_values() -> None:
    same_series(y.diff(x, 2) + y, ics={_at(0, ZERO): ONE, _at(1, ZERO): ZERO}, closed=True)
    same_series(y.diff(x) - 1 - y**2, order=8, ics={_at(0, ZERO): ZERO})
    same_series(y.diff(x, 3) + y, order=5, ics={_at(0, ZERO): ONE, _at(2, ZERO): ZERO})
    same_series(AIRY, order=4, ics={_at(0, ONE): ONE, _at(1, ONE): ZERO})
    same_series(LANE_EMDEN, ics={_at(0, ZERO): ONE})
    refused: list[tuple[Expr, Optional[Expr], dict[Basic, Expr]]] = [
        # a value which contradicts the equation, a regular singular point
        (LANE_EMDEN, None, {_at(0, ZERO): ONE, _at(1, ZERO): ONE}),
        (BESSEL, None, {_at(0, ZERO): ONE}),
        # two points, another point than x0, a derivative of the order, no value of y
        (AIRY, None, {_at(0, ZERO): ONE, _at(1, ONE): ONE}),
        (AIRY, ONE, {_at(0, ZERO): ONE}),
        (AIRY, None, {_at(2, ZERO): ONE}),
        (AIRY, None, {x: ONE}),
    ]
    for equation, x0, ics in refused:
        assert same_series(equation, x0, ics=ics) == 'ValueError'
    assert same_series(AIRY, order=0) == 'ValueError'


def test_closed_forms() -> None:
    kummer = 2*x*y.diff(x, 2) + (1 - 2*x)*y.diff(x) - y
    for equation in (y.diff(x, 2) + y, y.diff(x) - y, kummer, BESSEL,
                     x**2*y.diff(x, 2) + x*y.diff(x) + (x**2 - Rational(1, 4))*y):
        same_series(equation, closed=True)
    # without numerical checks the sum is given unchecked
    same_series(y.diff(x, 2) + y, closed=True, checks=False)


def test_classify_point() -> None:
    points: list[Expr] = [ONE, ZERO, oo, -oo, a]
    for equation in (BESSEL, AIRY, y.diff(x, 2) + exp(x)*y, x**2*y.diff(x) + y):
        for point in points:
            try:
                expected = series_ode.classify_point(equation, y, point)
            except ValueError as error:  # exp(x) has no Laurent series at oo
                with pytest.raises(ValueError, match=re.escape(str(error))):
                    call('classify_point', equation, y, point)
                continue
            assert call('classify_point', equation, y, point) == Symbol(expected), (equation, point)
    for bad in (y.diff(x) - y**2, y - x):
        with pytest.raises(ValueError):
            series_ode.classify_point(bad, y)
        with pytest.raises(ValueError):
            call('classify_point', bad, y, ZERO)
