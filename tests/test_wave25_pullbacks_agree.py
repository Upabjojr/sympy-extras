"""Integration round 31, area ``pullbacks``, in the Rust port against the
Python, on the inputs of the regression tests
``solvers/tests/test_round31_D1.py`` (Bessel and Whittaker functions of a
rational function, :mod:`~sympy_extras.solvers.special_pullbacks`) and
``test_round31_D2.py`` (Gauss's function of a rational function,
:mod:`~sympy_extras.solvers.hypergeometric_pullbacks`), and of the doctests of
the two modules."""
from __future__ import annotations

from typing import Callable, Optional

import pytest

from sympy_extras.core import Expr, Function, Integer, Rational, Symbol, Tuple, sqrt
from sympy_extras.core.basic import Basic
from sympy_extras.solvers import hypergeometric_pullbacks as hp
from sympy_extras.solvers import special
from sympy_extras.solvers import special_pullbacks as sp
from sympy_extras.solvers.linear_ode import _normal

from .conftest import load

rc = load("sympy_extras_rs.core")
x, a, b, n = Symbol('x'), Symbol('a'), Symbol('b'), Symbol('n')
y = Function('y')(x)
NONE = Symbol('NONE')
ZERO, ONE = Integer(0), Integer(1)

Equation = tuple[Expr, Expr, Expr]


def _text(f: Callable[[], Basic]) -> str:
    """The result as text (or the name of the exception)."""
    try:
        return str(f())
    except Exception as error:
        assert 'not ported' not in str(error), error
        return type(error).__name__


def _agree(python: Callable[[], Basic], op: str, *args: Basic) -> str:
    """The text of the call in Rust, the same as that of the Python."""
    text = _text(lambda: rc.logic_call('ode', [Symbol(op), *args]))
    assert text == _text(python)
    return text


def _shown(found: Optional[list[Expr]]) -> Basic:
    return NONE if found is None else Tuple(*found)


def _agree_solutions(equation: Equation) -> str:
    A, B, C = equation
    return _agree(lambda: _shown(sp.pullback_solutions(A, B, C, x)), 'pullback_solutions', A, B, C, x)


def _id(value: object) -> str:
    return str(value)


# ---------------------------------------------------------------------------
# Bessel and Whittaker functions of a rational function (task D1)

def _bessel_equation(f: Expr, nu: Expr, u: Expr) -> Equation:
    """The equation of ``exp(Integral(u)) J_nu(sqrt(f))``."""
    fp, fpp = f.diff(x), f.diff(x, 2)
    p0 = fp/f - fpp/fp
    q0 = fp**2*(f - nu**2)/(4*f**2)
    return ONE, _normal(p0 - 2*u), _normal(u**2 - u.diff(x) - p0*u + q0)


def _whittaker_equation(f: Expr, kappa: Expr, mu: Expr, u: Expr) -> Equation:
    """The equation of ``exp(Integral(u)) M_{kappa, mu}(f)/sqrt(f')``."""
    r = sp.whittaker_invariant(f, kappa, mu**2, x)
    return ONE, _normal(-2*u), _normal(u**2 - u.diff(x) - r)


def _gauge_equation(f: Expr, nu: Expr, A: Expr, B: Expr) -> Equation:
    """The equation of ``A w + B w'`` for the solutions ``w`` of the normal
    form of the pullback of Bessel's equation by ``sqrt(f)``."""
    s = sp.bessel_invariant(f, nu**2, x)
    C = A.diff(x) + B*s
    D = A + B.diff(x)
    E1 = C.diff(x) + D*s
    E2 = C + D.diff(x)
    determinant = C*B - D*A
    return ONE, _normal((A*E2 - B*E1)/determinant), _normal((D*E1 - C*E2)/determinant)


def _derivative_equation(nu: Expr) -> Equation:
    """The equation of ``J_nu'(x)``."""
    return x**2*(x**2 - nu**2), x*(x**2 - 3*nu**2), (x**2 - nu**2)**2 - x**2 - nu**2


PULLBACKS: list[Equation] = [
    _bessel_equation(x**3 + x, n, 2/x + 1),
    (x*(x**2 + 1)**2, (x**2 - 1)*(x**2 + 1), 4*x**3*((x**2 + 1)**2 - n**2)),
    # poles at conjugate points
    _bessel_equation((x**2 - 1)/(x**2 + 1), Rational(2, 3), 1/(x - 2)),
    # zeros which are not seen: Airy's equation, y'' = x**2 y
    (ONE, ZERO, -x),
    (ONE, ZERO, -x**2),
    _bessel_equation(x**3 + x, Rational(1, 3), ZERO),
    _bessel_equation((x + 1)**3/x, ZERO, ZERO),
    _bessel_equation(x**4, Rational(1, 5), ZERO),
    _bessel_equation(x**2*(x - 1), Rational(3, 7), ZERO),
    _bessel_equation(x**3, ONE, ZERO),
    _bessel_equation(1/x, n, ZERO),
    _bessel_equation(a*x**2 + b, n, ZERO),
    # integrals with a parameter
    (x, Integer(2), -a),
    (x, Integer(2), Integer(-1)),
    (x, ONE, -x),
    _bessel_equation(-x**4/64, ZERO, -x/4),
    # Whittaker's functions
    _whittaker_equation(x + 1/x, Integer(2), Rational(1, 3), ZERO),
    _whittaker_equation(x**2 + 1, Rational(1, 2), n, x),
    _whittaker_equation(1/x, Integer(3), Rational(1, 5), ZERO),
    _whittaker_equation(x**3, a, n, ZERO),
    _whittaker_equation(x**2, Rational(1, 3), ONE, ZERO),
    (x, Rational(1, 3) - x, -Rational(2, 7)),
    (x**4, ZERO, -(x**2 + x + 1)),
    (x**2, a*x, b*x**2 + a*x + 1),
]

GAUGES: list[Equation] = [
    _gauge_equation(x**2, Rational(1, 3), ONE, x),
    _gauge_equation(-4*x, ONE, x, x**2 + 1),
    _gauge_equation(x**2 + 1, ZERO, x, ONE),
    _derivative_equation(Rational(1, 3)),
    _derivative_equation(Integer(2)),
    _derivative_equation(Rational(3, 4)),
    _gauge_equation(x**3 + x, Rational(2, 5), ZERO, ONE),
]

NO_PULLBACKS: list[Equation] = [
    (x*(x - 1)*(x - a), (x - 1)*(x - a) + x*(x - a) + x*(x - 1), x - b),
    (ONE, x, x**3),
    (ONE, ZERO, ZERO),
]


@pytest.mark.parametrize('equation', PULLBACKS, ids=_id)
def test_pullback_solutions(equation: Equation) -> None:
    assert _agree_solutions(equation).startswith('(')


@pytest.mark.parametrize('equation', GAUGES, ids=_id)
def test_gauge_transformations(equation: Equation) -> None:
    assert _agree_solutions(equation).startswith('(')


@pytest.mark.parametrize('equation', NO_PULLBACKS, ids=_id)
def test_no_pullback(equation: Equation) -> None:
    assert _agree_solutions(equation) == 'NONE'


BESSEL_FORMS: list[tuple[Expr, Expr]] = [
    (x**2, n**2), (x**3 + x, Rational(1, 9)), (1/(x**2 + 1), Rational(1, 9)), (-4*x**3/9, Rational(1, 9)),
    (a*x**2 + b, n**2),
]


@pytest.mark.parametrize('f, nu2', BESSEL_FORMS, ids=_id)
def test_bessel_pullback(f: Expr, nu2: Expr) -> None:
    r = sp.bessel_invariant(f, nu2, x)
    assert _agree(lambda: r, 'bessel_invariant', f, nu2, x) == str(r)

    def python() -> Basic:
        found = sp.bessel_pullback(r, x)
        return NONE if found is None else Tuple(found.f, found.nu2)
    assert _agree(python, 'bessel_pullback', r, x) != 'NONE'


WHITTAKER_FORMS: list[tuple[Expr, Expr, Expr]] = [
    (x, n, a**2), (x + 1/x, Integer(2), Rational(1, 9)), (x**2 + 1, Rational(1, 2), n**2),
    (-x**3, Rational(1, 3), Rational(1, 16)),
]


@pytest.mark.parametrize('f, kappa, mu2', WHITTAKER_FORMS, ids=_id)
def test_whittaker_pullback(f: Expr, kappa: Expr, mu2: Expr) -> None:
    r = sp.whittaker_invariant(f, kappa, mu2, x)
    assert _agree(lambda: r, 'whittaker_invariant', f, kappa, mu2, x) == str(r)

    def python() -> Basic:
        found = sp.whittaker_pullback(r, x)
        return NONE if found is None else Tuple(found.f, found.kappa, found.mu2)
    assert _agree(python, 'whittaker_pullback', r, x) != 'NONE'


PROJECTIVE: list[tuple[Expr, Expr, bool]] = [
    (-1 + Rational(3, 4)/x**2, -1 - Rational(1, 4)/x**2, True),
    (x, x, True),
    (sp.bessel_invariant(x**2, Rational(1, 9), x), sp.bessel_invariant(x**2, Rational(1, 16), x), False),
    # with a parameter: not tried
    (-1 + (4*n**2 - 1)/(4*x**2), -1 + (4*(n + 1)**2 - 1)/(4*x**2), False),
]


@pytest.mark.parametrize('r, s, found', PROJECTIVE, ids=_id)
def test_projective_gauge(r: Expr, s: Expr, found: bool) -> None:
    def python() -> Basic:
        gauge = sp.projective_gauge(r, s, x)
        return NONE if gauge is None else Tuple(gauge.R, gauge.A, gauge.B)
    assert (_agree(python, 'projective_gauge', r, s, x) != 'NONE') is found


# ---------------------------------------------------------------------------
# Gauss's function of a rational function (task D2)

def _gauss_equation(f: Expr, a: Expr, b: Expr, c: Expr) -> Equation:
    """The equation of ``2F1(a, b; c; f(x))``."""
    fp, fpp = f.diff(x), f.diff(x, 2)
    return f*(1 - f)*fp, fp**2*(c - (a + b + 1)*f) - f*(1 - f)*fpp, -a*b*fp**3


def _zagier(a: int, b: int, c: int) -> Equation:
    """The equation of Zagier's sporadic Apéry-like sequences."""
    return x*(1 - a*x + c*x**2), 1 - 2*a*x + 3*c*x**2, -b + c*x


def _with_factor(equation: Equation, w: Expr) -> Equation:
    """The equation of the solutions times ``exp(Integral(w))``."""
    A, B, C = equation
    return A, B - 2*w*A, C - w*B + A*(w**2 - w.diff(x))


THIRD, TWO_THIRDS = Rational(1, 3), Rational(2, 3)
CUBIC = _gauss_equation(x**2*(3 - 2*x), THIRD, TWO_THIRDS, ONE)

HYPERGEOMETRIC: list[Equation] = [
    CUBIC,
    (x*(x - 1)*(2*x - 3)*(2*x + 1), (2*x - 1)*(8*x**2 - 8*x - 3), 8*x*(x - 1)),
    (x*(x - 1)*(2*x - 1), 6*x**2 - 6*x + 1, 2*x - 1),
    (1 - x**3, -3*x**2, -x),
    _zagier(7, 2, -8), _zagier(9, 3, 27), _zagier(10, 3, 9), _zagier(12, 4, 32), _zagier(17, 6, 72),
    # imaginary and irrational exponent differences
    (x**2*(x - 1)**2*(x + 1)**2, ZERO, x**2 + Rational(1, 7)),
    _gauss_equation(x**2, Rational(1, 2) - sqrt(3)/2, Rational(1, 2) + sqrt(3)/2, ONE),
    # the quotient of the formal solutions
    _gauss_equation(x**4/(4*x - 3), Rational(29, 84), Rational(1, 84), Rational(6, 7)),
    _gauss_equation(x**4*(3 - 2*x**2), THIRD, TWO_THIRDS, ONE),
    _with_factor(CUBIC, 2*x + THIRD/(x + 1)),
    _gauss_equation(4*x/(1 + x)**2, Rational(1, 5), THIRD, Rational(2, 5)),
    _gauss_equation(x**2, ONE, THIRD, Integer(2)),
    _gauss_equation(x**3, Rational(2, 5), Rational(1, 15), TWO_THIRDS),
]

#: refusals, with the largest degree searched
REFUSED: list[tuple[Equation, int]] = [
    (_zagier(11, 3, -1), 6),
    ((x*(1 - x), 1 - 2*x, a), 6),
    ((ONE, ZERO, -x), 6),
    (_gauss_equation(x, ONE, THIRD, Integer(2)), 6),
    ((x*(x - 1)*(x - 3), ZERO, ONE), 3),
]


def _agree_hypergeometric(equation: Equation, degree: int) -> str:
    A, B, C = equation
    return _agree(lambda: _shown(hp.hypergeometric_pullback_solutions(A, B, C, x, max_degree=degree)),
                  'hypergeometric_pullback_solutions', A, B, C, x, Integer(degree), NONE)


@pytest.mark.parametrize('equation', HYPERGEOMETRIC, ids=_id)
def test_hypergeometric_pullback_solutions(equation: Equation) -> None:
    assert _agree_hypergeometric(equation, 6).startswith('(')


@pytest.mark.parametrize('equation, degree', REFUSED, ids=_id)
def test_no_hypergeometric_pullback(equation: Equation, degree: int) -> None:
    assert _agree_hypergeometric(equation, degree) == 'NONE'


FORMS: list[tuple[Expr, Equation]] = [
    (x**2*(3 - 2*x), (ZERO, ZERO, THIRD)),
    ((x**2 + 1)/x, (Rational(1, 5), Rational(1, 4), Rational(1, 7))),
    (x**4/(4*x - 3), (Rational(1, 7), Rational(1, 2), THIRD)),
    (x**3, (THIRD, Rational(1, 5), THIRD)),
    (x**2, (Rational(1, 2), sqrt(3), THIRD)),
]


@pytest.mark.parametrize('f, exponents', FORMS, ids=_id)
def test_hypergeometric_pullback(f: Expr, exponents: Equation) -> None:
    r = hp.pullback_invariant(f, exponents, x)
    assert r is not None
    invariant: Expr = r
    assert _agree(lambda: invariant, 'pullback_invariant', f, Tuple(*exponents), x) == str(r)

    def python() -> Basic:
        found = hp.hypergeometric_pullback(invariant, x)
        return NONE if found is None else Tuple(found.f, *found.exponents)
    assert _agree(python, 'hypergeometric_pullback', r, x, Integer(6), NONE) != 'NONE'


def test_invariant_with_a_parameter() -> None:
    exponents = (THIRD, THIRD, THIRD)
    assert hp.pullback_invariant(a*x, exponents, x) is None
    assert _agree(lambda: NONE, 'pullback_invariant', a*x, Tuple(*exponents), x) == 'NONE'
    assert _agree(lambda: NONE, 'pullback_invariant', x**2, Tuple(a, THIRD, THIRD), x) == 'NONE'


# ---------------------------------------------------------------------------
# the hook of special_solutions

@pytest.mark.parametrize('equation', [CUBIC, PULLBACKS[1], GAUGES[3], (x*(x - 1)*(x - 3), ZERO, ONE)], ids=_id)
def test_special_solutions(equation: Equation) -> None:
    A, B, C = equation
    node = A*y.diff(x, 2) + B*y.diff(x) + C*y
    _agree(lambda: _shown(special.special_solutions(node, y)), 'special_solutions', node, y)
