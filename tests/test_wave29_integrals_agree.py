"""Wave 29, the integrals: the inputs of the regression tests of the fixes of
sympy/sympy#32168, #32173, #32178, #32181 and #32193 in the integrals and in
``hyperexpand``, in the Rust port against the Python (``test_sympy_32168.py``,
``test_sympy_issue_32173_laplace.py``, ``test_transforms_32173.py``,
``test_sympy_issue_32178_a.py``, ``test_meijerint_32178_B.py``,
``test_sympy_issue_32178_c.py``, ``test_sympy_issue_32181_A.py``, ``..._b.py``,
``test_sympy_issue_32193_a.py``, ``..._b.py``, ``..._rd5.py``). Those tests
check the Python answers against mpmath."""
from __future__ import annotations

import re
from typing import Callable, Final, Optional, Sequence, Union

import mpmath
import pytest

from sympy_extras.core import Derivative, E, Float, I, Integer, Rational, Symbol, Tuple, oo, pi, sqrt
from sympy_extras.core.basic import Basic
from sympy_extras.core.evalf import numeric_value
from sympy_extras.core.expr import Expr, to_expr
from sympy_extras.core.logic import Boolean, and_, false, not_, or_, true
from sympy_extras.core.relational import gt, le, lt, ne
from sympy_extras.functions import (Abs, DiracDelta, Si, bessely, cos, erfc, exp, exp_polar, expint, floor, gamma,
                                    heaviside, hyper, log, meijerg, piecewise, sin, tan)
from sympy_extras.integrals.definite import (_finite_at, _Integrator, _powers_of_zero, _rational_pole_divergence,
                                             definite_integral)
from sympy_extras.integrals.integral import Integral, jump_part
from sympy_extras.integrals.laplace import transform as laplace_transform
from sympy_extras.integrals.meijer_sheets import cut_arguments, sector, sheet_condition
from sympy_extras.integrals.meijer_substitutions import _numbers_decided, _roots_in
from sympy_extras.integrals.meijer_transforms import (cosine_transform, hankel_transform, inverse_mellin_transform,
                                                      sine_transform)
from sympy_extras.integrals.meijerint import (meijerint_definite, meijerint_indefinite, meijerint_inversion,
                                              rewrite_single)
from sympy_extras.integrals.mellin import mellin_transform
from sympy_extras.integrals.risch.rationaltools import ratint
from sympy_extras.integrals.risch.rde import no_cancel_b_small, normal_denom, weak_normalizer
from sympy_extras.integrals.risch.risch import DifferentialExtension, risch_integrate
from sympy_extras.integrals.risch.tower import TowerPoly
from sympy_extras.polys.cad.indexedroot import IndexedRoot
from sympy_extras.polys.complexrootof import CRootOf
from sympy_extras.sets import Contains, Integers, interval
from sympy_extras.simplify.hyperexpand import hyperexpand

from .conftest import load

rc = load("sympy_extras_rs.core")
R = Rational
x, y, z, s, t = Symbol('x'), Symbol('y'), Symbol('z'), Symbol('s'), Symbol('t')
a, b, c = Symbol('a'), Symbol('b'), Symbol('c')
xp, tp = Symbol('x', positive=True), Symbol('t', positive=True)
xr, yr = Symbol('x', real=True), Symbol('y', real=True)
NONE = Symbol('NONE')
ZERO, ONE = Integer(0), Integer(1)
Point = dict[Basic, Basic]


def _result(f: Callable[[], Basic]) -> Union[Basic, str]:
    """The result, or the name of the exception."""
    try:
        return f()
    except NotImplementedError as error:
        assert 'not ported' not in str(error), error
        return 'NotImplementedError'
    except Exception as error:
        # (a ValueError with this message in the Rust)
        if type(error).__name__ == 'NonElementaryIntegralException' or str(error).startswith('NonElementaryIntegral'):
            return 'NonElementary'
        return type(error).__name__


def _text(found: Union[Basic, str]) -> str:
    """The text, the numbers of the dummies left out."""
    return re.sub(r'\b_?([a-zA-Z]+(?:_[a-z]+)*)_?\d+\b', r'\1', str(found))


def _call(name: str, *args: Basic) -> Basic:
    found = rc.logic_call(name, list(args))
    assert isinstance(found, Basic)
    return found


def _helper(name: str, *args: Basic) -> Basic:
    return _call('definite', Symbol('helper'), Symbol(name), *args)


def _pair(found: Optional[tuple[Expr, Boolean]]) -> Basic:
    return NONE if found is None else Tuple(found[0], found[1])


def _optional(found: Optional[Basic]) -> Basic:
    return NONE if found is None else found


def _agree(rust: Callable[[], Basic], python: Callable[[], Basic]) -> None:
    assert _text(_result(rust)) == _text(_result(python))


def _number(e: Basic, point: Point) -> Optional[complex]:
    value = e.subs(point)
    if not isinstance(value, Expr):
        return None
    number = numeric_value(value, 80)
    return None if number is None else complex(number)


def _agree_at(rust: Callable[[], Basic], python: Callable[[], Basic], points: Sequence[Point]) -> None:
    """The same text, or the same values and conditions at the ``points``:
    the form of a value found with a dummy depends on the order of the
    dummies, which the two sides number apart."""
    found, expected = _result(rust), _result(python)
    if _text(found) == _text(expected):
        return
    assert isinstance(found, Basic) and isinstance(expected, Basic), (found, expected)
    assert NONE not in (found, expected), (found, expected)
    parts = list(zip(found.args, expected.args)) if isinstance(found, Tuple) else [(found, expected)]
    compared = 0
    for one, two in parts:
        for point in points:
            if isinstance(two, Expr):
                u, v = _number(one, point), _number(two, point)
                assert (u is None) == (v is None), (one, two, point)
                if u is not None and v is not None:
                    compared += 1
                    assert abs(u - v) <= 1e-12*max(1.0, abs(v)), (one, two, point)
            else:
                assert str(one.subs(point)) == str(two.subs(point)), (one, two, point)
    assert compared


# ---------------------------------------------------------------------------
# the quadrature of Integral.evalf (#32168)

TINY: Final[Expr] = Integer(10)**60
J: Final[Integral] = Integral(Abs(x - sqrt(2)), x, 0, 3)
QUADRATURES: Final[list[tuple[Expr, int]]] = [
    (Integral(exp(-x**2)/TINY, x, 0, 2), 15), (Integral(1/(1 + x**2)/Integer(10)**30, x, 1, R(5, 2)), 15),
    (Integral(cos(x)**2/TINY, x, 0, 2), 15), (Integral(sqrt(x)/Integer(10)**30, x, 0, 3), 15),
    (Integral(exp(-x**2)/Integer(10)**100, x, -oo, oo), 15), (Integral(exp(-x**2)/Integer(10)**30, x, 0, 3), 15),
    (Integral(exp(-x), x, 100, 101), 15), (Integral(heaviside(x - R(1, 3))/Integer(10)**20, x, 0, 1), 15),
    (Integral(exp(-x)*x**50, x, 0, oo), 50), (Integral(10**20*heaviside(x - R(1, 3)), x, 0, 1), 15),
    (Integral(1 + I*exp(-x**2)/Integer(10)**30, x, 0, 2), 15),
    (Integral(Integral(sqrt(Abs(y - x)), y, 0, 1), x, 0, 1), 15), (J, 15), (gamma(J), 15), (Integral(x, x, 0, J), 15),
    (Integral(log(Abs(x)), x, -1, 1), 15), (Integral((exp(x) - 1)/x, x, -1, 1), 15), (Integral(1/x, x, -1, 1), 15),
    (Integral(floor(x), x, 0, R(11, 2)), 15), (Integral(x - floor(x), x, 0, R(7, 2)), 15),
]


@pytest.mark.parametrize('case', range(len(QUADRATURES)))
def test_evalf_of_integrals(case: int) -> None:
    e, digits = QUADRATURES[case]
    found, expected = _call('evalf', e, Integer(digits), Tuple()), e.evalf(digits)
    if str(found) == str(expected):
        return
    # (the last digits of a quadrature depend on the nodes, which the two sides choose by their own error estimates)
    assert isinstance(found, Expr) and found.is_number and not found.has(Integral), (found, expected)
    u, v = numeric_value(found, 200), numeric_value(expected, 200)
    assert u is not None and v is not None
    assert abs(u - v) <= mpmath.mpf(10)**(2 - digits)*abs(v), (found, expected)


# ---------------------------------------------------------------------------
# the Laplace and Mellin transforms (#32173)

w = Symbol('w', real=True)
INVERSIONS: Final[list[tuple[Expr, Symbol, list[Point]]]] = [
    (1/(s**2 + 2*sin(w)*s + 1 - cos(w)**2), t, [{w: R(7, 10), t: R(1, 2)}, {w: pi/6, t: R(13, 5)}]),
    (s/(s**2 + 2*sin(w)*s + 1 - cos(w)**2), t, [{w: R(7, 10), t: R(1, 2)}, {w: pi/6, t: R(13, 5)}]),
    (1/(s**2 + 1 - sin(w)**2 - cos(w)**2), t, [{w: R(7, 10), t: R(1, 2)}]),
    (1/(s*(s - 1)*sqrt(s + 3)), t, [{t: R(1, 2)}, {t: R(13, 5)}]), (1/((s + 2)*sqrt(s + 1)), t, [{t: R(1, 2)}]),
    (sqrt(s**2)/(sqrt(s) + 1)**3, t, [{t: R(1, 2)}, {t: Integer(3)}]),
    ((s**3)**R(1, 2)/(sqrt(s) + 1)**3, t, [{t: ONE}]),
    (exp(a**2*s**2)*erfc(a*s), tp, [{a: R(1, 2), tp: R(1, 3)}, {a: -R(1, 2), tp: R(1, 3)}, {a: I/2, tp: ONE}]),
    (log(b*s)/s, tp, [{b: Integer(2), tp: R(1, 3)}, {b: -1 + I, tp: ONE}]),
]


@pytest.mark.parametrize('case', range(len(INVERSIONS)))
def test_inversions(case: int) -> None:
    f, time, points = INVERSIONS[case]
    _agree_at(lambda: _call('meijerint', Symbol('inversion'), f, s, time),
              lambda: _pair(meijerint_inversion(f, s, time)),
              points)


LAPLACE: Final[list[Expr]] = [
    Derivative(heaviside(t - 1), t), Derivative(heaviside(t), t), DiracDelta(t, 1), DiracDelta(t), DiracDelta(t - 2, 1)]


@pytest.mark.parametrize('case', range(len(LAPLACE)))
def test_laplace_transforms(case: int) -> None:
    f, u = LAPLACE[case], Symbol('u', positive=True)
    _agree(lambda: _call('meijerint', Symbol('laplace_transform'), f, t, u),
           lambda: _optional(laplace_transform(f, t, u)))


cr = Symbol('c', real=True)
MELLIN: Final[list[Expr]] = [
    exp(-cr*x)*heaviside(x - 1), exp(-x)*heaviside(1 - x), (1 - x)**R(1, 2)*heaviside(1 - x), x**b*exp(-a*x),
    x**Symbol('b', real=True)*exp(-x)]


@pytest.mark.parametrize('case', range(len(MELLIN)))
def test_mellin_transforms(case: int) -> None:
    f = MELLIN[case]

    def python() -> Basic:
        found = mellin_transform(f, x, s)
        return NONE if found is None else Tuple(found.transform, found.strip[0], found.strip[1], found.condition)
    _agree(lambda: _call('mellin', Symbol('transform'), f, x, s), python)


p = Symbol('p', positive=True)
AT: Final[list[Point]] = [{x: R(1, 2), a: Integer(2), p: R(3, 2)}, {x: R(5, 2), a: R(3, 4), p: R(3, 2)}]
INVERSE_MELLIN: Final[list[tuple[Expr, Expr, Expr]]] = [
    (1/(s - a), ZERO, oo), (1/(s - p), ZERO, oo), (1/(s - a), ZERO, ONE), (1/(s + p), ZERO, oo), (1/(s - a), -oo, ONE),
    (1/(s - a), ONE, oo), (2**s*gamma(s)/gamma(s + 1) + gamma(-s)/gamma(1 - s), -oo, oo), ((2**s - 1)/s, -ONE, ONE),
    (gamma(s), -R(1, 10), ONE), (gamma(s) - 1/s, -ONE, ONE), (gamma(s), ZERO, oo), (gamma(s), -ONE, ZERO),
]


@pytest.mark.parametrize('case', range(len(INVERSE_MELLIN)))
def test_inverse_mellin_transforms(case: int) -> None:
    F, lower, upper = INVERSE_MELLIN[case]
    _agree_at(lambda: _call('meijerint', Symbol('inverse_mellin'), F, s, x, lower, upper),
              lambda: _pair(inverse_mellin_transform(F, s, x, (lower, upper))), AT)


kn, kr, kp = Symbol('kn', negative=True), Symbol('kr', real=True), Symbol('k', positive=True)
Transform = Callable[[Expr, Symbol, Expr], Optional[tuple[Expr, Boolean]]]
FREQUENCIES: Final[list[tuple[str, Expr, Symbol, list[Point]]]] = [
    ('sine', x**R(-1, 3), kn, [{kn: -R(3, 10)}]), ('cosine', x**R(-1, 3), kn, [{kn: -R(3, 10)}]),
    ('sine', x**R(-1, 3), kr, [{kr: R(3, 10)}, {kr: -R(7, 5)}]),
    ('cosine', x**R(-1, 3), kr, [{kr: R(3, 10)}, {kr: -R(7, 5)}]),
    ('sine', exp(-x)*cos(2*x), kp, [{kp: R(13, 10)}, {kp: Integer(3)}]),
    ('cosine', cos(x)/(1 + x**2), kp, [{kp: R(1, 2)}, {kp: Integer(2)}]),
    ('cosine', exp(-x)*sin(2*x), kp, [{kp: R(13, 10)}]), ('sine', 1/x, kr, [{kr: R(3, 10)}, {kr: -R(7, 5)}]),
]


@pytest.mark.parametrize('case', range(len(FREQUENCIES)))
def test_sine_and_cosine_transforms(case: int) -> None:
    name, f, k, points = FREQUENCIES[case]
    python: Transform = sine_transform if name == 'sine' else cosine_transform
    _agree_at(lambda: _call('meijerint', Symbol(name), f, x, k), lambda: _pair(python(f, x, k)), points)


@pytest.mark.parametrize('order', [ONE, Integer(2), R(1, 2)])
def test_hankel_transforms_of_a_negative_variable(order: Expr) -> None:
    _agree_at(lambda: _call('meijerint', Symbol('hankel'), exp(-x), x, kn, order),
              lambda: _pair(hankel_transform(exp(-x), x, kn, order)), [{kn: -R(4, 5)}])


# ---------------------------------------------------------------------------
# the G-functions (#32178)

br, ar = Symbol('b', real=True), Symbol('a', real=True)
wp = Symbol('w', positive=True)
DEFINITE: Final[list[tuple[Expr, Expr, Expr, list[Point]]]] = [
    (exp(br*x**2 - x**4), -oo, oo, [{br: ONE}, {br: -R(1, 2)}]),
    (exp(b*x**2 - x**4), -oo, oo, [{b: ONE}, {b: -I}, {b: 2 + I}]),
    (exp(br*x - x**3), ZERO, oo, [{br: ONE}, {br: -ONE}]),
    (exp(-a*x)/(x + c), ZERO, oo, [{a: ONE, c: ONE}, {a: 1 + 2*I, c: -2 + I}]),
    (exp(I*a*x)*Si(x), ZERO, oo, [{a: 1 + 2*I}, {a: -1 + 2*I}]),
    (exp(-x**2)/sqrt(x)*exp(-2*I*pi*x*kr), ZERO, oo, [{kr: R(3, 10)}, {kr: -R(3, 10)}]),
    (cos(a*x**2)*cos(wp*x), ZERO, oo, [{a: Integer(2), wp: R(7, 10)}, {a: Integer(-2), wp: R(7, 10)}]),
    (exp(-x**3)*exp(-s*x), ZERO, oo, [{s: ONE}, {s: -R(11, 10)}]),
    (bessely(0, (R(1, 2) + I)*x)*exp(-s*x), ZERO, oo, [{s: Integer(3)}, {s: 2 - 3*I}]),
    (meijerg([], [], [x], [], x), ONE, Integer(2), []), (meijerg([], [], [x], [], x), ZERO, oo, []),
    (hyper([x], [1], x), ZERO, ONE, []), (sqrt(x)*log(-2 - I*x), ZERO, ONE, [{}]),
]


@pytest.mark.parametrize('case', range(len(DEFINITE)))
def test_definite_integrals_of_g_functions(case: int) -> None:
    f, lower, upper, points = DEFINITE[case]
    _agree_at(lambda: _call('meijerint', Symbol('definite'), f, x, lower, upper),
              lambda: _pair(meijerint_definite(f, x, lower, upper)), points)


SHEETS: Final[list[tuple[Expr, list[Symbol]]]] = [
    (exp(a*c)*expint(1, a*c), [a, c]), (sqrt(b)*exp(b**2/8), [b]), (log(1 - a), [a]), (a**b, [a, b]), (Abs(a), [a]),
    (log(a)*hyper([a], [1], a**2), [a]), (sqrt(a/b)*meijerg([], [], [0, 0], [], a**2), [a, b]), (exp(a)*a**2, [a]),
    (gamma(a)*expint(2, -a), [a]), (log(I*a**2*c), [a, c]),
]


@pytest.mark.parametrize('case', range(len(SHEETS)))
def test_sectors(case: int) -> None:
    value, names = SHEETS[case]
    _agree(lambda: _call('meijerint', Symbol('sector'), value, Tuple(*names)), lambda: _optional(sector(value, names)))

    def cuts() -> Basic:
        found = cut_arguments(value, names)
        return NONE if found is None else Tuple(*found)
    _agree(lambda: _call('meijerint', Symbol('cut_arguments'), value, Tuple(*names)), cuts)


def test_sheet_conditions() -> None:
    cases: list[tuple[Expr, Expr]] = [(exp(-a), meijerg([], [], [0], [], a)), (log(1 + a**2), log(1 + a**2)),
                                      (sqrt(a**2), a), (a, sqrt(a**2)), (log(a**2), 2*log(a))]
    for value, exact in cases:
        _agree(lambda: _call('meijerint', Symbol('sheet_condition'), value, exact, true),
               lambda: _optional(sheet_condition(value, exact, true)))


def test_roots_and_decided_numbers() -> None:
    e = s**2 + (R(1, 2) + I)**2
    _agree(lambda: _call('meijerint', Symbol('roots_in'), e, s), lambda: Tuple(*_roots_in(e, s)))
    for condition in (and_(ne((-1 + I/2)**2/(R(1, 2) + I)**2, -1), gt(a, 0)), and_(ne((1 + I)**2, 2*I + 1), gt(a, 0))):
        _agree(lambda: _call('meijerint', Symbol('numbers_decided'), condition), lambda: _numbers_decided(condition))


bp = Symbol('b', positive=True)
SHIFTS: Final[list[Expr]] = [
    x - 2, 2 - x, x + 2, -x - 2, -2 - I*x, -2 + I*x, I*x + 3, -I*x + 3*I, x + 1 - I, -x + 1 - I, (1 + I)*x - 2,
    (1 - I)*x + 2*I, -I*x + 1 + I, I*x - 1 - I, -I*bp*x - 2, I*bp*x - 2, bp - I*x]
REWRITTEN: Final[list[Expr]] = [log(shift) for shift in SHIFTS] + [
    meijerg([], [], [x], [], x), meijerg([x], [], [], [], 2), hyper([x], [1], x), hyper([1], [x], 2*x), hyper([x],
    [1], 2)]


@pytest.mark.parametrize('case', range(len(REWRITTEN)))
def test_rewriting_as_g_functions(case: int) -> None:
    f = REWRITTEN[case]

    def python() -> Basic:
        found = rewrite_single(f, x)
        return NONE if found is None else Tuple(Tuple(*[Tuple(*term) for term in found[0]]), found[1])
    _agree(lambda: _call('meijerint', Symbol('rewrite'), f, x, Symbol('True')), python)


INDEFINITE: Final[list[tuple[Expr, Symbol]]] = [
    (x**2*heaviside(x**3 - 1), x), (heaviside(x**3 - 1), x), (log(x)**2*heaviside(x - 1), x),
    ((1 - xp)**R(3, 2)/sqrt(xp), xp), (log(xp)*heaviside(xp**2 - 1), xp), ((1 - xp**2)**R(3, 2)/xp, xp),
    (meijerg([x], [], [], [], 2), x), (hyper([x], [1], x), x)]


@pytest.mark.parametrize('case', range(len(INDEFINITE)))
def test_antiderivatives(case: int) -> None:
    f, v = INDEFINITE[case]
    _agree_at(lambda: _call('meijerint', Symbol('indefinite'), f, v), lambda: _pair(meijerint_indefinite(f, v)),
              [{v: R(1, 2)}, {v: R(3, 2)}, {v: Integer(2)}])


# ---------------------------------------------------------------------------
# hyperexpand (#32178 C)

n = Symbol('n', negative=True)
X: Final[list[Point]] = [{x: -R(2, 5)}, {x: R(5, 2)}, {x: R(1, 5) + I/2}]
EXPANSIONS: Final[list[tuple[Expr, list[Point]]]] = [
    (hyper([-R(1, 2)], [], 1 - x**2), X), (hyper([1, 1], [R(3, 2)], 1 - x**2), X), (hyper([1, R(1, 2)], [2],
    1 - x**2), X),
    (hyper([-R(1, 2)], [], x + 1), X), (hyper([1], [R(4, 3)], x**2), X), (hyper([R(1, 3)], [R(2, 3)], x**2), X),
    (hyper([1], [R(4, 3)], 1/x), X), (hyper([1], [R(4, 3)], x/(x - 1)), X), (hyper([-R(1, 2)], [], n + 1),
    [{n: -R(3, 10)}]),
    (hyper([3, -R(1, 2), -R(1, 2)], [R(1, 2), 2], 1), [{}]), (hyper([2, -R(1, 2), -R(1, 2)], [R(1, 2), 1], 1), [{}]),
    (hyper([4, -R(1, 2), -R(1, 2)], [R(1, 2), 3], 1), [{}]), (meijerg([1, 1], [], [1], [0], -2), [{}]),
    (meijerg([], [], [R(1, 2)], [0], -1), [{}]), (meijerg([], [], [R(1, 3)], [], -2), [{}]),
    (meijerg([], [], [R(1, 3)], [], I), [{}]), (meijerg([R(1, 3)], [], [], [], -I), [{}]),
    (meijerg([], [], [R(1, 3)], [], -I), [{}]), (meijerg([1, 0], [], [], [-1], -3), [{}]),
    (meijerg([R(1, 3)], [], [], [], -x), X), (meijerg([R(1, 2)], [], [R(1, 3)], [], -x), X),
    (meijerg([], [], [R(1, 3)], [], -x), X), (meijerg([], [], [R(1, 3)], [], -I*x), X),
    (meijerg([R(1, 3)], [], [0], [], -I*x), X), (meijerg([R(1, 3)], [], [], [], I*x), X),
    (hyper([R(1, 2), R(1, 2)], [1], -I*x), [{x: R(3, 10)}]), (hyper([-R(1, 2), R(1, 2)], [1], -I*x), [{x: R(3, 10)}]),
    (meijerg([], [a], [0], [], 1), [{a: Integer(3)}]), (meijerg([], [p], [0], [], 1), [{p: Integer(3)}]),
    (meijerg([a], [], [], [0], 1), [{a: Integer(3)}]), (meijerg([1, 1], [], [1], [0], 2*exp_polar(I*pi)), [{}]),
    (meijerg([1, 1], [], [1], [0], 2*exp_polar(-I*pi)), [{}]), (meijerg([1, 1], [], [1], [0], 2*exp_polar(2*I*pi)),
    [{}]),
    (meijerg([R(1, 3)], [], [R(1, 4)], [], 2*exp_polar(I*pi)), [{}]),
    (meijerg([R(1, 3)], [], [R(1, 4)], [], 2*exp_polar(-I*pi)), [{}]),
    (meijerg([1], [], [-R(5, 3)], [], n), [{n: -R(2, 5)}, {n: Integer(-3)}]),
    (meijerg([-R(1, 2)], [0, R(1, 2)], [0, -2, 1], [], -R(2, 5)), [{}]),
    (meijerg([1], [R(7, 3), R(5, 2)], [3, 2, R(1, 2)], [], -R(2, 5)), [{}]),
    (meijerg([0, R(1, 2), R(1, 2)], [], [0], [-1, 0], -1), [{}]),
]


@pytest.mark.parametrize('case', range(len(EXPANSIONS)))
def test_hyperexpand(case: int) -> None:
    f, points = EXPANSIONS[case]
    _agree_at(lambda: _call('hyperexpand', f, false, Symbol('default'), NONE), lambda: hyperexpand(f), points)


F1, F2 = Float(1.0), Float(2.0)
FLOATS: Final[list[Expr]] = [
    meijerg([F1, F1], [], [F1], [Float(0.0)], z), hyper([1, F1], [2], z), hyper([F1, F1], [F2], z),
    hyper([Float(0.5), F1], [Float(1.5)], z), meijerg([], [F1], [Float(0.0), Float(0.0)], [], z)]


@pytest.mark.parametrize('case', range(len(FLOATS)))
def test_hyperexpand_with_float_parameters(case: int) -> None:
    f = FLOATS[case]
    _agree_at(lambda: _call('floats', Symbol('hyperexpand'), f, Symbol('False'), Symbol('default'), NONE),
              lambda: hyperexpand(f), [{z: R(1, 2)}])


# ---------------------------------------------------------------------------
# the definite integrals (#32173 MH3, #32181, #32193 RT3)

UNIT: Final[Boolean] = Contains(xr, interval(ZERO, ONE))
u, v = Symbol('u'), Symbol('v')
DISC: Final[Expr] = piecewise((ONE, le(u**2 + v**2, 1)), (ZERO, true))
CIRCLE: Final[Expr] = piecewise((ONE, le((xr - 5)**2 + (yr - 5)**2, 1)), (ZERO, true))
CHORDS: Final[list[Point]] = [{v: value} for value in (ZERO, -R(3, 5), R(99, 100), ONE, -R(7, 5))]
IN_RANGES: Final[list[tuple[Expr, Symbol, Expr, Expr, list[Point]]]] = [
    (piecewise((ONE, UNIT), (ZERO, true)), xr, ZERO, Integer(2), []),
    (piecewise((ONE, not_(UNIT)), (ZERO, true)), xr, ZERO, Integer(2), []),
    (piecewise((ONE, and_(xr < 3, not_(UNIT))), (ZERO, true)), xr, ZERO, Integer(4), []),
    (piecewise((xr, UNIT), (ONE, true)), xr, -ONE, Integer(2), []),
    (piecewise((ONE, or_(UNIT, xr > 3)), (ZERO, true)), xr, ZERO, Integer(4), []),
    (piecewise((ONE, Contains(xr, Integers)), (ZERO, true)), xr, ZERO, Integer(3), []),
    (DISC, u, Integer(-2), Integer(2), CHORDS), (DISC, u, Integer(2), Integer(-2), CHORDS),
    (CIRCLE, xr, ZERO, Integer(9), [{yr: R(47, 8)}, {yr: Integer(7)}]),
    ((x**3 - 3*x + 1)**-2, x, ZERO, ONE, []),
    (exp(b*xr**2 - xr**4), xr, -oo, oo, [{b: ONE}, {b: -ONE}]),
]


@pytest.mark.parametrize('case', range(len(IN_RANGES)))
def test_definite_integrals(case: int) -> None:
    f, name, lower, upper, points = IN_RANGES[case]
    _agree_at(lambda: _call('definite', Symbol('integral'), f, name, lower, upper, Tuple(), Tuple()),
              lambda: definite_integral(f, (name, lower, upper)), points)


def test_powers_of_zero() -> None:
    for e in (3 + ZERO**(s - 1)*x, 1 + ZERO**s, x + 1, ZERO**s*ZERO**a):
        _agree(lambda: _helper('powers_of_zero', e), lambda: _pair(_powers_of_zero(e)))

    def python() -> Basic:
        found = _Integrator(None)._evaluated_antiderivative(F, f, x, ZERO, ONE)
        return NONE if found is None else Tuple(found.value, found.condition)
    F, f = x**s*hyper((s,), (s + 1,), x)/s, x**(s - 1)*exp(x)
    _agree(lambda: _helper('evaluated_antiderivative', F, f, x, ZERO, ONE), python)


def test_poles_at_root_objects() -> None:
    cubic, quintic = x**3 - 3*x + 1, x**5 - x + 1
    root, r = IndexedRoot(cubic, x, 1), CRootOf(quintic, 0)
    places: list[tuple[Expr, Expr]] = [
        (1/cubic, root), (cubic**-2, root), (1/quintic, r), (1/quintic, CRootOf(cubic, 0)), (1/cubic, ZERO),
        ((x + 1)/cubic**3, root), (1/(a*cubic), root)]
    for f, end in places:
        assert (_helper('finite_at', f, x, end) == true) is _finite_at(f, x, end), (f, end)
        for name, side in (('plus', '+'), ('minus', '-')):
            _agree(lambda: _helper('rational_pole', f, x, end, Symbol(name)),
                   lambda: _optional(_rational_pole_divergence(f, x, end, side)))
    for name, side in (('plus', '+'), ('minus', '-')):
        _agree(lambda: _helper('divergence_at', 1/cubic, x, root, Symbol(name)),
               lambda: _optional(_Integrator(None)._divergence_at(1/cubic, x, root, side)))


STEP: Final[Expr] = piecewise((xr*yr, lt(xr, yr)), (ZERO, true))
MOVING: Final[list[Integral]] = [
    Integral(STEP, xr, ZERO, Integer(2)), Integral(piecewise((ONE, lt(xr, yr)), (ZERO, true)), xr, ZERO, Integer(2)),
    Integral(piecewise((xr, lt(xr, yr)), (ZERO, true)), xr, ZERO, Integer(2)),
    Integral(heaviside(yr - xr), xr, ZERO, Integer(2)),
    Integral(piecewise((xr*yr, lt(xr, 1)), (yr**2, true)), xr, ZERO, Integer(2)),
    Integral(piecewise((ONE, lt(xr, yr)), (ZERO, true)), xr, ZERO, yr),
    Integral(piecewise((xr, lt(xr, yr)), (xr**2, true)), xr, yr, Integer(3)),
    Integral(piecewise((xr, lt(xr, 2*yr)), (ONE, true)), xr, ZERO, yr)]


@pytest.mark.parametrize('case', range(len(MOVING)))
def test_derivatives_of_integrals_with_moving_jumps(case: int) -> None:
    e = MOVING[case]
    _agree(lambda: _call('integral', Symbol('diff'), e, yr), lambda: e.diff(yr))


def test_jump_part() -> None:
    for f in (STEP, piecewise((xr*yr, lt(xr, 1)), (ZERO, true)), piecewise((xr, le(xr, 2*yr)), (yr, true))):
        _agree(lambda: _call('integral', Symbol('jump_part'), f, xr, yr), lambda: _optional(jump_part(f, xr, yr)))


# ---------------------------------------------------------------------------
# the Risch algorithm and the rational functions (#32193)

L: Final[Expr] = log(exp(x) + 1)
T: Final[Expr] = tan(x)
RISCH: Final[list[Expr]] = [
    exp(x) + exp(x + 1) + exp(2*x + 2) + exp(4*x + 4), (exp(x) + exp(x + 1) + exp(4*x + 4))/(exp(2*x + 2) + 1),
    exp(x) + exp(x + 1) + exp(R(3, 2)*(x + 1)), exp(-x) + exp(-x - 1) + exp(x/3 + R(1, 3)),
    exp(R(1, 2))/(E + exp(x)), exp(x + R(1, 2))/(exp(x + 1) + 1)**2, (x*exp(R(1, 2)) + 1)*exp(x)/E,
    log(x)*log(x**R(3, 2)), log(x**R(3, 2))*log(x**R(5, 2)), log(x + 1)*log((x + 1)**R(3, 2))/(x + 1),
    log(x**R(3, 2))**2, log(x)*log(x**R(-3, 2)), log(x**R(3, 2))**2/x, log(log(x)**R(3, 2))/x, log(x)*log(x**y),
    log(x**y),
    log(sqrt(x))**2, log(x**R(5, 2))/log(x), (exp(1/x**2)*exp(1/x)/x).diff(x), exp(x)*(2*T**3 + T**2 + 2*T + 1),
    exp(2*x)*(T**3 + T**2 + T + 1), exp(L**2), exp(x*L), exp(x)*exp(L**2)*L, exp(x)*exp(L**2)*L/(exp(x) + 1),
    x*exp(x) + log(x)]


@pytest.mark.parametrize('case', range(len(RISCH)))
def test_risch_integrate(case: int) -> None:
    f = RISCH[case]
    _agree(lambda: _call('risch_integrate', f, x), lambda: risch_integrate(f, x))


def test_branch_constants_of_the_logarithms_of_powers() -> None:
    for f in (log(x**y), log(sqrt(x))**2, log(x)*log(x**R(3, 2)), log(x**-1 + 1), log(x**R(-3, 2))*log(x**R(5, 2))):
        found = _call('risch_forms', Symbol('power_branches'), f, x)
        assert len(found.args) == len(DifferentialExtension(f, x).power_branches), f


Tower = tuple[list[Symbol], list[Expr]]
BASE: Final[Tower] = ([x], [ONE])
TANGENT: Final[Tower] = ([x, t], [ONE, t**2 + 1])


def _tower(tower: Tower) -> tuple[Tuple, DifferentialExtension]:
    gens, derivations = tower
    return (Tuple(Tuple(*gens), Tuple(*derivations), Tuple(), Tuple(), Tuple()),
            DifferentialExtension.manual([TowerPoly.from_expr(d, g) for d, g in zip(derivations, gens)]))


def _polys(*found: TowerPoly) -> Tuple:
    return Tuple(*[q.as_expr() for q in found])


def test_differential_equations_with_unreduced_coefficients() -> None:
    rust, DE = _tower(BASE)
    ga, gd = -x**2 - x - 2, x**4
    for fa, fd in ((-x**3 - 2*x**2, x**5), (-x - 2, x**3), (x**2, x**3)):
        fs = [TowerPoly.from_expr(e, x) for e in (fa, fd)]
        gs = [TowerPoly.from_expr(e, x) for e in (ga, gd)]

        def normal() -> Basic:
            A, (ba, bd), (ca, cd), h = normal_denom(fs[0], fs[1], gs[0], gs[1], DE)
            return _polys(A, ba, bd, ca, cd, h)

        def weak() -> Basic:
            q, (numerator, denominator) = weak_normalizer(fs[0], fs[1], DE)
            return _polys(q, numerator, denominator)
        _agree(lambda: _call('risch_tower', Symbol('normal_denom'), rust, fa, fd, ga, gd), normal)
        _agree(lambda: _call('risch_tower', Symbol('weak_normalizer'), rust, fa, fd), weak)


def test_solutions_in_the_base_field() -> None:
    rust, DE = _tower(TANGENT)
    for b_, c_, degree in ((ONE, ONE, 0), (ONE, ONE, 1), (ONE, ONE, 2), (ONE, t, 2), (x, t**2 + 1, 2), (ONE, t**4, 1)):
        def python() -> Basic:
            found = no_cancel_b_small(TowerPoly.from_expr(b_, t), TowerPoly.from_expr(c_, t), degree, DE)
            return _polys(found) if isinstance(found, TowerPoly) else _polys(*found)
        _agree(lambda: _call('risch_tower', Symbol('no_cancel_b_small'), rust, b_, c_, Integer(degree)), python)


QUARTICS: Final[list[Expr]] = [
    x**2*(x**2 + 1)/(x**8 + x**7 - 3*x**6 - 2*x**5 + 5*x**4 + 2*x**3 - 3*x**2 - x + 1), 1/(x**4 + x**3 + x**2 + x + 1)]


@pytest.mark.parametrize('case', range(len(QUARTICS)))
def test_conjugate_roots_printed_differently(case: int) -> None:
    f = to_expr(QUARTICS[case])
    _agree_at(lambda: _call('ratint', Symbol('ratint'), f, x, Symbol('t'), NONE), lambda: ratint(f, x),
              [{x: -ONE}, {x: R(1, 7)}, {x: Integer(2)}])
