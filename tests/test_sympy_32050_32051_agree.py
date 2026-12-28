"""The fixes of sympy/sympy#32050 (vectors, conics, integrals over regions)
and sympy/sympy#32051 (strings) in the Rust port: the Python regression
tests with the functions of the port in the place of the Python ones, and
the two compared on the same inputs, the errors too."""
from __future__ import annotations

import random
from typing import Any, Callable

import pytest

from sympy_extras.core import Expr, Function, Integer, Rational, Symbol, Tuple, false, srepr, true
from sympy_extras.core.expr import to_expr
from sympy_extras.core.parsing import ParseUnsupported, parse
from sympy_extras.core.tests import test_sympy_issue_32051 as strings
from sympy_extras.diffgeom import Metric
from sympy_extras.functions import cos, exp, sin
from sympy_extras.integrals.tests import test_regions_native as regions
from sympy_extras.matrices import ExprMatrix
from sympy_extras.solvers.diophantine_quadratic import rational_parametrization
from sympy_extras.solvers.tests import test_diophantine_quadratic as quadratic
from sympy_extras.vector.orthogonal import OrthogonalCoordinates

from .conftest import load

rc = load("sympy_extras_rs.core")
NONE = Symbol('NONE')
r, t, u, v, w, x, y, z = (Symbol(name) for name in 'rtuvwxyz')


# ---------------------------------------------------------------------------
# the functions of the port

def _parse(text: str, evaluate: bool = True) -> Any:
    try:
        return rc.logic_call('parse', [Symbol(text), true if evaluate else false])
    except ValueError as error:
        assert 'not ported' not in str(error), error
        if 'ParseUnsupported' in str(error):
            raise ParseUnsupported(str(error)) from None
        raise


def _parametrization(eq: Any, point: Any, parameters: Any = None) -> Any:
    found = rc.logic_call('diophantine', [
        Symbol('rational_parametrization'), to_expr(eq), NONE, Tuple(*[to_expr(p) for p in point]),
        NONE if parameters is None else Tuple(*parameters)])
    return tuple(found.args)


def _regions(f: Any, condition: Any, variables: Any = None, measure: str = 'lebesgue') -> Any:
    return rc.logic_call('calculus', [Symbol('regions'), to_expr(f), condition,
                                      NONE if variables is None else Tuple(*variables), Tuple(), Symbol(measure),
                                      NONE, NONE])


def _geodesics(rows: list[list[Any]], coordinates: list[Symbol], parameter: Symbol) -> Any:
    m = ExprMatrix.from_rows(rows)
    given = Tuple(Integer(m.rows), Integer(m.cols), Tuple(*m.entries))
    return list(rc.logic_call('calculus', [Symbol('metric'), Symbol('geodesic_equations'), given,
                                           Tuple(*coordinates), parameter]).args)


def _orthogonal(method: str, coordinates: list[Symbol], functions: list[Any]) -> Any:
    found = rc.logic_call('calculus', [Symbol('orthogonal'), Symbol(method), Tuple(*coordinates),
                                       Tuple(*[to_expr(f) for f in functions])])
    return found.args[1].args


def _outcome(f: Callable[[], Any]) -> str:
    """The result as text, or the error with its message."""
    try:
        found = f()
    except ParseUnsupported:
        return 'ParseUnsupported'
    except RecursionError:
        return 'ParseUnsupported'
    except Exception as error:
        assert 'not ported' not in str(error), error
        return '%s: %s' % (type(error).__name__, error)
    if isinstance(found, (list, tuple)):
        return str([srepr(e) for e in found])
    return srepr(found)


# ---------------------------------------------------------------------------
# the strings

@pytest.mark.parametrize('name', [name for name in dir(strings) if name.startswith('test_')])
def test_strings_known(name: str, monkeypatch: pytest.MonkeyPatch) -> None:
    # (sympify stays the Python one: its bridge is SymPy's parser)
    monkeypatch.setattr(strings, 'parse', _parse)
    getattr(strings, name)()


TEXTS = ['1/2j', '2j**2', '2J*x', '1e3j', '.5j', '2jx', 'x2j', '0.[3]', '.[1]', '1.2[34]', '1.5[0]', '1[3]', '1.[x]',
         '1.2[34', '2.[9]j', 'x % y', 'x*y % 3', 'x % 3*y', '7 // 2 // 2', 'x // y', 'x // 2 * 3', '-7 // 2', '7.5 // 2',
         '7 % 4 * 2', '-2**3 % 5', 'x % 0', '7 // 0', 'Mod(x, 0)', 'Mod(7, 3)', 'Mod(x + x, 3, evaluate=False)',
         'x + y - x + 2', 'x - (y - x)', 'x*y/x/y', 'x/(y*x)', '-(-x)', '--x', '-(-(2*3))', 'x - -y', '-2*x', '2 - 3',
         'sin(0, evaluate=False)', 'sin(0, evaluate=True)', 'sqrt(4, evaluate=False)', 'sin(x, evaluate=1)',
         'sin(evaluate=False, x)', 'f(x, evaluate=False)', 'sin(x, evaluate=True, evaluate=False)', 'Rational(1, 2, evaluate=True)',
         'log(8, 2, evaluate=False)', 'log(8, 2, evaluate=True)', 'Max(1, 2, evaluate=False)', 'evaluate(x)', 'evaluate + 1',
         'abs(x)', 'abs(-2)', 'abs(x, y)', 'abs()', 'abs', 'max(1, 2)', 'min(x, y)', 'max()', 'pow(2, -1)', 'pow(x)',
         'pow(x, 2, 3)', 'round(x)', 'sum(x)', 'sum + 1', 'id*len', 'vars(x)', 'abs(x, evaluate=False)', 'x\n+ y', '1\n2',
         'x[0]', 'x[0] = 5', 'x; y', 'x!', '1.5e3', 'sin((1 + 1) % 3)', 'Piecewise((x % 2, x > 0), (0, True))',
         # (a modulo with a decimal number was nan in the Rust)
         '7.5 % 2', '-7.5 % 2', '7 % 0.5', '7.5 % -2.5', '0.1 % 0.03', 'x % 0.5', '0.5 % x', '(x + 2) % 0.5', '2.5*x % 5',
         '0.0 % x', 'x % 0.0', 'x % 1.0', '(x % 3) % 1.5', '(x % 0.5) % 0.25', 'pi % 0.5', '0.5 % pi', '2*pi % 1.5', '2j % 0.5',
         'oo % 0.5', '0.5 % oo', '0.5 % 0.5', 'sqrt(2) % 0.1', 'sin(1.5) % 1',
         'Sum(k % 2, (k, 0, 3))', 'Integral(2j*x, x)', '('*40 + 'x' + ')'*40, '('*400 + 'x' + ')'*400,
         'f('*400 + 'x' + ')'*400]


@pytest.mark.parametrize('evaluate', [True, False])
@pytest.mark.parametrize('text', TEXTS)
def test_strings(text: str, evaluate: bool) -> None:
    assert _outcome(lambda: _parse(text, evaluate)) == _outcome(lambda: parse(text, evaluate))


def test_random_strings() -> None:
    rng = random.Random(32051)
    atoms = ['x', 'y', '2', '3', '7', '0.5', '2j', '0.[3]', 'sin(x)', 'abs(y)', '(x + 1)', '(2*3)']
    for _ in range(300):
        text = rng.choice(atoms)
        for _ in range(rng.randint(1, 5)):
            text += rng.choice([' + ', ' - ', '*', '/', ' % ', ' // ', ' - -']) + rng.choice(atoms)
        for evaluate in (True, False):
            assert _outcome(lambda: _parse(text, evaluate)) == _outcome(lambda: parse(text, evaluate)), text


# ---------------------------------------------------------------------------
# the quadrics

def test_rational_parametrization_known(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(quadratic, 'rational_parametrization', _parametrization)
    quadratic.test_rational_parametrization_sympy_32050()


def test_rational_parametrization() -> None:
    d0, d1 = Symbol('d_0'), Symbol('d_1')
    cases: list[tuple[Expr, tuple[int, ...]]] = [
        (d0**2 + 2*d1**2 - 4, (2, 0)), (x**2 - y**2, (1, 1)), (x*y, (1, 0)), (x**2 - y**2, (0, 0)), ((x - y)**2, (1, 1)),
        (x**2 + y**2 - z**2, (0, 0, 0)), ((x + 2)*(3*x - y - 6), (-2, -12)), (x**2 + y**2 - 4, (1, 0)),
        (d0*x + d1*x - 1, (1, 0, 1))]
    for eq, point in cases:
        assert _outcome(lambda: _parametrization(eq, point)) == _outcome(lambda: rational_parametrization(eq, point)), eq
    circle = x**2 + y**2 - 4
    for parameters in [(r,), (r, t), (r, t, u)]:
        assert _outcome(lambda: _parametrization(circle, (2, 0), parameters)) \
            == _outcome(lambda: rational_parametrization(circle, (2, 0), parameters)), parameters


def test_large_cones() -> None:
    from sympy_extras.solvers.conics import cone_point
    port = load('sympy_extras_rs.solvers.conics')
    rng = random.Random(50)
    for size in (10**4, 10**8, 10**12):
        for _ in range(40):
            i, j, k = (rng.choice([-1, 1])*rng.randint(1, size) for _ in range(3))
            form = (i, j, k, 0, 0, 0)
            assert port.cone_point(form) == cone_point(form), form


# ---------------------------------------------------------------------------
# the regions, the metric and the orthogonal coordinates

def test_regions_known(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(regions, 'integrate_by_ranges', _regions)
    regions.test_hausdorff_sympy_32050()


def test_regions() -> None:
    from sympy_extras.core import eq, ne
    from sympy_extras.integrals.regions import integrate_by_ranges
    c, p = Symbol('c'), Symbol('p', positive=True)
    cases: list[tuple[Any, Any, list[Symbol], str]] = [
        (1, eq(x + y, 1), [x, y], 'hausdorff'), (x, eq(y, 0), [x, y], 'hausdorff'), (c, eq(y, 0), [x, y], 'hausdorff'),
        (-p, eq(y, 0) & (x > 0), [x, y], 'hausdorff'), (1, x > 0, [x], 'lebesgue'), (1, x > 0, [x, y], 'lebesgue'),
        (exp(-x**2), (x > 0) & (y > x), [x, y], 'lebesgue'), (1, (x > c) & (y > 0) & (y < 1), [x, y], 'lebesgue'),
        (x, ne(x, 0), [x, y], 'lebesgue'), (exp(-x), (x > 0) & (y > 0), [x, y], 'lebesgue')]
    for f, condition, variables, measure in cases:
        assert _outcome(lambda: _regions(f, condition, variables, measure)) \
            == _outcome(lambda: integrate_by_ranges(to_expr(f), condition, variables, measure=measure)), (f, condition)


def test_geodesic_equations() -> None:
    a, m, s = Function('a'), Symbol('m'), Symbol('s')
    rows: list[list[Any]] = [[Integer(-1), Integer(0)], [Integer(0), m*a(t)**2]]
    for parameter in (s, t, x, m):
        assert _outcome(lambda: _geodesics(rows, [t, x], parameter)) \
            == _outcome(lambda: Metric(rows, [t, x]).geodesic_equations(parameter)), parameter


def test_orthogonal_coordinates() -> None:
    cases: list[tuple[list[Symbol], list[Any]]] = [
        ([u, v, w], [u, v, 0]), ([u, v, w], [u*(cos(v)**2 + sin(v)**2 - 1) + u, w, 1]), ([u, v, w], [u, v]),
        ([u, v, w], [r*cos(u), v, w]), ([x, y, z], [x - y, x + y, z]), ([x, y], [x + y, y]), ([u, v], [u, v, 3]),
        ([r, t, z], [r*cos(t), r*sin(t), z]), ([u, v, w], [2*u, v, w])]
    for coordinates, functions in cases:
        assert _outcome(lambda: _orthogonal('from_transformation', coordinates, functions)) == _outcome(
            lambda: OrthogonalCoordinates.from_transformation(coordinates, functions).scale_factors), functions
    scales: list[list[Any]] = [[1, 0, 1], [1, r, Rational(1, 2)], [1, 2]]
    for factors in scales:
        assert _outcome(lambda: _orthogonal('new', [u, v, w], factors)) \
            == _outcome(lambda: OrthogonalCoordinates([u, v, w], factors).scale_factors), factors
