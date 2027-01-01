"""The gaps round in the Rust port against the Python: inequalities in one
unknown (``solvers/inequalities*.py``: conjunct by conjunct, disjunct by
disjunct, rounding functions with irrational slopes, of periodic functions and
with real parameters), the complete integrals through a polynomial first
integral (``solvers/charpit.py``) and the limits of gamma functions of gamma
functions by enclosures (``series/enclosures.py``), on the inputs of the
regression tests ``solvers/tests/test_gaps_SI.py``,
``solvers/tests/test_gaps_hooks.py`` and ``series/tests/test_gaps_LO.py``
(its use in ``core/limits.py`` is compared by the tests of the limits). The
Python tests are run with the functions of the port too."""
from __future__ import annotations

from typing import Callable, Final, Iterable, Optional, Sequence, Union

import pytest

from sympy_extras.assumptions.solve import solve
from sympy_extras.core import E, Eq, Expr, Function, Mod, Ne, Rational, Symbol, Tuple, oo, pi, sqrt
from sympy_extras.core.basic import Basic
from sympy_extras.core.expr import as_expr
from sympy_extras.core.logic import Boolean, and_, or_, to_boolean, true
from sympy_extras.functions import (Abs, Max, Min, atan, ceiling, cos, digamma, exp, floor, frac, gamma, harmonic, log,
                                    loggamma, sin)
from sympy_extras.series import enclosures
from sympy_extras.series.tests import test_gaps_LO as known_limits
from sympy_extras.sets import Reals, Set
from sympy_extras.solvers import charpit, inequalities, inequalities_cases
from sympy_extras.solvers.inequalities_floor import solve_floor_relations
from sympy_extras.solvers.inequalities_logarithmic import solve_by_logarithms
from sympy_extras.solvers.solveset import solveset
from sympy_extras.solvers.tests import test_gaps_hooks as known_hooks
from sympy_extras.solvers.tests import test_gaps_SI as known

from .conftest import load

rc = load("sympy_extras_rs.core")
NONE: Final[Symbol] = Symbol('NONE')
x = Symbol('x', real=True)
a = Symbol('a', real=True)
u, v = Symbol('u'), Symbol('v')
half = Rational(1, 2)


def _call(name: str, *args: Basic) -> Basic:
    """A function of ``logic_call`` of the port."""
    found = rc.logic_call(name, list(args))
    assert isinstance(found, Basic)
    return found


def _set(found: Basic) -> Set:
    assert isinstance(found, Set), found
    return found


def _text(f: Callable[[], Optional[Basic]]) -> str:
    """The result as text, or the name of the exception."""
    try:
        found = f()
    except Exception as error:
        assert 'not ported' not in str(error), error
        return type(error).__name__
    return str(NONE if found is None else found)


def _agree(rust: Callable[[], Optional[Basic]], python: Callable[[], Optional[Basic]]) -> str:
    text = _text(rust)
    assert text == _text(python)
    return text


def _ids(value: object) -> str:
    return str(value)


# ---------------------------------------------------------------------------
# the functions of the port with the signatures of the Python

def rust_solve(formula: Boolean, assumptions: Optional[Boolean] = None) -> Set:
    given = Tuple() if assumptions is None else Tuple(assumptions)
    return _set(_call('assume_solve', Tuple(formula), Tuple(x), given, Reals, to_boolean(False)))


def rust_method(name: str, formula: Boolean, unknown: Symbol) -> Optional[Set]:
    found = _call('inequalities', Symbol(name), formula, unknown)
    return None if found == NONE else _set(found)


def rust_conjuncts(formula: Boolean, unknown: Symbol) -> Optional[Set]:
    return rust_method('conjuncts', formula, unknown)


def rust_reduce(statements: Union[Boolean, Sequence[Boolean]], symbols: Union[Symbol, Sequence[Symbol]] = ()) -> Basic:
    listed = statements if isinstance(statements, Boolean) else Tuple(*statements)
    return _call('inequalities', Symbol('reduce'), listed, symbols if isinstance(symbols, Symbol) else Tuple(*symbols))


def rust_solveset(f: Basic, unknown: Symbol, domain: Set) -> Set:
    return _set(_call('transcendental', Symbol('solveset'), f, unknown, domain))


def rust_complete_integral(equation: Basic, f: Basic) -> Optional[Basic]:
    found = _call('systems', Symbol('complete_integral'), equation, f)
    return None if found == NONE else found


def rust_check_complete_integral(equation: Basic, f: Basic, solution: Basic) -> bool:
    return _call('systems', Symbol('check_complete_integral'), equation, f, solution) == true


def _optional(found: Basic) -> Optional[Expr]:
    """An empty Tuple is Python's None."""
    return None if isinstance(found, Tuple) and not found.args else as_expr(found)


def rust_enclosed_limit(e: Expr, unknown: Symbol, x0: Expr) -> Optional[Expr]:
    return _optional(_call('series', Symbol('enclosed_limit'), e, unknown, x0))


def rust_limit_by_parts(e: Expr, unknown: Symbol) -> Optional[Expr]:
    return _optional(_call('series', Symbol('limit_by_parts'), e, unknown))


def rust_nested_gamma_functions(e: Expr, unknown: Symbol) -> bool:
    return _call('series', Symbol('nested_gamma_functions'), e, unknown) == true


# ---------------------------------------------------------------------------
# the regression tests of the Python on the port

def _checks(names: Iterable[str]) -> list[str]:
    return [name for name in names if name.startswith('test_')]


@pytest.mark.parametrize('name', _checks(vars(known)))
def test_known_inequalities(name: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(known, '_solve', rust_solve)
    # (imported by the tests themselves)
    monkeypatch.setattr(inequalities, 'reduce_inequalities', rust_reduce)
    monkeypatch.setattr(inequalities_cases, 'solve_by_conjuncts', rust_conjuncts)
    monkeypatch.setattr(charpit, 'complete_integral', rust_complete_integral)
    monkeypatch.setattr(charpit, 'check_complete_integral', rust_check_complete_integral)
    vars(known)[name]()


@pytest.mark.parametrize('name', _checks(vars(known_hooks)))
def test_known_hooks(name: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(known_hooks, 'solveset', rust_solveset)
    vars(known_hooks)[name]()


@pytest.mark.parametrize('name', ['test_digamma_of_nested_gamma_functions', 'test_the_helpers'])
def test_known_enclosures(name: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(known_limits, 'enclosed_limit', rust_enclosed_limit)
    monkeypatch.setattr(known_limits, 'limit_by_parts', rust_limit_by_parts)
    monkeypatch.setattr(known_limits, 'nested_gamma_functions', rust_nested_gamma_functions)
    vars(known_limits)[name]()


# ---------------------------------------------------------------------------
# the answers of the port against those of the Python

SOLVED: list[Boolean] = [
    Abs(x)**(1/x) > 1, Abs(x)**(1/x) <= 1, Eq(floor(sin(x)), 0), Eq(ceiling(cos(x)), 1), floor(sin(x)) < 0,
    Mod(x, pi) < 1, Mod(x, 2*pi) < pi, frac(x/pi) < Rational(1, 3), frac(pi*x) < half, frac(-pi*x) < half,
    Mod(x, E) >= 1, floor(sqrt(2)*x) + floor(x/sqrt(2)) > 3, Mod(x, pi) + Mod(x, 2*pi) < 1,
    Max(x, exp(x)) < 2, Min(x, log(x)) > 0, Min(x, sin(x)) > 0, Max(x, exp(-x)) > 2, Min(exp(x), 2 - x) >= 1,
    and_(x > 0, sin(x) > 0), and_(x > -1, x < 7, sin(x) > half), and_(x < 0, cos(x) >= 0, frac(x) < half),
    or_(x < 0, sin(x) > half), or_(log(x) > 1, sin(x) > half), floor(x) > a, floor(x) >= a, floor(x) < a,
    floor(x) <= a, ceiling(x) < a, ceiling(x) <= a, ceiling(x) > a, ceiling(x) >= a, Eq(floor(x), a), Eq(ceiling(x), a),
    Ne(floor(x), a), Ne(ceiling(x), a), floor(2*x + 1) > a, 1 - 2*floor(x) > a, frac(x) < a, frac(x) >= a,
    Mod(x, 3) < a, Eq(frac(x), a), Ne(frac(x), a), Mod(x, pi) < a, floor(exp(x)) > a, atan(x) + atan(1/x) > 0]


@pytest.mark.parametrize('formula', SOLVED, ids=_ids)
def test_solve(formula: Boolean) -> None:
    _agree(lambda: rust_solve(formula), lambda: solve(formula, x, domain=Reals))


@pytest.mark.parametrize('formula', SOLVED, ids=_ids)
def test_entry_points(formula: Boolean) -> None:
    _agree(lambda: _call('inequalities', Symbol('is_unsolved'), formula, x),
           lambda: to_boolean(inequalities.unsolved_by_solve(formula, x)))
    _agree(lambda: rust_method('unsolved', formula, x), lambda: inequalities.solve_unsolved_univariate(formula, x))


METHODS: list[tuple[str, Callable[[Boolean, Symbol], Optional[Set]], list[Boolean]]] = [
    ('conjuncts', inequalities_cases.solve_by_conjuncts, [
        and_(exp(x) > x, exp(x) < 2), x > 0, and_(x > 0, sin(x) > 0), and_(sin(x) > 0, cos(x) > 0),
        and_(x > 0, x < a), and_(exp(x) > 2, exp(x) < 1)]),
    ('disjuncts', inequalities_cases.solve_by_disjuncts, [
        or_(x < 0, sin(x) > half), or_(log(x) > 1, sin(x) > half), or_(sin(x) > half, sin(x) < -half), x > 0]),
    ('floor', solve_floor_relations, [
        floor(x) + floor(a) > 1, floor(x)*a > 1, floor(x) + frac(x) > a, floor(1/x) > a, Ne(floor(log(x)), a),
        floor(x) > u, Mod(x, -pi) < a, Mod(x, a) < 1, floor(pi*x + 1) > x, floor(pi*x) + floor(x) > 1]),
    ('logarithms', solve_by_logarithms, [Abs(x)**(1/x) > 1, Abs(x)**x > 1, x**x > 1])]
CASES = [(name, method, formula) for name, method, formulas in METHODS for formula in formulas]


@pytest.mark.parametrize('name,method,formula', CASES, ids=_ids)
def test_methods(name: str, method: Callable[[Boolean, Symbol], Optional[Set]], formula: Boolean) -> None:
    _agree(lambda: rust_method(name, formula, x), lambda: method(formula, x))


def test_reduce_inequalities() -> None:
    _agree(lambda: rust_reduce(u**2 > 4, u), lambda: inequalities.reduce_inequalities(u**2 > 4, u))
    _agree(lambda: rust_reduce([u > 1, u < 3], u), lambda: inequalities.reduce_inequalities([u > 1, u < 3], u))
    _agree(lambda: rust_reduce(frac(u) > half), lambda: inequalities.reduce_inequalities(frac(u) > half))
    triangle: list[Boolean] = [u + v < 1, u > 0, v > 0]
    _agree(lambda: rust_reduce(triangle, [u, v]), lambda: inequalities.reduce_inequalities(triangle, [u, v]))


@pytest.mark.parametrize('formula', [sin(x) > 0, Mod(x, pi) < 1, Max(x, exp(x)) < 2, sin(x) + cos(x**2) > 0], ids=_ids)
def test_solveset(formula: Boolean) -> None:
    _agree(lambda: rust_solveset(formula, x, Reals), lambda: solveset(formula, x, Reals))


def test_complete_integral() -> None:
    w = Function('w')(u, v)
    assert isinstance(w, Expr)
    equation = w.diff(u)**2 + u*w.diff(v) - w
    found, expected = rust_complete_integral(equation, w), charpit.complete_integral(equation, w)
    assert isinstance(found, Eq) and expected is not None
    assert found.lhs == expected.lhs == w
    if found.rhs != expected.rhs:
        # (the first integrals come in an order which depends on time limits, and a complete integral is not unique:
        # another one must be proved by the Python check and have both constants)
        assert {Symbol('a'), Symbol('b')} <= found.rhs.free_symbols
        assert charpit.check_complete_integral(equation, w, found), (found, expected)


INNER = log(gamma(log(gamma(u))))
LIMITS: list[tuple[Expr, Expr]] = [
    (INNER, oo), (gamma(log(gamma(u))), oo), (INNER/(u*log(u)**2), oo), (exp(digamma(INNER))/u, oo),
    (loggamma(loggamma(-u))/(u*log(-u)**2), -oo), (loggamma(u)/(u*log(u)), oo), (digamma(u)/log(u), oo),
    (harmonic(u) - log(u), oo), (atan(loggamma(u)), oo), (1/gamma(u), oo), (-gamma(u), oo), (gamma(u)*sin(u), oo),
    (u**2, oo), (gamma(u), as_expr(Rational(0)))]


@pytest.mark.parametrize('e,x0', LIMITS, ids=_ids)
def test_enclosed_limit(e: Expr, x0: Expr) -> None:
    _agree(lambda: rust_enclosed_limit(e, u, x0), lambda: enclosures.enclosed_limit(e, u, x0))
    assert rust_nested_gamma_functions(e, u) == enclosures.nested_gamma_functions(e, u)


# (u*exp(-u) is a RecursionError in the Python for a u which is not known to be real, and so in the port)
t = Symbol('t', positive=True)
PARTS: list[tuple[Expr, Symbol]] = [
    (e, u) for e in (u - log(u), log(u) - u, (2*u - exp(u))/u, log(log(u))/u, exp(-u)*u, atan(-u), (1 + 1/u)**2,
                     sqrt(u)*log(u), sin(u), as_expr(Rational(3)), v)]
PARTS += [(e, t) for e in (exp(-t)*t, log(t)/t, t - exp(log(t)**2), t**2*exp(-t) + log(1 + 1/t), (t - t**2)/t**3)]


@pytest.mark.parametrize('e,unknown', PARTS, ids=_ids)
def test_limit_by_parts(e: Expr, unknown: Symbol) -> None:
    _agree(lambda: rust_limit_by_parts(e, unknown), lambda: enclosures.limit_by_parts(e, unknown))
