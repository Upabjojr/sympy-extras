"""The special functions, sets, polynomials and simplification of the limits
round in the Rust port against the Python: the tractable forms at infinity,
the sectors of the asymptotic series, the cuts whose side a parameter
decides, a symbol which may stand for a tuple, the polynomials of products
built unevaluated, the products of factors which do not commute and the
cases at the ends of open regions."""
from __future__ import annotations

from typing import Callable, Optional, Sequence

import pytest

from sympy_extras._special_values import CasesIncomplete, Point, with_special_values
from sympy_extras.concrete.expr_with_limits import Product
from sympy_extras.core import Dummy, Function, I, Integer, Rational, Symbol, Tuple, evaluate, oo
from sympy_extras.core.basic import Basic
from sympy_extras.core.expr import Expr
from sympy_extras.core.function import AppliedUndef
from sympy_extras.core.logic import and_, true
from sympy_extras.core.relational import Eq, Gt, Lt
from sympy_extras.functions import (asin, atan, conjugate, digamma, exp, lerchphi, li, log, loggamma, sign, sqrt,
    uppergamma)
from sympy_extras.functions.elementary.piecewise import piecewise
from sympy_extras.functions.special._tractable import tractable_at_infinity, unbounded_order
from sympy_extras.functions.special.error_functions import eis, erfs
from sympy_extras.functions.special.gamma_functions import infinite_direction, within_sector
from sympy_extras.functions.special.struve import struveh, struvel
from sympy_extras.integrals.integral import Integral
from sympy_extras.polys.polytools import gcd
from sympy_extras.series.branchcuts import undecided_cut
from sympy_extras.sets import (PowerSet, Reals, Set, complement, condition_set, finite_set, intersection, interval,
    point_set, product_set)
from sympy_extras.simplify.simplify import simplify
from sympy_extras.solvers.recurr import rsolve_linear

from .conftest import load

rc = load("sympy_extras_rs.core")

x, y, z, a, h = Symbol('x'), Symbol('y'), Symbol('z'), Symbol('a'), Symbol('h')
t, u = Symbol('t', real=True), Symbol('u', real=True)
p = Symbol('p', positive=True)
k, m, n = (Symbol(s, integer=True) for s in 'kmn')


def outcome(f: Callable[[], object]) -> str:
    try:
        r = f()
    except NotImplementedError as e:
        return 'SKIP' if 'not ported' in str(e) else 'NotImplementedError'
    except Exception as e:
        return type(e).__name__
    return 'None' if r is None or str(r) in ('NONE', '()') else str(r)


def call(name: str, *args: Basic) -> Callable[[], object]:
    return lambda: rc.logic_call(name, list(args))


def same(name: str, args: Sequence[Basic], expected: Callable[[], object]) -> None:
    got = outcome(call(name, *args))
    assert got == outcome(expected), (name, args)


@pytest.mark.parametrize("e", [lerchphi(Rational(1, 2), 3, x), lerchphi(Rational(1, 2), a, x), uppergamma(2, x),
                               uppergamma(Rational(1, 3), x), uppergamma(a, x), struveh(1, x), struvel(1, x),
                               struveh(Rational(1, 3), x), li(x)])
def test_tractable_at_infinity(e: Expr) -> None:
    from sympy_extras.core.function import DefinedFunction
    assert isinstance(e, DefinedFunction)
    f: DefinedFunction = e
    arguments = tuple(b for b in f.args if isinstance(b, Expr))
    same('series', [Symbol('tractable_at_infinity'), e, x], lambda: tractable_at_infinity(f, arguments, x))


@pytest.mark.parametrize("e", [x, exp(x), log(x), sqrt(x) + 1, x**a, Integer(3)])
def test_unbounded_order(e: Expr) -> None:
    same('series', [Symbol('unbounded_order'), e, x], lambda: unbounded_order(e, x))


@pytest.mark.parametrize("point", [oo, -oo, oo*I, -oo*I, oo*sign(1 + I), oo*sign(-1 + I), oo*sign(-1 - 2*I), x,
                                   Integer(1), oo*sign(x)])
def test_sectors(point: Expr) -> None:
    same('series', [Symbol('infinite_direction'), point], lambda: infinite_direction(point))
    for angle in (Rational(3, 4), Rational(1, 2), Integer(1)):
        for closed in (False, True):
            args = [Symbol('within_sector'), point, Integer(angle.p), Integer(angle.q),
                    true if closed else Eq(Integer(0), Integer(1))]
            same('series', args, lambda: within_sector(point, angle, closed))


def test_helpers_of_the_error_functions() -> None:
    logx = Dummy('logx')
    same('series', [Symbol('leading_logx'), eis(log(1/h)), h, logx],
         lambda: eis(log(1/h)).as_leading_term(h, logx=logx))
    for e in (erfs((1 + I)/h), erfs(1/h), erfs(h), erfs(-1/h)):
        same('leading_term', [e, h], lambda: e.as_leading_term(h))
    same('apply_function', [Symbol('conjugate'), erfs(z)], lambda: conjugate(erfs(z)))


@pytest.mark.parametrize("e", [loggamma(I*x), digamma(I*x), loggamma((1 + I)*x), loggamma(-x)])
def test_asymptotic_series_along_a_ray(e: Expr) -> None:
    same('series', [Symbol('aseries'), e, x, Integer(4), Integer(0), Symbol('False')], lambda: e.aseries(x, 4))


@pytest.mark.parametrize("e, found", [(log(t + I*x), log(t)), (sqrt(t + I*x), sqrt(t)), (asin(t + I*x), asin(t)),
                                      (log(p + I*x), log(p)), (log(t*u + I*x), log(t*u)), (log(x + a), log(a)),
                                      (asin(1 + p + I*x), asin(1 + p)), (atan(t + x), atan(t))])
def test_cuts_decided_by_a_parameter(e: Expr, found: Expr) -> None:
    for side in ('+', '-'):
        same('series', [Symbol('undecided_cut'), e, found, x, Integer(0), Symbol(side)],
             lambda: undecided_cut(e, found, x, Integer(0), side))


def test_a_symbol_may_be_a_point() -> None:
    points = point_set(Tuple(1, 2), Tuple(3, 4))
    f = Function('f')
    condition = condition_set(Tuple(x, y), Gt(x, y), product_set(Reals, Reals))
    bases: list[Set] = [points, product_set(Reals, Reals), PowerSet(points), condition,
                        condition_set(Tuple(x, y), Gt(x, y), Reals)]
    elements: list[Expr | Set] = [z, f(z), t, z + 1, Integer(1), finite_set(x), finite_set(x + 1), finite_set(1)]
    for base in bases:
        for element in elements:
            same('contains', [element, base], lambda: base.contains(element))
    sets: list[Set] = [finite_set(x), finite_set(1), finite_set(x, 1), finite_set(t), interval(0, 1)]
    for s in sets:
        same('is_subset', [points, s], lambda: points.is_subset(s))
        same('is_subset', [s, points], lambda: s.is_subset(points))
        same('intersection', [points, s], lambda: intersection(points, s))
        same('complement', [s, points], lambda: complement(s, points))


def test_polynomials_of_products_built_unevaluated() -> None:
    with evaluate(False):
        half = x**2 + x + Integer(3)/2
        built = (Integer(1) + 3)*Rational(1, 2) + x*x + (x + 1)**2
    assert str(rc.polytools_call('gcd', [built, half], [])) == str(gcd(built, half)) == 'x**2 + x + 3/2'
    with evaluate(False):
        square = x*x
    assert str(rc.polytools_call('gcd', [square, x**3], [x])) == str(gcd(square, x**3, x)) == 'x**2'


def test_products_which_do_not_commute() -> None:
    A, B = Symbol('A', commutative=False), Symbol('B', commutative=False)
    for e in (Product(A, (k, 1, n))*Product(B, (k, 1, n)), A*Product(B, (k, 1, n))*A**2,
              Product(A**k, (k, 1, n))*B*Product(A**k, (k, n + 1, m)),
              Product(A**k, (k, 1, n))*Product(A**k, (k, n + 1, m))*B,
              B*Product(A**k, (k, n + 1, m))*Product(A**k, (k, 1, n))):
        same('simplify', [Symbol('simplify'), e], lambda: simplify(e))


def test_cases_between_two_open_regions() -> None:
    kept = Integral(atan(1/(x - t)), x, Integer(0), Integer(1))
    value = piecewise((log(-t), Lt(t, 0)), (log(t), and_(Gt(t, 0), Lt(t, 1))), (kept, True))
    alternative = t + 5

    def compute(point: Point, assumptions: object) -> Optional[Expr]:
        return alternative.subs({q: v for q, v in point.items()})

    def expected(budget: Optional[float]) -> Optional[Expr]:
        try:
            return with_special_values(value, [t], None, compute, budget=budget, condition_points=True, complete=True)
        except CasesIncomplete:
            return None

    args = [Symbol('complete'), value, Tuple(t), alternative]
    same('special_values', [*args, Symbol('NONE')], lambda: expected(None))
    assert 'Eq(t, 0)' in outcome(lambda: expected(None))
    # (no time: incomplete)
    same('special_values', [*args, Integer(0)], lambda: expected(0.0))


def test_recurrence_with_cases() -> None:
    w = Function('w')
    equation = w(n + 1) - a*w(n) - 1
    initial: dict[AppliedUndef, Expr | int] = {w(Integer(0)): Integer(1)}
    pairs = Tuple(*[Tuple(key, value) for key, value in initial.items()])
    same('recurr', [Symbol('rsolve_linear'), equation, w(n), pairs], lambda: rsolve_linear(equation, w(n), initial))
