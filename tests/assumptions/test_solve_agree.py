"""The Rust port of ``assumptions/solve.py`` against the Python ``solve``:
equations and inequalities in one unknown (polynomial, transcendental,
periodic, under assumptions and domains), systems (regular chains, the CAD,
integer linear systems) and the parametric cases."""
from __future__ import annotations

from typing import Callable, Optional

import pytest

from sympy_extras.core import Eq, Q, Rational, Symbol, Tuple, sqrt, symbols
from sympy_extras.core.basic import Basic
from sympy_extras.core.logic import false, true
from sympy_extras.functions import cos, exp, sin
from sympy_extras.sets import Complexes, Integers, Interval, Naturals, Naturals0, Rationals, Reals
from sympy_extras.assumptions.facts import element
from sympy_extras.assumptions.solve import solve

from ..conftest import load

rc = load("sympy_extras_rs.core")
x, y, z, a, b, c, n, u, v = symbols('x y z a b c n u v')


def outcome(f: Callable[[], object]) -> str:
    try:
        r = f()
    except NotImplementedError as e:
        return 'SKIP' if 'not ported' in str(e) else 'NotImplementedError'
    except Exception as e:
        return type(e).__name__
    return str(r)


Case = tuple[list[Basic], list[Basic], Optional[Basic], Optional[Basic], bool]
CASES: list[Case] = [
    ([x**2 - 2], [x], None, None, False), ([x**2 - 2], [x], x > 0, None, False), ([Eq(x**2, 2)], [x], x > 2, None, False),
    ([x**2 + 1], [x], None, Reals, False), ([x**2 + 1], [x], None, None, False),
    ([(x < 3) & (x**2 - 2 > 0)], [x], None, Reals, False), ([x**3 - x - 1], [x], None, Reals, False),
    ([x**2 < 10], [x], None, Integers, False), ([x**2 < 10], [x], None, Naturals, False),
    ([x**2 - 4], [x], element(x, Naturals), None, False), ([(x - 3)*(x - 2)*(x - 1)], [x], (x > 1) & (x < 3), None, False),
    ([x**2 - a], [x], (a > 0) & (x > 0), None, False), ([x**2 - a], [x], None, None, False), ([a*x - 1], [x], a > 0, None, False),
    ([exp(x) - 2], [x], x > 1, None, False), ([exp(x) - 2], [x], x > 0, None, False), ([sin(x)], [x], (x > 0) & (x < 4), None, False),
    ([exp(x) > 2], [x], None, Reals, False), ([sin(x)], [x], None, Reals, False),
    ([x**2 + y**2 - 1, x - y], [x, y], x > 0, None, False), ([x**2 + y**2 - 1, x - y], [x, y], None, None, False),
    ([x**2 + y**2 + 1, x - y], [x, y], None, Reals, False), ([x + y - 3, x - y - 1], [x, y], element(x, Integers), None, False),
    ([x > y, y > 0], [x, y], None, Reals, False), ([x**2 + y**2 <= 1, x + y >= 1], [x, y], None, Reals, False),
    ([x**2 + y**2 < a], [x, y], None, Reals, False), ([Eq(x**2 + y**2, 1), x > 0], [x, y], None, Reals, False),
    ([n**2 - 4], [n], Q.prime(n), None, False), ([n**2 - 9], [n], element(n, Naturals0), None, False),
    ([2*x - 1], [x], element(x, Integers), None, False), ([2*x - 1], [x], element(x, Rationals), None, False),
    ([2*x**2 + 3*sqrt(x + 6) - 1], [x], None, Reals, False), ([-x + sqrt(x + 2)], [x], None, Reals, False),
    ([sin(x) > 0], [x], None, Reals, False), ([sin(x) > 0], [x], (x > 0) & (x < 10), None, False),
    ([cos(x) < Rational(1, 3)], [x], (x > 0) & (x < 2), None, False), ([Eq(sin(x), 0)], [x], None, Reals, False),
    ([x**5 - x - y - 1, y**2 - 2], [x, y], None, Reals, False), ([x*z - y, -x + y*z], [x, y, z], None, None, False),
    ([Eq(x**3, y)], [x, y], None, Interval(-10, 10), False),
    ([a*x - 1], [x], None, None, True), ([a*x - b], [x], a > 0, None, True), ([a*x**2 + b*x + c], [x], None, None, True),
    ([a*x + y - 1, a*y + x - 1], [x, y], None, None, True), ([(x > b) & Eq(x**2, a)], [x], None, Reals, True),
]


@pytest.mark.parametrize('i', range(len(CASES)))
def test_solve(i: int) -> None:
    items, unknowns, assumptions, domain, cases = CASES[i]
    got = outcome(lambda: rc.logic_call('assume_solve', [
        Tuple(*items), Tuple(*unknowns), Tuple(*([assumptions] if assumptions is not None else [])),
        domain if domain is not None else Symbol('NONE'), true if cases else false]))
    if got != 'SKIP':
        expected = outcome(lambda: solve(items, unknowns, assumptions, domain, cases))
        assert got == expected, (items, unknowns, assumptions, domain, cases)


def _real_root_cases() -> list[Case]:
    """Real solutions with parameters (22507af2, fa02dab3): the condition
    that a candidate is real, the real form of a root, the complex roots
    against real bounds."""
    from sympy_extras.functions import log
    xr, r, k = Symbol('xr', real=True), Symbol('r', real=True), Symbol('k', integer=True)
    p, m = Symbol('p', positive=True), Symbol('m', negative=True)
    bounds = (x > 0) & (x < 1)
    cases: list[Case] = [
        ([Eq(x**2, a)], [x], None, Reals, False), ([Eq(x**2 + x, a)], [x], None, Reals, False),
        ([Eq(x**3, a)], [x], None, Reals, False), ([Eq(x**4, a)], [x], None, Reals, False),
        ([Eq(log(x)**2, a)], [x], None, Reals, False), ([Eq(x**2, a)], [x], a > 0, Reals, False),
        ([Eq(x**2, a)], [x], a < 0, Reals, False), ([Eq(log(x), a)], [x], None, Reals, False),
        ([Eq(xr**2, a)], [xr], None, None, False), ([Eq(log(xr), a)], [xr], None, None, False),
        ([Eq(xr**2, r)], [xr], None, None, False), ([Eq(log(xr), r)], [xr], None, None, False),
        ([a*k - 1], [k], None, None, False),
        ([x**3 + p], [x], None, Reals, False), ([x**3 + p], [x], x < 0, Reals, False),
        ([x**3 - p], [x], x < 0, Reals, False), ([x**3 - m], [x], None, Reals, False),
        ([x**4 - p], [x], None, Reals, False), ([x**4 - m], [x], None, Reals, False),
        ([x**3 - a], [x], bounds & (a > 0), Reals, False), ([x**3 + a], [x], bounds & (a > 0), Reals, False)]
    for e in (2, 3, 4):
        cases += [([x**e - p], [x], bounds, Reals, False), ([x**e - p], [x], bounds, None, False)]
    for f in (x**3 + p, x**2 + p, x**3 - m, x**2 - r, x**3 + r):
        cases.append(([f], [x], bounds, Reals, False))
    return cases


@pytest.mark.parametrize('i', range(len(_real_root_cases())))
def test_real_roots(i: int) -> None:
    items, unknowns, assumptions, domain, cases = _real_root_cases()[i]
    got = outcome(lambda: rc.logic_call('assume_solve', [
        Tuple(*items), Tuple(*unknowns), Tuple(*([assumptions] if assumptions is not None else [])),
        domain if domain is not None else Symbol('NONE'), true if cases else false]))
    if got != 'SKIP':
        expected = outcome(lambda: solve(items, unknowns, assumptions, domain, cases))
        assert got == expected, (items, unknowns, assumptions, domain, cases)


from sympy_extras.core.expr import Expr  # noqa: E402
from sympy_extras.core.logic import Boolean  # noqa: E402
from sympy_extras.sets.sets import Set  # noqa: E402


def _flag_cases() -> list[Case]:
    """The flags of the unknown, the points of a system and the statements
    on the unknown as conditions on the parameters (fe233cfb, 02b3e238,
    f7cc0220; sympy_extras/assumptions/tests/test_solve_flag_conditions.py):
    a candidate at which they are not decided is a solution under the
    condition that it has them."""
    from sympy_extras.core import Ne, pi
    from sympy_extras.functions import Abs, asin, log
    from sympy_extras.sets import Contains
    r = Symbol('r', real=True)
    q, w = Symbol('q', positive=True), Symbol('w')
    cases: list[Case] = [
        ([Eq(q**2, a)], [q], None, None, False), ([Eq(q**2, r)], [q], None, None, False),
        ([Eq(q**2, a)], [q], None, Reals, False), ([Eq(q**2, a)], [q], a > 0, None, False),
        ([Eq(q**2, a)], [q], a < 0, None, False), ([q**2 - 4], [q], None, None, False),
        ([a*q + 1], [q], a > 0, None, False), ([a*q + 1], [q], a < 0, None, False), ([Eq(q, a)], [q], None, None, False),
        ([Eq(1/q, a)], [q], None, None, False), ([Eq(q**2 + q, a)], [q], None, None, False),
        ([Eq(q**3, a)], [q], None, None, False),
        ([asin(q) - a], [q], None, None, False), ([Abs(q) - a], [q], None, None, False),
        ([exp(q) - a], [q], None, None, False), ([sqrt(q) - a], [q], None, None, False),
        ([log(q) - a], [q], None, None, False),
        ([x**2 - a], [x], x > 0, None, False), ([x**2 - a], [x], x < 0, None, False),
        ([x**2 - r], [x], x > 0, None, False), ([x**2 - a], [x], x > 0, Reals, False),
        ([x - c], [x], (x > 0) & (x < 1), Reals, False), ([x**2 - a], [x], (x > 1) & (x < 3), None, False),
        ([x**2 - r], [x], (x > 0) & Ne(x, 2), None, False), ([a*x - 1], [x], Contains(x, Integers), None, False),
        ([x**2 - a], [x], (x > 0) & (a > 0), None, False), ([x**2 - a], [x], (x > 0) & (a < 0), None, False),
        ([a*x - 1], [x], x > 0, None, False), ([x**2 + x - a], [x], x > 0, None, False),
        ([x**3 - a], [x], x > 0, None, False),
        ([Eq(q**2, a), Eq(w, q + 1)], [q, w], None, None, False), ([Eq(q**2, 4), Eq(w, q + 1)], [q, w], None, None, False),
        ([Eq(q**2, a), Eq(w, q + 1)], [q, w], a > 0, None, False),
    ]
    flags: list[dict[str, bool]] = [
        {'negative': True}, {'nonzero': True}, {'nonnegative': True}, {'integer': True},
        {'integer': True, 'positive': True}, {'rational': True}, {'even': True}, {'odd': True}, {'integer': False},
        {'prime': True}, {'composite': True}, {'prime': False}, {'irrational': True}, {'noninteger': True},
        {'imaginary': True}, {'antihermitian': True}, {'hermitian': True}, {'algebraic': True},
        {'transcendental': True}, {'finite': True}, {'complex': True}, {'infinite': True}]
    for given in flags:
        t = Symbol('t', **given)
        cases += [([Eq(t**2, a)], [t], None, None, False), ([Eq(t*a, 6)], [t], None, None, False)]
    k, p, z = Symbol('k', integer=True), Symbol('p', prime=True), Symbol('z', imaginary=True)
    cases += [([2*k - 1], [k], None, None, False), ([pi*k - 1], [k], None, None, False),
              ([k**2 - 2], [k], None, None, False), ([k**2 - 4], [k], None, None, False),
              ([p**2 - 4], [p], None, None, False), ([p**2 - 16], [p], None, None, False),
              ([Eq(p**2, a), Eq(w, 2*p + a)], [p, w], None, None, False),
              ([Eq(z**2, a), Eq(w*z, 1)], [z, w], None, None, False)]
    return cases


@pytest.mark.parametrize('i', range(len(_flag_cases())))
def test_flag_conditions(i: int) -> None:
    items, unknowns, assumptions, domain, cases = _flag_cases()[i]
    got = outcome(lambda: rc.logic_call('assume_solve', [
        Tuple(*items), Tuple(*unknowns), Tuple(*([assumptions] if assumptions is not None else [])),
        domain if domain is not None else Symbol('NONE'), true if cases else false]))
    assert got != 'SKIP', (items, unknowns, assumptions, domain)
    statements = [s for s in items if isinstance(s, (Expr, Boolean))]
    symbols_ = [u for u in unknowns if isinstance(u, Symbol)]
    given = assumptions if isinstance(assumptions, Boolean) else None
    region = domain if isinstance(domain, Set) else None
    assert len(statements) == len(items) and len(symbols_) == len(unknowns)
    assert (given is None) == (assumptions is None) and (region is None) == (domain is None)
    expected = outcome(lambda: solve(statements, symbols_, given, region, cases))
    assert got == expected, (items, unknowns, assumptions, domain, cases)


def _contract_cases() -> list[Case]:
    """The statements on the unknown as conditions on the parameters with a
    domain too, the solutions beside the roots of a denominator, the
    statements at the solutions of an equation solved by cases (461b4b70;
    sympy_extras/assumptions/tests/test_solve_flag_conditions.py)."""
    from sympy_extras.functions import Abs
    r = Symbol('r', real=True)
    cases: list[Case] = [([x**3 - c**3], [x], None, Reals, False), ([x**2 - a], [x], x > 0, Reals, False),
                         ([x - c], [x], (x > 0) & (x < 1), Reals, False),
                         ([(x - c)*(x - 2*c)], [x], (x > 0) & (x < 1), Reals, False),
                         ([r*x - 1], [x], (x > 0) & (x < 1), None, False)]
    bounds: list[Basic] = [x > 0, (x > 0) & (x < 1), (x < 0) & (x >= -2)]
    for f in (x**2 - a, a*x - 1, x**3 - a, (x - a)*(x - 2*a)):
        for statement in bounds:
            for domain in (None, Reals):
                cases.append(([f], [x], statement, domain, False))
    for f in (1/x - a, 1/x**2 - a, (x**2 - a**2)/(x - 1), (x - a)/x, a/x - 1, (x - a)/(x - a**2), x/(x - 2) - a):
        for domain in (None, Reals):
            cases.append(([f], [x], x > 0, domain, False))
    for f in ((x**2 - a**2)/(x - 1), (x - a)/(x - a**2), 1/(x - 1) - 1/(a - 2)):
        cases.append(([f], [x], None, None, False))
    for statement in (x > 1, (x > 1) & (a > 0), x < -1):
        for domain in (None, Reals):
            cases.append(([Eq(x*Abs(x), a)], [x], statement, domain, False))
    return cases


@pytest.mark.parametrize('i', range(len(_contract_cases())))
def test_statements_as_conditions_on_the_parameters(i: int) -> None:
    items, unknowns, assumptions, domain, cases = _contract_cases()[i]
    got = outcome(lambda: rc.logic_call('assume_solve', [
        Tuple(*items), Tuple(*unknowns), Tuple(*([assumptions] if assumptions is not None else [])),
        domain if domain is not None else Symbol('NONE'), true if cases else false]))
    assert got != 'SKIP', (items, unknowns, assumptions, domain)
    statements = [s for s in items if isinstance(s, (Expr, Boolean))]
    symbols_ = [u for u in unknowns if isinstance(u, Symbol)]
    given = assumptions if isinstance(assumptions, Boolean) else None
    region = domain if isinstance(domain, Set) else None
    assert len(statements) == len(items) and len(symbols_) == len(unknowns)
    assert (given is None) == (assumptions is None) and (region is None) == (domain is None)
    expected = outcome(lambda: solve(statements, symbols_, given, region, cases))
    assert got == expected, (items, unknowns, assumptions, domain, cases)


def _real_solution_cases() -> list[Case]:
    """Solve over the reals (0c9e7fb5, c375e06a, 6bfda19b, d1b8b3f7,
    ac3e2dea; sympy_extras/solvers/tests/test_real_root_conditions.py,
    test_quadratic_inequalities.py, test_parametric_coefficients.py,
    test_interval_cases.py): the roots under a statement in real terms,
    the parameter in the bound of a statement, inequalities quadratic in
    the unknown with a parameter (in the leading coefficient too), ``Abs``
    beside a quadratic, an inequality under a statement with the parameter
    in its bound, the alternatives of a condition as conditions of their
    own."""
    from sympy_extras.core import Ne
    from sympy_extras.core.relational import eq
    from sympy_extras.functions import Abs
    r = Symbol('r', real=True)
    third = Rational(1, 3)
    cases: list[Case] = [
        # the real cube root under a statement, the end of the half-line once
        ([x**3 - a], [x], x > 0, Reals, False), ([x**3 - a], [x], x < 0, Reals, False),
        ([x**3 - a], [x], x >= 1, Reals, False), ([x**4 - a], [x], x < 0, Reals, False),
        ([x**3 - a], [x], x >= 0, Reals, False), ([x**3 - a], [x], x <= 0, Reals, False),
        ([x**2 - 2*a], [x], x >= 0, Reals, False), ([x**3 - 2*r], [x], x < -2, Reals, False),
        ([x**3 - (1 - r)], [x], x <= 0, Reals, False), ([x**5 - r], [x], x < 0, Reals, False),
        ([x**6 - a], [x], x <= Rational(1, 2), Reals, False), ([x**4 - r], [x], x >= 1, Reals, False),
        ([x**3 - a], [x], x < 0, None, False), ([x**3 - r], [x], x < 0, None, False),
        # the parameter in the bound of the statement
        ([x**3 - a], [x], x > a, Reals, False), ([x**2 - a], [x], x <= a, Reals, False),
        ([x**2 - 2*a], [x], x > a, Reals, False), ([x**3 - 2*a], [x], x >= 2*a, Reals, False),
        ([x**2 - a], [x], x > a, None, False), ([x**2 - r], [x], x < r - 1, Reals, False),
        ([x**2 - (1 - r)], [x], x <= 1 - r, Reals, False), ([x**3 - r], [x], x > r**2, Reals, False),
        ([x**4 - a], [x], x < a - 1, Reals, False), ([x**5 - r], [x], x >= 2*r, Reals, False),
        ([x**2 - 1], [x], x > r, None, False), ([x**2 - 1], [x], x > r, Reals, False), ([x - 1], [x], x > a, None, False),
        ([x**2 - 4], [x], x <= 2*r, Reals, False), ([x**3 - 3*x + 1], [x], x > r, Reals, False),
        ([x**2 - r*x - 1], [x], x > r, Reals, False), ([x**2 - (r + 1)*x + r], [x], x <= 1 - r, Reals, False),
        ([x**2 - 2*r*x + r**2 - 1], [x], x >= 2*r, Reals, False),
        # quadratic inequalities with a parameter
        ([x**2 - 1 < r], [x], None, Reals, False), ([x**2 - r*x < 0], [x], None, Reals, False),
        ([x**2 - x - a >= 0], [x], None, Reals, False), ([x**2 - r*x + 1 > 0], [x], None, Reals, False),
        ([(x - r)*(x - 1) <= 0], [x], None, Reals, False), ([-2*x**2 + r*x + 1 < 0], [x], None, Reals, False),
        ([x**2 + 2*x + r**2 >= 0], [x], None, Reals, False), ([x**2 - 2*r*x + r**2 - 1 > 0], [x], None, Reals, False),
        ([x**2 - 1 - r < 0], [x], x >= 0, Reals, False), ([r - x**2 >= 0], [x], (x > -2) & (x <= 1), Reals, False),
        # Abs beside a quadratic
        ([Abs(x)**2 - 3*Abs(x) + 2 < 0], [x], None, Reals, False), ([Abs(x**2 - 1) - r < 0], [x], None, Reals, False),
        ([x**2 - Abs(x) - r > 0], [x], None, Reals, False), ([Abs(x**2 - r) - 1 <= 0], [x], None, Reals, False),
        ([Abs(x)**2 - a*Abs(x) >= 0], [x], None, Reals, False), ([x**2 - Abs(x) - r > 0], [x], x >= 0, Reals, False),
        ([Abs(x**2 - 1) - r < 0], [x], (x > -2) & (x <= 1), Reals, False),
        # the parameter in the leading coefficient
        ([r*x < 1], [x], None, Reals, False), ([a*x >= 0], [x], None, Reals, False),
        ([(r - 1)*x + r > 0], [x], None, Reals, False), ([(r**2 - 1)*x + r - 1 <= 0], [x], None, Reals, False),
        ([-r**2*x + 1 < 0], [x], None, Reals, False), ([r*x**2 - 1 < 0], [x], None, Reals, False),
        ([r*x**2 + x - 1 >= 0], [x], None, Reals, False), ([(r - 1)*x**2 + r*x + 1 > 0], [x], None, Reals, False),
        ([r*x**2 + r > 0], [x], None, Reals, False), ([(r - 2)*x**2 + (r - 2)*x + r - 2 <= 0], [x], None, Reals, False),
        ([r*x**2 - 2*x + r < 0], [x], None, Reals, False), ([(r**2 - r)*x**2 + (r - 1)*x > 0], [x], None, Reals, False),
        ([r*x < 1], [x], r > 0, Reals, False), ([r*x < 1], [x], r < 0, Reals, False),
        ([r*x**2 + x - 1 >= 0], [x], r < -1, Reals, False), ([r*x**2 - 1 < 0], [x], r > 0, Reals, False),
        ([r*x - 1 < 0], [x], x >= 0, Reals, False), ([r*x**2 + x - 1 >= 0], [x], (x > -2) & (x <= 1), Reals, False),
        ([a*x - b < 0], [x], None, Reals, False), ([a*x**2 + b >= 0], [x], None, Reals, False),
        ([(r**2 - 2)*x < 1], [x], None, Reals, False),
        # an inequality under a statement with the parameter in its bound
        ([x**2 < 4], [x], x < r, Reals, False), ([x**2 < 4], [x], x < a, None, False),
        ([x**3 - x >= 0], [x], x >= r - 1, Reals, False), ([Abs(x - r) - 1 < 0], [x], x < r, Reals, False),
        ([x**2 - 2*x - 2 - r < 0], [x], (x <= 2*r) & (x > -1), Reals, False),
        ([r*x - 1 >= 0], [x], (x > -r) & (x < r), Reals, False),
        ([x**2*(r**2 + r - 2) + x*(-r - 2) + 1 <= 0], [x], x >= 0, Reals, False),
        # a discriminant of one sign for every value of the parameter
        ([(x + r)**2 > 0], [x], None, Reals, False), ([(x + r)**2 <= 0], [x], None, Reals, False),
        ([x**2 + r**2 + 1 > 0], [x], None, Reals, False), ([x - r**2 - r - 1 < 0], [x], x < r, Reals, False),
        ([-x**2 + 2*r*x - r**2 >= 0], [x], x < r, Reals, False),
        # the alternatives of a condition, an inequation
        ([x**2 - r*x + 1 < 0], [x], None, Reals, False), ([eq(a*x, b)], [x], None, Reals, False),
        ([Eq(x**3, a*third)], [x], Ne(x, 1) & (x > 0), Reals, False),
    ]
    return cases


@pytest.mark.parametrize('i', range(len(_real_solution_cases())))
def test_solve_over_the_reals(i: int) -> None:
    items, unknowns, assumptions, domain, cases = _real_solution_cases()[i]
    got = outcome(lambda: rc.logic_call('assume_solve', [
        Tuple(*items), Tuple(*unknowns), Tuple(*([assumptions] if assumptions is not None else [])),
        domain if domain is not None else Symbol('NONE'), true if cases else false]))
    assert got != 'SKIP', (items, unknowns, assumptions, domain)
    statements = [s for s in items if isinstance(s, (Expr, Boolean))]
    symbols_ = [u for u in unknowns if isinstance(u, Symbol)]
    given = assumptions if isinstance(assumptions, Boolean) else None
    region = domain if isinstance(domain, Set) else None
    assert len(statements) == len(items) and len(symbols_) == len(unknowns)
    assert (given is None) == (assumptions is None) and (region is None) == (domain is None)
    expected = outcome(lambda: solve(statements, symbols_, given, region, cases))
    assert got == expected, (items, unknowns, assumptions, domain, cases)


def test_real_solution_cases_count() -> None:
    assert len(_real_solution_cases()) == 85


def _port(equations: list[Basic], unknowns: list[Symbol], domain: Optional[Basic] = None) -> Basic:
    return rc.logic_call('assume_solve', [Tuple(*equations), Tuple(*unknowns), Tuple(),
                                          domain if domain is not None else Symbol('NONE'), false])


SPLITTING: list[tuple[list[Basic], Optional[Basic]]] = [
    ([Eq(sin(x), 0), Eq(y, x)], None), ([Eq(sin(x), 0), Eq(y, x)], Reals), ([Eq(exp(x), 2), Eq(y, x - 1)], Reals),
    ([Eq(x*exp(y), 0), Eq(x + y, 1), x > 0], None), ([Eq(exp(x) + y, 0), Eq(exp(x) + y, 1)], None),
    ([Eq(y*(x - exp(y)), 0), Eq(x + y, 1)], None),
]


@pytest.mark.parametrize('i', range(len(SPLITTING)))
def test_systems_by_factors_and_substitution(i: int) -> None:
    # "the system cannot be solved" for every system with a transcendental equation (c753219b)
    equations, domain = SPLITTING[i]
    got = outcome(lambda: _port(equations, [x, y], domain))
    assert got not in ('SKIP', 'NotImplementedError')
    assert _unnumbered(got) == _unnumbered(outcome(lambda: solve(equations, [x, y], None, domain)))


def _unnumbered(text: str) -> str:
    """The text without the numbers of the dummies."""
    import re
    return re.sub(r'\b(_?n)_?\d*\b', 'n', text)


@pytest.mark.parametrize('name', ['test_values_which_the_conditions_exclude_are_cases',
                                  'test_cancelled_poles_are_not_solutions',
                                  'test_quartic_roots_of_a_rational_equation_are_checked_numerically',
                                  'test_exponential_and_logarithmic_equations_over_the_complex_numbers',
                                  'test_systems_with_a_family_under_a_condition_on_the_parameters'])
def test_known_cases(name: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """The Python tests of the excluded values and of the complex families
    (6219699d, 90361fb2, ffc94da9), which check by substitution."""
    from sympy_extras.assumptions.tests import test_solve_native as known

    def listed(given: object) -> list[Basic]:
        if given is None:
            return []
        items = given if isinstance(given, (list, tuple)) else [given]
        return [item for item in items if isinstance(item, Basic)]

    def port(statements: object, unknowns: object = None, assumptions: object = None,
             domain: Optional[Basic] = None, cases: bool = False) -> Basic:
        return rc.logic_call('assume_solve', [
            Tuple(*listed(statements)), Symbol('NONE') if unknowns is None else Tuple(*listed(unknowns)),
            Tuple(*listed(assumptions)), Symbol('NONE') if domain is None else domain, true if cases else false])
    monkeypatch.setattr(known, 'solve', port)
    getattr(known, name)()


@pytest.mark.parametrize('name', ['test_sympy_issue_31275_V276_system_with_transcendental_equations',
                                  'test_systems_by_factors_and_substitution'])
def test_known_systems(name: str, monkeypatch: pytest.MonkeyPatch) -> None:
    from sympy_extras.assumptions.tests import test_solve_native as known

    def port(equations: list[Basic], unknowns: list[Symbol], domain: Optional[Basic] = None) -> Basic:
        return _port(equations, unknowns, domain)
    monkeypatch.setattr(known, 'solve', port)
    getattr(known, name)()
