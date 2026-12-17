"""Cubic and quartic equations with two real parameters: the roots by the
cases of the cylindrical decomposition, against the roots of the equation at
values of the parameters (mpmath), on both sides of the conditions and on
the curves where two cases meet."""
from __future__ import annotations

from fractions import Fraction
from typing import Optional, Sequence

import mpmath

from sympy_extras._numeric import reliable_value
from sympy_extras.assumptions.solve import _with_statements_at_the_roots, solve
from sympy_extras.assumptions.facts import Facts
from sympy_extras.core import Eq, Symbol
from sympy_extras.core.basic import Basic
from sympy_extras.core.expr import Expr, as_expr
from sympy_extras.core.logic import Boolean, BooleanTrue, true
from sympy_extras.polys.cad.cylindrical import cylindrical_cases
from sympy_extras.sets import Reals
from sympy_extras.sets.conditionset import ConditionSet, condition_set
from sympy_extras.sets.sets import Contains, EmptySetClass, FiniteSet, Set, union
from sympy_extras.solvers.tests._grid import rational

a, b, x = Symbol('a'), Symbol('b'), Symbol('x')
GRID = [(Fraction(i, 4), Fraction(j, 4)) for i in (-20, -8, -4, -1, 0, 3, 4, 9, 14) for j in (-13, -4, -1, 0, 1, 2, 7)]


def _real_roots(coefficients: Sequence[Fraction]) -> list[float]:
    """The distinct real roots of a polynomial, by its values."""
    dense = list(coefficients)
    while dense and dense[0] == 0:
        dense = dense[1:]
    if len(dense) < 2:
        return []
    with mpmath.workdps(60):
        found = mpmath.polyroots([mpmath.mpf(c.numerator)/c.denominator for c in dense], maxsteps=500, extraprec=800)
        real = sorted(mpmath.re(r) for r in found if abs(mpmath.im(r)) < mpmath.mpf(10)**-20)
        return [float(r) for i, r in enumerate(real) if i == 0 or r - real[i - 1] > mpmath.mpf(10)**-20]


def _elements(found: Set) -> list[float]:
    if isinstance(found, EmptySetClass):
        return []
    assert isinstance(found, FiniteSet), found
    values: list[float] = []
    for e in found.elements:
        value = reliable_value(as_expr(e), 30)
        assert value is not None and value.is_real is True, e
        values.append(float(value))
    return sorted(values)


def _at(found: Set, v: Fraction, w: Fraction) -> Set:
    rule: dict[Basic, Basic] = {a: rational(v), b: rational(w)}
    at_values = found._xreplace_evaluated(rule)
    assert isinstance(at_values, Set)
    return at_values


def _check(found: Set, f: Expr, degree: int, statement: Optional[Boolean], points: Sequence[tuple[Fraction, Fraction]]) -> None:
    for v, w in points:
        coefficients: list[Fraction] = []
        for k in range(degree, -1, -1):
            c = f.coeff(x, k)._xreplace_evaluated({a: rational(v), b: rational(w)})
            value = reliable_value(as_expr(c), 30)
            assert value is not None
            coefficients.append(Fraction(float(value)))
        expected: list[float] = []
        for r in _real_roots(coefficients):
            # (a root at a bound is a rational number at the values of the tests)
            near = Fraction(r).limit_denominator(64)
            exact = rational(near if abs(float(near) - r) < 1e-12 else Fraction(r))
            if statement is None or isinstance(
                    statement._xreplace_evaluated({x: exact, a: rational(v), b: rational(w)}), BooleanTrue):
                expected.append(r)
        got = _elements(_at(found, v, w))
        assert len(got) == len(expected) and all(abs(p - q) < 1e-9 for p, q in zip(got, expected)), \
            (f, statement, v, w, got, expected)


def test_a_cubic_under_a_bound_by_a_parameter() -> None:
    # Cardano's formulas under conditions which were not decided at a = 1, b = -1/4: the decomposition did not
    # end in time (a sample point took minutes)
    f = x**3 + x**2*(a + 1) + x*(b**2 + 1) - 3
    found = solve(f, x, [x < 1, x <= b], domain=Reals)
    assert isinstance(_at(found, Fraction(1), Fraction(-1, 4)), EmptySetClass)
    # (the root is b at (8, 1/2), 1 at (-1, 1); two roots meet on a = 9/4, b = 0)
    special = [(Fraction(8), Fraction(1, 2)), (Fraction(-1), Fraction(1)), (Fraction(9, 4), Fraction(0)),
               (Fraction(9, 4), Fraction(1, 2)), (Fraction(-1), Fraction(2))]
    _check(found, f, 3, (x < 1) & (x <= b), GRID + special)


def test_a_cubic_with_a_square_of_a_parameter() -> None:
    # (more than 200 s)
    f = b**2*x**3 + x**2 + x*(1 - a) - b
    found = solve(f, x, domain=Reals)
    assert all(a_set.sym == x and x not in a_set.condition.free_symbols
               for a_set in found.atoms(ConditionSet) if isinstance(a_set, ConditionSet))
    _check(found, f, 3, None, GRID + [(Fraction(1), Fraction(0)), (Fraction(0), Fraction(0))])


def test_the_statements_at_the_roots() -> None:
    # where the decomposition with the statements does not end in time: each root under the statements at it
    f = x**3 + x**2*(a + 1) + x*(b**2 + 1) - 3
    facts = Facts([Contains(a, Reals), Contains(b, Reals)])
    statement = (x < 1) & (x <= b)
    cases = _with_statements_at_the_roots(Eq(f, 0), statement, x, facts, None)
    assert cases is not None
    found = union(*[condition_set(x, condition, members) for condition, members in cases])
    _check(found, f, 3, statement, GRID[::2] + [(Fraction(8), Fraction(1, 2)), (Fraction(9, 4), Fraction(0))])
    assert _with_statements_at_the_roots(Eq(f, 0), true, x, facts, None) is None
    assert _with_statements_at_the_roots(x**2 > a, x < b, x, facts, None) is None


def test_a_quartic_with_two_parameters() -> None:
    # the decomposition took 44 s (fractions in fields of degree 24) and the solutions came as Ferrari's formulas
    # under conditions on their imaginary parts; -2, -2 has a double root
    f = x**4 + (a + b)*x**2 + a*b*x - 1
    found = union(*[condition_set(x, condition, members)
                    for condition, members in cylindrical_cases(Eq(f, 0), [a, b], [x])])
    _check(found, f, 4, None, GRID + [(Fraction(-2), Fraction(-2)), (Fraction(5), Fraction(-5))])
