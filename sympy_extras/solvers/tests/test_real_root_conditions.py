"""Tests of the conditions under which the candidates of ``x**n = w``
are real solutions under a statement on the unknown: ``solve(x**3 - a,
x, x < 0, domain=Reals)`` gave ``-a**(1/3)/2 + sqrt(3)*I*a**(1/3)/2``
under a condition written on ``atan2(im(a), re(a))/3``, and is
``-(-a)**(1/3)`` under ``a < 0`` now; ``solve(x**2 - 2*a, x, x >= 0,
domain=Reals)`` lost the solution ``0`` at ``a = 0`` (the condition on
``sqrt(2)*sqrt(a)`` was written on ``atan2(im(a), re(a))/2``, which is
not a number there).

The oracle is independent of the solver: at each value of the parameter
the real ``n``-th roots of the number are computed in floating point
and filtered by the statement, and compared with the set which the
substitution of the value in the answer gives. The values are on both
sides of the ends of every condition and on the ends (where the root is
0, or on the bound of the statement)."""
from __future__ import annotations

import math
from fractions import Fraction
from typing import Callable

from sympy_extras.assumptions.solve import solve
from sympy_extras.core import I, Rational, Symbol, sqrt
from sympy_extras.core.evalf import N
from sympy_extras.core.expr import Expr
from sympy_extras.core.logic import Boolean
from sympy_extras.core.relational import eq
from sympy_extras.functions import Atan2, Im, Re
from sympy_extras.sets import Reals
from sympy_extras.sets.conditionset import condition_set
from sympy_extras.sets.sets import EmptySetClass, FiniteSet, Set, finite_set, union
from sympy_extras.solvers.solvers import real_root_form

x, a = Symbol('x'), Symbol('a')
r = Symbol('r', real=True)

_VALUES = [Fraction(k, 2) for k in range(-6, 7)] + [
    Fraction(v) for v in (-64, -32, -9, -8, 8, 16, 32, 64)] + [
    Fraction(1, 8), Fraction(-1, 8), Fraction(1, 16), Fraction(1, 32), Fraction(-1, 32), Fraction(1, 4),
    Fraction(9, 8), Fraction(-7, 8), Fraction(17, 16), Fraction(33, 32)]

_STATEMENTS: dict[str, tuple[Callable[[Symbol], Boolean], Callable[[float], bool]]] = {
    'x > 0': (lambda s: s > 0, lambda v: v > 0),
    'x < 0': (lambda s: s < 0, lambda v: v < 0),
    'x >= 0': (lambda s: s >= 0, lambda v: v >= 0),
    'x <= 0': (lambda s: s <= 0, lambda v: v <= 0),
    'x >= 1': (lambda s: s >= 1, lambda v: v >= 1),
    'x < -2': (lambda s: s < -2, lambda v: v < -2),
    'x <= 1/2': (lambda s: s <= Rational(1, 2), lambda v: v <= 0.5),
}


def _real_roots(n: int, w: Fraction) -> list[float]:
    """The real ``n``-th roots of ``w``; those of the perfect powers
    among the values are exact, so that the bounds of the statements
    are met exactly."""
    size = round(abs(float(w))**(1/n), 12)
    if n % 2:
        return [size if w >= 0 else -size]
    if w > 0:
        return [-size, size]
    return [0.0] if w == 0 else []


def _check(found: Set, parameter: Symbol, n: int, radicand: Callable[[Fraction], Fraction],
           holds: Callable[[float], bool]) -> None:
    for value in _VALUES:
        at_value = found.subs(parameter, Rational(value.numerator, value.denominator))
        assert isinstance(at_value, (EmptySetClass, FiniteSet)), (found, value, at_value)
        got = sorted(float(N(e, 20)) for e in at_value.elements) if isinstance(at_value, FiniteSet) else []
        expected = sorted(v for v in _real_roots(n, radicand(value)) if holds(v))
        assert len(got) == len(expected) and all(abs(g - e) < 1e-9 for g, e in zip(got, expected)), \
            (found, value, at_value, expected)


def _plain(found: Set) -> bool:
    """No statement on real and imaginary parts or arguments, and no
    solution written with the imaginary unit."""
    return not found.has(Atan2) and not found.has(I) and not found.has(Re) and not found.has(Im)


def test_the_real_cube_root_under_a_statement() -> None:
    cube_root: Expr = a**Rational(1, 3)
    assert solve(x**3 - a, x, x > 0, domain=Reals) == condition_set(x, a > 0, finite_set(cube_root))
    assert solve(x**3 - a, x, x < 0, domain=Reals) == condition_set(x, a < 0, finite_set(-(-a)**Rational(1, 3)))
    assert solve(x**3 - a, x, x >= 1, domain=Reals) == condition_set(x, a >= 1, finite_set(cube_root))
    assert solve(x**4 - a, x, x < 0, domain=Reals) == condition_set(x, a > 0, finite_set(-a**Rational(1, 4)))
    # the end of the half-line is kept, once: the other candidates are 0 there too, and gave a case
    # Eq(a, 0) of their own
    assert solve(x**3 - a, x, x >= 0, domain=Reals) == condition_set(x, a >= 0, finite_set(cube_root))
    assert solve(x**3 - a, x, x <= 0, domain=Reals) == condition_set(x, a <= 0, finite_set(-(-a)**Rational(1, 3)))
    assert solve(x**2 - 2*a, x, x >= 0, domain=Reals) == condition_set(x, a >= 0, finite_set(sqrt(2)*sqrt(a)))


def test_roots_under_statements_against_the_real_roots() -> None:
    cases: list[tuple[int, Callable[[Symbol], Expr], Callable[[Fraction], Fraction], list[str]]] = [
        (3, lambda p: p, lambda v: v, ['x > 0', 'x < 0', 'x >= 0', 'x <= 0', 'x >= 1', 'x < -2', 'x <= 1/2']),
        (3, lambda p: 2*p, lambda v: 2*v, ['x < 0', 'x >= 1']),
        (3, lambda p: 1 - p, lambda v: 1 - v, ['x <= 0', 'x < -2']),
        (2, lambda p: 2*p, lambda v: 2*v, ['x >= 0', 'x <= 0', 'x >= 1', 'x <= 1/2']),
        (4, lambda p: p, lambda v: v, ['x < 0', 'x >= 1', 'x <= 0']),
        (5, lambda p: p, lambda v: v, ['x < 0', 'x >= 1']),
        (6, lambda p: p, lambda v: v, ['x <= 1/2']),
    ]
    for n, build, radicand, names in cases:
        for name in names:
            statement, holds = _STATEMENTS[name]
            for parameter in (a, r):
                found = solve(x**n - build(parameter), x, statement(x), domain=Reals)
                assert _plain(found), (n, name, found)
                _check(found, parameter, n, radicand, holds)


def test_roots_under_statements_without_a_domain() -> None:
    # the statement makes the unknown real: the same candidates, under the statements that the parameter
    # is real which the complex domain asks for
    found = solve(x**3 - a, x, x < 0)
    assert not found.has(Atan2) and not found.has(I), found
    _check(found, a, 3, lambda v: v, lambda v: v < 0)
    found = solve(x**3 - r, x, x < 0)
    assert found == condition_set(x, r < 0, finite_set(-(-r)**Rational(1, 3)))


def test_real_root_form() -> None:
    third = Rational(1, 3)
    assert real_root_form(-r**third/2 + sqrt(3)*I*r**third/2) == (r <= 0, -(-r)**third)
    assert real_root_form(-r**third/2 - sqrt(3)*I*r**third/2) == (eq(r, 0), 0)
    # the number is real, or its power is not: nothing to say
    assert real_root_form(-r**third) is None
    assert real_root_form((1 + I)*r**third) is None
    assert real_root_form(I*r**Rational(1, 4)) == (eq(r, 0), 0)
    # the fifth roots of unity are nested radicals: the one which turns the principal root of a negative
    # number onto the real line is found by its exact power and a numerical argument
    for candidate in (-sqrt(5)*r**Rational(1, 5)/4 - r**Rational(1, 5)/4 + I*r**Rational(1, 5)*sqrt(Rational(5, 8) - sqrt(5)/8),
                      -sqrt(5)*r**Rational(1, 5)/4 - r**Rational(1, 5)/4 - I*r**Rational(1, 5)*sqrt(Rational(5, 8) - sqrt(5)/8)):
        found = real_root_form(candidate)
        assert found is not None
        for value in (Fraction(-32), Fraction(-1, 2), Fraction(0)):
            exact = Rational(value.numerator, value.denominator)
            assert found[0].subs(r, exact) == (candidate.subs(r, exact).is_real is True or value == 0) \
                or abs(complex(N(candidate.subs(r, exact), 20)).imag) < 1e-15
            if found[0].subs(r, exact) == True:  # noqa: E712
                assert abs(complex(N(found[1].subs(r, exact) - candidate.subs(r, exact), 20))) < 1e-15


#: statements on the unknown with the parameter in the bound, and the same of two numbers (the root
#: and the value of the parameter)
_BOUNDS: dict[str, tuple[Callable[[Symbol, Symbol], Boolean], Callable[[float, float], bool]]] = {
    'x > p': (lambda s, p: s > p, lambda v, t: v > t),
    'x <= p': (lambda s, p: s <= p, lambda v, t: v <= t),
    'x >= 2*p': (lambda s, p: s >= 2*p, lambda v, t: v >= 2*t),
    'x < p - 1': (lambda s, p: s < p - 1, lambda v, t: v < t - 1),
    'x > p**2': (lambda s, p: s > p**2, lambda v, t: v > t**2),
    'x <= 1 - p': (lambda s, p: s <= 1 - p, lambda v, t: v <= 1 - t),
}


def test_the_parameter_in_the_bound_of_the_statement() -> None:
    # the candidates of x**n = w(p) under x > p and the like: conditions on the parameter alone, in real
    # terms (-sqrt(a) under x < a - 1 was left under a condition written on atan2(im(a), re(a))/2, the
    # others under conjunctions which were not tidied, and a cube root took 30 s)
    assert solve(x**3 - a, x, x > a, domain=Reals) == union(
        condition_set(x, (a > 0) & (a < 1), finite_set(a**Rational(1, 3))),
        condition_set(x, a < -1, finite_set(-(-a)**Rational(1, 3))))
    assert solve(x**2 - a, x, x <= a, domain=Reals) == union(
        condition_set(x, a >= 0, finite_set(-sqrt(a))), condition_set(x, a >= 1, finite_set(sqrt(a))))
    assert solve(x**2 - 2*a, x, x > a, domain=Reals) == condition_set(x, (a > 0) & (a < 2), finite_set(sqrt(2)*sqrt(a)))
    assert solve(x**3 - 2*a, x, x >= 2*a, domain=Reals) == union(
        condition_set(x, (a >= 0) & (a <= Rational(1, 2)), finite_set(2**Rational(1, 3)*a**Rational(1, 3))),
        condition_set(x, a <= -Rational(1, 2), finite_set(-2**Rational(1, 3)*(-a)**Rational(1, 3))))
    cases: list[tuple[int, Callable[[Symbol], Expr], Callable[[Fraction], Fraction], list[str]]] = [
        (2, lambda p: p, lambda v: v, ['x > p', 'x <= p', 'x >= 2*p', 'x < p - 1', 'x > p**2', 'x <= 1 - p']),
        (2, lambda p: 2*p, lambda v: 2*v, ['x > p', 'x <= p', 'x >= 2*p', 'x < p - 1']),
        (2, lambda p: 1 - p, lambda v: 1 - v, ['x > p', 'x <= p', 'x < p - 1', 'x <= 1 - p']),
        (3, lambda p: p, lambda v: v, ['x > p', 'x <= p', 'x >= 2*p', 'x < p - 1', 'x > p**2', 'x <= 1 - p']),
        (3, lambda p: 2*p, lambda v: 2*v, ['x > p', 'x <= p', 'x >= 2*p']),
        (4, lambda p: p, lambda v: v, ['x > p', 'x <= p', 'x < p - 1']),
        (5, lambda p: p, lambda v: v, ['x > p', 'x >= 2*p']),
    ]
    for n, build, radicand, names in cases:
        for name in names:
            statement, holds = _BOUNDS[name]
            for parameter in (a, r):
                found = solve(x**n - build(parameter), x, statement(x, parameter), domain=Reals)
                assert _plain(found), (n, name, found)
                for value in _VALUES:
                    at_value = found.subs(parameter, Rational(value.numerator, value.denominator))
                    assert isinstance(at_value, (EmptySetClass, FiniteSet)), (found, value, at_value)
                    got = sorted(float(N(e, 20)) for e in at_value.elements) if isinstance(at_value, FiniteSet) else []
                    expected = sorted(v for v in _real_roots(n, radicand(value)) if holds(v, float(value)))
                    assert len(got) == len(expected) and all(abs(g - e) < 1e-9 for g, e in zip(got, expected)), \
                        (n, name, found, value, at_value, expected)
    # without a domain the statement makes the unknown and the parameter real
    assert solve(x**2 - a, x, x > a) == condition_set(x, (a > 0) & (a < 1), finite_set(sqrt(a)))


def test_roots_without_a_parameter_under_a_bound_with_one() -> None:
    # the bound was not read: solve(x**2 - 1, x, x > r) was {-1, 1} for every r (the isolation of the
    # real roots, which replaces an answer left under a condition, took the statement for none)
    expected = union(condition_set(x, r < -1, finite_set(-1)), condition_set(x, r < 1, finite_set(1)))
    assert solve(x**2 - 1, x, x > r) == expected
    assert solve(x**2 - 1, x, x > r, domain=Reals) == expected
    assert solve(x - 1, x, x > a) == condition_set(x, a < 1, finite_set(1))
    assert solve(x**2 - 4, x, x <= 2*r, domain=Reals) == union(
        condition_set(x, r >= -1, finite_set(-2)), condition_set(x, r >= 1, finite_set(2)))
    found = solve(x**3 - 3*x + 1, x, x > r, domain=Reals)
    for value, count in ((Fraction(-2), 3), (Fraction(0), 2), (Fraction(1), 1), (Fraction(2), 0)):
        at_value = found.subs(r, Rational(value.numerator, value.denominator))
        assert (len(at_value.elements) if isinstance(at_value, FiniteSet) else 0) == count, (found, value, at_value)


def _quadratic_roots(b: Fraction, c: Fraction) -> list[float]:
    """The real roots of ``x**2 + b*x + c``, exact where the
    discriminant is the square of a rational number."""
    d = b*b - 4*c
    if d < 0:
        return []
    if d == 0:
        return [float(-b/2)]
    p, q = math.isqrt(d.numerator), math.isqrt(d.denominator)
    if p*p == d.numerator and q*q == d.denominator:
        root = Fraction(p, q)
        return [float((-b - root)/2), float((-b + root)/2)]
    return [(-float(b) - float(d)**0.5)/2, (-float(b) + float(d)**0.5)/2]


def test_quadratic_roots_under_a_bound_with_the_parameter() -> None:
    cases: list[tuple[Callable[[Symbol], Expr], Callable[[Fraction], tuple[Fraction, Fraction]]]] = [
        (lambda p: x**2 - p - 1, lambda v: (Fraction(0), -v - 1)),
        (lambda p: x**2 - p*x - 1, lambda v: (-v, Fraction(-1))),
        (lambda p: x**2 - p*x + 1, lambda v: (-v, Fraction(1))),
        (lambda p: x**2 - (p + 1)*x + p, lambda v: (-v - 1, v)),
        (lambda p: x**2 - 2*p*x + p**2 - 1, lambda v: (-2*v, v**2 - 1)),
    ]
    for build, coefficients in cases:
        for name in ('x > p', 'x <= p', 'x >= 2*p', 'x <= 1 - p'):
            statement, holds = _BOUNDS[name]
            found = solve(build(r), x, statement(x, r), domain=Reals)
            assert _plain(found), (name, found)
            for value in _VALUES:
                at_value = found.subs(r, Rational(value.numerator, value.denominator))
                assert isinstance(at_value, (EmptySetClass, FiniteSet)), (found, value, at_value)
                got = sorted(float(N(e, 20)) for e in at_value.elements) if isinstance(at_value, FiniteSet) else []
                expected = sorted(v for v in _quadratic_roots(*coefficients(value)) if holds(v, float(value)))
                assert len(got) == len(expected) and all(abs(g - e) < 1e-9 for g, e in zip(got, expected)), \
                    (name, found, value, at_value, expected)
