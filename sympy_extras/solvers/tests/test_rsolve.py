"""Recurrences: every solution is checked by substitution into the
recurrence and against the values computed by iteration."""
from __future__ import annotations

from typing import Callable, Optional, Sequence

from sympy_extras.core import Eq, Function, Integer, Rational, Symbol, expand
from sympy_extras.core.expr import Expr, to_expr
from sympy_extras.polys.polytools import cancel
from sympy_extras.simplify.simplify import simplify
from sympy_extras.solvers.rsolve import rsolve, rsolve_multiplicative, rsolve_riccati, rsolve_system

n = Symbol('n')
c = Symbol('c')
y, z, u = Function('y'), Function('z'), Function('u')


def value(e: Expr, k: int) -> Expr:
    return simplify(to_expr(e.subs(n, Integer(k))))


def iterate(step: Callable[[list[Expr], int], Expr], start: Sequence[Expr], count: int) -> list[Expr]:
    values = list(start)
    while len(values) < count:
        values.append(step(values, len(values) - len(start)))
    return values


def assert_values(solution: Optional[Expr], expected: Sequence[Expr]) -> None:
    assert solution is not None
    for k, v in enumerate(expected):
        assert cancel(value(solution, k) - v) == 0, (k, value(solution, k), v)


def test_linear_goes_to_rsolve_linear() -> None:
    assert_values(rsolve(y(n + 2) - y(n + 1) - y(n), y(n), {y(0): 0, y(1): 1}),
                  [Integer(v) for v in [0, 1, 1, 2, 3, 5, 8, 13]])
    assert rsolve(y(n + 1) - 2*y(n) - 1, y(n), [0]) == 2**n - 1
    assert rsolve(Eq(y(n), n*y(n - 1)), y(n), {0: 1}) is not None


def test_multiplicative() -> None:
    # y(n + 1) = 3*y(n)**2
    assert_values(rsolve(Eq(y(n + 1), 3*y(n)**2), y(n), {y(0): 2}),
                  iterate(lambda v, i: 3*v[-1]**2, [Integer(2)], 6))
    # y(n + 2) = y(n + 1)*y(n): Fibonacci exponents
    assert_values(rsolve(y(n + 2) - y(n + 1)*y(n), y(n), {0: 2, 1: 3}),
                  iterate(lambda v, i: v[-1]*v[-2], [Integer(2), Integer(3)], 7))
    # y(n + 2) = y(n)**2/y(n + 1) and a constant factor
    assert_values(rsolve(Eq(y(n + 2), 5*y(n)**2/y(n + 1)), y(n), [2, 3]),
                  iterate(lambda v, i: 5*v[-2]**2/v[-1], [Integer(2), Integer(3)], 7))
    # negative values have no logarithm, the solution still holds
    assert_values(rsolve_multiplicative(Eq(y(n + 1), -y(n)**3), y(n), {y(0): -2}),
                  iterate(lambda v, i: -v[-1]**3, [Integer(-2)], 5))
    general = rsolve_multiplicative(Eq(y(n + 1), c*y(n)**3), y(n))
    assert general is not None and general.free_symbols == {Symbol('C0'), c, n}
    assert_values(general, iterate(lambda v, i: c*v[-1]**3, [Symbol('C0')], 4))
    # not of this form
    assert rsolve_multiplicative(Eq(y(n + 1), y(n)**2 + 1), y(n)) is None
    assert rsolve_multiplicative(Eq(y(n + 1), y(n)**2*(y(n) + 1)), y(n)) is None
    assert rsolve(Eq(y(n + 1), y(n)**2 + 1), y(n)) is None


def test_riccati() -> None:
    assert rsolve(Eq(y(n + 1), y(n)/(y(n) + 1)), y(n), {y(0): 1}) == 1/(n + 1)
    assert_values(rsolve_riccati(Eq(y(n + 1), (2*y(n) + 1)/(y(n) + 2)), y(n), {y(0): 0}),
                  iterate(lambda v, i: (2*v[-1] + 1)/(v[-1] + 2), [Integer(0)], 6))
    # coefficients depending on n
    assert_values(rsolve(Eq(y(n + 1), (n + 1)*y(n)/(y(n) + 1)), y(n), {0: 1}),
                  iterate(lambda v, i: (i + 1)*v[-1]/(v[-1] + 1), [Integer(1)], 6))
    # y(n + 1)*y(n) + y(n + 1) = 3*y(n) + 2: written as a polynomial equation
    assert_values(rsolve(y(n + 1)*y(n) + y(n + 1) - 3*y(n) - 2, y(n), {y(0): 1}),
                  iterate(lambda v, i: (3*v[-1] + 2)/(v[-1] + 1), [Integer(1)], 6))
    general = rsolve_riccati(Eq(y(n + 1), (2*y(n) + 1)/(y(n) + 2)), y(n))
    assert general is not None
    assert_values(general, iterate(lambda v, i: (2*v[-1] + 1)/(v[-1] + 2), [Symbol('C0')], 4))
    # a*d = b*c: constant from the first step, not a Riccati recurrence
    assert rsolve_riccati(Eq(y(n + 1), (2*y(n) + 2)/(y(n) + 1)), y(n)) is None
    assert rsolve_riccati(Eq(y(n + 2), 1/y(n)), y(n)) is None


def test_least_shift_and_init() -> None:
    # the least shift is moved to y(n)
    assert rsolve(Eq(y(n), y(n - 1)/(y(n - 1) + 1)), y(n), {y(0): 1}) == 1/(n + 1)
    # a least shift above y(n) leaves y(0) free: not solved here
    assert rsolve_multiplicative(Eq(y(n + 2), y(n + 1)**2), y(n)) is None


def test_system() -> None:
    solution = rsolve_system([Eq(y(n + 1), y(n) + z(n)), Eq(z(n + 1), z(n))], [y(n), z(n)], {y(0): 0, z(0): 1})
    assert solution == {y(n): n, z(n): Integer(1)}
    # a system with a right-hand side and a higher order
    equations = [Eq(y(n + 2), z(n) + 1), Eq(z(n + 1), y(n) + n)]
    general = rsolve_system(equations, [y(n), z(n)])
    assert general is not None
    C0, C1, C2 = Symbol('C0'), Symbol('C1'), Symbol('C2')
    ys: list[Expr] = [C0, C1]
    zs: list[Expr] = [C2]
    for k in range(6):
        ys.append(zs[k] + 1)
        zs.append(ys[k] + k)
    for k in range(6):
        assert cancel(expand(value(general[y(n)], k) - ys[k])) == 0
        assert cancel(expand(value(general[z(n)], k) - zs[k])) == 0
    # an output without shifts: z(n) = 2*y(n) + 2**n
    solution = rsolve_system([Eq(y(n + 1), z(n)), Eq(z(n), 2*y(n) + 2**n)], [y(n), z(n)], {y(0): 1})
    assert solution is not None
    assert_values(solution[y(n)], iterate(lambda v, i: 2*v[-1] + 2**i, [Integer(1)], 6))
    # singular leading matrix (task RC; before: None): 2*y(n) = z(n) at
    # every n >= 0, both divided by 3 at each step
    singular = rsolve_system([Eq(y(n + 1) + z(n + 1), y(n)), Eq(2*y(n + 1) + 2*z(n + 1), z(n))], [y(n), z(n)])
    assert singular is not None
    for k in range(5):
        assert cancel(expand(value(singular[y(n)], k) - C0/3**k)) == 0
        assert cancel(expand(value(singular[z(n)], k) - 2*C0/3**k)) == 0


def test_system_rotation() -> None:
    equations = [Eq(y(n + 1), -z(n)), Eq(z(n + 1), y(n))]
    solution = rsolve_system(equations, [y(n), z(n)], {y(0): 1, z(0): 0})
    assert solution is not None
    assert_values(solution[y(n)], [Integer(v) for v in [1, 0, -1, 0, 1, 0]])
    assert_values(solution[z(n)], [Integer(v) for v in [0, 1, 0, -1, 0, 1]])


def test_init_forms() -> None:
    first = rsolve(Eq(y(n + 1), 3*y(n)**2), y(n), {y(0): 2})
    assert rsolve(Eq(y(n + 1), 3*y(n)**2), y(n), {0: 2}) == first
    assert rsolve(Eq(y(n + 1), 3*y(n)**2), y(n), [2]) == first
    assert rsolve_riccati(Eq(y(n + 1), Rational(1, 2)*y(n)/(y(n) + 1)), y(n), [1]) is not None
    try:
        rsolve(Eq(y(n + 1), 3*y(n)**2), y(n), {u(0): 2})
    except ValueError:
        pass
    else:
        raise AssertionError('the value of another function was accepted')
