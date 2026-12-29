"""Nonlinear recurrences (task RB): every solution is compared with the
values computed by iterating the recurrence exactly, at several initial
values (the free constants replaced by numbers) and indices."""
from __future__ import annotations

from typing import Callable, Optional, Sequence

import pytest

from sympy_extras import _special_values
from sympy_extras._numeric import proved_zero
from sympy_extras.concrete.expr_with_limits import Product, Sum
from sympy_extras.core import And, Eq, Function, I, Integer, N, Rational, Symbol, expand, pi, sqrt
from sympy_extras.core.basic import Basic
from sympy_extras.core.expr import Expr, to_expr
from sympy_extras.functions.elementary.piecewise import Piecewise
from sympy_extras.functions.elementary.trigonometric import cos
from sympy_extras.polys.polytools import cancel
from sympy_extras.simplify.radsimp import radsimp
from sympy_extras.solvers.nonlinear_recurrences import (iterate_map, rsolve_map, rsolve_multiplicative,
                                                        rsolve_nonlinear, rsolve_periodic, rsolve_riccati)
from sympy_extras.solvers.rsolve import rsolve

n, a, x = Symbol('n'), Symbol('a'), Symbol('x')
C0, C1, C2 = Symbol('C0'), Symbol('C1'), Symbol('C2')
y = Function('y')

Step = Callable[[list[Expr], int], Expr]


def iterate(step: Step, start: Sequence[Expr], count: int) -> list[Expr]:
    """The values of the recurrence ``v[m + k] = step(v[k:k + m], k)``."""
    values = [to_expr(v) for v in start]
    m = len(start)
    while len(values) < count:
        k = len(values) - m
        values.append(cancel(radsimp(expand(step(values[k:k + m], k)))))
    return values


def value(solution: Expr, rule: dict[Basic, Basic], k: int) -> Expr:
    v = to_expr(to_expr(solution.subs(rule)).subs(n, Integer(k))) if rule else to_expr(solution.subs(n, Integer(k)))
    if v.has(Product, Sum):
        v = to_expr(v.doit())
    return v


def same(u: Expr, v: Expr, numeric: bool = False) -> bool:
    d = cancel(radsimp(expand(u - v)))
    if d == 0 or (d.is_number and proved_zero(d)):
        return True
    return numeric and d.is_number and abs(complex(N(d, 40))) < 1e-25


def check(solution: Optional[Expr], step: Step, starts: Sequence[Sequence[Expr]], count: int = 6,
          constants: Sequence[Symbol] = (C0, C1, C2), numeric: bool = False) -> None:
    """``solution`` agrees with the iteration from each list of initial
    values (which replace the constants, in order)."""
    assert solution is not None
    for start in starts:
        rule: dict[Basic, Basic] = {c: to_expr(v) for c, v in zip(constants, start)}
        expected = iterate(step, start, count)
        for k, e in enumerate(expected):
            assert same(value(solution, rule, k), e, numeric), (start, k, value(solution, rule, k), e)


# --- periodic -----------------------------------------------------------------------------------------------------

def test_periodic_moebius() -> None:
    # order 3: the general solution is a Piecewise in n mod 3
    solution = rsolve(Eq(y(n + 1), -1/(y(n) + 1)), y(n))
    assert solution == Piecewise((C0, Eq(n % 3, 0)), (-1/(C0 + 1), Eq(n % 3, 1)), ((-C0 - 1)/C0, True))
    check(solution, lambda v, k: -1/(v[0] + 1), [[Rational(2, 3)], [Integer(5)], [Rational(-7, 2)]], 8)
    # order 4 and 6 (the orders of a Moebius map over the rationals: 2, 3, 4, 6)
    four = rsolve(Eq(y(n + 1), (y(n) + 1)/(1 - y(n))), y(n))
    assert isinstance(four, Piecewise) and len(four.args) == 4
    check(four, lambda v, k: (v[0] + 1)/(1 - v[0]), [[Integer(2)], [Rational(1, 3)]], 9)
    six = rsolve(Eq(y(n + 1), (2*y(n) - 1)/(y(n) + 1)), y(n), [3])
    assert isinstance(six, Piecewise) and len(six.args) == 6
    check(six, lambda v, k: (2*v[0] - 1)/(v[0] + 1), [[Integer(3)]], 13)
    # a parameter: an involution for every a
    involution = rsolve(Eq(y(n + 1), (a*y(n) + 1)/(y(n) - a)), y(n))
    assert isinstance(involution, Piecewise) and len(involution.args) == 2
    check(involution.xreplace({a: Integer(3)}), lambda v, k: (3*v[0] + 1)/(v[0] - 3), [[Integer(2)]], 5)
    # an algebraic coefficient: order 5
    golden = (1 + sqrt(5))/2
    five = rsolve_periodic(Eq(y(n + 1), golden - 1/y(n)), y(n), [2])
    assert isinstance(five, Piecewise) and len(five.args) == 5
    check(five, lambda v, k: golden - 1/v[0], [[Integer(2)]], 11)
    # 1/y: also a multiplicative recurrence, periodic first
    assert rsolve(Eq(y(n + 1), 1/y(n)), y(n)) == Piecewise((C0, Eq(n % 2, 0)), (1/C0, True))


def test_periodic_higher_order() -> None:
    # Lyness' recurrence, period 5
    lyness = rsolve(Eq(y(n + 2), (y(n + 1) + 1)/y(n)), y(n))
    assert isinstance(lyness, Piecewise) and len(lyness.args) == 5
    check(lyness, lambda v, k: (v[1] + 1)/v[0], [[Integer(1), Integer(2)], [Rational(3, 7), Integer(-5)]], 12)
    assert rsolve(Eq(y(n + 2), (y(n + 1) + 1)/y(n)), y(n), [1, 2]) == \
        Piecewise((1, Eq(n % 5, 0)), (2, Eq(n % 5, 1)), (3, Eq(n % 5, 2)), (2, Eq(n % 5, 3)), (1, True))
    # in the polynomial form
    check(rsolve(y(n + 2)*y(n) - y(n + 1) - 1, y(n)), lambda v, k: (v[1] + 1)/v[0], [[Integer(2), Integer(3)]], 11)
    # Todd's recurrence, period 8
    todd = rsolve(Eq(y(n + 3), (1 + y(n + 1) + y(n + 2))/y(n)), y(n))
    assert isinstance(todd, Piecewise) and len(todd.args) == 8
    check(todd, lambda v, k: (1 + v[1] + v[2])/v[0], [[Integer(1), Integer(2), Integer(3)]], 17)
    # y(n + 2) = y(n + 1)/y(n), period 6 (a multiplicative recurrence)
    six = rsolve(Eq(y(n + 2), y(n + 1)/y(n)), y(n))
    assert isinstance(six, Piecewise) and len(six.args) == 6
    check(six, lambda v, k: v[1]/v[0], [[Integer(2), Integer(3)], [Integer(-1), Rational(1, 5)]], 13)


def test_periodic_not() -> None:
    assert rsolve_periodic(Eq(y(n + 1), 2*y(n)/(y(n) + 1)), y(n)) is None
    assert rsolve_periodic(Eq(y(n + 1), y(n)**2), y(n)) is None
    assert rsolve_periodic(Eq(y(n + 2), y(n + 1)*y(n)), y(n)) is None
    assert rsolve_periodic(Eq(y(n + 1), -1/(y(n) + n)), y(n)) is None
    # the values from these initial ones are undefined at n = 5 (0/0)
    assert rsolve_periodic(Eq(y(n + 2), (y(n + 1) + 1)/y(n)), y(n), [1, -2]) is None
    # y(n + 1) is undefined: the initial value is a pole
    assert rsolve_periodic(Eq(y(n + 1), -1/(y(n) + 1)), y(n), [-1]) is None


# --- multiplicative --------------------------------------------------------------------------------------------

def test_multiplicative_coefficient_in_n() -> None:
    # c(n) = n + 1: a product of powers with the impulse response 2**(n - 1 - j)
    solution = rsolve_multiplicative(Eq(y(n + 1), (n + 1)*y(n)**2), y(n))
    check(solution, lambda v, k: (k + 1)*v[0]**2, [[Integer(1)], [Integer(-2)], [Rational(1, 3)]], 6)
    assert solution is not None and solution.has(Product)
    # c(n) = n vanishes at n = 0
    check(rsolve(Eq(y(n + 1), n*y(n)**2), y(n)), lambda v, k: k*v[0]**2, [[Integer(3)]], 5)
    # powers of constant bases: closed exponents
    assert rsolve_multiplicative(Eq(y(n + 1), 2**n*y(n)**2), y(n), [1]) == 2**(2**n - n - 1)
    solution = rsolve_multiplicative(Eq(y(n + 1), 3*2**n*y(n)**3), y(n))
    assert solution is not None and not solution.has(Product)
    check(solution, lambda v, k: 3*2**k*v[0]**3, [[Integer(1)], [Rational(-1, 2)]], 5)
    # second order with a coefficient in n
    second = rsolve(Eq(y(n + 2), (n + 1)*y(n + 1)*y(n)), y(n))
    check(second, lambda v, k: (k + 1)*v[1]*v[0], [[Integer(1), Integer(2)], [Integer(2), Integer(-1)]], 6)


def test_multiplicative_alternating() -> None:
    # y(n)*y(n + 1) = n + 1: products over the even and the odd indices
    solution = rsolve(Eq(y(n + 1), (n + 1)/y(n)), y(n))
    assert solution is not None and not solution.has(Product)
    check(solution, lambda v, k: (k + 1)/v[0], [[Integer(1)], [Rational(2, 3)], [Integer(-5)]], 9)
    check(rsolve(Eq(y(n + 1), (n + 1)**2/(n + 2)/y(n)), y(n)), lambda v, k: Rational(1)*(k + 1)**2/(k + 2)/v[0],
          [[Integer(3)]], 8)


def test_multiplicative_rational_exponents() -> None:
    # |e| < 1 at first order: right for every value, the principal roots
    solution = rsolve(Eq(y(n + 1), sqrt(y(n))), y(n))
    assert solution == C0**(2**(-n))
    for start in [Integer(-4), 3 + 4*I, Rational(-1, 7) - 2*I]:
        values = iterate(lambda v, k: sqrt(v[0]), [start], 5)
        for k, v in enumerate(values):
            assert same(value(solution, {C0: start}, k), v, numeric=True)
    check(rsolve(Eq(y(n + 1), 2*sqrt(y(n))), y(n)), lambda v, k: 2*sqrt(v[0]), [[Integer(9)], [Integer(-4)]], 5,
          numeric=True)
    check(rsolve(Eq(y(n + 1), (n + 1)*y(n)**Rational(1, 3)), y(n)), lambda v, k: (k + 1)*v[0]**Rational(1, 3),
          [[Integer(8)], [Integer(-8)]], 5, numeric=True)
    # |e| > 1: only from positive initial values
    assert rsolve(Eq(y(n + 1), y(n)**Rational(3, 2)), y(n), [4]) == 4**((Rational(3, 2))**n)
    assert rsolve_multiplicative(Eq(y(n + 1), y(n)**Rational(3, 2)), y(n)) is None
    assert rsolve_multiplicative(Eq(y(n + 1), y(n)**Rational(3, 2)), y(n), [-4]) is None
    # a negative coefficient: the arguments leave (-pi, pi]
    assert rsolve_multiplicative(Eq(y(n + 1), -sqrt(y(n))), y(n)) is None
    # linear: left to rsolve_linear
    assert rsolve_multiplicative(Eq(y(n + 1), (n + 1)*y(n)), y(n)) is None


# --- Riccati ---------------------------------------------------------------------------------------------------

def test_riccati_bernoulli() -> None:
    # c(0) = 0: the old linearisation lost y(0) (the constant was C1 = -y(0)/2)
    solution = rsolve(Eq(y(n + 1), y(n)/(n*y(n) + 1)), y(n))
    assert solution == 2*C0/(C0*n**2 - C0*n + 2)
    check(solution, lambda v, k: v[0]/(k*v[0] + 1), [[Integer(1)], [Rational(-2, 3)], [Integer(0)]], 7)
    # a harmonic number
    harmonic = rsolve(Eq(y(n + 1), (n + 1)*y(n)/(y(n) + n + 1)), y(n))
    check(harmonic, lambda v, k: (k + 1)*v[0]/(v[0] + k + 1), [[Integer(1)], [Rational(1, 2)]], 6)
    # a coefficient 2**n: products and sums, since rsolve_linear does not take it
    geometric = rsolve_riccati(Eq(y(n + 1), 2*y(n)/(y(n) + 2**n)), y(n))
    check(geometric, lambda v, k: 2*v[0]/(v[0] + 2**k), [[Integer(1)], [Rational(-3, 2)]], 6)


def test_riccati_first_values() -> None:
    # the step at n = 1 forgets y(1): y(n) = 1 from n = 2 on
    solution = rsolve(Eq(y(n + 1), (n*y(n) + 1)/(y(n) + n)), y(n))
    assert solution == Piecewise((C0, Eq(n, 0)), (1/C0, Eq(n, 1)), (1, True))
    check(solution, lambda v, k: (k*v[0] + 1)/(v[0] + k), [[Rational(3, 7)], [Integer(5)]], 6)


def test_riccati_constant_solution() -> None:
    # y = 1 solves it for every n: y = 1 + 1/v, v of first order
    solution = rsolve(Eq(y(n + 1), (2*y(n) + 1)/(y(n) + 2)), y(n))
    check(solution, lambda v, k: (2*v[0] + 1)/(v[0] + 2), [[Integer(0)], [Integer(1)], [Rational(-5, 3)]], 6)
    general = rsolve(Eq(y(n + 1), (a*y(n) + 1)/(y(n) + a)), y(n))
    assert general is not None
    for point in [Integer(3), Rational(1, 2), Integer(-3)]:
        here = to_expr(general.xreplace({a: point}))
        check(here, lambda v, k: (point*v[0] + 1)/(v[0] + point), [[Integer(2)], [Rational(-1, 3)]], 5)
    # the second order linearisation (no solution free of n)
    golden = rsolve(Eq(y(n + 1), 1/(1 + y(n))), y(n), [1])
    check(golden, lambda v, k: 1/(1 + v[0]), [[Integer(1)]], 8)


# --- maps conjugate to powers and Chebyshev polynomials -----------------------------------------------------------

def test_map_square_minus_two() -> None:
    # Lucas numbers L(2**(n + 1)): 3, 7, 47, 2207
    solution = rsolve(Eq(y(n + 1), y(n)**2 - 2), y(n), [3])
    assert solution == ((3 + sqrt(5))/2)**(2**n) + ((3 - sqrt(5))/2)**(2**n)
    assert [expand(value(solution, {}, k)) for k in range(4)] == [3, 7, 47, 2207]
    general = rsolve(Eq(y(n + 1), y(n)**2 - 2), y(n))
    check(general, lambda v, k: v[0]**2 - 2, [[Integer(3)], [Rational(1, 3)], [Integer(-2)], [Integer(2)]], 5)


def test_map_chebyshev() -> None:
    # 2*y**2 - 1 = T_2(y): cosines in [-1, 1], powers otherwise
    half = rsolve(Eq(y(n + 1), 2*y(n)**2 - 1), y(n), [Rational(1, 2)])
    assert half == cos(2**n*pi/3)
    check(half, lambda v, k: 2*v[0]**2 - 1, [[Rational(1, 2)]], 6, constants=(), numeric=True)
    general = rsolve(Eq(y(n + 1), 2*y(n)**2 - 1), y(n))
    assert general == ((C0 + sqrt(C0**2 - 1))**(2**n) + (C0 - sqrt(C0**2 - 1))**(2**n))/2
    check(general, lambda v, k: 2*v[0]**2 - 1, [[Integer(3)], [Rational(1, 3)], [Integer(-1)]], 5)
    # T_3, -T_3 (the sign gives (-1)**n), T_4
    check(rsolve(Eq(y(n + 1), 4*y(n)**3 - 3*y(n)), y(n)), lambda v, k: 4*v[0]**3 - 3*v[0],
          [[Integer(2)], [Rational(1, 2)], [Rational(-2, 5)]], 4)
    minus = rsolve(Eq(y(n + 1), -4*y(n)**3 + 3*y(n)), y(n))
    assert minus is not None and minus.has((-1)**n)
    check(minus, lambda v, k: -4*v[0]**3 + 3*v[0], [[Integer(2)], [Rational(1, 3)]], 4)
    t4 = rsolve(Eq(y(n + 1), 8*y(n)**4 - 8*y(n)**2 + 1), y(n), [Rational(1, 3)])
    check(t4, lambda v, k: 8*v[0]**4 - 8*v[0]**2 + 1, [[Rational(1, 3)]], 4, constants=(), numeric=True)
    check(rsolve(Eq(y(n + 1), 8*y(n)**4 - 8*y(n)**2 + 1), y(n)), lambda v, k: 8*v[0]**4 - 8*v[0]**2 + 1,
          [[Rational(1, 3)], [Integer(2)]], 4)
    # D_3 conjugated by 3*y + 1: an irrational square root in the closed form
    conjugate = rsolve(Eq(y(n + 1), ((3*y(n) + 1)**3 - 3*(3*y(n) + 1) - 1)/3), y(n))
    check(conjugate, lambda v, k: ((3*v[0] + 1)**3 - 3*(3*v[0] + 1) - 1)/3, [[Integer(1)], [Rational(-1, 2)]], 4)


def test_map_logistic() -> None:
    # r = 4: Schroeder's solution sin(2**n*t)**2 = (1 - cos(2**(n + 1)*t))/2
    quarter = rsolve(Eq(y(n + 1), 4*y(n)*(1 - y(n))), y(n), [Rational(1, 4)])
    assert quarter == Rational(1, 2) - cos(2**n*pi/3)/2
    check(quarter, lambda v, k: 4*v[0]*(1 - v[0]), [[Rational(1, 4)]], 6, constants=(), numeric=True)
    general = rsolve(Eq(y(n + 1), 4*y(n)*(1 - y(n))), y(n))
    check(general, lambda v, k: 4*v[0]*(1 - v[0]), [[Rational(1, 3)], [Integer(2)], [Integer(-1)]], 5)
    # r = 2: conjugate to z**2
    assert rsolve(Eq(y(n + 1), 2*y(n)*(1 - y(n))), y(n)) == Rational(1, 2) - (1 - 2*C0)**(2**n)/2
    # r = 3: no closed form
    assert rsolve(Eq(y(n + 1), 3*y(n)*(1 - y(n))), y(n)) is None


def test_map_monomial() -> None:
    check(rsolve(Eq(y(n + 1), 4*(y(n) - 1)**3 + 1), y(n)), lambda v, k: 4*(v[0] - 1)**3 + 1,
          [[Integer(2)], [Rational(1, 3)]], 4)
    general = rsolve(Eq(y(n + 1), a*(y(n) - 1)**3 + 1), y(n))
    assert isinstance(general, Piecewise) and general.args[0].cond == And(Eq(a, 0), Eq(n, 0))
    check(to_expr(general.subs(a, Integer(5))), lambda v, k: 5*(v[0] - 1)**3 + 1, [[Integer(2)], [Rational(1, 3)]], 4)
    check(to_expr(general.subs(a, Integer(0))), lambda v, k: Integer(1), [[Integer(2)], [Rational(1, 3)]], 4)


def test_map_rational() -> None:
    # Newton's iteration for sqrt(2), and for sqrt(a)
    newton = rsolve(Eq(y(n + 1), (y(n)**2 + 2)/(2*y(n))), y(n))
    check(newton, lambda v, k: (v[0]**2 + 2)/(2*v[0]), [[Integer(1)], [Integer(-3)], [Rational(7, 5)]], 5)
    root = rsolve(Eq(y(n + 1), (y(n)**2 + a)/(2*y(n))), y(n))
    assert root is not None
    check(root.xreplace({a: Integer(5)}), lambda v, k: (v[0]**2 + 5)/(2*v[0]), [[Integer(1)], [Integer(3)]], 4)
    # conjugate to 1/z**2: a 2-cycle of fully ramified points, 1 <-> -1
    swap = rsolve(Eq(y(n + 1), -(y(n)**2 + 1)/(2*y(n))), y(n))
    check(swap, lambda v, k: -(v[0]**2 + 1)/(2*v[0]), [[Integer(2)], [Rational(1, 3)], [Integer(1)], [Integer(-1)]],
          5)
    assert rsolve(Eq(y(n + 1), -(y(n)**2 + 1)/(2*y(n))), y(n), [1]) == Piecewise((1, Eq(n % 2, 0)), (-1, True))
    # conjugate to y**2 - 2 by 1/y: 0 is totally invariant
    inverse = rsolve(Eq(y(n + 1), y(n)**2/(1 - 2*y(n)**2)), y(n))
    check(inverse, lambda v, k: v[0]**2/(1 - 2*v[0]**2), [[Integer(1)], [Rational(1, 3)], [Integer(0)]], 5)
    assert rsolve(Eq(y(n + 1), y(n)**2/(1 - 2*y(n)**2)), y(n), [0]) == 0


def test_map_not_solved() -> None:
    # no exceptional point: no closed form
    assert rsolve(Eq(y(n + 1), y(n)**2 + 1), y(n)) is None
    assert rsolve(Eq(y(n + 1), y(n)**2 - 1), y(n)) is None
    assert iterate_map(x**3 + x, x, Integer(1), n) is None
    # degree one: Riccati or linear, not here
    assert iterate_map((x + 1)/(x + 2), x, Integer(1), n) is None
    assert rsolve_map(Eq(y(n + 1), n*y(n)**2), y(n)) is None


def test_iterate_map() -> None:
    assert iterate_map(x**2 - 2, x, Integer(3), n) == ((3 + sqrt(5))/2)**(2**n) + ((3 - sqrt(5))/2)**(2**n)
    assert iterate_map(2*x*(1 - x), x, a, n) == Rational(1, 2) - (1 - 2*a)**(2**n)/2


def test_init_beyond_the_order() -> None:
    # a value at an index >= m is not taken (it would have to be solved for)
    assert rsolve_nonlinear(Eq(y(n + 1), y(n)**2 - 2), y(n), {1: 7}) is None


# --- the cases of the parameters ----------------------------------------------------------------------------------

def test_parameter_cases() -> None:
    # at a = -1 and a = 1 the map (a*y + 1)/(y + a) is a constant
    solution = rsolve(Eq(y(n + 1), (a*y(n) + 1)/(y(n) + a)), y(n), [2])
    assert isinstance(solution, Piecewise)
    for point in [Integer(-1), Integer(1), Integer(2), Rational(-1, 2)]:
        here = to_expr(solution.subs(a, point))
        check(here, lambda v, k: cancel((point*v[0] + 1)/(v[0] + point)), [[Integer(2)]], 5, constants=())
    # Bernoulli a*y/(y + 1): a = 0 (zero from n = 1) and a = 1 (1/(n + 1/C0))
    bernoulli = rsolve(Eq(y(n + 1), a*y(n)/(y(n) + 1)), y(n))
    assert isinstance(bernoulli, Piecewise)
    for point in [Integer(0), Integer(1), Integer(3)]:
        here = to_expr(bernoulli.subs(a, point))
        check(here, lambda v, k: point*v[0]/(v[0] + 1), [[Integer(2)], [Rational(-1, 7)]], 5)
    # Newton's map at a = 0 is y/2
    newton = rsolve(Eq(y(n + 1), (y(n)**2 + a)/(2*y(n))), y(n))
    assert isinstance(newton, Piecewise) and newton.args[0].cond == Eq(a, 0)
    check(to_expr(newton.subs(a, Integer(0))), lambda v, k: v[0]/2, [[Integer(3)]], 4)


def test_parameter_cases_out_of_time(monkeypatch: pytest.MonkeyPatch) -> None:
    # (merge onto master after the known bugs, batch 31: with no time left for the cases, Newton's map was returned
    # without its case Eq(a, 0), where the general formula is 0/0; now None, as rsolve_linear)
    monkeypatch.setattr(_special_values, '_BUDGET_SHARE', 1e-12)
    assert rsolve(Eq(y(n + 1), (y(n)**2 + a)/(2*y(n))), y(n)) is None
    # (no parameter: no cases, and the answer does not depend on their time)
    newton = rsolve(Eq(y(n + 1), (y(n)**2 + 2)/(2*y(n))), y(n))
    check(newton, lambda v, k: (v[0]**2 + 2)/(2*v[0]), [[Integer(1)]], 4)


def test_linear_after_cancellation() -> None:
    # (1 - y)/(y - 1) is -1 wherever it is defined
    assert rsolve(Eq(y(n + 1), (1 - y(n))/(y(n) - 1)), y(n), [5]) == Piecewise((5, Eq(n, 0)), (-1, True))
    assert rsolve_nonlinear(Eq(y(n + 1), y(n)**2/y(n) + 1), y(n), [0]) == n
