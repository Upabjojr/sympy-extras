"""Tests of the recurrence solvers: polynomial, hypergeometric and
d'Alembertian solutions. Every solution is also checked by substitution
(the solvers do that themselves; the tests check the count, the form and
the independence). The solvers are native; SymPy's ``Matrix.rank`` is the
oracle of the independence."""
from __future__ import annotations

import random
from fractions import Fraction
from typing import Union

import sympy
from sympy.testing.pytest import raises

from sympy_extras.core import Eq, Expr, Function, I, Integer, Rational, Symbol, expand, sqrt
from sympy_extras.core.numbers import nan, zoo
from sympy_extras.concrete.expr_with_limits import Product, Sum
from sympy_extras.functions import Piecewise, RisingFactorial, factorial, harmonic
from sympy_extras.interop import to_sympy
from sympy_extras.polys.densetools import dup_shift
from sympy_extras.polys.domains import QQ
from sympy_extras.polys.polytools import cancel, lcm
from sympy_extras.settings import configure
from sympy_extras.simplify.radsimp import fraction
from sympy_extras.solvers.recurr import (_value, gosper_form, is_recurrence_solution, rsolve_dalembertian,
    rsolve_hypergeometric, rsolve_linear, rsolve_polynomial)

n = Symbol('n')
y = Function('y')
ZERO, ONE = Integer(0), Integer(1)


def compose(ratio: Expr, coefficients: list[Expr]) -> list[Expr]:
    """The coefficients of ``(N - ratio)`` applied to the operator with
    the given coefficients, cleared of denominators."""
    d = len(coefficients) - 1
    out: list[Expr] = []
    for i in range(d + 2):
        previous = coefficients[i - 1].subs(n, n + 1) if 1 <= i <= d + 1 else ZERO
        current = coefficients[i] if i <= d else ZERO
        out.append(cancel(previous - ratio*current))
    common: Expr = ONE
    for c in out:
        common = lcm(common, fraction(cancel(c))[1])
    return [expand(cancel(c*common)) for c in out]


def independent(solutions: list[Expr], points: range) -> bool:
    # the sums written out (the summation evaluates the inner sums
    # symbolically first and leaves hypergeometric functions at 1)
    values = sympy.Matrix([[to_sympy(_value(s, n, i)) for s in solutions] for i in points])
    return bool(values.rank(simplify=True) == len(solutions))


def test_polynomial_solutions() -> None:
    assert rsolve_polynomial([1, -2, 1], n) == [1, n]
    assert rsolve_polynomial([1, -3, 3, -1], n) == [1, n, n**2]
    assert rsolve_polynomial([n + 1, -n], n) == [n]
    assert rsolve_polynomial([(n + 1)**2, -n**2 - 1], n) == []
    # y(n + 2) - (n + 2) y(n + 1) + n y(n) has no polynomial solution
    assert rsolve_polynomial([n, -(n + 2), 1], n) == []
    # a degree found only through the second polynomial b_1(e): the
    # difference operator lowers the degree
    assert rsolve_polynomial([-1, 1], n) == [1]
    raises(ValueError, lambda: rsolve_polynomial([0, 0], n))


def test_gosper_form() -> None:
    z, a, b, c = gosper_form((n + 2)/n, n)
    assert (z, a.as_expr(), b.as_expr(), c.as_expr()) == (1, 1, 1, n**2 + n)
    z, a, b, c = gosper_form(2*(n + 1)/(n + 3), n)
    assert (z, a.as_expr(), b.as_expr(), c.as_expr()) == (2, n + 1, n + 3, 1)
    # the ratio of n!/(n + 1): n + 2 is not a nonnegative shift of n + 1,
    # so that nothing moves into c
    z, a, b, c = gosper_form(cancel((n + 1)**2/(n + 2)), n)
    assert z == 1 and a.as_expr() == n**2 + 2*n + 1 and b.as_expr() == n + 2 and c.as_expr() == 1
    # the ratio of (n + 1) n!: n + 2 = (n + 1) shifted by one
    z, a, b, c = gosper_form(cancel((n + 2)*(n + 1)/(n + 1)), n)
    assert z == 1 and a.as_expr() == n + 2 and b.as_expr() == 1 and c.as_expr() == 1
    # n + 2 is n + 3 shifted by one: the pair moves into c
    z, a, b, c = gosper_form((n + 3)*(n + 1)/(n + 2), n)
    assert z == 1 and a.as_expr() == n + 1 and b.as_expr() == 1 and c.as_expr() == n + 2
    raises(ValueError, lambda: gosper_form(ZERO, n))


def test_hypergeometric_solutions() -> None:
    assert rsolve_hypergeometric([-(n + 1), 1], n) == [factorial(n)]
    assert rsolve_hypergeometric([-2, 1], n) == [2**n]
    assert set(rsolve_hypergeometric([-1, -1, 1], n)) == {((1 - sqrt(5))/2)**n, ((1 + sqrt(5))/2)**n}
    # two hypergeometric solutions with polynomial parts
    solutions = rsolve_hypergeometric(compose(2*(n + 1)/n, compose(n + 2, [ONE])), n)
    assert len(solutions) == 2 and independent(solutions, range(1, 5))
    # a solution with an irreducible quadratic factor stays a Product
    [solution] = rsolve_hypergeometric([n**2 + 1, -(n + 1)], n)
    assert solution.has(Product) and is_recurrence_solution([n**2 + 1, -(n + 1)], n, solution)
    # the constant solution of the harmonic recurrence, and no other
    assert rsolve_hypergeometric([n + 1, -(2*n + 3), n + 2], n) == [1]
    # no hypergeometric solution
    assert rsolve_hypergeometric([1, -(n + 1), 1], n) == []
    # the trailing coefficient zero: the recurrence in y(n + 1), y(n + 2)
    assert rsolve_hypergeometric([0, -(n + 2), 1], n) == [factorial(n)]
    # coefficients which are rational functions of n
    assert rsolve_hypergeometric([-(n + 1)/(n + 2), 1], n) == [1/(n + 1)]


def test_hypergeometric_solutions_over_extensions() -> None:
    """The roots outside the field of the coefficients: number fields over
    QQ and extensions of QQ(a) (the outputs of the SymPy-based version of the
    module, checked by substitution by the solver)."""
    a = Symbol('a')
    assert rsolve_hypergeometric([-a, 0, 1], n) == [(-sqrt(a))**n, a**(n/2)]
    assert rsolve_hypergeometric([1, 0, 1], n) == [(-I)**n, I**n]
    assert rsolve_hypergeometric([-sqrt(2), 1], n) == [2**(n/2)]
    assert len(rsolve_dalembertian([6, 0, -5, 0, 1], n)) == 4
    # (z**2 - a)**2: the polynomial parts n of the double roots over QQ(a)(sqrt(a))
    assert rsolve_dalembertian([a**2, 0, -2*a, 0, 1], n) == [(-sqrt(a))**n, n*(-sqrt(a))**n, a**(n/2), n*a**(n/2)]


def test_dalembertian_reduction_over_a_number_field() -> None:
    # (N - (n + 1)) (N**2 - N - 1): the third solution comes from the
    # reduction by ((1 - sqrt(5))/2)**n, over QQ(sqrt(5))
    solutions = rsolve_dalembertian([n + 1, n, -(n + 2), 1], n)
    assert len(solutions) == 3 and any(s.count(Sum) == 2 for s in solutions)
    assert independent(solutions, range(0, 4))
    for s in solutions:
        assert is_recurrence_solution([n + 1, n, -(n + 2), 1], n, s, count=8)


def test_dalembertian_solutions() -> None:
    k = Symbol('k', integer=True)
    assert rsolve_dalembertian([n + 1, -(2*n + 3), n + 2], n) == [1, harmonic(n)]
    assert rsolve_dalembertian([n + 1, -(n + 3), 1], n) == [
        factorial(n), factorial(n)*Sum(1/factorial(k + 1), (k, 0, n - 1))]
    assert rsolve_dalembertian([1, -2, 1], n) == [1, n]
    assert rsolve_dalembertian([-1, 3, -3, 1], n) == [1, n, n**2]
    assert rsolve_dalembertian([1, -(n + 1), 1], n) == []
    # a hypergeometric solution without a second d'Alembertian one: the
    # involution numbers y(n + 2) = y(n + 1) + (n + 1) y(n) have none, the
    # recurrence of n! times the involution numbers neither
    assert rsolve_dalembertian([-(n + 1), -1, 1], n) == []
    # nested sums: a third order operator with the factors N - 1, N - 1, N - (n + 1)
    coefficients = compose(ONE, compose(ONE, compose(n + 1, [ONE])))
    solutions = rsolve_dalembertian(coefficients, n)
    assert len(solutions) == 3 and independent(solutions, range(0, 5))
    assert any(s.count(Sum) == 2 for s in solutions)


def test_dalembertian_solutions_of_products_of_first_order_factors() -> None:
    """Random operators (N - r_3)(N - r_2)(N - r_1): exactly d independent
    solutions, each verified by the solver."""
    rng = random.Random(3)
    linear: list[Expr] = [n + 1, n + 2, 2*n + 1, n + Rational(1, 2), n**2 + 1]
    zs: list[Expr] = [ONE, Integer(2), Integer(-1), Rational(1, 2)]
    for _ in range(12):
        d = rng.randint(1, 2)
        coefficients: list[Expr] = [ONE]
        for _ in range(d):
            a: Expr = ONE
            for f in rng.sample(linear, rng.randint(0, 1)):
                a = a*f
            b: Expr = ONE
            for f in rng.sample(linear, rng.randint(0, 1)):
                b = b*f
            coefficients = compose(cancel(rng.choice(zs)*a/b), coefficients)
        solutions = rsolve_dalembertian(coefficients, n)
        assert len(solutions) == d, (coefficients, solutions)
        if d > 1:
            start = 1 if any(_value(s, n, 0).is_finite is False for s in solutions) else 0
            assert independent(solutions, range(start, start + d + 2))


def test_rsolve_linear() -> None:
    k = Symbol('k', integer=True)
    C0, C1 = Symbol('C0'), Symbol('C1')
    assert rsolve_linear(y(n + 1) - 2*y(n), y(n)) == C0*2**n
    assert rsolve_linear(y(n + 1) - 2*y(n), y(n), {y(0): 3}) == 3*2**n
    assert rsolve_linear(y(n + 1) - (n + 1)*y(n) - 1, y(n)) == \
        C0*factorial(n) + factorial(n)*Sum(1/factorial(k + 1), (k, 0, n - 1))
    assert rsolve_linear(Eq((n + 2)*y(n + 2), (2*n + 3)*y(n + 1) - (n + 1)*y(n)), y(n), {y(0): 0, y(1): 1}) == \
        harmonic(n)
    # the general solution of the Fibonacci recurrence, and the Fibonacci numbers
    general = rsolve_linear(y(n + 2) - y(n + 1) - y(n), y(n))
    assert general is not None and general.has(C0, C1) and general.subs({C0: 0, C1: 0}) == 0
    fibonacci = rsolve_linear(y(n + 2) - y(n + 1) - y(n), y(n), {y(0): 0, y(1): 1})
    assert fibonacci is not None
    assert [fibonacci.subs(n, i).expand() for i in range(8)] == [0, 1, 1, 2, 3, 5, 8, 13]
    # a polynomial right-hand side with a closed form found by the summation
    assert rsolve_linear(y(n + 1) - 2*y(n) - n, y(n)) == 2**n*C0 - n - 1
    # a sum of hypergeometric terms on the right
    assert rsolve_linear(y(n + 1) - y(n) - n - 2**n, y(n), {y(0): 0}) == 2**n + n**2/2 - n/2 - 1
    # incomplete solution spaces give None
    assert rsolve_linear(y(n + 2) - (n + 1)*y(n + 1) + y(n), y(n)) is None
    # a negative shift and rational coefficients
    assert rsolve_linear(y(n) - n*y(n - 1) - 1, y(n)) == \
        C0*factorial(n) + factorial(n)*Sum(1/factorial(k + 1), (k, 0, n - 1))
    assert rsolve_linear(y(n + 1) - y(n)/(n + 1) - 1/(n + 1), y(n)) == \
        C0/factorial(n) + Sum(factorial(k), (k, 0, n - 1))/factorial(n)
    # errors
    raises(ValueError, lambda: rsolve_linear(y(n + 1)*y(n) - 1, y(n)))
    raises(ValueError, lambda: rsolve_linear(y(n**2) - y(n), y(n)))
    raises(ValueError, lambda: rsolve_linear(n**2 - 1, y(n)))
    # an initial value depending on the index is not a constant: SymPy
    # substitutes it and returns a sequence which does not satisfy the
    # recurrence (sympy/sympy#31275, V255)
    raises(ValueError, lambda: rsolve_linear((-16*n**2 + 32*n - 12)*y(n - 1) + (4*n**2 - 12*n + 9)*y(n), y(n),
                                             {y(1): n*(2*n + 1)*(2*n - 1)/3}))
    kk = Symbol('K')
    constant = rsolve_linear((-16*n**2 + 32*n - 12)*y(n - 1) + (4*n**2 - 12*n + 9)*y(n), y(n), {y(1): kk})
    assert constant is not None and expand(constant - kk*4**(n - 1)*(2*n - 1)) == 0
    raises(ValueError, lambda: rsolve_linear(y(n + 1) - 2*y(n), y(n), {y(0): 1, y(1): 3}))


def test_rsolve_linear_with_parameters() -> None:
    """Parameters in the coefficients: the field QQ(a) (the outputs of the
    SymPy-based version of the module)."""
    a, C0, C1 = Symbol('a'), Symbol('C0'), Symbol('C1')
    assert rsolve_linear(y(n + 1) - a*y(n) - 1, y(n)) == Piecewise((C0 + n, Eq(a, 1)), (C0*a**n + 1/(1 - a), True))
    assert rsolve_linear(y(n + 2) - 2*y(n + 1) + y(n) - a, y(n)) == C0 + C1*n + a*n**2/2
    assert rsolve_linear(y(n + 1) - (n + a)*y(n), y(n)) == C0*RisingFactorial(a, n)
    # a parameter with assumptions keeps them (the field renames the parameters)
    p = Symbol('p', positive=True)
    [solution] = rsolve_hypergeometric([-(p + 1), 1], n)
    assert solution == (p + 1)**n and solution.free_symbols == {n, p}


def test_is_recurrence_solution() -> None:
    assert is_recurrence_solution([-(n + 1), 1], n, factorial(n))
    assert is_recurrence_solution([n + 1, -(2*n + 3), n + 2], n, harmonic(n))
    assert not is_recurrence_solution([-2, 1], n, 3**n)
    assert is_recurrence_solution([-2, 1], n, 2**n + 1, rhs=-1)
    # a solution valid from n = 1 only
    assert is_recurrence_solution([n, -(n + 2), 1], n, factorial(n - 1), start=1)


def test_rising_factorials_are_written_as_factorials() -> None:
    [solution] = rsolve_hypergeometric([-(n + 3), 1], n)
    assert solution == factorial(n + 2)/2
    [solution] = rsolve_hypergeometric([-(2*n + 1), 2*(n + 1)], n)
    assert solution == RisingFactorial(Rational(1, 2), n)/factorial(n)
    # the shift used throughout
    assert dup_shift([Fraction(1), Fraction(0)], Fraction(1), QQ) == [Fraction(1), Fraction(1)]


def test_zero_test_on_roots_of_a_cubic() -> None:
    from sympy_extras._timeout import attempt
    from sympy_extras.solvers.recurr import _is_zero
    # the tribonacci recurrence: the zero test of the linear system for
    # the constants asked for the minimal polynomial (by resultants) of
    # every entry, combinations of Cardano's formulas, and
    # rsolve_linear with initial values did not return; a number which
    # is not small at 120 digits is now known not to be zero
    from sympy_extras.polys.polyroots import roots
    x = Symbol('x')
    found = roots(x**3 - x**2 - x - 1, x)
    r0, r1, r2 = list(found) if isinstance(found, dict) else list(found)
    assert attempt(lambda: _is_zero(r0 - r1), 10, native=True) is False
    assert attempt(lambda: _is_zero(r0*r1 - r2**2), 10, native=True) is False
    # the zeros are still proved: the sum of the roots is 1, their product 1
    assert attempt(lambda: _is_zero(r0 + r1 + r2 - 1), 10, native=True) is True
    assert attempt(lambda: _is_zero(r0*r1*r2 - 1), 10, native=True) is True


def test_right_hand_side_with_factorials_in_the_denominator() -> None:
    # the bug: the equation was multiplied by the denominator of its
    # right-hand side, factorial(n)*factorial(n + 1), and the coefficients
    # were no rational functions any more (ValueError); the recurrence of
    # the sums of binomial(2n, k) up to n (1, 3, 11, 42, 163, ...)
    S = Function('S')
    rhs = factorial(2*n)/(factorial(n)*factorial(n + 1))
    solution = rsolve_linear(S(n + 1) - 4*S(n) + rhs, S(n), {S(Integer(0)): 1})
    assert solution is not None
    assert [solution.subs(n, Integer(i)).doit() for i in range(5)] == [1, 3, 11, 42, 163]


def iterated(coefficients: list[Expr], rhs: Expr, initial: list[Expr], count: int) -> list[Expr]:
    """The first ``count`` terms of the sequence, by running the recurrence
    ``sum coefficients[i] y(n + i) = rhs`` from its initial values."""
    values = list(initial)
    d = len(coefficients) - 1
    for m in range(count - d):
        rest = sum((c.subs(n, m)*values[m + i] for i, c in enumerate(coefficients[:d])), ZERO)
        values.append(cancel((rhs.subs(n, m) - rest)/coefficients[d].subs(n, m)))
    return values


def test_initial_values_before_the_solutions_start() -> None:
    # the bug: the constants were fitted at y(0), y(1) although the
    # d'Alembertian solutions of (n + 1) y(n + 2) - (n + 1) y(n + 1) + 2 y(n)
    # = n 3**n satisfy it from n = 4 on only (1 - n/3 vanishes at 3, the
    # sums start at 4): the result was 3/2 at n = 2 instead of 3; with
    # (n + 2) y(n + 2) + (n + 1) y(n + 1) + 2 y(n) = n! the initial values
    # were declared inconsistent (ValueError)
    cases: list[tuple[list[Expr], Expr, list[Expr]]] = [
        ([Integer(2), -n - 1, n + 1], n*3**n, [ZERO, Integer(3)]),
        ([Integer(2), n + 1, n + 2], factorial(n), [ONE, -ONE]),
        ([Integer(2), -n - 1, n + 1], ZERO, [ONE, Integer(2)])]
    for coefficients, rhs, initial in cases:
        equation = sum((c*y(n + i) for i, c in enumerate(coefficients)), ZERO) - rhs
        solution = rsolve_linear(equation, y(n), {y(Integer(i)): v for i, v in enumerate(initial)})
        assert solution is not None
        expected = iterated(coefficients, rhs, initial, 10)
        assert [cancel(_value(solution, n, i) - expected[i]) for i in range(10)] == [ZERO]*10, equation


def number(v: Union[int, Rational]) -> Expr:
    return Integer(v) if isinstance(v, int) else v


def substituted(e: Expr, values: dict[Symbol, Expr]) -> Expr:
    for s, v in values.items():
        e = e.subs(s, v)
    return e


def agrees_with_iteration(solution: Expr, coefficients: list[Expr], rhs: Expr, initial: list[Expr],
                          values: dict[Symbol, Expr], count: int = 11) -> bool:
    """Whether ``solution`` at the values of the parameters is the sequence
    run by the recurrence from its initial values."""
    at = substituted(solution, values)
    expected = iterated([substituted(c, values) for c in coefficients], substituted(rhs, values),
                        [substituted(v, values) for v in initial], count)
    return all(cancel(expand(_value(at, n, i) - expected[i])) == 0 for i in range(count))


def general_at(solution: Expr, coefficients: list[Expr], rhs: Expr, values: dict[Symbol, Expr]) -> bool:
    """Whether ``solution`` at the values of the parameters is defined,
    satisfies the recurrence for every value of its constants and gives
    every sequence of initial values (for a recurrence of order d with
    nonzero leading and trailing coefficients there)."""
    d = len(coefficients) - 1
    constants = [Symbol('C%d' % i) for i in range(d)]
    at = substituted(solution, values)
    if any(_value(at, n, i).has(nan, zoo) for i in range(d + 4)):
        return False
    if not is_recurrence_solution([substituted(c, values) for c in coefficients], n, at, substituted(rhs, values)):
        return False
    rows = [[to_sympy(expand(_value(at, n, i).diff(c))) for c in constants] for i in range(d)]
    return bool(sympy.Matrix(rows).rank() == d)


def test_isolated_parameter_values_get_cases() -> None:
    a = Symbol('a')
    # the bug: a**n/(a - 1) + (a - 2)/(a - 1), undefined at a = 1, where
    # the solution is n + 1
    coefficients: list[Expr] = [a, -(a + 1), ONE]
    solution = rsolve_linear(y(n + 2) - (a + 1)*y(n + 1) + a*y(n), y(n), {y(0): 1, y(1): 2})
    assert solution is not None
    for v in (-2, 0, 1, Rational(1, 2), 3):
        assert agrees_with_iteration(solution, coefficients, ZERO, [ONE, Integer(2)], {a: number(v)})
    # the bug: C0 + C1*a**n, which is no general solution at a = 1
    solution = rsolve_linear(y(n + 2) - (a + 1)*y(n + 1) + a*y(n), y(n))
    assert solution is not None
    for v in (-1, 1, 2, Rational(1, 3)):
        assert general_at(solution, coefficients, ZERO, {a: number(v)})
    # the bug: a double characteristic root at a = 1 and at a = -1, where
    # C0*(a - sqrt(a**2 - 1))**n + C1*(a + sqrt(a**2 - 1))**n is not general
    # and the solution with initial values divides by sqrt(a**2 - 1)
    coefficients = [ONE, -2*a, ONE]
    solution = rsolve_linear(y(n + 2) - 2*a*y(n + 1) + y(n), y(n))
    assert solution is not None
    for v in (-1, 1, 2, 0):
        assert general_at(solution, coefficients, ZERO, {a: number(v)})
    solution = rsolve_linear(y(n + 2) - 2*a*y(n + 1) + y(n), y(n), {y(0): 1, y(1): 2})
    assert solution is not None
    for v in (-1, 1, 2, 0):
        assert agrees_with_iteration(solution, coefficients, ZERO, [ONE, Integer(2)], {a: number(v)})
    # the bug: C0*a**n + 1/(1 - a) at a = 1 (C0 + n there)
    solution = rsolve_linear(y(n + 1) - a*y(n) - 1, y(n), {y(0): 0})
    assert solution is not None
    for v in (0, 1, 2):
        assert agrees_with_iteration(solution, [-a, ONE], ONE, [ZERO], {a: number(v)})


def test_resonant_right_hand_sides_get_cases() -> None:
    # the particular solutions 2**n/(2 - a) and n/(1 - a) - 1/(1 - a)**2
    # have a pole where the right-hand side solves the homogeneous equation
    a = Symbol('a')
    for rhs in (2**n, n, n*a**n, a**n, 3**n*n):
        solution = rsolve_linear(y(n + 1) - a*y(n) - rhs, y(n), {y(0): 1})
        assert solution is not None, rhs
        for v in (0, 1, 2, 3, -1):
            assert agrees_with_iteration(solution, [-a, ONE], rhs, [ONE], {a: number(v)}), (rhs, v)
        general = rsolve_linear(y(n + 1) - a*y(n) - rhs, y(n))
        assert general is not None, rhs
        for v in (1, 2, 3, -1):
            assert general_at(general, [-a, ONE], rhs, {a: number(v)}), (rhs, v)


def test_vanishing_coefficients_at_parameter_values() -> None:
    a = Symbol('a')
    C0, C1 = Symbol('C0'), Symbol('C1')
    # the bug: C0*(1/a)**n at a = 0, where the recurrence says y(n) = 0
    solution = rsolve_linear(a*y(n + 1) - y(n), y(n))
    assert solution is not None and substituted(solution, {a: ZERO}) == 0
    # the bug: C0*(-sqrt(a))**n + C1*a**(n/2) at a = 0, where y(0) and
    # y(1) are free and y(n) = 0 after them
    solution = rsolve_linear(y(n + 2) - a*y(n), y(n))
    assert solution is not None
    at = substituted(solution, {a: ZERO})
    assert [_value(at, n, i) for i in range(5)] == [C0, C1, 0, 0, 0]
    # the trailing coefficient zero at a = 0 and the right-hand side a**n
    # an impulse there (0**n): the sequence from the initial values
    coefficients: list[Expr] = [2*a*(1 - a), -(a + 1), ONE]
    solution = rsolve_linear(sum((c*y(n + i) for i, c in enumerate(coefficients)), ZERO) - a**n, y(n),
                             {y(0): -3, y(1): -1})
    assert solution is not None
    for v in (0, Rational(1, 2), Rational(1, 3), 1, 2):
        assert agrees_with_iteration(solution, coefficients, a**n, [Integer(-3), -ONE], {a: number(v)})


def test_initial_values_which_leave_constants_free() -> None:
    # the bug: the constants which the initial values leave free were set
    # to zero: n*y(n + 1) = (n + 1)*y(n) with y(0) = 0 gave 0, and lost the
    # solutions C0*n (y(1) is free)
    C0 = Symbol('C0')
    assert rsolve_linear(n*y(n + 1) - (n + 1)*y(n), y(n), {y(0): 0}) == C0*n


def test_isolated_values_of_two_parameters() -> None:
    a, b = Symbol('a'), Symbol('b')
    # the bug: the free values y(0) = y(1) = 2 at a = b = 0 (y(n + 2) =
    # (-1)**n there) came after the case (-1)**(n - 2) of n >= 2, which took
    # them
    coefficients: list[Expr] = [-a*b/2, b - a/2, ONE]
    rhs = (-1)**n
    solution = rsolve_linear(sum((c*y(n + i) for i, c in enumerate(coefficients)), ZERO) - rhs, y(n),
                             {y(0): 2, y(1): 2})
    assert solution is not None
    points: list[dict[Symbol, Expr]] = [{a: ZERO, b: ZERO}, {a: Integer(-2), b: ONE}, {a: Integer(2), b: -ONE},
                                        {a: Integer(-2), b: Integer(3)}, {a: ONE, b: Integer(2)}]
    for values in points:
        assert agrees_with_iteration(solution, coefficients, rhs, [Integer(2), Integer(2)], values), values
    # the bug: no case at a = b + 1, where the denominator
    # a**2 - a*b - 2*a + b + 1 of the solution is zero but is not expanded
    # to 0 by the substitution
    coefficients = [a*(b + 1), -a - b - 1, ONE]
    solution = rsolve_linear(sum((c*y(n + i) for i, c in enumerate(coefficients)), ZERO) - 1, y(n),
                             {y(0): a, y(1): -3})
    assert solution is not None
    points = [{a: Rational(1, 2), b: Rational(-1, 2)}, {a: Integer(3), b: Integer(2)}, {a: ONE, b: ZERO},
              {a: Integer(2), b: Integer(5)}]
    for values in points:
        assert agrees_with_iteration(solution, coefficients, ONE, [a, Integer(-3)], values), values


def test_vanishing_rising_factorials_of_a_parameter_in_sums() -> None:
    a = Symbol('a')
    # the bug: RisingFactorial(a, n)*Sum(2**k*factorial(k)/RisingFactorial(a
    # + 1, k), (k, 0, n - 1))/(a*factorial(n)): at a = -1, -2, ... the
    # factor outside is 0 from n = 1 - a on and the sum infinite, and the
    # product was 0 (y(3) = 0 at a = -1 instead of 5/3), an infinite family
    # of wrong values which cases cannot list
    coefficients: list[Expr] = [-(n + a), n + 1]
    rhs = 2**n
    solution = rsolve_linear(Eq((n + 1)*y(n + 1), (n + a)*y(n) + 2**n), y(n), {y(0): 1})
    assert solution is not None
    for v in (-1, -2, -3, -5, 0, 1, Rational(1, 2), Rational(-3, 2)):
        assert agrees_with_iteration(solution, coefficients, rhs, [ONE], {a: number(v)}), v
    general = rsolve_linear(Eq((n + 1)*y(n + 1), (n + a)*y(n) + 2**n), y(n))
    assert general is not None
    for v in (-1, -2, -4, 0, 3, Rational(1, 3)):
        assert general_at(general, coefficients, rhs, {a: number(v)}), v
    # the factor outside a sum whose terms divide by a product of a
    # parameter: inside it, Product(k**2 + a, (k, 0, n - 1))/Product(j**2 +
    # a, (j, 0, k)) cancelled to Product(j**2 + a, (j, k + 1, n - 1))
    coefficients = [-(n**2 + a), ONE]
    solution = rsolve_linear(y(n + 1) - (n**2 + a)*y(n) - 1, y(n), {y(0): 2})
    assert solution is not None
    for v in (-1, -4, -9, 0, 2):
        assert agrees_with_iteration(solution, coefficients, ONE, [Integer(2)], {a: number(v)}, count=7), v


def test_closed_forms_of_sums_are_bounded() -> None:
    a = Symbol('a')
    # the bug: the closed form of the sum of the particular solution ran
    # for 699 s (the summation checked a candidate in mpmath's lower
    # incomplete gamma function at a negative argument, which recursed
    # without end); the summation now runs under the time limit, and the
    # value of lowergamma there is Kummer's
    coefficients: list[Expr] = [-a - n - 1, ONE]
    rhs = (-1)**n
    solution = rsolve_linear(-(-1)**n + (-a - n - 1)*y(n) + y(n + 1), y(n), {y(0): 1})
    assert solution is not None
    for v in (-1, -2, -3, 0, 2, Rational(1, 2)):
        assert agrees_with_iteration(solution, coefficients, rhs, [ONE], {a: number(v)}), v
    general = rsolve_linear(-(-1)**n + (-a - n - 1)*y(n) + y(n + 1), y(n))
    assert general is not None
    for v in (-2, 0, Rational(5, 3)):
        assert general_at(general, coefficients, rhs, {a: number(v)}), v


def test_the_check_of_a_particular_solution_is_bounded() -> None:
    a = Symbol('a')
    # the bug: the residuals of the candidate particular solution, written
    # out and expanded, ran for minutes; the check runs under the time
    # limit, and a solution which is not checked in time is not returned
    coefficients: list[Expr] = [a*n**2 + 3*a*n + 2*a, -a*n**2 - 2*a*n - a - n**2 - 3*n - 2, n**2 + 2*n + 1]
    rhs = 3**n
    with configure(timeout=2):
        solution = rsolve_linear(sum((c*y(n + i) for i, c in enumerate(coefficients)), ZERO) - rhs, y(n))
    if solution is not None:
        for v in (-2, 3):
            assert general_at(solution, coefficients, rhs, {a: number(v)}), v


def test_sums_whose_poles_do_not_cancel_are_not_returned() -> None:
    a = Symbol('a')
    # the bug: RisingFactorial(a, n)*Sum((k/(a + 1) + 1)*Sum(2*factorial(j +
    # 1)**2/(RisingFactorial(a + 3, j)*factorial(j + 2)), ...), ...): the
    # quotient RisingFactorial(a, n)/RisingFactorial(a + 3, j) keeps the
    # factor a + n of the denominator at j = n - 2, and the terms were 0
    # where they are undefined (y(4) = 0 at a = -3 instead of -13/48);
    # such a solution is not returned
    coefficients: list[Expr] = [a**2*n + 2*a**2 + 2*a*n**2 + 6*a*n + 4*a + n**3 + 4*n**2 + 4*n,
                                -a*n**2 - 5*a*n - 6*a - n**3 - 6*n**2 - 12*n - 8, n**2 + 4*n + 4]
    solution = rsolve_linear(sum((c*y(n + i) for i, c in enumerate(coefficients)), ZERO) - a, y(n),
                             {y(0): 1, y(1): 0})
    if solution is not None:
        for v in (-3, -4, -5, Rational(1, 2)):
            assert agrees_with_iteration(solution, coefficients, a, [ONE, ZERO], {a: number(v)}, count=8), v


def holds_from_zero(solution: Expr, coefficients: list[Expr], rhs: Expr, dimension: int, count: int = 11) -> bool:
    """Whether ``solution``, its constants set to random rationals, satisfies
    the recurrence exactly at ``n = 0, ..., count - 1``, and its values at
    ``n = 0, ..., 7`` span a family of the given ``dimension``."""
    d = len(coefficients) - 1
    constants = sorted([s for s in solution.free_symbols if isinstance(s, Symbol) and s.name.startswith('C')],
                       key=lambda s: s.name)
    values = [_value(solution, n, i) for i in range(count + d)]
    if any(v.has(nan, zoo) for v in values):
        return False
    rows = [[to_sympy(expand(values[i].diff(c))) for c in constants] for i in range(8)]
    if (sympy.Matrix(rows).rank() if constants else 0) != dimension:
        return False
    rng = random.Random(5)
    for _ in range(2):
        chosen = {c: Rational(rng.randint(-9, 9), rng.randint(1, 5)) for c in constants}
        at = [cancel(expand(v.subs(chosen))) for v in values]
        for m in range(count):
            residual = sum((c.subs(n, m)*at[m + i] for i, c in enumerate(coefficients)), ZERO) - rhs.subs(n, m)
            if cancel(expand(residual)) != 0:
                return False
    return True


def test_general_solutions_hold_from_the_first_index() -> None:
    # the bug: the general solution was the closed form as it is, whose
    # sums start at k = 2, so that it failed the recurrence at n = 0 and 1
    coefficients: list[Expr] = [n**2 + 5*n + 6, -(2*n**2 + 8*n + 6), n**2 + 3*n + 2]
    rhs = (-1)**n
    solution = rsolve_linear(sum((c*y(n + i) for i, c in enumerate(coefficients)), ZERO) - rhs, y(n))
    assert solution is not None
    assert holds_from_zero(solution, coefficients, rhs, 2)
    # the bug: the case Eq(a, -1) of a parametric recurrence (this one at
    # a = -1), 2**n*C0/n + ..., undefined at n = 0, and wrong at n = 1, 2:
    # its trailing coefficient vanishes at n = 0 (and n = 2), so that y(0)
    # is free
    coefficients = [-2*n**3 + 8*n, n**3 - n**2 - 8*n - 6, n**2 + 3*n + 2]
    solution = rsolve_linear(sum((c*y(n + i) for i, c in enumerate(coefficients)), ZERO) - 1, y(n))
    assert solution is not None
    assert holds_from_zero(solution, coefficients, ONE, 2)


def test_general_solutions_after_a_zero_of_the_leading_coefficient() -> None:
    # the bug: C0*(n - 2) for (n - 2)*y(n + 1) = (n - 1)*y(n), which is
    # not general: the equation at n = 2 is 0 = y(2), so that y(3) is free
    # as well as y(1) (y(0) = 2*y(1), y(2) = 0)
    coefficients: list[Expr] = [-(n - 1), n - 2]
    solution = rsolve_linear((n - 2)*y(n + 1) - (n - 1)*y(n), y(n))
    assert solution is not None
    assert holds_from_zero(solution, coefficients, ZERO, 2)
    # with an initial value, the other constant stays
    solution = rsolve_linear((n - 2)*y(n + 1) - (n - 1)*y(n), y(n), {y(0): 2})
    assert solution is not None
    assert [_value(solution, n, i) for i in range(3)] == [2, 1, 0]
    assert holds_from_zero(solution, coefficients, ZERO, 1)
    # n*y(n + 1) = (n + 1)*y(n) keeps its single constant: y(0) = 0
    solution = rsolve_linear(n*y(n + 1) - (n + 1)*y(n), y(n))
    assert solution is not None
    assert holds_from_zero(solution, [-(n + 1), n], ZERO, 1)
    # a parameter: (n - 2)*y(n + 1) = (n + a)*y(n) gives y(0) = y(1) = y(2)
    # = 0 but at a = 0, -1, -2, where a value before y(3) is free (the
    # pivots of the equations of the first values vanish there)
    a = Symbol('a')
    solution = rsolve_linear((n - 2)*y(n + 1) - (n + a)*y(n), y(n))
    assert solution is not None
    for v, dimension in ((0, 2), (-1, 2), (-2, 2), (1, 1), (Rational(1, 2), 1)):
        at = solution.subs(a, number(v))
        assert holds_from_zero(at, [-(n + number(v)), n - 2], ZERO, dimension), v


def test_equations_of_order_zero_with_free_values() -> None:
    a = Symbol('a')
    # the bug: at a = 0 the order drops to zero, p(n)*y(n) = rhs(n), and p
    # vanishing at a nonnegative integer gave no case: the generic solution,
    # (1/a)**n*..., undefined there, was returned for a = 0, where
    # n*(n + 2)*y(n) = -n has the solutions y(0) free, y(n) = -1/(n + 2)
    solution = rsolve_linear(a*y(n + 1) - n*(n + 2)*y(n) - n, y(n))
    assert solution is not None
    assert holds_from_zero(solution.subs(a, ZERO), [-n*(n + 2), ZERO], n, 1)
    # (n - 1)*y(n + 1) = 2*a*y(n): at a = 0, y(0) and y(2) are free
    solution = rsolve_linear((n - 1)*y(n + 1) - 2*a*y(n), y(n))
    assert solution is not None
    assert holds_from_zero(solution.subs(a, ZERO), [ZERO, n - 1], ZERO, 2)
    assert holds_from_zero(solution.subs(a, Rational(1, 3)), [-Rational(2, 3), n - 1], ZERO, 1)


def test_parameter_values_where_first_values_are_free() -> None:
    a = Symbol('a')
    # the bug: at a = 0 every coefficient vanishes at n = 0 and n = 1, so
    # that y(0), ..., y(3) are free; the point was found (a pivot of the
    # equations of the first values) but not taken, the cases Eq(n, m) of
    # the first values standing for branches in the parameters: the
    # generic solution, with three constants, was returned there
    coefficients: list[Expr] = [2*a*n**2 - 2*a*n + 2*n**3 - 2*n**2,
                                -a*n**3 + a*n**2 - a*n + a - n**4 + n**3 - n**2 + n,
                                a*n**2 - 2*a*n + a + n**3 - 2*n**2 + n]
    solution = rsolve_linear(sum((c*y(n + i) for i, c in enumerate(coefficients)), ZERO), y(n))
    assert solution is not None
    for v, dimension in ((0, 4), (Rational(1, 2), 3), (2, 3)):
        at = solution.subs(a, number(v))
        assert holds_from_zero(at, [c.subs(a, number(v)) for c in coefficients], ZERO, dimension), v
    # the bug: the case at a = 0 of (n + 1)*y(n + 1) = a*(n - 2)*y(n),
    # Piecewise((C0, Eq(n, 0)), (0, True)), lost its last branch, equal to
    # the generic one (0 from n = 3 on), so that the first values of the
    # generic solution, -2*C0/a at n = 1, were taken at a = 0
    coefficients = [-a*(n - 2), n + 1]
    solution = rsolve_linear((n + 1)*y(n + 1) - a*(n - 2)*y(n), y(n))
    assert solution is not None
    for v in (0, 1, Rational(-1, 2)):
        at = solution.subs(a, number(v))
        assert holds_from_zero(at, [c.subs(a, number(v)) for c in coefficients], ZERO, 1), v


def test_poles_of_rising_factorials_at_the_first_values() -> None:
    a = Symbol('a')
    # the bug: 2 - 2*RisingFactorial(a + 1, n - 1)/factorial(n - 1), with no
    # case a = 0: at n = 0 it is 2 - 2*(1/a)*0 for a != 0, its value 0 at
    # a = 0 (1/0 hidden by 1/factorial(-1) = 0) instead of y(0) = 2
    coefficients: list[Expr] = [n + a, -(2*n + a + 1), n + 1]
    equation = sum((c*y(n + i) for i, c in enumerate(coefficients)), ZERO)
    firsts: list[list[Expr]] = [[Integer(2), ZERO], [ZERO, Integer(2)], [ONE, Integer(3)]]
    for first in firsts:
        solution = rsolve_linear(equation, y(n), {y(0): first[0], y(1): first[1]})
        assert solution is not None
        for v in (0, 1, 2, -1, Rational(1, 2)):
            assert agrees_with_iteration(solution, coefficients, ZERO, first, {a: number(v)}), (first, v)


def test_solutions_with_a_vanishing_parameter_factor() -> None:
    a = Symbol('a')
    # the bug: the homogeneous solution a*(a + 1)*(a + 2)/((n - a)*(n - a -
    # 1)*(n - a - 2)) (normalised to 1 at n = 0) is 0 at a = 0, -1, -2:
    # the general solution was 1/3 there, without its constant, and the
    # solution with y(0) = -3/2 was 1/3 (y(1) = 4 at a = 0)
    coefficients: list[Expr] = [a - n + 2, n - a + 1]
    equation = sum((c*y(n + i) for i, c in enumerate(coefficients)), ZERO) - 1
    solution = rsolve_linear(equation, y(n), {y(0): Rational(-3, 2)})
    assert solution is not None
    for v in (0, -1, -2, Rational(1, 2), Rational(-5, 2)):
        assert agrees_with_iteration(solution, coefficients, ONE, [Rational(-3, 2)], {a: number(v)}), v
    general = rsolve_linear(equation, y(n))
    assert general is not None
    for v in (0, -1, -2, Rational(1, 2)):
        at = general.subs(a, number(v))
        assert holds_from_zero(at, [c.subs(a, number(v)) for c in coefficients], ONE, 1), v


def test_contradicting_initial_values_do_not_use_up_the_cases() -> None:
    a = Symbol('a')
    # the bug: y(0) = 1 contradicts the recurrence at a = 2 and a = -2 (its
    # leading coefficient zero at n = 0), which took seconds to find; the
    # budget of the cases ran out before a = -1, where the generic solution
    # is RisingFactorial(-1, n)*Sum(... k/(a + 1) ...), 0*zoo: it was 0 there
    # from n = 2 on instead of 1/4, 17/60, ...
    coefficients: list[Expr] = [a*(a + n), (n - a + 2)*(n + a + 2)]
    equation = sum((c*y(n + i) for i, c in enumerate(coefficients)), ZERO) - 2**n
    solution = rsolve_linear(equation, y(n), {y(0): 1})
    assert solution is not None
    for v in (-1, 0, Rational(1, 2)):
        assert agrees_with_iteration(solution, coefficients, 2**n, [ONE], {a: number(v)}, count=6), v


def test_similar_hypergeometric_solutions_in_two_classes_are_dependent() -> None:
    # the bug: three hypergeometric (and d'Alembertian) solutions of an
    # equation of order two, the third 5/4 of (1 - n/3)*(n + 1)! from n = 3
    # on: the quotient of their ratios is q(n + 1)/q(n) for a q which is no
    # polynomial, so that they fell into two similarity classes
    coefficients: list[Expr] = [(n - 2)*(n - 1)*(n + 2)*(n + 3), -(n - 1)*(n + 3)*(2*n + 1), (n - 2)*(n + 4)]
    for solve in (rsolve_hypergeometric, rsolve_dalembertian):
        found = solve(coefficients, n)
        assert len(found) == 2, solve
        for h in found:
            assert is_recurrence_solution(coefficients, n, h, start=3, count=8)
        rows = [[to_sympy(_value(h, n, i)) for h in found] for i in (4, 5)]
        assert sympy.Matrix(rows).rank() == 2


def _iterated_values(coefficients: list[tuple[int, int]], least: int, rhs: tuple[int, int],
                     initial: dict[int, Fraction], count: int) -> dict[int, Fraction]:
    """The values y(0), ..., y(count - 1) of ``sum (c0 + c1*n)*y(n + least +
    i) = r0 + r1*n`` for every n >= 0, by direct iteration in Fractions
    from the free values ``initial`` (y(0), ..., y(least + order - 1))."""
    values = dict(initial)
    d = len(coefficients) - 1
    for m in range(count):
        if m + least + d in values:
            continue
        rest = sum((Fraction(c0 + c1*m)*values[m + least + i] for i, (c0, c1) in enumerate(coefficients[:d])),
                   Fraction(0))
        lead = coefficients[d][0] + coefficients[d][1]*m
        values[m + least + d] = (Fraction(rhs[0] + rhs[1]*m) - rest)/lead
    return values


def test_first_values_free_when_the_least_shift_is_above_n() -> None:
    from sympy_extras.solvers.recurr import _is_zero
    # the bug: y(n + 1) = 1 was shifted down to y(n) = 1, which holds for
    # n >= 0 and fixes y(0) = 1, so that y(0) = 5 raised "the initial
    # values are inconsistent with the recurrence"; the equation holds
    # for n >= 0 and says nothing about y(0)
    solution = rsolve_linear(y(n + 1) - 1, y(n), {y(0): 5})
    assert solution is not None
    assert [_value(solution, n, i) for i in range(4)] == [5, 1, 1, 1]
    # without initial values y(0) is a free constant (it was 1)
    solution = rsolve_linear(Eq(y(n + 1), 1), y(n))
    assert solution is not None
    assert _value(solution, n, 0) == Symbol('C0') and _value(solution, n, 3) == 1
    # (n + 3)*y(n + 1) = 0: 1 at n = 0 and 0 after (the bug: inconsistent)
    solution = rsolve_linear((n + 3)*y(n + 1), y(n), {y(0): 1})
    assert solution is not None
    assert [_value(solution, n, i) for i in range(4)] == [1, 0, 0, 0]
    # y(n + 2) = n*y(n + 1): y(0) and y(1) free, 0 from n = 2 on (the
    # bug: y(1) = -y(0), from the shifted equation at n = -1)
    solution = rsolve_linear(y(n + 2) - n*y(n + 1), y(n), {y(0): 2, y(1): 3})
    assert solution is not None
    assert [_value(solution, n, i) for i in range(5)] == [2, 3, 0, 0, 0]
    # random equations whose least shift is 1 or 2, against the iteration
    rng = random.Random(11)
    checked = 0
    for _ in range(12):
        least, d = rng.choice([1, 2]), rng.choice([0, 1])
        coefficients = [(rng.randint(-3, 3), rng.choice([0, 1])) for _ in range(d)] \
            + [(rng.randint(1, 3), rng.choice([0, 1]))]
        rhs = (rng.randint(-2, 2), rng.choice([0, 1]))
        equation = sum(((c0 + c1*n)*y(n + least + i) for i, (c0, c1) in enumerate(coefficients)), ZERO) \
            - (rhs[0] + rhs[1]*n)
        initial = {k: Fraction(rng.randint(-5, 5)) for k in range(least + d)}
        solution = rsolve_linear(equation, y(n), {y(Integer(k)): Rational(v.numerator, v.denominator)
                                                  for k, v in initial.items()})
        assert solution is not None, equation
        values = _iterated_values(coefficients, least, rhs, initial, 8)
        for i in range(8):
            v = values[i]
            assert _is_zero(_value(solution, n, i) - Rational(v.numerator, v.denominator)), (equation, i)
        checked += 1
    assert checked == 12
