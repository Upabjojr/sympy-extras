"""Tests of task RA of the Diophantine and recurrences work: the search of
the hypergeometric solutions by classes of singularities modulo the
integers, the quadratic splitting field over ``QQ``, the Liouvillian
solutions (interlacings of hypergeometric terms) and the d'Alembertian
right-hand sides. Every solution is checked against the recurrence
iterated exactly from its first values, not against the solver's own
check."""
from __future__ import annotations

from typing import Optional

from sympy_extras._timeout import clock
from sympy_extras.concrete.expr_with_limits import Sum
from sympy_extras.core import Expr, Function, I, Integer, Rational, Symbol, sqrt
from sympy_extras.functions.elementary.piecewise import Piecewise
from sympy_extras.functions import RisingFactorial, factorial, harmonic
from sympy_extras.functions.combinatorial.numbers import Harmonic
from sympy_extras.functions.special.gamma_functions import Gamma
from sympy_extras.polys.polytools import cancel, lcm
from sympy_extras.settings import settings
from sympy_extras.simplify.radsimp import fraction
from sympy_extras.solvers.recurr import (_annihilator, _is_zero, _normal, _value, is_recurrence_solution,
    rsolve_dalembertian, rsolve_hypergeometric, rsolve_linear, rsolve_liouvillian)

n = Symbol('n')
a = Symbol('a')
y = Function('y')
k = Symbol('k', integer=True)
j = Symbol('j', integer=True)
ZERO, ONE = Integer(0), Integer(1)
C0, C1, C2 = Symbol('C0'), Symbol('C1'), Symbol('C2')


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
    return [cancel(c*common) for c in out]


def iterated(coefficients: list[Expr], rhs: Expr, first: dict[int, Expr], last: int) -> dict[int, Expr]:
    """The sequence of ``sum coefficients[i] y(n + i) = rhs`` from its
    first values, run exactly (the leading coefficient nonzero there)."""
    d = len(coefficients) - 1
    values = dict(first)
    for m in range(min(first), last - d + 1):
        if m + d in values:
            continue
        rest: Expr = Integer(0)
        for i in range(d):
            rest = rest + _value(coefficients[i], n, m)*values[m + i]
        lead = _value(coefficients[d], n, m)
        assert not _is_zero(lead), (coefficients, m)
        values[m + d] = _normal((_value(rhs, n, m) - rest)/lead)
    return values


def agrees(solution: Expr, values: dict[int, Expr], skip: Optional[set[int]] = None) -> bool:
    for m, v in values.items():
        if skip is not None and m in skip:
            continue
        if not _is_zero(_normal(_value(solution, n, m) - v)):
            return False
    return True


def first_values(solution: Expr, points: range) -> dict[int, Expr]:
    return {m: _normal(_value(solution, n, m)) for m in points}


def test_hypergeometric_search_by_classes_is_fast() -> None:
    # (the bug: Petkovšek's pairs of divisors of the trailing and the
    # leading coefficients, here 2**10 times 2**9 of them before the gcd
    # condition, took minutes; the classes modulo the integers leave a few
    # vectors (g_q) to try)
    r1 = 2*(n + 1)*(n + 2)*(n + 3)*(n + 4)/((n + 5)*(n + 6)*(n + 7)*(n + 8))
    r2 = -(n + 2)*(n + 3)*(n + 9)/(3*(n + 10)*(n + 11))
    r3 = (n + 1)**2*(n + 4)/((n + 12)*(2*n + 1))
    coefficients = compose(r3, compose(r2, compose(r1, [ONE])))
    start = clock()
    solutions = rsolve_hypergeometric(coefficients, n)
    assert clock() - start < 10*settings.time_scale
    assert len(solutions) == 1
    assert is_recurrence_solution(coefficients, n, solutions[0], count=8)
    # the solution of N - r1: 2**n/((n + 1)...(n + 7))**... up to a constant
    assert is_recurrence_solution([-r1, ONE], n, solutions[0], count=6)


def test_hypergeometric_solutions_of_an_operator_of_order_four() -> None:
    r1 = 2*(n + 1)*(n + 3)/((n + 5)*(n + 7))
    r2 = -(n + 2)*(n + 4)/(3*(n + 6))
    r3 = Rational(1, 2)*(n + 1)**2/(n + 9)
    r4 = 5*(n + 3)*(2*n + 1)/(n + 8)
    coefficients = compose(r4, compose(r3, compose(r2, compose(r1, [ONE]))))
    start = clock()
    [solution] = rsolve_hypergeometric(coefficients, n)
    # (62 s with the divisor pairs on a loaded machine, about 1 s now)
    assert clock() - start < 10*settings.time_scale
    # the solution is 2**n/((n + 1)(n + 2)(n + 3)**2 (n + 4)**2 (n + 5)(n + 6)) up to a constant
    expected = 2**n/((n + 1)*(n + 2)*(n + 3)**2*(n + 4)**2*(n + 5)*(n + 6))
    assert _is_zero(_normal(_value(solution/expected, n, 3) - _value(solution/expected, n, 7)))
    assert is_recurrence_solution(coefficients, n, solution, count=8)


def test_hypergeometric_solutions_over_the_quadratic_splitting_field() -> None:
    # (the bug: y(n + 2) - (2 n + 1) y(n + 1) + (n**2 + 1) y(n) = 0, the
    # least common left multiple of N - (n - I) and N - (n + I), had no
    # hypergeometric solution: the divisors of n**2 + 1 over QQ are 1 and
    # n**2 + 1, never n - I)
    coefficients: list[Expr] = [n**2 + 1, -(2*n + 1), ONE]
    solutions = rsolve_hypergeometric(coefficients, n)
    assert set(solutions) == {RisingFactorial(I, n), RisingFactorial(-I, n)}
    general = rsolve_linear(y(n + 2) - (2*n + 1)*y(n + 1) + (n**2 + 1)*y(n), y(n), {y(0): 1, y(1): 3})
    assert general is not None
    assert agrees(general, iterated(coefficients, ZERO, {0: ONE, 1: Integer(3)}, 10))


def test_liouvillian_solutions_interlacings() -> None:
    # (the bug: y(n + 2) = (n + 1) y(n) had no solution: its solutions are
    # 2**(n/2)*gamma(n/2 + 1/2) and (-1)**n times it, Liouvillian but not
    # hypergeometric)
    coefficients: list[Expr] = [-(n + 1), ZERO, ONE]
    assert rsolve_dalembertian(coefficients, n) == []
    solutions = rsolve_liouvillian(coefficients, n)
    assert len(solutions) == 2
    for s in solutions:
        assert is_recurrence_solution(coefficients, n, s, count=8)
    general = rsolve_linear(y(n + 2) - (n + 1)*y(n), y(n))
    assert general is not None and general.has(C0) and general.has(C1)
    solution = rsolve_linear(y(n + 2) - (n + 1)*y(n), y(n), {y(0): 1, y(1): 1})
    assert solution is not None
    # the double factorials: 1, 1, 1, 2, 3, 8, 15, 48, ...
    assert agrees(solution, iterated(coefficients, ZERO, {0: ONE, 1: ONE}, 12))


def test_liouvillian_solutions_with_a_vanishing_trailing_coefficient() -> None:
    # y(n + 2) = n y(n): y(2) = 0 whatever y(0), the even values after it 0
    coefficients: list[Expr] = [-n, ZERO, ONE]
    general = rsolve_linear(y(n + 2) - n*y(n), y(n))
    assert general is not None
    solution = rsolve_linear(y(n + 2) - n*y(n), y(n), {y(0): 5, y(1): 1})
    assert solution is not None
    assert agrees(solution, iterated(coefficients, ZERO, {0: Integer(5), 1: ONE}, 12))
    # the general solution with its constants chosen
    chosen = general.subs({C0: Integer(5), C1: Integer(7)})
    assert agrees(chosen, iterated(coefficients, ZERO, first_values(chosen, range(2)), 12))


def test_liouvillian_solutions_of_order_three() -> None:
    # y(n + 3) = (n + 1)(n + 2) y(n): 9**(n/3)*gamma(n/3 + 1/3)*gamma(n/3 + 2/3)
    # times the cube roots of unity to the n
    coefficients: list[Expr] = [-(n + 1)*(n + 2), ZERO, ZERO, ONE]
    solutions = rsolve_liouvillian(coefficients, n)
    assert len(solutions) == 3
    solution = rsolve_linear(y(n + 3) - (n + 1)*(n + 2)*y(n), y(n), {y(0): 1, y(1): 2, y(2): -1})
    assert solution is not None
    assert agrees(solution, iterated(coefficients, ZERO, {0: ONE, 1: Integer(2), 2: -ONE}, 12))


def test_liouvillian_solutions_up_to_a_gauge_transformation() -> None:
    # y = u(n + 1) + n u(n) with u(n + 2) = (n + 1) u(n): the sections of y
    # are sums of two hypergeometric terms each
    coefficients: list[Expr] = [-n*(n + 1)*(n + 2), n + 2, (n - 1)*(n + 1)]
    solutions = rsolve_liouvillian(coefficients, n)
    assert len(solutions) == 2
    for s in solutions:
        assert is_recurrence_solution(coefficients, n, s, start=2, count=8)
    # y(0) is free (the trailing coefficient is zero at n = 0), y(2) = 2 y(1)
    # and y(3) is free (the leading one is zero at n = 1)
    general = rsolve_linear((n - 1)*(n + 1)*y(n + 2) + (n + 2)*y(n + 1) - n*(n + 1)*(n + 2)*y(n), y(n))
    assert general is not None
    chosen = general.subs({C0: Integer(2), C1: Integer(-1), C2: Integer(3)})
    values = first_values(chosen, range(4))
    assert _is_zero(_normal(values[2] - 2*values[1]))
    assert agrees(chosen, iterated(coefficients, ZERO, {1: values[1], 2: values[2], 3: values[3]}, 12))


def test_sums_over_liouvillian_solutions() -> None:
    # (N**2 - (n + 1))(N - 1): the constants and the sums of the
    # interlacings
    equation = y(n + 3) - y(n + 2) - (n + 1)*y(n + 1) + (n + 1)*y(n)
    coefficients: list[Expr] = [n + 1, -(n + 1), -ONE, ONE]
    solution = rsolve_linear(equation, y(n), {y(0): 1, y(1): 0, y(2): 2})
    assert solution is not None
    assert agrees(solution, iterated(coefficients, ZERO, {0: ONE, 1: ZERO, 2: Integer(2)}, 10))


def test_liouvillian_solutions_with_a_parameter() -> None:
    solution = rsolve_linear(y(n + 2) - a*(n + 1)*y(n), y(n), {y(0): 1, y(1): 2})
    assert solution is not None
    for value in (Integer(2), Integer(-3), Rational(1, 2), ZERO):
        coefficients: list[Expr] = [-value*(n + 1), ZERO, ONE]
        assert agrees(solution.subs(a, value), iterated(coefficients, ZERO, {0: ONE, 1: Integer(2)}, 10))


def test_no_liouvillian_solutions() -> None:
    # irreducible operators of order two without an interlacing: no
    # Liouvillian solution at all (Hendriks and Singer), the central
    # Delannoy numbers among them (a Legendre function of the index)
    assert rsolve_liouvillian([ONE, -(n + 1), ONE], n) == []
    assert rsolve_liouvillian([n + 1, -3*(2*n + 3), n + 2], n) == []
    assert rsolve_linear(n*y(n) - 3*(2*n - 1)*y(n - 1) + (n - 1)*y(n - 2), y(n), {y(0): 1, y(1): 3}) is None


def test_annihilators_of_dalembertian_terms() -> None:
    for term in (harmonic(n), n*harmonic(n), Sum(1/factorial(k), (k, 0, n)), 2**n*harmonic(n + 1),
                 Sum(harmonic(k)/(k + 1), (k, 0, n - 1)), harmonic(n) + 3**n):
        found = _annihilator(term, n)
        assert found is not None, term
        operator, first = found
        # (the bug: the annihilator of n*harmonic(n) was (n + 1)*(N - 1)**2,
        # the denominator of the ratio of n left out)
        for m in range(first, first + 6):
            total: Expr = Integer(0)
            for i, c in enumerate(operator):
                total = total + _value(c, n, m)*_value(term, n, m + i)
            assert _is_zero(_normal(total)), (term, m)
    assert _annihilator(harmonic(n)**2, n) is None
    assert _annihilator(Sum(1/(k + n), (k, 1, n)), n) is None


def test_dalembertian_right_hand_sides() -> None:
    # (the bug: a right-hand side which is no hypergeometric term gave
    # None: harmonic numbers, indefinite sums)
    cases: list[tuple[list[Expr], Expr, dict[int, Expr]]] = [
        ([-ONE, ONE], harmonic(n), {0: ONE}),
        ([-Integer(2), ONE], harmonic(n), {0: ZERO}),
        ([-ONE, ONE], Sum(1/factorial(k), (k, 0, n)), {0: Integer(2)}),
        ([Integer(2), -Integer(3), ONE], n*harmonic(n), {0: ONE, 1: -ONE}),
        ([-(n + 2), n + 1], harmonic(n + 1), {0: ZERO}),
        ([-ONE, ONE], harmonic(n) + 2**n, {0: ZERO}),
        ([-ONE, ONE], Sum(2**k + 1/(k + 1), (k, 0, n - 1)), {0: ONE}),
        ([n + 1, -(2*n + 3), n + 2], harmonic(n, 2), {0: ONE, 1: Integer(2)}),
    ]
    for coefficients, rhs, first in cases:
        equation = sum((c*y(n + i) for i, c in enumerate(coefficients)), Integer(0)) - rhs
        solution = rsolve_linear(equation, y(n), {y(Integer(m)): v for m, v in first.items()})
        assert solution is not None, (coefficients, rhs)
        assert agrees(solution, iterated(coefficients, rhs, first, 9)), (coefficients, rhs, solution)


def test_dalembertian_right_hand_side_with_a_parameter() -> None:
    solution = rsolve_linear(y(n + 1) - a*y(n) - harmonic(n), y(n), {y(0): 1})
    assert solution is not None
    for value in (Integer(2), ONE, ZERO, Integer(-1)):
        coefficients: list[Expr] = [-value, ONE]
        assert agrees(solution.subs(a, value), iterated(coefficients, harmonic(n), {0: ONE}, 9)), value


def test_interlacings_are_exact_at_the_integers() -> None:
    # the sections as quotients of rising factorials from the first index
    # of their class: no gamma(1/2) or gamma(1/3) whose quotients the
    # values would have to cancel
    first, second = rsolve_liouvillian([-(n + 1), ZERO, ONE], n)
    for s in (first, second):
        assert not s.has(Gamma)
    double = [ONE, ONE, ONE, Integer(2), Integer(3), Integer(8), Integer(15), Integer(48)]
    for m in range(8):
        assert _value(first, n, m) == (double[m] if m % 2 == 0 else ZERO)
        assert _value(second, n, m) == (double[m] if m % 2 == 1 else ZERO)
    for s in rsolve_liouvillian([-(n + 1)*(n + 2), ZERO, ZERO, ONE], n):
        assert not s.has(Gamma)
        values = [_value(s, n, m) for m in range(9)]
        assert all(v.is_Rational for v in values)


def test_inner_sums_of_particular_solutions_in_closed_form() -> None:
    # the inner sum of Sum(Sum(1/(j + 1), (j, 0, k - 1)), (k, 0, n - 1)) is
    # harmonic(k)
    solution = rsolve_linear(y(n + 1) - y(n) - harmonic(n), y(n), {y(0): ZERO})
    assert solution is not None
    assert not any(isinstance(s, Sum) and s.function.has(Sum) for s in solution.atoms(Sum))
    assert solution.has(Harmonic)
    assert agrees(solution, iterated([-ONE, ONE], harmonic(n), {0: ZERO}, 9))


def test_algebraic_numbers_with_parameters_or_several_of_them() -> None:
    # (the bug: NotImplementedError, the coefficients in no field which
    # the solver had: an algebraic number with a parameter, two radicals,
    # a radical and I)
    r2, r3 = sqrt(2), sqrt(3)
    solution = rsolve_linear(y(n + 1) - r2*a*y(n), y(n), {y(0): ONE})
    assert solution is not None
    for value in (Integer(3), Rational(-1, 2)):
        assert agrees(solution.subs(a, value), iterated([-r2*value, ONE], ZERO, {0: ONE}, 7))
    coefficients: list[Expr] = [r2*r3, -(r2 + r3), ONE]
    solution = rsolve_linear(y(n + 2) - (r2 + r3)*y(n + 1) + sqrt(6)*y(n), y(n), {y(0): ZERO, y(1): ONE})
    assert solution is not None and not solution.has(Piecewise)
    assert agrees(solution, iterated(coefficients, ZERO, {0: ZERO, 1: ONE}, 8))
    solution = rsolve_linear(y(n + 1) - (I + r2)*(n + 1)*y(n), y(n), {y(0): ONE})
    assert solution is not None
    assert agrees(solution, iterated([-(I + r2)*(n + 1), ONE], ZERO, {0: ONE}, 7))
    # the characteristic roots a and sqrt(2) meet at a = sqrt(2): a case
    solution = rsolve_linear(y(n + 2) - (r2 + a)*y(n + 1) + r2*a*y(n), y(n), {y(0): ZERO, y(1): ONE})
    assert solution is not None
    for root in (r2, ZERO, Integer(2), -r2):
        coefficients = [r2*root, -(r2 + root), ONE]
        assert agrees(solution.subs(a, root), iterated(coefficients, ZERO, {0: ZERO, 1: ONE}, 8)), root
