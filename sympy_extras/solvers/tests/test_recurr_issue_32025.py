"""The recurrence items of sympy/sympy#32025 (PR1-PR8, RH1-RH12) which
were wrong here too: every solution is checked by substitution into the
recurrence and against the values computed by iterating it exactly, and
the number of its constants against the dimension of the solution space."""
from __future__ import annotations

import time
from typing import Optional, Sequence

import mpmath
from sympy.testing.pytest import raises

from sympy_extras._testing import untyped
from sympy_extras.core import Float, Function, I, Integer, Rational, Symbol, expand
from sympy_extras.core.add import add
from sympy_extras.core.evalf import numeric_value
from sympy_extras.core.expr import Expr
from sympy_extras.functions import Piecewise, factorial
from sympy_extras.settings import settings
from sympy_extras.simplify.simplify import simplify
from sympy_extras.solvers.recurr import (_value, is_recurrence_solution, rsolve_hypergeometric, rsolve_linear,
                                         rsolve_polynomial)
from sympy_extras.solvers.rsolve import rsolve

n, m = Symbol('n'), Symbol('m')
y, z = Function('y'), Function('z')
C0, C1 = Symbol('C0'), Symbol('C1')


def iterated(coefficients: Sequence[Expr], rhs: Expr, initial: Sequence[Expr], count: int) -> list[Expr]:
    """``y(0), ..., y(count - 1)`` of ``sum coefficients[i]*y(n + i) = rhs``
    by exact iteration from its first values (the leading coefficient
    nonzero at the indices met)."""
    values = list(initial)
    d = len(coefficients) - 1
    while len(values) < count:
        k = Integer(len(values) - d)
        rest = add(*[c.subs(n, k)*values[len(values) - d + i] for i, c in enumerate(coefficients[:d])])
        values.append(expand((rhs.subs(n, k) - rest)/coefficients[d].subs(n, k)))
    return values


def same_values(solution: Optional[Expr], values: Sequence[Expr]) -> bool:
    assert solution is not None
    return all(simplify(expand(_value(solution, n, k) - v)) == 0 for k, v in enumerate(values))


def constants_of(solution: Expr) -> list[Symbol]:
    return sorted([s for s in solution.free_symbols if isinstance(s, Symbol) and s.name[:1] == 'C'
                   and s.name[1:].isdigit()], key=lambda s: s.name)


def branch(solution: Expr) -> Expr:
    """The last (generic) branch of a solution with cases."""
    return solution.args[-1].expr if isinstance(solution, Piecewise) else solution


def test_gaussian_coefficients_are_linear() -> None:
    # sympy/sympy#32025 RH1: y(n + 2) - 2*(1 + I)*y(n + 1) + 2*I*y(n), the
    # double characteristic root 1 + I, gave None: the front end took it
    # for a nonlinear recurrence (Poly over ZZ_I, not ported, raised)
    coefficients: list[Expr] = [2*I, -2*(1 + I), Integer(1)]
    equation = y(n + 2) - 2*(1 + I)*y(n + 1) + 2*I*y(n)
    solution = rsolve(equation, y(n))
    assert solution is not None and constants_of(solution) == [C0, C1]
    for c in (C0, C1):
        assert is_recurrence_solution(coefficients, n, expand(solution).coeff(c))
    # the two are independent: (1 + I)**n and n*(1 + I)**n
    first = [_value(expand(solution).coeff(c), n, k) for c in (C0, C1) for k in (0, 1)]
    assert simplify(expand(first[0]*first[3] - first[1]*first[2])) != 0
    assert same_values(rsolve(equation, y(n), [1, 3]), iterated(coefficients, Integer(0), [Integer(1), Integer(3)], 7))


def test_terms_in_y_which_cancel() -> None:
    # sympy/sympy#32025 RH12: (n + 1)*y(n) - n*y(n) - y(n) raised "the
    # equation is not linear in y(n)": its terms in y cancel
    message = ''
    try:
        rsolve((n + 1)*y(n) - n*y(n) - y(n), y(n))
    except ValueError as error:
        message = str(error)
    assert 'cancel' in message
    raises(ValueError, lambda: rsolve_linear((n + 1)*y(n) - n*y(n) - y(n) - 1, y(n)))


def test_initial_values_of_another_function_or_a_float() -> None:
    # sympy/sympy#32025 RH11: the key 1.9 raised AttributeError, and z(1),
    # a value of another function, was read as y(1)
    raises(ValueError, lambda: untyped(rsolve_linear)(y(n + 1) - 2*y(n), y(n), {1.9: 1}))
    raises(ValueError, lambda: rsolve_linear(y(n + 1) - 2*y(n), y(n), {z(Integer(1)): 1}))
    raises(ValueError, lambda: rsolve_linear(y(n + 1) - 2*y(n), y(n), {y(Rational(3, 2)): 1}))
    raises(ValueError, lambda: untyped(rsolve)(y(n + 1) - 2*y(n), y(n), {Rational(1, 2): 1}))


def test_hypergeometric_right_hand_side_with_a_sum_in_its_denominator() -> None:
    # sympy/sympy#32025 RH10: the expansion of the equation multiplies out
    # the denominator (n + 1)*factorial(n), and the right-hand side
    # n/(n*factorial(n) + factorial(n)) was no hypergeometric term: None
    solution = rsolve(y(n + 1) - y(n) + n/(factorial(n)*(n + 1)), y(n))
    assert solution is not None and constants_of(solution) == [C0]
    assert is_recurrence_solution([-1, 1], n, solution, -n/(factorial(n)*(n + 1)), 0, 8)
    assert same_values(solution.subs(C0, 0), [1/factorial(Integer(k)) for k in range(6)])
    solution = rsolve(y(n + 1) - y(n) - 1/((n + 1)*(n + 2)*factorial(n)), y(n))
    assert solution is not None and constants_of(solution) == [C0]
    assert is_recurrence_solution([-1, 1], n, solution, 1/((n + 1)*(n + 2)*factorial(n)), 0, 8)


def test_floats_are_the_rational_numbers_they_store() -> None:
    # sympy/sympy#32025 PR5: y(n + 1) - y(n) - 0.5 gave None (in SymPy a
    # ValueError); PR4: float coefficients raised "the coefficients must
    # be rational functions of n"
    solution = rsolve(y(n + 1) - y(n) - Float(0.5), y(n))
    assert solution is not None and solution.has(Float) and constants_of(solution) == [C0]
    assert all(abs(float(_value(solution.subs(C0, 2), n, k)) - (2 + 0.5*k)) < 1e-12 for k in range(6))
    solution = rsolve(Float(0.5)*n*y(n + 1) - Float(0.5)*(n + 1)*y(n) - Float(0.5), y(n))
    assert solution is not None and constants_of(solution) == [C0]
    # y(0) = -1 from the equation at n = 0, then y(n + 1) = ((n + 1)*y(n) + 1)/n
    assert all(abs(float(_value(solution.subs(C0, 3), n, k)) - (3*k - 1)) < 1e-12 for k in range(6))
    assert rsolve_polynomial([Float(1.0)*(n + 1), Float(-1.0)*n], n) == [n]
    assert rsolve_polynomial([Float(0.5)*(n + 1), Float(-0.5)*n], n) == [n]
    [h] = rsolve_hypergeometric([Float(1.0)*n, Float(-1.0)*(n + 2)], n)
    # 2/(n*(n + 1)) with floats: h(n + 1)/h(n) = n/(n + 2)
    assert all(abs(float(_value(h, n, k + 1)/_value(h, n, k)) - k/(k + 2)) < 1e-12 for k in range(1, 6))
    assert len(rsolve_hypergeometric([Float(1.0)*n*(n + 1), Float(-2.0)*(n + 1)*(n + 2),
                                      Float(1.0)*(n + 2)*(n + 3)], n)) == 2


def test_polynomial_right_hand_side_at_once() -> None:
    # sympy/sympy#32025 PR1: with a parameter, a polynomial right-hand side
    # got a particular solution term by term, d'Alembertian ones whose
    # harmonic numbers cancel (544 s for the last equation; the solution
    # n**3 + C0*n*(n + 1))
    start = time.perf_counter()
    coefficients: list[Expr] = [(n + m)*(n + 2), -(n + m)*n]
    f = expand((n + m)*((n + 2)*n**3 - n*(n + 1)**3))
    solution = rsolve_linear(coefficients[0]*y(n) + coefficients[1]*y(n + 1) - f, y(n))
    assert solution is not None
    assert expand(branch(solution) - n**3 - C0*n*(n + 1)) == 0
    assert is_recurrence_solution(coefficients, n, branch(solution), f, 1, 6)
    # L(1) and L(n) for the operator of the first item: 1 and n plus the kernel
    coefficients = [(n + 2)*(n + m + 1), -n*(n + m)]
    for g in (Integer(1), n):
        f = expand(coefficients[0]*g + coefficients[1]*g.subs(n, n + 1))
        solution = rsolve_linear(coefficients[0]*y(n) + coefficients[1]*y(n + 1) - f, y(n))
        assert solution is not None
        assert expand(branch(solution) - g - C0*n*(n + 1)*(n + m)) == 0
    assert time.perf_counter() - start < 30*settings.time_scale


def test_the_leading_coefficient_vanishing_at_the_first_indices() -> None:
    # sympy/sympy#32025 PR1: -3*(n + 3)*(n + m)*y(n) + 3*(n + 2)*(n + m)*y(n + 1) = f
    # has the polynomial solution 2*n**3 - 3*n**2 - 1 + C0*(n + 2); at
    # m = 0 (and m = -1) the leading coefficient vanishes at n = 0 (n = 1),
    # a value is free: cases of their own, with two constants
    coefficients: list[Expr] = [-3*(n + 3)*(n + m), 3*(n + 2)*(n + m)]
    f = 12*m*n**3 + 45*m*n**2 - 3*m*n - 3*m + 12*n**4 + 45*n**3 - 3*n**2 - 3*n
    solution = rsolve_linear(coefficients[0]*y(n) + coefficients[1]*y(n + 1) - f, y(n))
    assert isinstance(solution, Piecewise)
    assert expand(branch(solution) - (2*n**3 - 3*n**2 - 1 + C0*(n + 2))) == 0
    for value in (0, -1):
        at = solution.subs(m, value)
        assert len(constants_of(at)) == 2
        assert is_recurrence_solution([c.subs(m, value) for c in coefficients], n, at, f.subs(m, value), 0, 6)


def numeric_values(solution: Expr, count: int) -> list[mpmath.mpc]:
    values: list[mpmath.mpc] = []
    for k in range(count):
        v = numeric_value(_value(solution, n, k), 120)
        assert v is not None
        values.append(v)
    return values


def test_cardano_roots_with_a_polynomial_factor() -> None:
    # sympy/sympy#32025 RH6: the three solutions of y(n + 3) = y(n + 1) + y(n)
    # (powers of Cardano's roots) were right here but took two minutes and
    # more with a factor n + 2 (the zero tests of the residuals at six
    # indices each, and the exact ranks of the merged solutions)
    for factor in (Integer(1), n + 2):
        start = time.perf_counter()
        solution = rsolve(factor*(y(n + 3) - y(n + 1) - y(n)), y(n))
        assert time.perf_counter() - start < 20*settings.time_scale
        assert solution is not None
        constants = constants_of(solution)
        assert len(constants) == 3
        basis = [numeric_values(expand(solution).coeff(c), 9) for c in constants]
        with mpmath.workprec(120):
            for values in basis:
                assert all(abs(values[k + 3] - values[k + 1] - values[k]) < mpmath.mpf(10)**-25 for k in range(6))
            # independent: their Casoratian at n = 0
            assert abs(mpmath.det(mpmath.matrix([values[:3] for values in basis]))) > mpmath.mpf(10)**-10


def test_initial_values_with_cardano_roots() -> None:
    # sympy/sympy#32025 RH9: the constants fitted to y(0), y(1), y(2) =
    # 0, 2, -1 (SymPy: no answer after five minutes; here 145 s)
    start = time.perf_counter()
    solution = rsolve(y(n + 3) - y(n + 1) - y(n), y(n), [0, 2, -1])
    assert time.perf_counter() - start < 45*settings.time_scale
    assert solution is not None and not constants_of(solution)
    expected = iterated([Integer(-1), Integer(-1), Integer(0), Integer(1)], Integer(0),
                        [Integer(0), Integer(2), Integer(-1)], 12)
    with mpmath.workprec(120):
        assert all(abs(v - int(e)) < mpmath.mpf(10)**-25 for v, e in zip(numeric_values(solution, 12), expected))
