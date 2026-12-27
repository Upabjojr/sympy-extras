"""Tests of the q-difference and mixed n / c**n recurrences (task RE):
q-hypergeometric (qHyper) and d'Alembertian solutions, rational solutions
in n and c**n, first order products, the cases of the isolated values.

Every solution is checked by iterating the recurrence exactly at sample
values of the parameters and of the constants (an oracle independent of
the solver), not by its printed form."""
from typing import Optional

from sympy_extras.concrete.qhyper import QPochhammer
from sympy_extras.core import Eq, Function, Integer, Rational, Symbol
from sympy_extras.core.basic import Basic
from sympy_extras.core.expr import Expr, to_expr
from sympy_extras.core.function import AppliedUndef
from sympy_extras.functions import Piecewise
from sympy_extras.polys.polytools import cancel
from sympy_extras.solvers.qrecurr import (q_form, q_integer_zeros, q_polynomial_solutions, rsolve_q_dalembertian,
                                          rsolve_q_hypergeometric, rsolve_q_rational)
from sympy_extras.solvers.recurr import _is_zero, _value, rsolve_linear
from sympy_extras.solvers.rsolve import rsolve

n, c, a, m = Symbol('n'), Symbol('c'), Symbol('a'), Symbol('m')
y = Function('y')

#: sample values of the parameters at which the recurrences are iterated
SAMPLES: list[dict[Basic, Basic]] = [{c: Integer(3)}, {c: Rational(1, 2)}, {c: Rational(-2, 3)}]


def _at(solution: Expr, k: int, constants: dict[Basic, Basic]) -> Expr:
    return cancel(_value(to_expr(solution.subs(constants)), n, k))


def _iterates(equation: Expr, solution: Optional[Expr], points: list[dict[Basic, Basic]], count: int = 8,
              start: int = 0) -> bool:
    """Whether ``solution`` (with constants ``C0, C1, ...``) satisfies the
    recurrence ``equation = 0`` in ``y(n + i)`` at ``n = start, ...,
    start + count - 1`` for each of the parameter ``points``, the
    constants given sample values: every value of the solution is put into
    the equation at each index, exactly."""
    if solution is None:
        return False
    shifts = sorted({to_expr(t.args[0] - n) for t in equation.atoms(AppliedUndef)
                     if isinstance(t, AppliedUndef) and t.func == y(n).func}, key=str)
    offsets = [s.p for s in shifts if isinstance(s, Integer)]
    constants: dict[Basic, Basic] = {Symbol('C%d' % i): Rational(2*i + 3, i + 5) for i in range(4)}
    for point in points:
        at_point = to_expr(solution.subs(point))
        problem = to_expr(equation.subs(point))
        for k in range(start, start + count):
            rule: dict[Basic, Basic] = {y(n + i): _at(at_point, k + i, constants) for i in offsets}
            value = _value(to_expr(to_expr(problem.subs(rule)).subs(n, Integer(k))), n, k)
            if not _is_zero(value):
                return False
    return True


def test_q_factorial() -> None:
    # y(n + 1) = (1 - c**(n + 1))*y(n): q-hypergeometric, no rational solution; was None
    equation = y(n + 1) - (1 - c**(n + 1))*y(n)
    solution = rsolve(equation, y(n))
    assert solution == Symbol('C0')*QPochhammer(c, c, n)
    assert _iterates(equation, solution, SAMPLES)
    assert rsolve(equation, y(n), {y(0): 1}) == QPochhammer(c, c, n)


def test_q_hypergeometric_second_order() -> None:
    # (sigma - c*Q)(sigma - Q)-like operator with the two q-hypergeometric solutions c**(n*(n - 1)/2) and
    # c**(n*(n + 1)/2) (Z = 1 and Z = c in qHyper); was None
    coefficients: list[Expr] = [c**(2*n + 2), -c*(c + 1)*c**n, Integer(1)]
    found = rsolve_q_hypergeometric(coefficients, n)
    assert len(found) == 2
    for h in found:
        assert any(cancel(h/(c**(n*(n - 1)/2)*c**(j*n))) == 1 for j in (0, 1))
    equation = y(n + 2) - c*(c + 1)*c**n*y(n + 1) + c**(2*n + 2)*y(n)
    assert _iterates(equation, rsolve(equation, y(n)), SAMPLES)


def test_q_hypergeometric_with_quadratic_roots() -> None:
    # the q-hypergeometric solutions Z**n*c**(n*(n - 1)/2), Z the roots of c*Z**2 - (c + 1)*Z + c, irrational
    equation = y(n + 2) - (c + 1)*c**n*y(n + 1) + c**(2*n + 1)*y(n)
    assert len(rsolve_q_hypergeometric([c**(2*n + 1), -(c + 1)*c**n, Integer(1)], n)) == 2
    assert _iterates(equation, rsolve(equation, y(n)), [{c: Integer(3)}, {c: Rational(1, 2)}], count=6)


def test_numeric_base_with_complex_q_hypergeometric_solutions() -> None:
    # base 2, Z = (3 +- sqrt(7)*I)/4; the factorisation over I failed silently, so that the ratio
    # Z*2**n was written as a product of 2**i*(3 - sqrt(7)*I) instead of a power of 2
    equation = y(n + 2) - 3*2**n*y(n + 1) + 2**(2*n + 1)*y(n)
    solution = rsolve(equation, y(n))
    assert solution is not None and not solution.has(QPochhammer)
    assert _iterates(equation, solution, [{}], count=6)


def test_q_dalembertian() -> None:
    # y(n + 2) - y(n + 1) = c**n*(y(n + 1) - y(n)): 1 and sum_{k < n} c**(k*(k - 1)/2); was None
    found = rsolve_q_dalembertian([c**n, -(1 + c**n), Integer(1)], n)
    assert len(found) == 2 and found[0] == 1
    equation = y(n + 2) - (1 + c**n)*y(n + 1) + c**n*y(n)
    for h in found:
        assert _iterates(equation, h, SAMPLES)
    assert _iterates(equation, rsolve(equation, y(n)), SAMPLES)


def test_q_hypergeometric_times_polynomial() -> None:
    # one class of q-hypergeometric solutions (double root Z = 1): c**(n*(n - 1)/2)*(C0 + C1*n), the second
    # by the reduction of order; was None
    equation = y(n + 2) - 2*c*c**n*y(n + 1) + c*c**(2*n)*y(n)
    solution = rsolve(equation, y(n))
    assert _iterates(equation, solution, SAMPLES)
    assert solution is not None and solution.has(Symbol('C1'))


def test_inhomogeneous_q_recurrences() -> None:
    # y(n + 1) = (1 - c**(n + 1))*y(n) + 1: the q-factorial times a sum; was None
    equation = y(n + 1) - (1 - c**(n + 1))*y(n) - 1
    assert _iterates(equation, rsolve(equation, y(n)), SAMPLES)
    # a right-hand side c**(n*(n + 1)/2) whose exponent is not linear: was refused (no base read from it)
    equation = y(n + 1) - c**n*y(n) - c**(n*(n + 1)/2)
    solution = rsolve(equation, y(n))
    assert _iterates(equation, solution, SAMPLES)
    # the particular solution n*c**(n*(n - 1)/2), in closed form
    assert solution is not None and not solution.has(Symbol('k'))


def test_q_binomial_recurrence() -> None:
    # the q-binomial coefficient [n, m]_c in n, m a symbol: c**(n + 1 - m) has a symbolic offset in its
    # exponent (refused before); the checks took minutes on the powers c**(j - m)
    equation = (1 - c**(n + 1 - m))*y(n + 1) - (1 - c**(n + 1))*y(n)
    solution = rsolve(equation, y(n))
    assert solution == Symbol('C0')*QPochhammer(c, c, n)/QPochhammer(c**(1 - m), c, n)
    assert _iterates(equation, solution, [{c: Integer(3), m: Rational(1, 3)}, {c: Rational(1, 2), m: Rational(5, 2)}],
                     count=5)


def test_rational_solution_beyond_the_old_exponent_bound() -> None:
    # (sigma - c**n)(sigma - c**30): the solution c**(30*n) = Q**30 was missed (exponents searched up to 24)
    found = q_form([c**30*c**n, -(c**30 + c**n), Integer(1)], 0, n)
    assert found is not None
    solved = q_polynomial_solutions(found, n)
    assert solved is not None
    particular, basis = solved
    assert particular == 0 and len(basis) == 1
    ratios = {cancel(_value(to_expr((basis[0]/c**(30*n)).subs(c, 2)), n, k)) for k in range(1, 4)}
    assert len(ratios) == 1 and 0 not in ratios
    equation = y(n + 2) - (c**30 + c**n)*y(n + 1) + c**30*c**n*y(n)
    assert _iterates(equation, rsolve(equation, y(n)), [{c: Integer(2)}, {c: Rational(-1, 2)}], count=5)


def test_rational_solution_beyond_the_old_dispersion_bound() -> None:
    # 1/prod_{j=0}^{30} (c**(n + j) - 1): q-dispersion 30, beyond the old search bound 24
    coefficients: list[Expr] = [-(c**n - 1), c**(n + 31) - 1]
    found = rsolve_q_rational(coefficients, n)
    assert found is not None and found[0] == 0 and len(found[1]) == 1
    expected: Expr = Integer(1)
    for j in range(31):
        expected = expected/(c**(n + j) - 1)
    # a constant multiple: the same ratio at n = 1, 2, 3 (c = 3)
    ratios = {cancel(_value(to_expr((found[1][0]/expected).subs(c, 3)), n, k)) for k in range(1, 4)}
    assert len(ratios) == 1 and 0 not in ratios


def test_mixed_first_order_with_the_case_c_minus_1() -> None:
    # (n + c**n)*y(n + 1) = y(n): was None. At c = -1 the leading coefficient vanishes at n = 1: y(0) = y(1)
    # = 0 and y(2) is free, a case of its own
    equation = (n + c**n)*y(n + 1) - y(n)
    solution = rsolve(equation, y(n))
    assert isinstance(solution, Piecewise)
    assert any(pair.cond.has(Eq(c, -1)) or pair.cond == Eq(c, -1) for pair in solution.args)
    assert _iterates(equation, solution, SAMPLES + [{c: Integer(-1)}])
    # the value of the case at c = -1: zero at n = 0, 1
    at_minus_one = to_expr(solution.subs(c, -1))
    assert _at(at_minus_one, 0, {}) == 0 and _at(at_minus_one, 1, {}) == 0
    assert _at(at_minus_one, 2, {}) == Symbol('C0')


def test_mixed_rational_solutions() -> None:
    # (n + 1 + c**(n + 1))*y(n + 1) = (n + c**n)*y(n): C0/(n + c**n), the telescoped product; at c = -1, where
    # the coefficients vanish at n = 0 and n = 1, y = C0 at n = 1 and 0 elsewhere
    equation = (n + 1 + c**(n + 1))*y(n + 1) - (n + c**n)*y(n)
    solution = rsolve(equation, y(n))
    assert isinstance(solution, Piecewise)
    assert cancel(solution.args[-1].expr*(n + c**n)) == Symbol('C0')
    assert _iterates(equation, solution, SAMPLES + [{c: Integer(-1)}])
    found = rsolve_q_rational([-(n + c**n), n + 1 + c**(n + 1)], n)
    assert found is not None and found[0] == 0 and len(found[1]) == 1
    assert cancel(found[1][0]*(n + c**n)).free_symbols <= {c}


def test_mixed_inhomogeneous_first_order() -> None:
    # y(n + 1) = (n + c**n)*y(n) + 1: a product and a sum; was None
    equation = y(n + 1) - (n + c**n)*y(n) - 1
    assert _iterates(equation, rsolve(equation, y(n)), SAMPLES)


def test_mixed_second_order_through_a_rational_solution() -> None:
    # (sigma - c**n) o (sigma - r), r = (n + c**n)/(n + 1 + c**(n + 1)): the rational solution 1/(n + c**n)
    # and a d'Alembertian one; was None
    r = (n + c**n)/(n + 1 + c**(n + 1))
    r1 = (n + 1 + c**(n + 1))/(n + 2 + c**(n + 2))
    equation = to_expr(cancel((n + 2 + c**(n + 2))*(y(n + 2) - (r1 + c**n)*y(n + 1) + c**n*r*y(n))))
    solution = rsolve(equation, y(n))
    assert _iterates(equation, solution, [{c: Integer(3)}, {c: Rational(1, 2)}], count=6)


def test_base_minus_one_first_order() -> None:
    # (n + (-1)**n)*y(n + 1) = y(n): the base -1 is no q-difference equation, the product still solves it
    equation = (n + (-1)**n)*y(n + 1) - y(n)
    solution = rsolve(equation, y(n))
    assert _iterates(equation, solution, [{}])
    assert q_integer_zeros(n + (-1)**n, n, 40) == [1]


def test_integer_zeros_of_mixed_coefficients() -> None:
    # the integer zeros for every value of c: n + c**n - 1 at n = 0; none for n + c**n
    assert q_integer_zeros(n + c**n - 1, n, 40) == [0]
    assert q_integer_zeros(n + c**n, n, 40) == []
    assert q_integer_zeros((c**n - c**5)*(n - 7), n, 40) == [5, 7]


def test_q_form_refusals_kept() -> None:
    # coefficients which are no rational functions of n and of the powers of one base: None, no exception
    assert rsolve_linear(y(n + 1) - 2**n*3**(n*n)*y(n), y(n)) is None
