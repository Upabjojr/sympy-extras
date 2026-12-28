"""Summation round, task SE: the recurrences of the definite sums without a
closed form, multiple sums, WZ proofs with parameters and the cases of
the parameters in ``definite_sum``. Every value is compared with the sum
computed term by term."""
from __future__ import annotations

from fractions import Fraction
from typing import Optional

from sympy_extras.core import Eq, Expr, Function, Integer, Rational, Symbol
from sympy_extras.core.function import AppliedUndef
from sympy_extras.core.numbers import ComplexInfinity, NaN
from sympy_extras.functions import Piecewise, binomial, factorial, rf
from sympy_extras.polys.polytools import cancel
from sympy_extras.simplify.simplify import simplify
from sympy_extras.solvers.holonomic_sequences import holonomic_sequence
from sympy_extras.concrete.creative import definite_sum, sum_recurrence
from sympy_extras.concrete.expr_with_limits import Sum
from sympy_extras.concrete.multisums import double_sum, exchanged_limits, piecewise_sum
from sympy_extras.concrete.zeilberger import wz_certificate, wz_prove

n, k = Symbol('n'), Symbol('k')
x, a, b, c = Symbol('x'), Symbol('a'), Symbol('b'), Symbol('c')
S = Function('S')
N = Symbol('N', integer=True, nonnegative=True)
i, j = Symbol('i', integer=True), Symbol('j', integer=True)


def _exact(f: Expr, lower: Expr, upper: Expr, value: int) -> Expr:
    """The sum of ``f`` over ``k`` at ``n = value``, term by term (by
    Karr's convention for a reversed range: minus the terms between the
    limits), an inner sum of a term added up too."""
    lo, hi = lower.subs(n, value), upper.subs(n, value)
    assert isinstance(lo, Integer) and isinstance(hi, Integer)
    total: Expr = Integer(0)
    if hi.p < lo.p - 1:
        for t in range(hi.p + 1, lo.p):
            total = total - f.subs(n, value).subs(k, t).doit()
        return total
    for t in range(lo.p, hi.p + 1):
        total = total + f.subs(n, value).subs(k, t).doit()
    return total


def _shift(term: AppliedUndef) -> int:
    offset = term.args[0] - n
    assert isinstance(offset, Integer), term
    return offset.p


def _check_recurrence(f: Expr, lower: Expr, upper: Expr, last: int = 15) -> tuple[Eq, dict[AppliedUndef, Expr]]:
    """The recurrence of ``sum_recurrence`` holds at n = 0, ..., ``last``
    with the exact sums, and its initial values are those sums."""
    found = sum_recurrence(f, (k, lower, upper))
    assert found is not None, f
    recurrence, initial = found
    exact = [_exact(f, lower, upper, v) for v in range(last + 6)]
    for point, value in initial.items():
        index = point.args[0]
        assert isinstance(index, Integer)
        assert cancel(value - exact[index.p]) == 0, (f, point)
    lhs = recurrence.lhs - recurrence.rhs
    assert isinstance(lhs, Expr)
    for v in range(last + 1):
        at = lhs.subs(n, v)
        rule: dict[Expr, Expr] = {}
        for t in at.atoms(AppliedUndef):
            place = t.args[0]
            assert isinstance(t, AppliedUndef) and isinstance(place, Integer)
            rule[t] = exact[place.p]
        assert cancel(at.xreplace(rule)) == 0, (f, v)
    return recurrence, initial


def _same(recurrence: Eq, expected: Expr) -> bool:
    """Whether the recurrence is ``expected = 0``, up to expansion."""
    difference = recurrence.lhs - recurrence.rhs - expected
    assert isinstance(difference, Expr)
    return difference.expand() == 0


# ---------------------------------------------------------------------
# the recurrences of the sums without a closed form


def test_franel_numbers() -> None:
    f = binomial(n, k)**3
    assert definite_sum(f, (k, 0, n)) is None
    recurrence, initial = _check_recurrence(f, Integer(0), n)
    assert _same(recurrence, (n + 2)**2*S(n + 2) - (7*n**2 + 21*n + 16)*S(n + 1) - 8*(n + 1)**2*S(n))
    assert initial == {S(0): 1, S(1): 2}
    franel = holonomic_sequence(recurrence, S(n), list(initial.values()))
    assert franel.terms(16) == [Fraction(int(_exact(f, Integer(0), n, v))) for v in range(16)]


def test_apery_numbers() -> None:
    f = binomial(n, k)**2*binomial(n + k, k)**2
    recurrence, initial = _check_recurrence(f, Integer(0), n)
    assert _same(recurrence, (n + 2)**3*S(n + 2) - (2*n + 3)*(17*n**2 + 51*n + 39)*S(n + 1) + (n + 1)**3*S(n))
    assert initial == {S(0): 1, S(1): 5}
    apery = holonomic_sequence(recurrence, S(n), list(initial.values()))
    assert [int(t) for t in apery.terms(6)] == [1, 5, 73, 1445, 33001, 819005]


def test_central_delannoy_numbers() -> None:
    f = binomial(n, k)*binomial(n + k, k)
    recurrence, initial = _check_recurrence(f, Integer(0), n)
    assert _same(recurrence, (n + 2)*S(n + 2) - 3*(2*n + 3)*S(n + 1) + (n + 1)*S(n))
    delannoy = holonomic_sequence(recurrence, S(n), list(initial.values()))
    assert [int(t) for t in delannoy.terms(7)] == [1, 3, 13, 63, 321, 1683, 8989]


def test_apery_numbers_of_zeta_2() -> None:
    _check_recurrence(binomial(n, k)**2*binomial(n + k, k), Integer(0), n)


def test_recurrence_with_a_parameter() -> None:
    # the generating polynomials of the Narayana-like squares, no closed form
    f = binomial(n, k)**2*x**k
    recurrence, initial = _check_recurrence(f, Integer(0), n, last=10)
    assert initial == {S(0): 1, S(1): x + 1}
    assert recurrence.free_symbols == {n, x}


def test_recurrence_from_a_later_start() -> None:
    # the sums from 1 to n - 1 (Karr's convention at n = 0: minus the term at k = 0): the recurrence holds from
    # n = 1 on, written with n + 1
    f = binomial(n, k)**3
    recurrence, initial = _check_recurrence(f, Integer(1), n - 1)
    assert initial == {S(0): -1, S(1): 0, S(2): 8}
    assert recurrence.rhs != 0
    assert min(_shift(t) for t in (recurrence.lhs - recurrence.rhs).atoms(AppliedUndef)
               if isinstance(t, AppliedUndef)) == 1


def test_homogeneous_recurrence() -> None:
    f = binomial(2*n, k)
    inhomogeneous = sum_recurrence(f, (k, 0, n))
    assert inhomogeneous is not None and inhomogeneous[0].rhs != 0
    recurrence, initial = _check_recurrence(f, Integer(0), n)
    homogeneous = sum_recurrence(f, (k, 0, n), homogeneous=True)
    assert homogeneous is not None
    recurrence, initial = homogeneous
    assert recurrence.rhs == 0
    sequence = holonomic_sequence(recurrence, S(n), list(initial.values()))
    # (4**n + binomial(2*n, n))/2
    assert sequence.terms(16) == [Fraction(4**v + int(binomial(2*v, v)), 2) for v in range(16)]


def test_recurrence_of_a_double_sum() -> None:
    # the inner sum is binomial(2*k, k) on k >= 0, a Piecewise for an integer k of any sign; the first values and the
    # check add up the inner sums term by term
    f = binomial(n, k)*Sum(binomial(k, j)**2, (j, 0, k))
    recurrence, initial = _check_recurrence(f, Integer(0), n, last=10)
    assert _same(recurrence, (n + 2)*S(n + 2) - 3*(2*n + 3)*S(n + 1) + 5*(n + 1)*S(n))
    assert initial == {S(0): 1, S(1): 3}
    # the inner sums have no closed form: no recurrence
    assert sum_recurrence(binomial(n, k)*Sum(binomial(k, j)**3, (j, 0, k)), (k, 0, n)) is None


def test_recurrence_name_and_symbol() -> None:
    found = sum_recurrence(binomial(N, i)**3, (i, 0, N), name='F')
    assert found is not None
    recurrence, initial = found
    F = Function('F')
    assert initial == {F(0): 1, F(1): 2}
    assert recurrence.lhs.has(F(N + 2))


# ---------------------------------------------------------------------
# multiple sums


def _double(f: Expr, inner: tuple[Symbol, Expr, Expr], outer: tuple[Symbol, Expr, Expr], v: int) -> Expr:
    """The double sum at ``N = v``, term by term."""
    total: Expr = Integer(0)
    o, oa, ob = outer
    s, sa, sb = inner
    lo, hi = oa.subs(N, v), ob.subs(N, v)
    assert isinstance(lo, Integer) and isinstance(hi, Integer)
    for p in range(lo.p, hi.p + 1):
        ilo, ihi = sa.subs({N: v, o: p}), sb.subs({N: v, o: p})
        assert isinstance(ilo, Integer) and isinstance(ihi, Integer)
        for q in range(ilo.p, ihi.p + 1):
            total = total + f.subs({N: v, o: p, s: q})
    return total


def _check_double(f: Expr, inner: tuple[Symbol, Expr, Expr], outer: tuple[Symbol, Expr, Expr],
                  expected: Optional[Expr] = None, nested: bool = True) -> None:
    """The double sum, with two limits and (with ``nested``) as a sum of a
    sum, is ``expected`` and agrees with the terms added up."""
    forms = [Sum(f, inner, outer)] + ([Sum(Sum(f, inner), outer)] if nested else [])
    for value in (form.doit() for form in forms):
        assert not value.has(Sum), value
        if expected is not None:
            assert simplify(value - expected) == 0, value
        for v in range(7):
            assert simplify(value.subs(N, v).doit() - _double(f, inner, outer, v)) == 0, (value, v)


def test_double_sum_of_the_task() -> None:
    # the inner sum is Piecewise((1, Eq(k, 0)), (0, True)): its sum over k was left
    _check_double(binomial(N, i)*binomial(i, j)*(-1)**j, (j, Integer(0), i), (i, Integer(0), N), Integer(1))


def test_double_sum_with_a_condition_on_the_range() -> None:
    # the inner sum holds on k <= n, true on the range of k
    _check_double(binomial(N, i)*binomial(N - i, j), (j, Integer(0), N - i), (i, Integer(0), N), 3**N)
    _check_double(binomial(N, j)*binomial(j, i), (j, i, N), (i, Integer(0), N), 3**N)


def test_double_sum_with_a_point_case() -> None:
    _check_double(binomial(N, j)*binomial(j, i)*(-1)**i*i, (i, Integer(0), j), (j, Integer(0), N),
                  Piecewise((-N, N >= 1), (0, True)))


def test_double_sum_exchanged() -> None:
    # the partial row sums of binomial(n, j) have no closed form, the sum over k first has
    _check_double(binomial(N, j), (j, Integer(0), i), (i, Integer(0), N), (N + 2)*2**(N - 1))


def test_double_sum_symmetric_triangle() -> None:
    # neither order has a closed form inside: half the square and the diagonal
    _check_double(binomial(N, i)*binomial(N, j), (j, Integer(0), i), (i, Integer(0), N),
                  (4**N + binomial(2*N, N))/2)
    _check_double(binomial(N, i)*binomial(N, j), (j, Integer(0), i - 1), (i, Integer(0), N),
                  (4**N - binomial(2*N, N))/2, nested=False)


def test_double_sum_with_a_parameter() -> None:
    _check_double(binomial(N, i)*binomial(i, j)*x**j, (j, Integer(0), i), (i, Integer(0), N), (x + 2)**N)


def test_double_sum_helpers() -> None:
    m = Symbol('m', integer=True)
    assert piecewise_sum(Piecewise((1, Eq(i, 0)), (0, True)), i, 0, N) == 1
    # Karr's convention: the sum from 2 to m <= 0 is minus the terms from m + 1 to 1
    found = piecewise_sum(Piecewise((1, Eq(i, 1)), (0, True)), i, 2, m)
    assert found is not None
    for v in range(-3, 4):
        assert found.subs(m, v) == Sum(Piecewise((1, Eq(i, 1)), (0, True)), (i, 2, v)).doit().subs(m, v)
    assert piecewise_sum(Piecewise((1, i < 3), (0, True)), i, 0, N) is None
    assert exchanged_limits((j, 0, i), (i, 0, N)) == ((i, j, N), (j, 0, N))
    assert exchanged_limits((j, 0, N - i), (i, 0, N)) == ((i, 0, N - j), (j, 0, N))
    # a range which may be reversed: no exchange
    assert exchanged_limits((j, 0, i), (i, 0, m)) is None
    assert exchanged_limits((j, 0, 2*i), (i, 0, N)) is None
    assert double_sum(Sum(binomial(N, i), (i, 0, N))) is None


# ---------------------------------------------------------------------
# WZ proofs with parameters


def test_wz_with_parameters() -> None:
    assert wz_prove(binomial(a, k)*binomial(b, n - k), binomial(a + b, n), n, k) is True
    # the shift quotients in x: the powers of x and x + 1 were not combined by the simplification
    assert wz_prove(binomial(n, k)*x**k, (1 + x)**n, n, k) is True
    # the base case 1/a: the terms which are no numbers were not summed
    assert wz_prove((-1)**k*binomial(n, k)/(k + a), factorial(n)/rf(a, n + 1), n, k) is True
    # Chu-Vandermonde
    assert wz_prove(rf(-n, k)*rf(a, k)/(rf(c, k)*factorial(k)), rf(c - a, n)/rf(c, n), n, k) is True
    R = wz_certificate(binomial(n, k)*x**k, (1 + x)**n, n, k)
    assert R is not None and simplify(R - k/((x + 1)*(k - n - 1))) == 0
    # a certificate, but the values are wrong
    assert wz_prove(binomial(n, k), 2**(n + 1), n, k) is False
    assert wz_prove(binomial(n, k)*x**k, 2*(1 + x)**n, n, k) is False


# ---------------------------------------------------------------------
# the cases of the parameters in definite_sum


def _check_cases(f: Expr, value: Optional[Expr], points: list[dict[Symbol, Expr]]) -> None:
    assert value is not None
    for point in points:
        for v in range(6):
            expected = _exact(f.subs(point), Integer(0), n, v)
            if expected.has(NaN, ComplexInfinity):
                continue
            assert simplify(value.subs(point).subs(n, v).doit() - expected) == 0, (f, point, v)


def test_definite_sum_joint_points() -> None:
    # a/(a + n) was 0 at a = 0, n = 0, where the sum is 1
    f = (-1)**k*binomial(n, k)/binomial(a + k, k)
    _check_cases(f, definite_sum(f, (k, 0, n)), [{a: Integer(0)}, {a: Integer(2)}, {a: Rational(1, 2)}])


def test_definite_sum_zero_powers() -> None:
    # n*x*(x + 1)**(n - 1) was nan at x = -1, n = 0
    f = k*x**k*binomial(n, k)
    _check_cases(f, definite_sum(f, (k, 0, n)), [{x: Integer(-1)}, {x: Integer(0)}, {x: Integer(3)}])


def test_definite_sum_rising_factorials() -> None:
    # (-1)**n*gamma(a)/(factorial(n)*gamma(a - n)) was nan at every negative integer a
    f = (-1)**k*binomial(a, k)
    value = definite_sum(f, (k, 0, n))
    _check_cases(f, value, [{a: Integer(v)} for v in range(-4, 4)])
