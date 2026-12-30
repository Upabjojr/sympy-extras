"""Regression tests of the known bugs of batch 35 (KA) in the indefinite
integrals: the powers ``exp(u)**v``, ``P(x)**n**v`` and the logarithms
``log(exp(u))`` whose principal value is not the one the methods take
(the antiderivatives ``4*Ei(3*x**(9/4)/2)/9`` of
``exp(x**(9/4))**(3/2)/x`` and ``sqrt(3)*sqrt(pi)*erfi(sqrt(3)*x)/6`` of
``exp(2*x**2)**(3/2)`` were wrong for a complex ``x``, and for a negative
one in the first case), and the time limit of the integration in error
functions.

Every new antiderivative is checked numerically: its derivative by
central differences at 400 bits (``h = 10**-40``), with the integrand
evaluated by mpmath on its own, at real points of both signs and at
complex points."""
from __future__ import annotations

import random
import time
from fractions import Fraction
from typing import Callable

import mpmath

from sympy_extras._timeout import clock
from sympy_extras.core import I, Integer, Rational, Symbol, pi, sqrt
from sympy_extras.core._precision import working_precision
from sympy_extras.core.evalf import numeric_value
from sympy_extras.core.expr import Expr
from sympy_extras.core.relational import gt
from sympy_extras.functions import Ei, asinh, erf, erfc, erfi, exp, hyper, li, log
from sympy_extras.integrals.indefinite import (branch_nodes, indefinite_integral, is_antiderivative,
                                               verified_antiderivative)
from sympy_extras.integrals.integral import Integral
from sympy_extras.integrals.radicals import euler_substitution_antiderivative
from sympy_extras.integrals.risch.polymatrix import FieldMatrix
from sympy_extras.integrals.risch.tower import RationalFunction

x = Symbol('x')

#: real points of both signs, and complex points in the four quadrants
POINTS = [Rational(3, 2), Rational(-236, 97), Rational(7, 10), Rational(-13, 10),
          Rational(3, 2) + 5*I/4, Rational(-1, 2) + 7*I/5, 1 - 2*I, Rational(-9, 5) - 3*I/2, Rational(2, 7) + 3*I]

_PREC = 400
_STEP = Rational(1, 10**40)


def _mp(point: Expr) -> mpmath.mpc:
    value = numeric_value(point, _PREC)
    assert value is not None
    return value


def _derivative(F: Expr, point: Expr) -> mpmath.mpc:
    """``F'(point)`` by central differences, from the values of ``F``."""
    above = numeric_value(F.xreplace({x: point + _STEP}), _PREC)
    below = numeric_value(F.xreplace({x: point - _STEP}), _PREC)
    assert above is not None and below is not None, (F, point)
    with working_precision(_PREC):
        return (above - below) / (2*_mp(_STEP))


def _check(F: Expr, f: Callable[[mpmath.mpc], mpmath.mpc], points: list[Expr] = POINTS) -> None:
    """``F' == f`` at the ``points``, ``f`` an mpmath function."""
    for point in points:
        found = _derivative(F, point)
        with working_precision(_PREC):
            expected = f(_mp(point))
            assert abs(found - expected) <= abs(expected)*mpmath.mpf(10)**-30, (F, point, found, expected)


def _power(base: mpmath.mpc, exponent: Fraction) -> mpmath.mpc:
    return mpmath.power(base, mpmath.mpf(exponent.numerator)/exponent.denominator)


def test_powers_of_exponentials_off_the_real_line() -> None:
    f = exp(x**Rational(9, 4))**Rational(3, 2)/x
    # the old antiderivative: its derivative is -f at x = -236/97
    assert is_antiderivative(4*Ei(3*x**Rational(9, 4)/2)/9, f, x) is False
    F = indefinite_integral(f, x)
    assert not F.has(Integral)
    assert F == 4*exp(-3*x**Rational(9, 4)/2)*exp(x**Rational(9, 4))**Rational(3, 2)*Ei(3*x**Rational(9, 4)/2)/9
    _check(F, lambda t: _power(mpmath.exp(_power(t, Fraction(9, 4))), Fraction(3, 2))/t)

    g = exp(2*x**2)**Rational(3, 2)
    # the old antiderivative: its derivative is -g at x = 3/2 + 5*I/4
    assert is_antiderivative(sqrt(3)*sqrt(pi)*erfi(sqrt(3)*x)/6, g, x) is False
    G = indefinite_integral(g, x)
    assert G == sqrt(3)*sqrt(pi)*exp(-3*x**2)*exp(2*x**2)**Rational(3, 2)*erfi(sqrt(3)*x)/6
    _check(G, lambda t: _power(mpmath.exp(2*t**2), Fraction(3, 2)))


def test_real_variable_keeps_the_plain_antiderivatives() -> None:
    f = exp(x**Rational(9, 4))**Rational(3, 2)/x
    plain = 4*Ei(3*x**Rational(9, 4)/2)/9
    assert indefinite_integral(f, x, [gt(x, 0)]) == plain
    assert is_antiderivative(plain, f, x, [gt(x, 0)]) is True
    p = Symbol('p', positive=True)
    assert indefinite_integral(f.xreplace({x: p}), p) == plain.xreplace({x: p})
    g = exp(2*x**2)**Rational(3, 2)
    assert indefinite_integral(g, x, [gt(x, 0)]) == sqrt(3)*sqrt(pi)*erfi(sqrt(3)*x)/6
    r = Symbol('r', real=True)
    # (exp(2*r**2)**(3/2) is exp(3*r**2) for a real r)
    assert indefinite_integral(exp(2*r**2)**Rational(3, 2), r) == sqrt(3)*sqrt(pi)*erfi(sqrt(3)*r)/6
    # for x < 0, x**(9/4) is not real: the branch factor stays
    assert indefinite_integral(f.xreplace({x: r}), r).has(exp(r**Rational(9, 4))**Rational(3, 2))


def test_powers_of_polynomial_powers() -> None:
    # sqrt(x**3) is x**(3/2) only where -pi/3 < arg(x) <= pi/3: the old
    # 2*x**(5/2)/5 was wrong for x < 0
    f = sqrt(x**3)
    assert is_antiderivative(2*x**Rational(5, 2)/5, f, x) is False
    F = indefinite_integral(f, x)
    assert F == 2*x*sqrt(x**3)/5
    _check(F, lambda t: mpmath.sqrt(t**3))
    assert indefinite_integral(f, x, [gt(x, 0)]) == 2*x**Rational(5, 2)/5
    # sqrt((x**2 + 1)**3) is (x**2 + 1)**(3/2) for a real x, not off the
    # real line
    g = sqrt((x**2 + 1)**3)
    old = x*(x**2 + 1)**Rational(3, 2)/4 + 3*x*sqrt(x**2 + 1)/8 + 3*log(x + sqrt(x**2 + 1))/8
    assert is_antiderivative(old, g, x) is False
    G = indefinite_integral(g, x)
    assert not G.has(Integral)
    _check(G, lambda t: mpmath.sqrt((t**2 + 1)**3))
    # for a real r, (r**2 + 1)**3 is positive and sqrt((r**2 + 1)**3) is
    # (r**2 + 1)**(3/2)
    r = Symbol('r', real=True)
    assert indefinite_integral(g.xreplace({x: r}), r) == \
        r*(r**2 + 1)**Rational(3, 2)/4 + 3*r*sqrt(r**2 + 1)/8 + 3*asinh(r)/8


def test_even_power_in_the_gamma_form() -> None:
    # the exponential method gives -sqrt(pi)*erfc(sqrt(x**4))/4 for
    # x*exp(-x**4), wrong where re(x**2) < 0 (sqrt(x**4) = -x**2), and the
    # check let it through
    f = x*exp(-x**4)
    assert is_antiderivative(-sqrt(pi)*erfc(sqrt(x**4))/4, f, x) is False
    found = verified_antiderivative(f, x)
    assert found is not None and found[0] == sqrt(pi)*erf(x**2)/4
    _check(found[0], lambda t: t*mpmath.exp(-t**4))


def test_nested_branch_nodes() -> None:
    # rtest_integrate:252: (a**(c*sqrt(z**2)))**v, nodes in a node
    a, c, v = Symbol('a'), Symbol('c'), Symbol('v')
    f = (a**(c*sqrt(x**2)))**v
    assert [n.node for n in branch_nodes(f, x)] == [f, sqrt(x**2)]
    old = x*exp(c*v*sqrt(x**2)*log(a))/(c*v*sqrt(x**2)*log(a))
    assert is_antiderivative(old, f, x) is False
    F = indefinite_integral(f, x)
    assert not F.has(Integral)
    values = {a: Rational(3, 2), c: Integer(4), v: Rational(9, 2)}
    with working_precision(_PREC):
        A, C, V = mpmath.mpf(3)/2, mpmath.mpf(4), mpmath.mpf(9)/2
    _check(F.xreplace(values), lambda t: mpmath.power(mpmath.power(A, C*mpmath.sqrt(t**2)), V))


def test_linear_forms_without_constants() -> None:
    # rtest_integrate:241: exp(c*z**r)**v was unevaluated, the numerical
    # check of the exponential method refused z*hyper((1/r,), (1 + 1/r,),
    # c*v*z**r) for k*exp(c*v*z**r) (a sample at r = -1/4)
    c, r, v = Symbol('c'), Symbol('r'), Symbol('v')
    found = verified_antiderivative(exp(c*x**r)**v, x)
    assert found is not None
    assert found[0] == x*exp(c*x**r)**v*exp(-c*v*x**r)*hyper((1/r,), (1 + 1/r,), c*v*x**r)
    values = {c: Rational(3, 2), r: Rational(5, 2), v: Rational(7, 3)}
    with working_precision(_PREC):
        C, R, V = mpmath.mpf(3)/2, mpmath.mpf(5)/2, mpmath.mpf(7)/3
    _check(found[0].xreplace(values), lambda t: mpmath.power(mpmath.exp(C*mpmath.power(t, R)), V))


def test_nodes_kept_whole_when_the_form_has_no_antiderivative() -> None:
    # fricas_integ:74: the form (x + 1)*exp(x)/(x + log(x) + c) of the
    # logarithm log(x*exp(x)) has no antiderivative; the methods on the
    # integrand itself give li(x*exp(x)), right everywhere
    f = (x + 1)*exp(x)/log(x*exp(x))
    found = verified_antiderivative(f, x)
    assert found is not None and found[0] == li(x*exp(x))
    _check(found[0], lambda t: (t + 1)*mpmath.exp(t)/mpmath.log(t*mpmath.exp(t)))


def test_perfect_square_radicand() -> None:
    # rtestint:19: under b, c > 0 the Euler substitution sqrt(Q) = t -
    # sqrt(c)*x of the square Q = c*(x + b/(2*c))**2 gave an
    # antiderivative which was 0/0 for every x < -b/(2*c)
    b, c = Symbol('b'), Symbol('c')
    f = x**2/(b**2/(4*c) + b*x + c*x**2)**Rational(5, 2)
    facts = [gt(b, 0), gt(c, 0)]
    assert euler_substitution_antiderivative(f, x, facts) is None
    F = indefinite_integral(f, x, facts)
    assert not F.has(Integral)
    values = {b: Rational(1, 8), c: Rational(1, 2)}
    G = F.xreplace(values)
    # (defined on both sides of the double root -1/8)
    assert numeric_value(G.xreplace({x: Integer(-3)}), 53) is not None
    _check(G, lambda t: t**2/mpmath.power(mpmath.mpf(1)/128 + t/8 + t**2/2, mpmath.mpf(5)/2),
           POINTS + [Integer(-3)])


def test_branch_nodes() -> None:
    assert branch_nodes(exp(x), x) == []
    assert branch_nodes(sqrt(x + 1), x) == []
    assert branch_nodes(log(x**2), x) == []
    assert [(n.node, n.principal) for n in branch_nodes(log(exp(x)), x)] == [(log(exp(x)), x)]
    assert branch_nodes(sqrt(exp(x)), x, [gt(x, 0)]) == []
    r = Symbol('r', real=True)
    assert branch_nodes(sqrt(exp(r)), r) == []


def test_error_functions_within_their_time_limit() -> None:
    # the relations of erf(x)*erf(2*x) took 95 s (of processor) in
    # FieldMatrix: the method in error functions overran its limit of
    # 7.5 s, and the answer came from another method after a minute
    start = clock()
    found = verified_antiderivative(erf(x)*erf(2*x), x)
    assert found is not None
    assert found[1] == 'error functions'
    assert found[0] == ((x*erf(x) + exp(-x**2)/sqrt(pi))*erf(2*x) - sqrt(5)*erf(sqrt(5)*x)/(2*sqrt(pi))
                        + exp(-4*x**2)*erf(x)/(2*sqrt(pi)))
    assert clock() - start < 60


def _reference_rref(rows: list[list[Fraction]]) -> tuple[list[list[Fraction]], list[int]]:
    rows = [list(r) for r in rows]
    pivots: list[int] = []
    r = 0
    for c in range(len(rows[0])):
        p = next((i for i in range(r, len(rows)) if rows[i][c]), None)
        if p is None:
            continue
        rows[r], rows[p] = rows[p], rows[r]
        rows[r] = [e/rows[r][c] for e in rows[r]]
        for i in range(len(rows)):
            if i != r and rows[i][c]:
                rows[i] = [a - rows[i][c]*b for a, b in zip(rows[i], rows[r])]
        pivots.append(c)
        r += 1
        if r == len(rows):
            break
    return rows, pivots


def test_field_matrix_sparse_elimination() -> None:
    # the sparse elimination and the back substitution against a dense
    # Gauss-Jordan elimination on fractions
    rng = random.Random(35)
    for _ in range(60):
        m, n = rng.randint(1, 7), rng.randint(1, 8)
        rows = [[Fraction(rng.choice([0, 0, 0, 1, -1, 2, 3, -5])) for _ in range(n)] for _ in range(m)]
        M = FieldMatrix.from_rows([[RationalFunction.from_fraction(e) for e in r] for r in rows], cols=n)
        R, pivots = M.rref()
        expected, expected_pivots = _reference_rref(rows)
        assert pivots == tuple(expected_pivots)
        assert all(R.entry(i, j) == RationalFunction.from_fraction(expected[i][j]) for i in range(m) for j in range(n))
        basis = M.nullspace()
        assert len(basis) == n - len(pivots) == n - M.rank()
        free = [j for j in range(n) if j not in pivots]
        for j, v in zip(free, basis):
            # SymPy's basis: 1 at its free column, 0 at the other ones
            assert all(v.entry(k, 0) == RationalFunction.from_int(1 if k == j else 0) for k in free)
            assert all(e == RationalFunction.from_int(0) for e in (M*v))
    assert FieldMatrix.hstack([FieldMatrix.eye(2), FieldMatrix.column([3, 4])]) == \
        FieldMatrix.eye(2).row_join(FieldMatrix.column([3, 4]))


def test_field_matrix_banded_speed() -> None:
    # a banded matrix with a thousand rows: the dense elimination took
    # minutes (its reduced form is dense)
    n = 1000
    rows = [[0]*(n + 2) for _ in range(n)]
    for i in range(n):
        rows[i][i] = -1
        rows[i][i + 1] = 1
    M = FieldMatrix.from_rows(rows, cols=n + 2)
    start = time.process_time()
    basis = M.nullspace()
    assert len(basis) == 2
    assert all(e == RationalFunction.from_int(0) for v in basis for e in (M*v))
    assert time.process_time() - start < 30
