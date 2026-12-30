"""Integration round of 2026-12-29, task T4: readable logarithmic parts of
algebraic integrals, sums over the roots of the residue polynomial
(:mod:`sympy_extras.integrals.logsums`), real forms of the conjugate
logarithms, and the derivative of a ``RootSum`` of algebraic functions.

Every antiderivative is checked by differentiation at real points of both
signs and at a complex point, and its increase over intervals against
mpmath's quadrature; the sums over the roots are compared with the
explicit logarithms where those exist."""
from __future__ import annotations

from fractions import Fraction

import mpmath

from sympy_extras._numeric import reliable_complex
from sympy_extras._timeout import attempt
from sympy_extras.core import I, Rational, Symbol
from sympy_extras.core.expr import Expr
from sympy_extras.core.function import Lambda, diff
from sympy_extras.functions import log, sqrt
from sympy_extras.functions.elementary.exponential import Log
from sympy_extras.functions.elementary.trigonometric import Atan
from sympy_extras.integrals.curves import curve_antiderivative, integrate_on_curve
from sympy_extras.integrals.definite import _numeric_function
from sympy_extras.integrals.logsums import expression_sum, rootsum_choice, rootsum_form, written_explicitly
from sympy_extras.integrals.trager import is_nonelementary_algebraic, trager_antiderivative, trager_reduce
from sympy_extras.polys.polytools import cancel
from sympy_extras.polys.rootoftools import RootSum

x = Symbol('x')
t = Symbol('t')

#: points of both signs and a complex one
_POINTS = (Rational(1, 3), Rational(-5, 2), Rational(1, 2) + I)


def _differentiates_back(F: Expr, f: Expr) -> None:
    """``F' == f`` at real points of both signs and at a complex point."""
    derivative = diff(F, x)
    checked = 0
    for point in _POINTS:
        value = reliable_complex(derivative - f, 20, {x: point})
        if value is None:
            continue
        assert abs(value) < 1e-15, (F, point, value)
        checked += 1
    assert checked >= 2, F


def _increase(F: Expr, a: Rational, b: Rational) -> complex:
    value = reliable_complex(F.subs(x, b) - F.subs(x, a), 20)
    assert value is not None, (F, a, b)
    return value


def _quadrature(f: Expr, a: Rational, b: Rational) -> float:
    with mpmath.workdps(20):
        value = mpmath.quad(_numeric_function(f, x), [mpmath.mpf(a.p) / a.q, mpmath.mpf(b.p) / b.q])
        return float(mpmath.re(value))


def _matches_quadrature(F: Expr, f: Expr, intervals: list[tuple[Rational, Rational]]) -> None:
    for a, b in intervals:
        increase = _increase(F, a, b)
        assert abs(increase.imag) < 1e-12, (F, a, b, increase)
        assert abs(increase.real - _quadrature(f, a, b)) < 1e-9, (F, a, b, increase)


def _same_sum(A: Expr, B: Expr) -> bool:
    """Whether ``A`` and ``B`` are the same sum over the roots up to the
    name of their (dummy) variable."""
    if not (isinstance(A, RootSum) and isinstance(B, RootSum)):
        return False
    a, b = A.variable, B.variable
    return bool(A.expr.xreplace({a: t}) == B.expr.xreplace({b: t})
                and A.fun.expr.xreplace({a: t}) == B.fun.expr.xreplace({b: t}))


def test_the_choice_of_the_form() -> None:
    Q = Fraction
    # rational and quadratic residues are written explicitly
    assert written_explicitly([Q(1), Q(-3)], None) and written_explicitly([Q(1), Q(0), Q(2)], None)
    # an even quartic whose roots generate a field of degree four (V4, C4)
    assert written_explicitly([Q(9), Q(0), Q(3), Q(0), Q(1)], None)
    assert written_explicitly([Q(1), Q(0), Q(4), Q(0), Q(2)], None)
    # a cubic, a quartic of group D4: summed over
    assert not written_explicitly([Q(961), Q(0), Q(-279), Q(0), Q(28), Q(0), Q(-1)], None)
    assert not written_explicitly([Q(448), Q(0), Q(-48), Q(0), Q(1)], None)
    # the option forces either form (a linear factor is always explicit)
    assert not written_explicitly([Q(1), Q(0), Q(2)], True) and written_explicitly([Q(1), Q(-3)], True)
    assert written_explicitly([Q(1), Q(0), Q(1), Q(1)], False)
    assert rootsum_choice() is None
    with rootsum_form(True):
        assert rootsum_choice() is True
        with rootsum_form(False):
            assert rootsum_choice() is False
        assert rootsum_choice() is True
    assert rootsum_choice() is None


def test_residues_of_degree_three_or_more_are_summed_over_the_roots() -> None:
    # the residues are the roots of irreducible polynomials of degree 6 and 4
    # (of group D4): the integrals were not found (None after 30 to 60 s: the
    # closed forms of the residues, Cardano's or nested radicals, in number
    # fields of degree up to 24, or no field at all); now a sum over the roots
    # of the residue polynomial, found in a fraction of a second
    # (the intervals avoid the poles and the points where a logarithm of the
    # sum crosses its branch cut, -2.6 and 0.3 for the first, -1 for the
    # fourth: the sum is an antiderivative between them, as the explicit
    # logarithms with complex coefficients are)
    cases = [(1 / ((x**3 + x + 1) * sqrt(x**2 + 1)), [(Rational(1, 2), Rational(3)), (Rational(-2), Rational(-1))]),
             (1 / ((x**3 - 2) * sqrt(x**2 + 1)), [(Rational(2), Rational(4)), (Rational(-3), Rational(-1, 2))]),
             (x / ((x**4 - 2) * sqrt(x**2 + 1)), [(Rational(2), Rational(4)), (Rational(-1), Rational(1))]),
             (sqrt(x**2 + 1) / (x**4 + 1), [(Rational(-1, 2), Rational(3)), (Rational(-3), Rational(-3, 2))]),
             (1 / ((x**2 - 2) * sqrt(x**2 + x + 1)), [(Rational(3), Rational(5)), (Rational(-5), Rational(-3))])]
    for f, intervals in cases:
        F = attempt(lambda: trager_antiderivative(f, x), 60)
        assert F is not None, f
        assert F.has(RootSum) and not F.has(I), F
        _differentiates_back(F, f)
        _matches_quadrature(F, f, intervals)
        assert is_nonelementary_algebraic(f, x) is False


def test_the_sum_over_the_roots_has_the_form_of_trager() -> None:
    F = trager_antiderivative(1 / ((x**3 + x + 1) * sqrt(x**2 + 1)), x)
    assert isinstance(F, RootSum)
    # the residue polynomial, the residue times the logarithm of a function
    # whose coefficients are polynomials in the root with rational coefficients
    z = F.variable
    assert F.expr == 961 * z**6 - 279 * z**4 + 28 * z**2 - 1
    body = F.fun.expr
    logarithms = body.atoms(Log)
    assert len(logarithms) == 1
    argument = logarithms.pop().args[0]
    assert isinstance(argument, Expr) and argument.has(x, sqrt(x**2 + 1), z)
    assert cancel(body / log(argument)) == z / 2


def test_the_sum_and_the_explicit_form_agree() -> None:
    # the residues +-1/sqrt(56*(3 +- sqrt(2))) have closed forms: forced
    # explicit (the old answer, nested radicals) and summed over (the
    # default), the two forms have the same increase on both sides
    f = 1 / ((x**2 - 2) * sqrt(x**2 + x + 1))
    with rootsum_form(False):
        explicit = trager_antiderivative(f, x)
    summed = trager_antiderivative(f, x)
    assert explicit is not None and summed is not None
    assert not explicit.has(RootSum) and summed.has(RootSum)
    for a, b in [(Rational(3), Rational(5)), (Rational(-5), Rational(-3)), (Rational(-1, 2), Rational(1, 2))]:
        assert abs(_increase(explicit, a, b) - _increase(summed, a, b)) < 1e-15
    # the keyword of the public functions
    assert trager_antiderivative(f, x, rootsum=False) == explicit
    found = trager_reduce(f, x, rootsum=True)
    assert found is not None and _same_sum(found[0], summed) and found[1] == 0
    # quadratic residues forced into a sum
    f = 1 / ((x**2 + 1) * sqrt(x**2 + 2))
    with rootsum_form(True):
        F = trager_antiderivative(f, x)
    assert F is not None and F.has(RootSum)
    G = trager_antiderivative(f, x, rootsum=True)
    assert G is not None and _same_sum(G, F)
    _differentiates_back(F, f)


def test_conjugate_logarithms_are_written_in_real_form() -> None:
    # the logarithmic parts with conjugate residues were complex logarithms:
    # -I*log((-I*x + sqrt(x**4 + x**2 + 1))/(x**2 + 1))/2 for the first
    f = (2 * x**2 + 1) / ((x**2 + 1) * sqrt(x**4 + x**2 + 1))
    found = trager_reduce(f, x)
    assert found is not None
    F, h = found
    assert not F.has(I) and F.has(Atan), F
    _differentiates_back(F, f - h)
    for f, intervals in [((x**2 - 1) / ((x**2 + 1) * sqrt(x**4 + 1)), [(Rational(-2), Rational(3))]),
                         (1 / ((x**2 + 1) * sqrt(x**2 + 2)), [(Rational(-2), Rational(3))]),
                         (1 / ((x**2 + x + 1) * sqrt(x**2 + 1)), [(Rational(-2), Rational(3))])]:
        F_ = trager_antiderivative(f, x)
        assert F_ is not None and not F_.has(I), (f, F_)
        _differentiates_back(F_, f)
        _matches_quadrature(F_, f, intervals)


def test_the_derivative_of_a_sum_of_logarithms_of_algebraic_functions() -> None:
    # the derivative of the sum took more than five minutes (the inverse of
    # the denominator modulo the polynomial over EX, with sqrt(x**2 + 1) in
    # the coefficients); now the trace over the polynomials in x and a
    # variable for the root (Bareiss), a fraction of a second
    w = sqrt(x**2 + 1)
    argument = (-2883 * t**5 + 558 * t**3 - 28 * t + x * (-62 * t**3 + 9 * t) + w) / (31 * t**2 + x - 3)
    s = RootSum(961 * t**6 - 279 * t**4 + 28 * t**2 - 1, Lambda(t, t * log(argument) / 2), t)
    d = attempt(lambda: s.diff(x), 20)
    assert d is not None and not d.has(RootSum)
    _differentiates_back(s, d)
    # against the sum over the numerical roots
    with mpmath.workdps(30):
        roots = mpmath.polyroots([961, 0, -279, 0, 28, 0, -1], maxsteps=200, extraprec=100)
        X = mpmath.mpf(1) / 3
        W = mpmath.sqrt(X**2 + 1)
        total = mpmath.mpc(0)
        for r in roots:
            N = -2883 * r**5 + 558 * r**3 - 28 * r + X * (-62 * r**3 + 9 * r) + W
            G = 31 * r**2 + X - 3
            dN = -62 * r**3 + 9 * r + X / W
            total += r / 2 * (dN / N - 1 / G)
        value = reliable_complex(d, 25, {x: Rational(1, 3)})
        assert value is not None and abs(value - complex(total)) < 1e-15


def test_a_field_of_residues_without_generator_expression_on_a_curve() -> None:
    # Kauers' example 2 on the general curve: the residues generate a field
    # of degree eight whose generator is not real and not in radicals; the
    # native integrator gave no answer (None); now the mean of the
    # logarithmic part over the conjugates of the generator, a RootSum
    # (since the integration round of 2026-12-30, task PR, the sum per
    # class of conjugate residues, one logarithm in it, which the forced
    # explicit form writes in radicals: test_round30_PR.py)
    f = sqrt(x**2 + 1) / (x**4 + 1)
    result = integrate_on_curve(f, x)
    assert result.residue_field.degree == 8 and result.summed()
    F = attempt(lambda: curve_antiderivative(f, x), 60)
    assert F is not None and isinstance(F, RootSum) and F.fun.expr.count(Log) >= 1
    _differentiates_back(F, f)
    # (a logarithm of the sum crosses its branch cut near x = -0.3)
    _matches_quadrature(F, f, [(Rational(0), Rational(3)), (Rational(-3), Rational(-1, 2))])


def test_short_radicals_stay_explicit_on_a_curve() -> None:
    # residues in the field of the roots of t**6 + 1/3888 (a binomial):
    # explicit logarithms with cube roots, as before; forced into a sum
    f = 1 / ((x**3 - 2) * (x**3 + 1)**Rational(1, 3))
    result = integrate_on_curve(f, x)
    assert result.residue_field.degree == 6 and not result.summed()
    explicit = result.elementary_part()
    assert not explicit.has(RootSum)
    with rootsum_form(True):
        assert result.summed()
        summed = result.elementary_part()
    assert isinstance(summed, RootSum)
    _differentiates_back(summed, f)
    assert abs(_increase(explicit, Rational(2), Rational(3)) - _increase(summed, Rational(2), Rational(3))) < 1e-12
    # (the explicit form, logarithms with complex coefficients, jumps by an
    # imaginary constant on the other interval; the sum is real there)
    _matches_quadrature(summed, f, [(Rational(2), Rational(3)), (Rational(-1, 2), Rational(1))])


def test_the_remainder_summed_over_the_conjugates() -> None:
    # (the remainder of a sum over the conjugates is its mean over them:
    # here the remainder has rational coefficients, and the mean, by the
    # trace over the field of the residues, is the remainder itself)
    f = 1 / ((x**2 + x + 1) * sqrt(x**3 + 2))
    result = integrate_on_curve(f, x)
    assert result.residue_field.degree == 2 and result.remainder is not None
    h = result.remainder_expr()
    with rootsum_form(True):
        assert result.summed()
        h_summed = result.remainder_expr()
    for point in _POINTS:
        value = reliable_complex(h - h_summed, 20, {x: point})
        assert value is not None and abs(value) < 1e-15


def test_large_sums_over_the_roots_stay_nodes() -> None:
    # Trager's antiderivative of sqrt(1 - sqrt(x))/(x**2 - 1) is a sum over
    # the roots of a polynomial of degree eight with sqrt(x) and
    # sqrt(1 - sqrt(x)) in its function: written in the coefficients, its
    # derivative is a determinant of about two million terms, which ran for
    # hours (the typed trace now refuses it on a bound read before the
    # fractions are put together, and the derivative stays a sum over the
    # roots), and its values at points went through the same evaluation
    # (they are now taken at the numerical roots)
    # (since the integration round of 2026-12-30, task PR, the answer is a
    # sum per class of conjugate residues, over the roots of a quartic,
    # whose derivative is short and written out; the mean over the
    # conjugates of the generator of the field of the residues, the former
    # answer, is built below to keep the case of the large sum)
    x = Symbol('x')
    f = sqrt(1 - sqrt(x))/(x**2 - 1)
    F = attempt(lambda: trager_antiderivative(f, x), 120.0)
    assert isinstance(F, Expr) and F.has(RootSum)
    result = integrate_on_curve(f, x)
    K = result.residue_field
    assert K.degree == 8
    theta = Symbol('theta')
    mean = expression_sum(K.minpoly, theta, result._logarithms(theta)/K.degree)
    for G in (F, mean):
        derivative = attempt(lambda: diff(G, x), 20.0)
        assert isinstance(derivative, Expr)
        assert G is F or derivative.has(RootSum)
        for point in (Rational(3, 10), Rational(-2, 5) + I/7, Rational(5, 2) - I):
            value = attempt(lambda: reliable_complex(derivative - f, 30, {x: point}), 20.0)
            assert isinstance(value, complex) and abs(value) < 1e-20
