"""Integration round 30 (2026-12-30), task B1: primitive monomials over an
algebraic base (:mod:`sympy_extras.integrals.risch.algebraic_primitive`).

Every antiderivative is checked by differentiation at real points of both
signs and at complex points (the values by ``reliable_complex``); every
nonelementary verdict names the theorem it rests on:

- [Trager]: after the Hermite reduction in an integral basis normal at
  infinity, a remainder with a pole at infinity, or a third-kind part which
  is not a combination of the allowed ones, has no elementary integral;
- [Lemma]: differentials with at most simple poles which differ by the
  differential of a function are equal, so the third-kind part of the
  Hermite reduction decides the limited integration problems;
- [Bronstein 5.8]: if f in K[theta] has an elementary integral, theta a
  primitive monomial, then the coefficients satisfy the limited integration
  problems f_i - (i + 1)*b_{i+1}*Dtheta == Db_i + c*Dtheta."""
from __future__ import annotations

import time
from fractions import Fraction
from typing import Sequence

import mpmath
import sympy
from pytest import raises

from sympy_extras._numeric import reliable_complex
from sympy_extras.core import Dummy, I, Integer, Rational, Symbol
from sympy_extras.core.expr import Expr
from sympy_extras.core.function import diff
from sympy_extras.functions import acosh, asin, asinh, log, sqrt
from sympy_extras.integrals.risch.algebraic_primitive import (_coordinates, _independent, _isotypic_components,
                                                              _radical_classes, _RadicalClass, _rewrite_radical,
                                                              _values, _whole_third_kind_part,
                                                              integrate_primitive_over_curve, third_kind_part)
from sympy_extras.integrals.risch.risch import NonElementaryIntegral, risch_integrate, risch_integrate_separate
from sympy_extras.interop import to_sympy

x = Symbol('x')

#: real points of both signs, inside and outside the unit disc, and complex points
POINTS: tuple[Expr, ...] = (Rational(7, 10), Rational(-13, 10), Rational(23, 10), Rational(-37, 10), Rational(3),
                            Rational(3, 10) + Rational(4, 5)*I, Rational(-1, 2) - Rational(6, 5)*I,
                            Rational(11, 10) + Rational(1, 3)*I, Rational(-2, 5) + 3*I)


def _vanishes(e: Expr, points: Sequence[Expr] = POINTS) -> None:
    checked = 0
    for p in points:
        value = reliable_complex(e, 30, {x: p})
        if value is None:
            continue
        assert abs(value) < 1e-15, (e, p, value)
        checked += 1
    assert checked >= 6, e


def _quadrature(F: Expr, f: Expr, segments: Sequence[tuple[complex, complex]]) -> None:
    """``F(b) - F(a)`` against an mpmath quadrature of ``f`` on segments
    where both are analytic."""
    xs = sympy.Symbol('x')
    Fn = sympy.lambdify(xs, to_sympy(F), 'mpmath')
    fn = sympy.lambdify(xs, to_sympy(f), 'mpmath')
    for a, b in segments:
        exact = Fn(mpmath.mpc(b)) - Fn(mpmath.mpc(a))
        numeric = mpmath.quad(fn, [mpmath.mpc(a), mpmath.mpc(b)])
        assert abs(exact - numeric) < 1e-10, (F, f, a, b, exact, numeric)


def _elementary(f: Expr) -> Expr:
    A, rest = risch_integrate_separate(f, x)
    assert rest == 0, (f, A, rest)
    _vanishes(diff(A, x) - f)
    return A


def _nonelementary(f: Expr) -> tuple[Expr, Expr]:
    """The verdict and the elementary part checked: ``f == A' + h``."""
    A, rest = risch_integrate_separate(f, x)
    assert isinstance(rest, NonElementaryIntegral), (f, A, rest)
    _vanishes(diff(A, x) + rest.function - f)
    return A, rest.function


def _separate(f: Expr) -> tuple[Expr, Expr]:
    """``risch_integrate_separate`` with ``f == A' + h`` checked."""
    A, rest = risch_integrate_separate(f, x)
    h: Expr = rest.function if isinstance(rest, NonElementaryIntegral) else Rational(0)
    _vanishes(diff(A, x) + h - f)
    return A, rest


def test_integer_powers_of_a_dependent_radicand() -> None:
    # sqrt(x**2 - 1) depends on the sqrt(x - 1)*sqrt(x + 1) of the
    # derivative of acosh(x) and is rewritten through a locally constant
    # sigma; the square (x**2 - 1)**(-2) of the second term was rewritten
    # too, as if it were (x**2 - 1)**(-2/2): the remainder came out
    # acosh(x)/((x - 1)*(x + 1)) and the derivative of the two parts was off
    # by 0.19 at x = 3
    f = sqrt(x**2 - 1)*acosh(x) + acosh(x)/(x**2 - 1)**2
    A, rest = _separate(f)
    # the coefficient 1/(x**2 - 1)**2 of acosh(x) is not b' + c/sqrt(x**2 -
    # 1): its third-kind part has residues at x = 1 and x = -1 [Lemma,
    # Bronstein 5.8]; the sigma component is elementary
    assert rest == NonElementaryIntegral(acosh(x)/(x**2 - 1)**2, x)
    assert A.has(acosh(x)**2)
    # integer powers in the numerator, and the half-odd powers next to them
    _separate(sqrt(x**2 - 1)*acosh(x) + (x**2 - 1)**2*acosh(x))
    _separate((x**2 - 1)**Rational(3, 2)*acosh(x) + acosh(x)/(x**2 - 1)**3)
    _separate(x*acosh(x)**2/(x**2 - 1)**3 + sqrt(x**2 - 1)*acosh(x))
    # the rewrite itself: the square roots only
    theta = Symbol('theta')
    eta = 1/(sqrt(x - 1)*sqrt(x + 1))
    g, classes = _radical_classes([eta], sqrt(x**2 - 1)*theta + theta/(x**2 - 1)**2, x)
    assert len(classes) == 1
    assert g.has((x**2 - 1)**(-2))
    assert not g.has(sqrt(x**2 - 1))


C3 = Rational(1, 3)


def test_rewrites_keep_integer_powers() -> None:
    # the same mistake in _rewrite_radical (the coordinates): the x**2 of
    # sqrt(x**2 - 1) became y**4 with y == sqrt(x), and the radical
    # sqrt(x**2 - 1) was not recognised any more (a refusal, or the slow
    # field of a primitive element)
    y = Dummy('y')
    assert _rewrite_radical(sqrt(x**2 - 1)*sqrt(x) + x**2, x, y, 2) == sqrt(x**2 - 1)*y + x**2
    assert _rewrite_radical(x**Rational(3, 2) + x**3, x, y, 2) == y**3 + x**3
    # coordinates in the monomial basis of sqrt(x), sqrt(x**2 - 1): the
    # relation 2*v - w == 0 between v and w == 2*v is found
    v = x**Rational(3, 2)/(sqrt(x**2 - 1)*(x**2 + 1))
    rows = _coordinates([v, 2*v, sqrt(x)], x)
    assert len(rows[0]) == 4 and rows[1] == [([2*a for a in n], d) for n, d in rows[0]]


def test_isotypic_components() -> None:
    # sqrt(x)*acosh(x**2) over sqrt(x), sqrt(x**2 - 1), sqrt(x**2 + 1)
    # (degree 8) was refused at once (MAX_DEGREE 4: the integral bases took
    # minutes); the Hermite reduction of each component c*y**K works on the
    # curve of y**K alone (degree 2 here), the Galois group acting on the
    # monomials by characters
    W = sqrt(x)*sqrt(x**2 - 1)*sqrt(x**2 + 1)
    g = diff(W, x) + 1/x
    components = _isotypic_components(g, x)
    assert components is not None and len(components) == 2
    found = third_kind_part(g, x)
    assert found is not None
    _vanishes(diff(found[0] - W, x))
    assert found[1] == 1/x
    # x**(3/2)/sqrt(x**4 - 1): on u**2 == x**3/(x**4 - 1), a pole at
    # infinity after the reduction [Trager]
    assert third_kind_part(x*sqrt(x)/(sqrt(x**2 - 1)*sqrt(x**2 + 1)), x) is None
    # unique: the same parts on the whole curve (degree 4 here, to stay fast)
    h = x/(sqrt(x - 1)*sqrt(x + 2)) + 1/(x*sqrt(x - 1)) + 3*x**2
    by_parts, whole = third_kind_part(h, x), _whole_third_kind_part(h, x)
    assert by_parts is not None and whole is not None
    _vanishes(by_parts[1] - whole[1])
    _vanishes(diff(by_parts[0] - whole[0], x))
    # a component with a pole at infinity after the reduction: none of the
    # sum is elementary [Trager] (the component is a combination of the
    # conjugates of the sum)
    assert third_kind_part(x**2/(sqrt(x - 1)*sqrt(x + 1)*sqrt(x + 2)) + sqrt(x - 1), x) is None
    start = time.time()
    # x*asin(x**2) ... the remainder -4*x**(5/2)/(3*sqrt(x**4 - 1)) is
    # hyperelliptic of the second kind [Trager, Bronstein 5.8]
    A, h1 = _nonelementary(sqrt(x)*acosh(x**2))
    assert A == 2*x**Rational(3, 2)*acosh(x**2)/3
    assert not risch_integrate(sqrt(x)*acosh(x**2), x).has(acosh(x**2)**2)
    # degree 12 (x**(1/3), sqrt(x - 1), sqrt(x + 1)); it ran for minutes
    A, h2 = _nonelementary(x**C3*acosh(x))
    # the remainder is x**(-2/3)*(x**2 - 1)**(-1/2) up to a constant and a
    # locally constant sign: Chebyshev's binomial differential with (m + 1)/n
    # = 1/6, p = -1/2, (m + 1)/n + p = -1/3, none an integer
    _vanishes(h2 + 3/(16*x**Rational(2, 3)*sqrt(x - 1)*sqrt(x + 1)))
    # degree 16 and 32: elementary ones (derivatives) and verdicts
    _elementary(diff(sqrt(x)*sqrt(x + 1)*acosh(x**2), x))
    _elementary(diff(x**C3*sqrt(x + 2)*asin(x), x))
    f = diff(log(x)*sqrt(x)*sqrt(x + 1)*sqrt(x + 2), x) + sqrt(x)/sqrt(x + 2)
    F = _elementary(f)
    _quadrature(F, f, [(0.5, 2.0), (1.0 + 0.5j, 2.0 + 1.0j)])
    # the coefficient sqrt(x)*sqrt(x + 1) of acosh(x**2): its third-kind
    # part has residues at x == 0 and none of the derivative 2*x/sqrt(x**4 -
    # 1), which lives in another isotypic component [Lemma, Bronstein 5.8]
    assert risch_integrate_separate(sqrt(x)*sqrt(x + 1)*acosh(x**2), x) == (
        0, NonElementaryIntegral(sqrt(x)*sqrt(x + 1)*acosh(x**2), x))
    # x**(1/4)*asin(x) (degree 8, 31 s before)
    A, h3 = _nonelementary(x**Rational(1, 4)*asin(x))
    _vanishes(h3 + 4/(25*x**Rational(3, 4)*sqrt(1 - x**2)))
    # a denominator which is not a monomial in the radicals: inverted in
    # the algebra of the radicals
    _nonelementary(asin(x)/(sqrt(x) + sqrt(x + 2)))
    assert time.time() - start < 120


def test_independent_constants() -> None:
    def classes(*pairs: tuple[int, int]) -> list[_RadicalClass]:
        return [_RadicalClass(Dummy('s'), Integer(c), q, Fraction(c)) for q, c in pairs]
    # x**2 - 2, x**3 - 2, x**2 + 1: irreducible; Q(sqrt(2), sqrt(3)) and
    # Q(sqrt(2), I) of degree 4
    assert _independent(classes((2, 2)))
    assert _independent(classes((3, 2)))
    assert _independent(classes((2, -1)))
    assert _independent(classes((2, 2), (2, 3)))
    assert _independent(classes((2, 2), (2, -1)))
    assert _independent(classes((2, 2), (3, 3)))
    # sigma**2 == 1, cbrt(8), sqrt(2) with sqrt(8), sqrt(2)*sqrt(3) with
    # sqrt(6): some values (or all) of the symbols are dependent
    assert not _independent(classes((2, 1)))
    assert not _independent(classes((3, 8)))
    assert not _independent(classes((2, 2), (2, 8)))
    assert not _independent(classes((2, 2), (2, 3), (2, 6)))
    # x**3 + 1: the value -1 is rational
    assert not _independent(classes((3, -1)))


def test_irrational_constants() -> None:
    # cbrt(2*x**2 - 2)*cbrt(x**2 - 1) is 2**(1/3)*(x**2 - 1)**(2/3); the
    # field of the two cube roots has the constant cbrt(2) and was refused
    # (Kummer group order); the component of (x**2 - 1)**(2/3)*log(x) has no
    # solution: (x**2 - 1)**(2/3) is not b' + c/x (Chebyshev: m = 0, n = 2,
    # p = 2/3) [Lemma, Bronstein 5.8]
    f = log(x)*((x**2 - 1)**C3*(2*x**2 - 2)**C3 + 1)
    A, h = _nonelementary(f)
    assert A == x*log(x) - x
    assert h == 2**C3*(x**2 - 1)**Rational(2, 3)*log(x)
    assert integrate_primitive_over_curve(f, x) == (A, NonElementaryIntegral(h, x))
    # (2*x**3 + 6*x**2 + 6*x + 2)**(1/3) == sigma*(x + 1), sigma**3 == 2
    F = _elementary((2*x**3 + 6*x**2 + 6*x + 2)**C3*log(x))
    assert F.has(log(x))
    # cbrt(2*x**2 - 2) next to x*cbrt(x**2 - 1): the first a component of
    # cbrt(2), nonelementary as above; the second elementary
    A, h = _nonelementary(log(x)*(2*x**2 - 2)**C3 + x*log(x)*(x**2 - 1)**C3)
    _vanishes(h - 2**C3*(x**2 - 1)**C3*log(x))
    # explicit constants: sqrt(2), I, 2**(1/3) in sums
    F = _elementary(sqrt(2)*log(x)*sqrt(x + 1) + log(x)/sqrt(x + 1))
    _quadrature(F, sqrt(2)*log(x)*sqrt(x + 1) + log(x)/sqrt(x + 1), [(0.5, 3.0), (1.0 + 1.0j, 2.0 - 0.5j)])
    _elementary(diff(2**C3*x*log(x)*(x**2 - 1)**(2*C3) + sqrt(3)*log(x)*sqrt(x + 1), x))
    # two components with remainders, the constants independent: each
    # component is nonelementary (log(x)/sqrt(x**3 + 1) and
    # x*log(x)/sqrt(x**3 + 1): first and second kind differentials, not
    # b' + c/x [Lemma, Bronstein 5.8]), and so is the sum (the traces from
    # K(sqrt(2)) to K isolate the components; Liouville's theorem)
    Y = sqrt(x**3 + 1)
    for f in [sqrt(2)*log(x)/Y + x*log(x)/Y, I*log(x)/Y + x*log(x)/Y, (sqrt(2) + sqrt(3))*log(x)/Y,
              (1 + 2**C3 + 4**C3*x)*log(x)/Y]:
        assert _nonelementary(f)[0] == 0, f
    # sqrt(2*x**2 - 2) == sigma*sqrt(x - 1)*sqrt(x + 1), sigma == +-sqrt(2):
    # independent of the rationals, so acosh(x)/x (dilogarithm: 1/x is not
    # b' + c/sqrt(x**2 - 1)) and the sigma component are nonelementary apart
    f = sqrt(2*x**2 - 2)*acosh(x)/x + acosh(x)/x
    assert risch_integrate_separate(f, x) == (0, NonElementaryIntegral(f, x))


def test_regions_of_rational_values() -> None:
    # sigma == sqrt(x**2 - 1)/(sqrt(x - 1)*sqrt(x + 1)) is 1 or -1: the
    # integrand is 3*h or h with h == sqrt(x - 1)*sqrt(x + 1)*acosh(x)/x,
    # nonelementary on both sides (its coefficient of acosh(x) is not b' +
    # c/sqrt(x**2 - 1) [Lemma, Bronstein 5.8]); it was refused
    f = (sqrt(x**2 - 1) + 2*sqrt(x - 1)*sqrt(x + 1))*acosh(x)/x
    assert risch_integrate_separate(f, x) == (0, NonElementaryIntegral(f, x))
    # with sqrt(2*x**2 - 2) too: (2 + tau)*h or tau*h, tau == +-sqrt(2)
    # independent
    f = (sqrt(x - 1)*sqrt(x + 1) + sqrt(x**2 - 1) + sqrt(2*x**2 - 2))*acosh(x)/x
    assert risch_integrate_separate(f, x) == (0, NonElementaryIntegral(f, x))
    # (1 + sigma)*h is zero where sigma == -1 (x < -1): no verdict for the
    # whole plane, as before
    f = (sqrt(x**2 - 1) + sqrt(x - 1)*sqrt(x + 1))*acosh(x)/x
    assert integrate_primitive_over_curve(f, x) is None
    raises(NotImplementedError, lambda: risch_integrate(f, x))


def test_constants_in_the_parts_and_dependent_derivatives() -> None:
    # the curve algorithm writes the third-kind part of (2*x**2 -
    # 2)**(1/3)/(x + 1) with 2**(1/3)*(x**2 - 1)**(-2/3): the coordinates
    # take the constant as a generator (it made the linear algebra refuse);
    # that coefficient of log(x) is not b' + c/x [Lemma, Bronstein 5.8]
    f = (2*x**2 - 2)**C3*log(x)/(x + 1)
    assert risch_integrate_separate(f, x) == (0, NonElementaryIntegral(f, x))
    f = sqrt(1 - x**2)*log(x) + (2*x**2 - 2)**C3*log(x + 1)/(x + 1)
    assert _nonelementary(f)[0] == 0
    assert _elementary(diff((2*x**2 - 2)**C3*log(x)*x, x)) == 2**C3*x*(x**2 - 1)**C3*log(x)
    # derivatives with dependent radicals (sqrt(1 - x**2) and sqrt(x**2 - 1),
    # sqrt(x - 1)*sqrt(x + 1) and sqrt(x**2 - 1)): refused before their curves
    # (it took a minute) in round 30; decided since round 32 (task RTL) by
    # the functions divided by the locally constant symbols, see
    # test_round32_RTL.py
    for f in [sqrt(x)*acosh(x**2)*asin(x), sqrt(x + 1)*(2*x**2 - 2)**C3*acosh(x**2) + 3*acosh(x)]:
        start = time.time()
        found = integrate_primitive_over_curve(f, x)
        assert found is not None and isinstance(found[1], NonElementaryIntegral)
        assert time.time() - start < 20


def test_radicals_dependent_in_part() -> None:
    # sqrt(1 - x**2) and cbrt(1 - x**2) make the radical (1 - x**2)**(1/6),
    # whose class has order 3 over those of sqrt(x - 1) and sqrt(x + 1):
    # (1 - x**2)**(1/6) == (1 - x**2)**(2/3)/sqrt(1 - x**2), the cube root
    # independent (it was refused)
    F = (1 - x**2)**C3 + sqrt(1 - x**2)*acosh(x)/x
    A = _elementary(diff(F, x))
    _vanishes(diff(A - F, x))
    # the square root sigma*sqrt(x - 1)*sqrt(x + 1) times acosh(x) is
    # elementary, the cube root times acosh(x) is not: its coefficient
    # (1 - x**2)**(1/3) is not b' + c*eta (Lemma, Bronstein 5.8)
    f = (1 - x**2)**C3*acosh(x) + sqrt(1 - x**2)*acosh(x)
    assert _nonelementary(f)[1] == (1 - x**2)**C3*acosh(x)
    # (x**2 - 1)**(1/4) next to sqrt(x - 1)*sqrt(x + 1): order 2 of index 4, a
    # nested radical over their field: still refused
    f = diff((x**2 - 1)**Rational(1, 4)*acosh(x), x) + sqrt(x**2 - 1)*acosh(x)
    assert integrate_primitive_over_curve(f, x) is None


def test_regions_of_roots_of_unity() -> None:
    # cbrt((x - 1)**3) == sigma*(x - 1), sigma**3 == 1: sigma is 1 for x > 1
    # and a cube root of unity elsewhere; with remainders in two components
    # the integrand is specialised to each of 1, (-1 +- sqrt(3)*I)/2 and its
    # parts over Q(sqrt(3), I) integrated again (it was refused)
    f = sqrt(x - 1)*sqrt(x + 1)*log(x) + ((x - 1)**3)**C3*acosh(x)/(x + 1)
    assert risch_integrate_separate(f, x) is not None
    assert integrate_primitive_over_curve(f, x) == (0, NonElementaryIntegral(f, x))
    # sigma**3 == -1 next to 2**(1/3)
    f = (1 - x**2)**C3*log(x) + 2**C3*(x**2 - 1)**Rational(2, 3)*asin(x)
    assert integrate_primitive_over_curve(f, x) == (0, NonElementaryIntegral(f, x))
    # an elementary component next to a nonelementary one: no region needed
    F = ((x - 1)**3)**C3*log(x)*x
    _vanishes(diff(_elementary(diff(F, x) + log(x)/x) - F - log(x)**2/2, x))
    # the values: the roots of s**q == +-r**q in Q(sqrt(2), sqrt(3), I)
    assert _values(_RadicalClass(Dummy('s'), x, 3, Fraction(-8, 27))) == [
        {(0, 0, 0): Fraction(1, 3), (0, 1, 1): Fraction(1, 3)}, {(0, 0, 0): Fraction(-2, 3)},
        {(0, 0, 0): Fraction(1, 3), (0, 1, 1): Fraction(-1, 3)}]
    assert _values(_RadicalClass(Dummy('s'), x, 4, Fraction(-1))) is None
    assert _values(_RadicalClass(Dummy('s'), x, 2, Fraction(2))) is None


def test_constants_and_components_of_the_algebraic_parts() -> None:
    # the third-kind part of a sum over sqrt(2), sqrt(3) is that of each
    # part (the curve of all the radicals of degree 24 took minutes)
    W = sqrt(x)*sqrt(x**2 + 1)
    found = third_kind_part(sqrt(2)*diff(W, x) + sqrt(3)/x, x)
    assert found is not None
    _vanishes(diff(found[0] - sqrt(2)*W, x))
    assert found[1] == sqrt(3)/x
    # one part without an elementary integral: none for the sum (the
    # monomials 1, sqrt(2) are independent; Trager's criterion at infinity
    # for x**2/sqrt(1 - x**4))
    assert third_kind_part(sqrt(2)*x**2/sqrt(1 - x**4) + 1/x, x) is None
    # the last step, an algebraic integrand over (1 - x**2)**(1/3),
    # sqrt(x**2 + 1), sqrt(1 - x**2) and sqrt(2*x + 2) (degree 24), by parts
    # over sqrt(2) and isotypic components on their cyclic curves (more than
    # two minutes, now a few seconds)
    f = x*(1 - x**2)**C3*asinh(x) + sqrt(2*x + 2)*asin(x)
    start = time.time()
    A, h = _nonelementary(f)
    assert time.time() - start < 60
    assert not h.has(asin(x)) and not h.has(asinh(x))
    assert h.has((1 - x**2)**C3) and h.has(sqrt(x**2 + 1))
