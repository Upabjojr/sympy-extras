"""Integration round of 2026-12-30, task PR: the presentation of the
answers on a general curve (:mod:`sympy_extras.integrals.curves`): the
logarithms per class of conjugate residues (Trager's form,
:mod:`sympy_extras.integrals.curves_logarithms`) instead of the mean over
the conjugates of the generator of the field of all the residues, the real
form of the logarithms with complex coefficients of a real integrand, and
the SymPy face without ``CRootOf`` where a sum over the roots or radicals
exist.

Every antiderivative is checked by differentiation at real points of both
signs and at a complex point, and its increase over intervals where the
integrand is real against mpmath's quadrature."""
from __future__ import annotations

import mpmath

from sympy_extras._numeric import reliable_complex
from sympy_extras.core import I, Integer, Rational, Symbol
from sympy_extras.core.expr import Expr
from sympy_extras.core.function import diff
from sympy_extras.functions import cbrt, log, sqrt
from sympy_extras.functions.elementary.exponential import Log
from sympy_extras.functions.elementary.trigonometric import Atan
from sympy_extras.integrals.curves import curve_antiderivative, integrate_on_curve
from sympy_extras.integrals.curves_logarithms import combined_logarithms
from sympy_extras.integrals.definite import _numeric_function
from sympy_extras.integrals.logsums import normal_radicals, rootsum_form
from sympy_extras.integrals.trager import trager_antiderivative
from sympy_extras.polys.polytools import cancel
from sympy_extras.polys.rootoftools import RootSum

x = Symbol('x')

#: points of both signs and a complex one
_POINTS = (Rational(1, 3), Rational(5, 2), Rational(-5, 2), Rational(-1, 3), Rational(1, 2) + I)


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
    assert checked >= 4, F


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


def _real_form(F: Expr) -> bool:
    """No imaginary unit and an arctangent."""
    return not F.has(I) and F.has(Atan)


# ---------------------------------------------------------------- real form


def test_conjugate_logarithms_in_real_form_on_a_curve() -> None:
    # the general curve wrote I*log((x*sqrt(x**2 + 2) + I)/(x**2 + 1))/2
    f = 1/((x**2 + 1)*sqrt(x**2 + 2))
    F = curve_antiderivative(f, x)
    assert F is not None and _real_form(F)
    assert F == trager_antiderivative(f, x)
    _differentiates_back(F, f)
    _matches_quadrature(F, f, [(Rational(0), Rational(3)), (Rational(-3), Rational(-1, 2))])


def test_real_form_of_two_square_roots() -> None:
    # d/dx atan(sqrt(x) + sqrt(x + 1)), which the curve integrated as
    # -I*log((16*I*sqrt(x) + 16)/(7*sqrt(x + 1)))/2
    f = cancel(diff(Atan(sqrt(x) + sqrt(x + 1)), x))
    F = curve_antiderivative(f, x)
    assert F is not None and _real_form(F) and F.count(Atan) == 1
    _differentiates_back(F, f)
    _matches_quadrature(F, f, [(Rational(1, 2), Rational(3))])


def test_real_form_of_a_nested_root() -> None:
    # d/dx atan(sqrt(x + sqrt(x))): a long complex logarithm before
    f = cancel(diff(Atan(sqrt(x + sqrt(x))), x))
    F = curve_antiderivative(f, x)
    assert F is not None and _real_form(F) and F.count(Atan) == 1
    _differentiates_back(F, f)
    _matches_quadrature(F, f, [(Rational(1, 2), Rational(3))])


def test_real_form_of_cube_roots() -> None:
    # two logarithms with the complex cube roots of unity before; now as
    # the index-n code writes it: logarithms and a real arctangent
    f = 1/(x*cbrt(x**3 + 1))
    F = curve_antiderivative(f, x)
    assert F is not None and _real_form(F)
    _differentiates_back(F, f)
    _matches_quadrature(F, f, [(Rational(1, 2), Rational(3)), (Rational(-1, 2), Rational(-1, 10))])
    g = 1/cbrt(x**3 + 1)
    G = curve_antiderivative(g, x)
    assert G is not None and _real_form(G)
    _differentiates_back(G, g)
    _matches_quadrature(G, g, [(Rational(0), Rational(3)), (Rational(-1, 2), Rational(1, 2))])


def test_real_form_over_a_field_of_degree_six() -> None:
    # residues in the field of the roots of t**6 + 1/3888: the explicit form
    # had complex coefficients and powers of the generator, and jumped by an
    # imaginary constant on (-1/2, 1); now real (the argument of its
    # arctangent turns by more than 2*pi on (-1, 2**(1/3)), so that every
    # arctangent jumps there: it does at x = -0.64 and x = 0.2)
    f = 1/((x**3 - 2)*cbrt(x**3 + 1))
    result = integrate_on_curve(f, x)
    assert result.residue_field.degree == 6
    F = result.elementary_part()
    assert _real_form(F) and not F.has(RootSum)
    _differentiates_back(F, f)
    _matches_quadrature(F, f, [(Rational(2), Rational(3)), (Rational(-3, 5), Rational(1, 10))])
    # forced into sums: one class of residues, over a cubic
    with rootsum_form(True):
        summed = result.elementary_part()
    assert isinstance(summed, RootSum) and summed.degree == 3
    _differentiates_back(summed, f)


# ---------------------------------------------------------- per-root form


def test_one_logarithm_per_class_of_conjugate_residues() -> None:
    # Kauers' example 2: the residues generate a field of degree eight
    # without expression; the mean over its conjugates had a logarithm per
    # element of the basis of the residues over the polynomial of degree
    # eight; Trager's form has one, over the quartic of the residues
    f = sqrt(x**2 + 1)/(x**4 + 1)
    result = integrate_on_curve(f, x)
    assert result.residue_field.degree == 8 and len(result.logs) == 2
    F = curve_antiderivative(f, x)
    assert isinstance(F, RootSum) and F.degree == 4 and F.fun.expr.count(Log) == 1
    _differentiates_back(F, f)
    _matches_quadrature(F, f, [(Rational(0), Rational(3)), (Rational(-3), Rational(-1, 2))])
    # its roots are in radicals: the explicit form forced (no answer
    # before), in real form (an arctangent jumps at x = -0.66: the argument
    # of the logarithm turns by more than pi on the real line)
    E = curve_antiderivative(f, x, rootsum=False)
    assert E is not None and not E.has(RootSum) and _real_form(E)
    _differentiates_back(E, f)
    _matches_quadrature(E, f, [(Rational(-1, 2), Rational(3)), (Rational(-3), Rational(-1))])


def test_one_logarithm_over_the_residues_of_two_square_roots() -> None:
    # residues the roots of 4096*t**8 + 384*t**4 + 1, a generator without
    # expression: the mean over the conjugates had four logarithms
    f = 1/((x**2 + 1)*(sqrt(x + 1) + sqrt(x - 1)))
    F = curve_antiderivative(f, x)
    assert isinstance(F, RootSum) and F.degree == 8 and F.fun.expr.count(Log) == 1
    _differentiates_back(F, f)
    _matches_quadrature(F, f, [(Rational(3, 2), Rational(4))])


def test_classes_with_a_rational_residue_and_a_quartic() -> None:
    # sqrt(1 - sqrt(x))/(x**2 - 1): residues of degree eight before, summed
    # in a RootSum whose derivative was too large to write; now an explicit
    # logarithm and a sum over the roots of a quartic
    f = sqrt(1 - sqrt(x))/(x**2 - 1)
    F = trager_antiderivative(f, x)
    assert F is not None
    sums = [s for s in F.atoms(RootSum) if isinstance(s, RootSum)]
    assert len(sums) == 1 and sums[0].degree == 4
    _differentiates_back(F, f)
    _matches_quadrature(F, f, [(Rational(1, 10), Rational(1, 2))])


def test_a_real_quadratic_class() -> None:
    f = sqrt(x**2 + 1)/(x**2 - 2)
    F = curve_antiderivative(f, x)
    assert F is not None and not F.has(I) and not F.has(RootSum)
    assert F.count(Log) == 2
    _differentiates_back(F, f)
    _matches_quadrature(F, f, [(Rational(-1), Rational(1)), (Rational(2), Rational(4))])


# ----------------------------------------------------------------- helpers


def test_normal_radicals() -> None:
    a = Integer(18)**Rational(1, 3)*x
    b = Integer(2)**Rational(1, 3)*Integer(3)**Rational(2, 3)*x
    assert a != b
    assert normal_radicals(a - b) == 0
    assert normal_radicals(Integer(12)**Rational(1, 3)) == Integer(2)**Rational(2, 3)*Integer(3)**Rational(1, 3)
    assert normal_radicals(sqrt(x) + Integer(2)**Rational(1, 3)) == sqrt(x) + Integer(2)**Rational(1, 3)


def test_combined_logarithms() -> None:
    c = sqrt(6)/4
    e = c*log(x + 1) - c*log(x - 1) + log(x)
    assert combined_logarithms(e) == log(x) + c*log((x + 1)/(x - 1))
    # the sign taken out of the coefficient
    assert combined_logarithms(-c*log(x + 1) + c*log(x - 1)) == c*log((x - 1)/(x + 1))
    # nothing to combine
    assert combined_logarithms(c*log(x + 1) + log(x - 1)) == c*log(x + 1) + log(x - 1)


# ------------------------------------------------------------- SymPy face


def test_the_sympy_face_without_crootof() -> None:
    import sympy

    from sympy_extras._numeric_sympy import core_expr
    from sympy_extras.integrals.curves_sympy import curve_antiderivative as face_antiderivative
    from sympy_extras.integrals.curves_sympy import integrate_on_curve as face_integrate
    X = sympy.Symbol('x')
    f = sympy.sqrt(X**2 + 1)/(X**4 + 1)
    # the generator of the field of the residues was written CRootOf(...)
    F = face_antiderivative(f, X)
    assert F is not None and F.has(sympy.RootSum) and not F.has(sympy.CRootOf)
    with rootsum_form(False):
        E = face_antiderivative(f, X)
    assert E is not None and not E.has(sympy.CRootOf) and not E.has(sympy.RootSum)
    for G in (F, E):
        # (checked on the core: SymPy's numerical values of the derivative
        # of a RootSum take a minute)
        _differentiates_back(core_expr(G).xreplace({core_expr(X): x}), sqrt(x**2 + 1)/(x**4 + 1))
    result = face_integrate(f, X)
    assert result.remainder_expr() == 0
