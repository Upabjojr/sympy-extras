"""Tests of the integration round of 2026-12-31, task PL: polylogarithms of
weight 3 and more (:mod:`sympy_extras.integrals.risch.higher_polylogarithms`,
new module, and :func:`~sympy_extras.integrals.risch.polylogarithms.polylog_integrate`)
and the logarithmic integrals with parameters
(:mod:`sympy_extras.integrals.risch.logarithmic_integrals`).

Before this round ``log(x)*log(1 - x)/x``, ``atan(x)*log(x)/x``,
``log(x)**2*log(1 - x)/x`` and ``polylog(2, x)/(1 - x)`` had no
antiderivative (the indefinite integrator spent 60 to 120 s on each and left
it unevaluated): the dilogarithm decision proves that they need the weight
3, and nothing went on.

Every antiderivative is checked here independently of the core: SymPy's
``lambdify`` of the answer is differentiated by mpmath at complex points of
both half planes and at the real points where the integrand is real, and
its increment on a short segment is compared with mpmath's quadrature of
the integrand.  No verdict "not expressible" is given beyond the weight 2:
the tests of the cases not found check that nothing is claimed.
"""
from __future__ import annotations

from typing import Callable, Mapping, Optional

import mpmath
import sympy

from sympy_extras._numeric_sympy import sympy_expr
from sympy_extras.core import I, Integer, Rational, Symbol
from sympy_extras.core._precision import working_digits
from sympy_extras.core.expr import Expr
from sympy_extras.core.relational import Ne
from sympy_extras.functions import atan, atanh, exp, log, sin
from sympy_extras.functions.elementary.piecewise import Piecewise
from sympy_extras.functions.special.error_functions import CiNode, Ei, SiNode, li
from sympy_extras.functions.special.zeta_functions import PolyLog, polylog
from sympy_extras.integrals.risch.higher_polylogarithms import (higher_polylog_antiderivative,
                                                                higher_polylog_integrate, real_forms)
from sympy_extras.integrals.risch.logarithmic_integrals import li_integrate
from sympy_extras.integrals.risch.polylogarithms import dilog_integrate, polylog_antiderivative, polylog_integrate

x = Symbol('x')
a = Symbol('a')

#: complex points of both half planes, then real points of both signs
COMPLEX: list[complex] = [0.4 + 0.9j, -0.7 - 0.45j, 1.3 - 0.6j]
REAL: list[float] = [0.35, 0.8, 2.7, -0.6, -3.4]


def numerical(e: Expr, values: Optional[Mapping[Symbol, Expr]] = None) -> Callable[[mpmath.mpc], mpmath.mpc]:
    """``e`` as a function of ``x`` evaluated by mpmath (through SymPy)."""
    replaced = e if values is None else e.xreplace(dict(values))
    function: Callable[[mpmath.mpc], mpmath.mpc] = sympy.lambdify(sympy.Symbol('x'), sympy_expr(replaced), 'mpmath')
    return function


def check(F: Expr, f: Expr, values: Optional[Mapping[Symbol, Expr]] = None, real: int = 1) -> None:
    """``F' == f`` by mpmath, independently of the core: at the complex
    points, and at the real points where ``f`` is real; ``F(b) - F(a)``
    against the quadrature of ``f`` on a short segment around each."""
    Fn, fn = numerical(F, values), numerical(f, values)
    checked = {'complex': 0, 'real': 0}
    with working_digits(30):
        for point in COMPLEX + REAL:
            z = mpmath.mpc(point)
            try:
                value = fn(z)
            except (ZeroDivisionError, ValueError):
                continue
            kind = 'complex' if isinstance(point, complex) else 'real'
            if kind == 'real' and abs(mpmath.im(value)) > mpmath.mpf(10)**-20:
                continue
            derivative = mpmath.diff(Fn, z)
            assert abs(derivative - value) < mpmath.mpf(10)**-15 * (1 + abs(value)), (F, f, point)
            left, right = z - mpmath.mpf(1) / 20, z + mpmath.mpf(1) / 20
            assert abs(Fn(right) - Fn(left) - mpmath.quad(fn, [left, right])) < mpmath.mpf(10)**-15, (F, f, point)
            checked[kind] += 1
    assert checked['complex'] >= 3 and checked['real'] >= real, (F, f, checked)


def found(f: Expr, weight: int) -> Expr:
    """The antiderivative of ``f`` by :func:`polylog_integrate`, which must
    be found with ``weight``; checked."""
    decision = polylog_integrate(f, x)
    assert decision.antiderivative is not None, decision
    assert decision.weight == weight, decision
    check(decision.antiderivative, f)
    return decision.antiderivative


def orders(F: Expr) -> set[int]:
    """The orders of the polylogarithms of ``F``."""
    return {int(n.args[0]) for n in F.atoms(PolyLog) if isinstance(n.args[0], Integer)}


# ---------------------------------------------------------------------
# weight 3 and more

def test_trilogarithm_of_the_task() -> None:
    """``log(x)*log(1 - x)/x``: no antiderivative with dilogarithms
    (Baddoura's theorem, the existing proof), and ``polylog(3, x) -
    log(x)*polylog(2, x)``; before: unevaluated after 121 s."""
    assert dilog_integrate(log(x)*log(1 - x)/x, x).expressible is False
    decision = polylog_integrate(log(x)*log(1 - x)/x, x)
    assert decision.dilogarithmic is False and decision.weight == 3
    assert decision.antiderivative == polylog(3, x) - log(x)*polylog(2, x)
    check(decision.antiderivative, log(x)*log(1 - x)/x)


def test_weight_three_products_of_logarithms() -> None:
    assert found(log(x)*log(1 + x)/x, 3) == polylog(3, -x) - log(x)*polylog(2, -x)
    found(log(x)*log(1 - x)/(1 - x), 3)
    found(log(x)*log(2 - x)/x, 3)
    found(log(x)*log(1 - x)/(x*(1 - x)), 3)
    found(log(x)**2/(x**2 - 1), 3)


def test_weight_three_three_letters() -> None:
    """Three finite letters: arguments which are cross-ratios such as
    ``2*x/(x - 1)`` or ``(1 - x)/(x + 1)``."""
    found(log(x)*log(1 - x)/(x + 1), 3)
    found(log(1 - x)*log(1 + x)/x, 3)
    found(log(x)*log(1 - x)/(x - 2), 3)


def test_inverse_tangent_times_logarithm() -> None:
    """``atan(x)*log(x)/x``: the inverse tangent as logarithms of ``1 -+
    I*x``, the polylogarithms of ``+-I*x`` (no real form with classical
    polylogarithms of real arguments: ``Im(polylog(3, I*x))`` is the inverse
    tangent integral)."""
    F = found(atan(x)*log(x)/x, 3)
    assert orders(F) == {2, 3}
    found(atan(x)**2/x, 3)


def test_quadratic_letters() -> None:
    """The arguments of the logarithms of the integrand as arguments of the
    polylogarithms: ``polylog(3, x**2 + 1)`` for ``log(x**2 + 1)**2/x``."""
    assert found(log(x)*log(x**2 + 1)/x, 3) == polylog(3, -x**2)/4 - log(x)*polylog(2, -x**2)/2
    F = found(log(x**2 + 1)**2/x, 3)
    assert polylog(3, x**2 + 1) in F.atoms(PolyLog)


def test_weight_four() -> None:
    assert found(log(x)**2*log(1 - x)/x, 4) == \
        -log(x)**2*polylog(2, x) + 2*log(x)*polylog(3, x) - 2*polylog(4, x)
    found(log(x)**2*log(1 + x)/x, 4)
    found(log(1 - x)**3/x, 4)
    found(log(x)*log(1 - x)**2/x, 4)


def test_polylogarithms_in_the_integrand() -> None:
    """``polylog(2, x)/(1 - x)`` was outside the dilogarithm decision and
    left unevaluated."""
    assert dilog_integrate(polylog(2, x)/(1 - x), x).expressible is None
    found(polylog(2, x)/(1 - x), 3)
    assert found(polylog(2, x)/x, 3) == polylog(3, x)
    assert found(polylog(2, -x)/x, 3) == polylog(3, -x)
    assert found(polylog(2, x**2)/x, 3) == polylog(3, x**2)/2
    assert found(log(1 - x)*polylog(2, x)/x, 4) == -polylog(2, x)**2/2
    found(polylog(3, x)/(1 - x), 4)


def test_rational_coefficients() -> None:
    """Higher poles and polynomials: Hermite's reduction by weight leaves
    an elementary part with rational coefficients."""
    found(log(x)*log(1 - x)/x**2, 2)
    found(log(x)*log(1 - x)/(x + 1)**2, 2)
    found(log(x)**2*log(1 - x)/(x - 2)**2 + log(x)*log(1 - x)/x, 3)


def test_parameters() -> None:
    """A parameter in a logarithm: the answer holds for every ``a`` where
    the integrand is defined."""
    F = higher_polylog_antiderivative(log(a*x)*log(1 - x)/x, x)
    assert F == polylog(3, x) - log(a*x)*polylog(2, x)
    for value in (Rational(3, 2), Rational(-2, 3)):
        check(F, log(a*x)*log(1 - x)/x, {a: value})
    check(F, log(a*x)*log(1 - x)/x, {a: 1 + 2*I}, real=0)


def test_exact_on_the_whole_plane() -> None:
    """The answers use no identity between values of logarithms: right in
    both half planes and on both sides of the real cuts (``log(1 + x)**2/x``
    is real for ``x > -1``; the answer is checked at ``x = -3.4`` too, where
    both are complex)."""
    f = log(1 + x)**2/x
    F = found(f, 3)
    Fn, fn = numerical(F), numerical(f)
    with working_digits(30):
        for point in (-3.4 + 1e-30j, -3.4 - 0.3j, 5.0 + 2.0j, -0.5 + 0.0j):
            z = mpmath.mpc(point)
            assert abs(mpmath.diff(Fn, z) - fn(z)) < mpmath.mpf(10)**-15 * (1 + abs(fn(z)))


def test_not_found_is_no_verdict() -> None:
    """``log(x)*log(1 - x)*log(1 + x)/x`` (weight 4, three letters) has no
    answer among the candidates; no verdict beyond the weight 2 is given."""
    decision = polylog_integrate(log(x)*log(1 - x)*log(1 + x)/x, x)
    assert decision.antiderivative is None and decision.weight is None
    assert decision.dilogarithmic is False
    assert higher_polylog_integrate(exp(x)*log(x), x).antiderivative is None
    assert higher_polylog_integrate(log(log(x))/x, x).antiderivative is None
    assert higher_polylog_integrate(I*log(x)*log(1 - x)/x, x).antiderivative is None


def test_dilogarithms_unchanged() -> None:
    """The dilogarithm decision answers first."""
    assert polylog_antiderivative(log(1 + x)/x, x) == -polylog(2, -x)
    d = polylog_integrate(atanh(x)/x, x)
    assert d.dilogarithmic is True and d.weight == 2


def test_real_forms() -> None:
    """Pairs of polylogarithms of conjugate imaginary arguments."""
    F = I*polylog(3, I*x)/2 + I*polylog(3, -I*x)/2
    assert real_forms(F) == I*polylog(3, -x**2)/8
    G = polylog(3, I*x) + polylog(3, -I*x)
    assert real_forms(G) == polylog(3, -x**2)/4
    with working_digits(30):
        z = mpmath.mpf('0.7')
        assert abs(numerical(G)(z) - numerical(real_forms(G))(z)) < mpmath.mpf(10)**-25


# ---------------------------------------------------------------------
# logarithmic integrals with parameters

b = Symbol('b')


def li_found(f: Expr) -> Expr:
    """The antiderivative of ``f`` by :func:`li_integrate`, which must be
    found."""
    decision = li_integrate(f, x)
    assert decision.verdict == 'found', decision
    assert decision.antiderivative is not None
    return decision.antiderivative


def test_li_with_parameters_and_cases() -> None:
    """Before: ``'undecided'`` for every integrand with a parameter."""
    F = li_found(exp(a*x)/x)
    assert F == Piecewise((Ei(a*x), Ne(a, 0)), (log(x), True))
    for value in (Rational(3, 2), Rational(-2, 3), Integer(0)):
        check(F, exp(a*x)/x, {a: value})
    check(F, exp(a*x)/x, {a: 1 + 2*I}, real=0)
    F = li_found(exp(x)/(x**2 - a))
    assert F.has(Piecewise) and F.args[-1].args[0] == Ei(x) - exp(x)/x
    for value in (Integer(2), Integer(-3), Integer(0)):
        check(F, exp(x)/(x**2 - a), {a: value})
    F = li_found(exp(a*x)*log(x))
    for value in (Rational(5, 4), Rational(-1, 2), Integer(0)):
        check(F, exp(a*x)*log(x), {a: value})


def test_li_two_parameters() -> None:
    f = exp(a*x)/(x*(x + b))
    F = li_found(f)
    for values in ({a: Rational(3, 2), b: Rational(1, 3)}, {a: Rational(-2, 3), b: Rational(-5, 4)},
                   {a: Integer(0), b: Rational(1, 3)}, {a: Rational(3, 2), b: Integer(0)},
                   {a: Integer(0), b: Integer(0)}):
        check(F, f, values)


def test_li_sine_integral_with_parameters() -> None:
    """The pairs ``Ei(I*u)``, ``Ei(-I*u)`` with parameters in ``u`` are
    paired (``-I*a*b - I*a*x`` is the negative of ``I*a*b + I*a*x`` only
    once expanded) and their coefficients written with sines and cosines."""
    f = sin(a*x)/(x + b)
    F = li_found(f)
    assert not F.has(I) and F.has(SiNode) and F.has(CiNode)
    for values in ({a: Rational(3, 2), b: Rational(1, 3)}, {a: Rational(-2, 3), b: Rational(-5, 4)},
                   {a: Integer(0), b: Rational(1, 3)}):
        check(F, f, values)


def test_li_no_verdict_with_parameters() -> None:
    """``exp(a*x)/log(x)``: no antiderivative for ``a != 0``, ``li(x)`` at
    ``a == 0``; the verdict ``'none'`` was false before (with the refusal
    lifted) and is ``'undecided'``."""
    assert li_integrate(exp(a*x)/log(x), x).verdict == 'undecided'
    assert li_integrate(exp(x)/log(x), x).verdict == 'none'
    assert li_integrate(1/log(x), x).antiderivative == li(x)
