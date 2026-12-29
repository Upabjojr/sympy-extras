"""The hyperbolic functions and the inverse trigonometric and hyperbolic
functions in the Risch algorithm (sinh, cosh, tanh, coth, sech, csch
through exponentials; atanh and acoth as logarithmic generators; asin,
acos, asinh, acosh, asec, acsc, asech, acsch by the rational
parametrisation of their conic). Before, the integrands were refused
("Hyperbolic, arc-sine and arc-cosine extensions are not supported", or
"Couldn't find an elementary transcendental extension").

Every antiderivative is checked by differentiation at real, negative and
complex points and by an mpmath quadrature on segments where it is
analytic; every nonelementary integral is the Risch algorithm's proof."""
from __future__ import annotations

from typing import Optional, Sequence

import mpmath
import sympy
from pytest import raises

from sympy_extras._numeric import reliable_complex
from sympy_extras.core import I, Integer, Rational, Symbol, pi
from sympy_extras.core.relational import Ne
from sympy_extras.core.expr import Expr
from sympy_extras.core.function import diff
from sympy_extras.functions import (acos, acosh, acoth, acsc, acsch, asec, asech, asin, asinh, atan, atanh, cos,
                                    cosh, coth, csc, csch, exp, log, Piecewise, sec, sech, sin, sinh, sqrt, tanh)
from sympy_extras.functions.elementary.exponential import Exp
from sympy_extras.integrals.risch.arcs import has_arcs, integrate_by_conic
from sympy_extras.integrals.risch.hyperbolic import exp_to_hyperbolic, hyperbolic_exp_form
from sympy_extras.integrals.risch.risch import (DifferentialExtension, NonElementaryIntegral, get_case, risch_integrate,
    risch_integrate_separate, smaller_first, update_sets)
from sympy_extras.integrals.risch.tower import TowerPoly
from sympy_extras.interop import to_sympy

x = Symbol('x')

#: real points on both sides of the singular points, complex points off the cuts
POINTS: tuple[Expr, ...] = (Rational(7, 10), Rational(-13, 10), Rational(23, 10), Rational(-37, 10),
                            Rational(3, 10) + Rational(4, 5)*I, Rational(-1, 2) - Rational(6, 5)*I,
                            Rational(11, 10) + Rational(1, 3)*I)

#: segments in the unit disc, where the functions of the tests are analytic
SEGMENTS: tuple[tuple[complex, complex], ...] = ((0.2, 0.5), (-0.6, -0.3), (0.1 + 0.2j, 0.3 + 0.4j))


def _vanishes(e: Expr, points: Sequence[Expr] = POINTS) -> None:
    checked = 0
    for p in points:
        value = reliable_complex(e, 30, {x: p})
        if value is None:
            continue
        assert abs(value) < 1e-15, (e, p, value)
        checked += 1
    assert checked >= 3, e


def _quadrature(F: Expr, f: Expr, segments: Sequence[tuple[complex, complex]]) -> None:
    xs = sympy.Symbol('x')
    Fn = sympy.lambdify(xs, to_sympy(F), 'mpmath')
    fn = sympy.lambdify(xs, to_sympy(f), 'mpmath')
    for a, b in segments:
        q = mpmath.quad(fn, [a, b])
        assert abs(q - (Fn(b) - Fn(a))) < 1e-10*max(1, abs(q)), (F, f, a, b)


def _antiderivative(f: Expr, segments: Optional[Sequence[tuple[complex, complex]]] = SEGMENTS) -> Expr:
    """The elementary antiderivative of ``f``, checked."""
    F, rest = risch_integrate_separate(f, x)
    assert rest == 0, (f, rest)
    _vanishes(diff(F, x) - f)
    if segments is not None:
        _quadrature(F, f, segments)
    return F


def _nonelementary(f: Expr) -> None:
    """The Risch algorithm proves that ``f`` has no elementary integral;
    the elementary part found next to it is checked."""
    F, rest = risch_integrate_separate(f, x)
    assert isinstance(rest, NonElementaryIntegral), (f, F, rest)
    if F != 0:
        _vanishes(diff(F, x) - (f - rest.function))


def test_hyperbolic_exp_form() -> None:
    for e in [sinh(2*x + 1), cosh(x), tanh(x/3), coth(x), sech(x), csch(x)]:
        _vanishes(hyperbolic_exp_form(e) - e)


def test_hyperbolic_functions_build_exponential_towers() -> None:
    # tanh(x) was refused ("Hyperbolic, arc-sine and arc-cosine extensions
    # are not supported (yet!)"); sech, csch fell through to "Couldn't find
    # an elementary transcendental extension"
    for f in [tanh(x), sech(x), csch(x), x*sinh(x)]:
        DE = DifferentialExtension(f, x)
        assert DE.exts == ['exp'] and DE.hyperbolic_args == {x}


def test_hyperbolic_antiderivatives() -> None:
    # all of these raised NotImplementedError without rewrite_complex=True
    for f in [x*sinh(x), exp(x)*cosh(x), tanh(x), 1/cosh(x), coth(x)/2 + 1/(1 + cosh(x)), sinh(x)**2,
              tanh(x)**2, tanh(x)**3, sech(x)**2, x*cosh(x)**2, sinh(x)*cosh(2*x), x*cosh(2*x + 1),
              exp(sinh(x))*cosh(x), x/cosh(x)**2, log(cosh(x))*tanh(x), sinh(x)*cos(x)]:
        _antiderivative(f)
    # csch has a pole at 0: segments off it
    _antiderivative(1/sinh(x), [(0.3, 0.6), (-0.9, -0.6), (0.2 + 0.7j, 0.4 + 0.9j)])
    _antiderivative(csch(x)**2, [(0.3, 0.6), (-0.9, -0.6), (0.2 + 0.7j, 0.4 + 0.9j)])


def test_hyperbolic_answers_in_hyperbolic_functions() -> None:
    # the answers come back through the user's functions where that is
    # shorter (they were sums of exponentials with rewrite_complex=True)
    assert risch_integrate(x*sinh(x), x) == x*cosh(x) - sinh(x)
    assert risch_integrate(tanh(x), x) == log(cosh(x))
    assert risch_integrate(sech(x)**2, x) == tanh(x)
    assert risch_integrate(tanh(x)**2, x) == x - tanh(x)
    assert risch_integrate(1/sinh(x), x) == log(tanh(x/2))
    # with an exponential of the user, the exponential form is shorter
    assert risch_integrate(exp(x)*cosh(x), x) == x/2 + exp(2*x)/4
    for f in [x*cosh(x)**2, sinh(x)**3, coth(x), x/cosh(x)**2]:
        assert not risch_integrate(f, x).has(Exp), f


def test_exp_to_hyperbolic() -> None:
    assert exp_to_hyperbolic((x - 1)*exp(x)/2 + (x + 1)*exp(-x)/2, [x], x, True) == x*cosh(x) - sinh(x)
    assert exp_to_hyperbolic(log(exp(2*x) + 1) - x, [x], x, True) == log(cosh(x))
    assert exp_to_hyperbolic(x + 2/(exp(2*x) + 1), [x], x, True) == x - tanh(x)
    # an identity when the expression is not an antiderivative: no
    # constant dropped, no logarithm moved
    e = exp(x)/2 + exp(-x)/2 + 1 + log(exp(x) + 1)
    found = exp_to_hyperbolic(e, [x], x, False)
    assert found == cosh(x) + 1 + log(exp(x) + 1)
    # a Piecewise of the conditions on a parameter: the exponentials of the
    # branches were left as a dummy theta, and sinh(a*x) integrated to 0
    a = Symbol('a')
    F = risch_integrate(sinh(a*x), x)
    assert F.free_symbols == {a, x}
    _vanishes(diff(F, x).subs(a, 3) - sinh(3*x))


def test_hyperbolic_nonelementary() -> None:
    # dilogarithms and the hyperbolic sine and cosine integrals: proven by
    # the Risch algorithm in the exponential tower (Bronstein, Theorem 6.2.1
    # and Section 5.9)
    for f in [x*tanh(x), tanh(x)/x, sinh(x)/x, exp(-x**2)*sinh(x), sinh(x**2), log(cosh(x))]:
        _nonelementary(f)


def test_inverse_hyperbolic_tangent() -> None:
    # atanh and acoth fell through to "Couldn't find an elementary
    # transcendental extension"
    DE = DifferentialExtension(x*atanh(x), x)
    assert DE.exts == ['log'] and DE.Tfuncs[0](x) == 2*atanh(x)
    for f in [atanh(x), x*atanh(x), acoth(x), x**2*atanh(x), atanh(x)/(1 - x**2), atanh(2*x + 1),
              atanh(1/x), log(x + 1) + atanh(x)]:
        _antiderivative(f, [(0.2, 0.5), (0.1 + 0.2j, 0.3 + 0.4j)])
    assert risch_integrate(atanh(x)/(1 - x**2), x) == atanh(x)**2/2
    for f in [atanh(x)**2, atanh(x)/x, atanh(exp(x))]:
        _nonelementary(f)


def test_atanh_generator_is_not_the_logarithm() -> None:
    # The generator stands for 2*atanh(x), which differs from
    # log((1 + x)/(1 - x)) by 2*pi*I on the real line left of -1 (their
    # derivatives agree): a logarithm met after the generator (here
    # exp(2*atanh(x)) is rewritten as (1 + x)/(1 - x), exactly, in the
    # second pass) must not become the generator itself but gets a branch
    # constant. The integrand raised "Couldn't find an elementary
    # transcendental extension" too: the logarithm appeared after the
    # logarithms of the pass were collected, and no pass followed.
    f = atanh(x)*log(exp(2*atanh(x)))/(1 - x**2)
    DE = DifferentialExtension(f, x)
    assert len(DE.backsubs) == 1 and DE.backsubs[0][1].has(atanh(x))
    F = risch_integrate(f, x)
    _vanishes(diff(F, x) - f, (Rational(1, 2), Rational(1, 3) + I, Rational(-5, 2) + I/7, 3 - I/5))


def test_complex_mode_secant_and_cosecant() -> None:
    # sec and csc were not rewritten through exponentials in the complex
    # mode ("Couldn't find an elementary transcendental extension")
    for f in [sec(x), csc(x), sec(x)**2*sin(x), 1/cos(x)]:
        F = risch_integrate(f, x, rewrite_complex=True)
        _vanishes(diff(F, x) - f, (Rational(1, 2), Rational(-1, 3), Rational(1, 5) + I/3))


def test_arcs_by_their_conic() -> None:
    # asin, acos raised "Hyperbolic, arc-sine and arc-cosine extensions are
    # not supported"; asinh, acosh, asec, ... "Couldn't find an elementary
    # transcendental extension"
    assert risch_integrate(asin(x), x) == x*asin(x) + sqrt(1 - x**2)
    assert risch_integrate(asinh(x), x) == x*asinh(x) - sqrt(x**2 + 1)
    assert risch_integrate(acos(x)/sqrt(1 - x**2), x) == -acos(x)**2/2
    for f in [asin(x), acos(x), asinh(x), x*asin(x), x*acos(x), asin(x)**2, asinh(x)**2, x**2*asin(x),
              asin(x)/sqrt(1 - x**2), asinh(x)/sqrt(x**2 + 1), exp(asinh(x)), asin(2*x + 1)/3, acos(-x),
              sqrt(1 - x**2)*asin(x), sqrt(4 - 4*x**2)*asin(x), x*asin(x)/sqrt(1 - x**2), asin(x) + acos(x),
              acos(-x)*asin(x), 1/(sqrt(1 - x**2)*(asin(x)**2 + 1)), exp(asin(x))*asin(x), log(x)*asin(x)]:
        _antiderivative(f)
    # functions with cuts through the unit disc: segments off them
    right = [(1.5, 1.9), (1.4 + 0.3j, 1.8 + 0.5j)]
    for f in [acosh(x), x*acosh(x), acosh(x)**2, acosh(x)/(sqrt(x - 1)*sqrt(x + 1)),
              sqrt(x - 1)*(x + 1)**Rational(3, 2)*acosh(x), asec(x), acsc(x), asin(1/x), acsch(x)]:
        _antiderivative(f, right)
    _antiderivative(asech(x), [(0.3, 0.6), (0.4 + 0.1j, 0.6 + 0.2j)])
    _antiderivative(asin(x)/(1 - x**2)**Rational(3, 2), [(0.2, 0.5), (-0.5, -0.2), (0.1 + 0.2j, 0.3 + 0.4j)])


def test_arcs_nonelementary() -> None:
    # integrals of the Clausen function and of exp(x)/sqrt(1 - x**2):
    # nonelementary in C(p) for the parameter p of the conic, so in
    # C(x, sqrt(1 - x**2)) too, since x <-> p is algebraic (Liouville's
    # theorem; elementary functions are closed under algebraic changes of
    # variable)
    # (log(x + 2)*asin(x) by parts needs the integral of log(2 + sin(t)),
    # a dilogarithm; log(x)*asin(x) is elementary, above)
    for f in [asin(x)/x, exp(x)*asin(x), asin(x)*atan(x), asec(x)**2, log(x + 2)*asin(x)]:
        _nonelementary(f)


def test_arcs_refused() -> None:
    # outside the conics, elliptic curves, two conics and other radicals
    # (asin(x**2), asin(x)*asinh(x), sqrt(x)*asin(x), acosh(x)/sqrt(x - 1),
    # sqrt(x**2 - 1)*acosh(x)) are decided over the curve of the radicals
    # since the integration round of 2026-12-29 (test_round29_A2.py); asin
    # and acos of one argument (algebraically dependent) are still refused
    for f in [asin(x**2)*acos(x**2)]:
        raises(NotImplementedError, lambda: risch_integrate(f, x))
    assert has_arcs(x*asin(x), x) and not has_arcs(asin(2) + atan(x), x)
    raises(ValueError, lambda: integrate_by_conic(atan(x), x))


def test_arcs_with_a_parameter() -> None:
    # the isolated value a = 0, where the argument is constant, is a case
    # (docs/conventions.md, "Isolated values of the parameters")
    a, b = Symbol('a'), Symbol('b')
    F = risch_integrate(asin(a*x), x)
    assert F == Piecewise((x*asin(a*x) + sqrt(-a**2*x**2 + 1)/a, Ne(a, 0)), (x*asin(a*x), True))
    G = risch_integrate(asinh(a*x + b), x)
    assert isinstance(G, Piecewise) and G.args[1].expr == x*asinh(a*x + b)
    cases: list[tuple[Expr, dict[Symbol, Expr]]] = [
        (asin(a*x), {a: Rational(1, 2)}), (x*asin(a*x), {a: Rational(1, 3)}),
        (asinh(a*x + b), {a: Rational(3, 2), b: Rational(1, 5)}),
        (acosh(a*x), {a: Rational(5, 2)}), (asin(x/a), {a: Integer(3)})]
    for f, values in cases:
        _vanishes((diff(risch_integrate(f, x), x) - f).subs(values))
    # no case where the argument is undefined (x/0)
    assert not isinstance(risch_integrate(asin(x/a), x), Piecewise)


def test_get_case_needs_the_degree() -> None:
    # Dt = t**2 and t*(t + 1) were 'exp' (multiples of t), t*(t**2 + 1)
    # was 'tan' (a multiple of t**2 + 1): hand-built towers were integrated
    # with the wrong algorithm
    t = Symbol('t')

    def case(e: Expr) -> str:
        return get_case(TowerPoly.from_expr(e, t), t)
    assert case(t**2) == case(t*(t + 1)) == case((t**2 + 1)*t) == 'other_nonlinear'
    assert case(x*t) == case(-t/2) == 'exp'
    assert case(2*t**2 + 2) == case(x*(t**2 + 1)) == 'tan'
    assert case(x*t + 1) == 'other_linear'
    assert case(1/x) == 'primitive' and case(Integer(1)) == 'base'
    # Dt = 1 above the base field is primitive (t = x + c), not the base case
    DE = DifferentialExtension.manual([TowerPoly.from_expr(Integer(1), x), TowerPoly.from_expr(Integer(1), t)])
    assert DE.cases == ['base', 'primitive']
    DE = DifferentialExtension.manual([TowerPoly.from_expr(Integer(1), x), TowerPoly.from_expr(t**2, t)],
                                      fa=TowerPoly.from_expr(t, t))
    assert DE.cases == ['base', 'other_nonlinear']
    # integrated since round 29, task R1 (NotImplementedError before; the
    # tower is not transcendental, t == -1/(x + c), but the answer
    # log(t*x + 1) is right: d/dx + t**2*d/dt of it is t)
    ans, rest = risch_integrate_separate(t, x, DE)
    assert rest == 0
    for xv, tv in ((Rational(3, 7), Rational(-5, 3)), (Rational(-2, 3), Rational(1, 9))):
        value = (ans.diff(x) + t**2*ans.diff(t) - t).subs({x: xv, t: tv})
        assert value == 0


def test_order_of_the_exponentials() -> None:
    # the tower was built in the order of a set: on exp(x) or exp(-x)
    atoms: set[Expr] = {exp(x), exp(-x), exp(2*x), exp(x**2)}
    expected = update_sets([], atoms, lambda e: True)
    assert expected[0] == exp(x) and set(expected) == atoms
    assert update_sets(reversed(expected), atoms, lambda e: False) == expected
    assert risch_integrate(1/cosh(x), x) == 2*atan(exp(x))


def test_order_of_the_inverse_functions() -> None:
    # the conic was that of the first inverse function of a set: x or -x
    nodes: list[Expr] = [acos(-x), asin(x), sqrt(1 - x**2)]
    assert smaller_first(nodes) == smaller_first(reversed(nodes))
    assert smaller_first(nodes)[0] == asin(x)
    root = sqrt(1 - x**2)
    assert risch_integrate(acos(-x)*asin(x), x) == \
        x*asin(x)**2 - 2*x + pi*root/2 + (pi*x/2 + 2*root)*asin(x)
