"""Regression tests of the known bugs of batch 39, group A (integrals).

5. ``Integral(Derivative(Heaviside(t - 1), t), (t, 0, 2))`` was 0: the
   branches 0 and 1 of the step put inside the unevaluated derivative;
   the Laplace integral of ``DiracDelta(t, 1)`` was ``u/2 -
   DiracDelta(0)``, a delta left at the end of the range.
6. The Laplace integral of ``exp(-exp(t))`` with a plain ``s`` did not
   return in 40 minutes (right on the base of the batch: a guard).
7. Inverse Laplace transforms were ``nan`` at ``t = 0`` (or at the shift):
   ``t*(... + sin(...)/t)``, a power of ``t`` not multiplied into the sum.
11. ``meijerg`` with ``p = q`` and ``|z| > 1`` off the principal sheet
   (right on the base of the batch, changed by sympy/sympy#32178 HG6: a
   guard).
12. Two entries of the table of :mod:`.meijerint` with a step
   ``Heaviside(z - (b/p)**(1/q))`` were never matched (dead code).
13. ``x**a/((x + 1)*(x + 2))`` over ``(0, oo)`` with a complex ``a`` had no
   case ``a = 0``: the window of the condition in ``re(a)`` was not read.
14. The asymptotic expansions at infinity with oscillating factors: the
   finite part dropped exponentials which grow as terms in ``epsilon``
   and raised on ``cos(1/epsilon)``; the order of decay of ``besselk`` and
   ``airyai`` at infinity was lost.
17. ``integral_divergence`` did not see a pole at a root object
   (``CRootOf``, ``IndexedRoot``): the value there is the reciprocal of a
   hidden zero, a large finite number.

Every new value is checked numerically with mpmath: quadratures at real
values of both signs and complex values of the parameters, Talbot's
inversion for the inverse Laplace transforms."""
from __future__ import annotations

from typing import Callable

import mpmath

from sympy_extras.core import Derivative, Function, I, Integer, Rational, Symbol, oo, pi
from sympy_extras.core.basic import Basic
from sympy_extras.core.evalf import numeric_value
from sympy_extras.core.expr import Expr
from sympy_extras.core.logic import BooleanTrue
from sympy_extras.core.numbers import nan
from sympy_extras.functions import (DiracDelta, airyai, airybi, besselj, besselk, cos, dirac_delta, exp, exp_polar,
                                    heaviside, log, meijerg, sin, uppergamma)
from sympy_extras.functions.elementary.piecewise import Piecewise
from sympy_extras.integrals.antiderivative import _finite_part, finite_part_integral
from sympy_extras.integrals.brackets import _order_at_infinity
from sympy_extras.integrals.definite import conditional_integral, definite_integral
from sympy_extras.integrals.divergence import integral_divergence, local_divergence
from sympy_extras.integrals.integral import is_unevaluated
from sympy_extras.integrals.meijerint import lookup_table, meijerint_inversion, rewrite_single
from sympy_extras.polys.cad.indexedroot import IndexedRoot
from sympy_extras.polys.complexrootof import CRootOf

t, u, s, x = Symbol('t'), Symbol('u'), Symbol('s'), Symbol('x')
a = Symbol('a')

_PREC = 60


def _mp(e: Expr) -> mpmath.mpc:
    value = numeric_value(e, _PREC)
    assert value is not None, e
    return value


def _close(found: mpmath.mpc, expected: mpmath.mpc, tolerance: float = 1e-10) -> bool:
    return bool(abs(found - expected) <= tolerance * max(1, abs(expected)))


# ---------------------------------------------------------------------------
# 5. derivatives of known functions and delta functions at the ends


def test_derivative_of_a_step_is_integrated_as_its_delta() -> None:
    # was 0: the Heaviside inside the unevaluated Derivative replaced by its branches 0 and 1
    assert definite_integral(Derivative(heaviside(t - 1), t), (t, 0, 2)) == 1
    found = conditional_integral(Derivative(heaviside(t - 1), t), t, Integer(0), Integer(2))
    assert found is not None and found.value == 1
    laplace = definite_integral(Derivative(heaviside(t - 1), t) * exp(-u * t), (t, 0, oo))
    for value in (Rational(1, 2), Rational(-3, 2), 1 + 2 * I):
        assert _close(_mp(laplace.subs(u, value)), mpmath.exp(-_mp(value)))
    # a smooth factor: the derivative of t**2*Heaviside(t - 1) is 2*t*Heaviside(t - 1) + DiracDelta(t - 1)
    assert definite_integral(Derivative(t**2 * heaviside(t - 1), t), (t, 0, 2)) == 4


def test_derivative_of_a_delta_at_the_end_of_the_range_is_refused() -> None:
    # was u/2 - DiracDelta(0): half of DiracDelta(t, 1) at the end diverges
    found = definite_integral(dirac_delta(t, 1) * exp(-u * t), (t, 0, oo))
    assert is_unevaluated(found)
    assert not any(isinstance(node, DiracDelta) and node.args[0] == 0 for node in found.atoms(DiracDelta))
    # inside the range it is -d/dt exp(-u*t) at 0
    assert definite_integral(dirac_delta(t, 1) * exp(-u * t), (t, -1, oo)) == u


def test_delta_functions_vanish_at_an_infinite_end() -> None:
    # unevaluated: the limit of the antiderivative u*exp(-u)*Heaviside(t - 1) + exp(-u)*DiracDelta(t - 1) at oo
    # was not found (the delta there is 0)
    assert definite_integral(dirac_delta(t - 1, 1) * exp(-u * t), (t, 0, oo)) == u * exp(-u)
    assert definite_integral(dirac_delta(t - 2, 2) * cos(t), (t, -oo, oo)) == -cos(2)
    assert definite_integral(dirac_delta(t**2 - 1) * exp(-t), (t, 0, oo)) == exp(-1) / 2


def test_derivative_of_an_undefined_function_with_a_step_is_not_read_as_branches() -> None:
    g = Function('g')
    found = definite_integral(Derivative(g(t) * heaviside(t - 1), t), (t, 0, 2))
    # unevaluated, or g(2): not g(2) - g(1), the integral of the branch 1 alone
    assert is_unevaluated(found) or found == g(Integer(2))


# ---------------------------------------------------------------------------
# 6. the Laplace integral of exp(-exp(t)) with a plain s


def test_laplace_integral_of_a_double_exponential_with_a_plain_parameter() -> None:
    # did not return in 40 minutes (right on the base of the batch)
    found = definite_integral(exp(-exp(t)) * exp(-s * t), (t, 0, oo))
    assert found == uppergamma(-s, 1)
    for value in (Rational(1, 2), Rational(-3, 2), 1 + 2 * I):
        sv = _mp(value)
        # (the tail beyond t = 40 is below exp(-exp(39)); mpmath's exp(-exp(t)) near infinity does not return)
        expected = mpmath.quad(lambda tt: mpmath.exp(-mpmath.exp(tt) - sv * tt), [0, 1, 4, 40])
        assert _close(_mp(found.subs(s, value)), expected)


# ---------------------------------------------------------------------------
# 7. inverse Laplace transforms defined at the origin


def _inverse(F: Expr) -> Expr:
    found = meijerint_inversion(F, s, t)
    assert found is not None and isinstance(found[1], BooleanTrue)
    return found[0]


#: the transforms, with their values at a complex q for mpmath's Talbot inversion, and the shift
_TRANSFORMS: list[tuple[Expr, Callable[[mpmath.mpc], mpmath.mpc], int]] = [
    (1 / (s**2 + s + 1)**2, lambda q: 1 / (q**2 + q + 1)**2, 0),
    (1 / (4 * s**2 + 1)**2, lambda q: 1 / (4 * q**2 + 1)**2, 0),
    (1 / (s * (s**2 + 1)**2), lambda q: 1 / (q * (q**2 + 1)**2), 0),
    (1 / (s**2 * (s**2 + 4)**2), lambda q: 1 / (q**2 * (q**2 + 4)**2), 0),
    (exp(-s) / (s**2 + s + 1)**2, lambda q: mpmath.exp(-q) / (q**2 + q + 1)**2, 1),
    (exp(-s) / (2 * s**2 + 3)**3, lambda q: mpmath.exp(-q) / (2 * q**2 + 3)**3, 1)]


def test_inverse_laplace_transforms_are_defined_at_the_origin() -> None:
    for F, numeric, shift in _TRANSFORMS:
        found = meijerint_inversion(F, s, t)
        assert found is not None and isinstance(found[1], BooleanTrue)
        f = found[0]
        # was nan at t = 0 (or at the shift t = 1): 2*t*(-3*cos(..) + 2*sqrt(3)*sin(..)/t)*exp(-t/2)*Heaviside(t)/9
        for end in (Integer(0), Integer(shift)):
            value = f.subs(t, end)
            assert value != nan and _close(_mp(value), mpmath.mpf(0))
        for point in (Rational(1, 2), Rational(17, 10), Rational(13, 4)):
            if point <= shift:
                # (before the shift the function is 0; Talbot's contour does not converge there)
                assert f.subs(t, point) == 0
                continue
            expected = mpmath.invertlaplace(numeric, _mp(point).real, method='talbot')
            assert _close(_mp(f.subs(t, point)), expected, 1e-8)


# ---------------------------------------------------------------------------
# 11. meijerg off the principal sheet


def test_meijerg_off_the_principal_sheet_with_p_equal_to_q() -> None:
    # log(1 + z) and Gamma(1/3)*(1 + z)**(-1/3) continued once around 0: was the principal value
    log_one_plus = meijerg([1, 1], [], [1], [0], 5 * exp_polar(2 * I * pi))
    assert _close(_mp(log_one_plus), mpmath.log(6) + 2j * mpmath.pi)
    power = meijerg([Rational(2, 3)], [], [0], [], 5 * exp_polar(2 * I * pi))
    expected = mpmath.gamma(mpmath.mpf(1) / 3) * mpmath.mpf(6)**(-mpmath.mpf(1) / 3) * mpmath.expj(-2 * mpmath.pi / 3)
    assert _close(_mp(power), expected)


# ---------------------------------------------------------------------------
# 12. no dead entries among the steps of the table


def test_every_step_entry_of_the_table_matches_an_instance_of_itself() -> None:
    from sympy_extras.core import Wild
    from sympy_extras.functions.special.delta_functions import Heaviside
    samples: list[dict[str, Expr]] = [{'p': Integer(3), 'q': Integer(2), 'a': Rational(1, 3), 'b': Integer(12)},
                                      {'p': Integer(1), 'q': Integer(1), 'a': Rational(1, 3), 'b': Integer(2)},
                                      {'p': Integer(2), 'q': Integer(1), 'a': Rational(1, 2), 'b': Integer(3)},
                                      {'p': Integer(-2), 'q': Integer(1), 'a': Rational(1, 2), 'b': Integer(-1)}]
    for entry in lookup_table()[(Heaviside,)]:
        matched = False
        for sample in samples:
            rule: dict[Basic, Basic] = {w: sample.get(w.name.rstrip('_'), Rational(7, 5))
                                        for w in entry.formula.atoms(Wild) if isinstance(w, Wild)}
            instance = entry.formula._xreplace_evaluated(rule)
            assert isinstance(instance, Expr)
            matched = matched or instance.match(entry.formula) is not None
        # Heaviside(z - (b/p)**(1/q))*(p*z**q - b)**(a - 1) and its mirror never matched
        assert matched, entry.formula


def test_steps_with_a_power_of_the_variable_come_from_the_mellin_transform() -> None:
    f = heaviside(x - 2) * (3 * x**2 - 12)**Rational(-1, 2)
    found = rewrite_single(f, x)
    assert found is not None
    terms, _ = found
    for point in (Rational(5, 2), Integer(7), Rational(1, 2)):
        value: Expr = Integer(0)
        for C, power, G in terms:
            value = value + C * point**power * G.subs(x, point)
        assert _close(_mp(value), _mp(f.subs(x, point)))


# ---------------------------------------------------------------------------
# 13. a window in re(a)


def test_isolated_value_of_a_complex_exponent_inside_a_strip_in_its_real_part() -> None:
    f = x**a / ((x + 1) * (x + 2))
    found = definite_integral(f, (x, 0, oo))
    assert isinstance(found, Piecewise)
    # was nan at a = 0 (pi*(2**a - 1)/sin(pi*a)): the integral is log(2)
    assert found.subs(a, 0) == log(2)
    for value in (Rational(1, 3), Rational(-1, 2), Rational(1, 4) + I / 2):
        av = _mp(value)
        expected = mpmath.quad(lambda xx: xx**av / ((xx + 1) * (xx + 2)), [0, 1, mpmath.inf])
        assert _close(_mp(found.subs(a, value)), expected, 1e-8)


# ---------------------------------------------------------------------------
# 14. expansions at infinity with oscillating factors


def test_finite_part_refuses_the_terms_which_do_not_vanish() -> None:
    e = Symbol('e', positive=True)
    # airybi(1/e) grows like exp(2/(3*e**(3/2))): was dropped as a term in e, finite part 0
    assert _finite_part(airybi(1 / e) - airybi(-1 / e), e) is None
    # cos(1/e) raised PoleError out of the finite part
    assert _finite_part(cos(1 / e), e) is None
    # sqrt(e)*cos(1/e - 3*pi/4) tends to 0, 1/e is dropped
    assert _finite_part(1 / e + besselj(1, 1 / e) + 3, e) == 3
    assert _finite_part(1 / e**2 + 2 * log(e) - 5, e) == -5


def test_finite_part_of_an_oscillation_without_a_limit_is_refused() -> None:
    # the excision 2*sin(1/epsilon) raised PoleError out of finite_part_integral (the integral of the derivative
    # of airybi(1/x) over (-1, 1), whose finite part was airybi(1) - airybi(-1), is refused by _finite_part above:
    # a minute and a half of antiderivatives and limits, too slow for the unit tests)
    assert finite_part_integral(Derivative(sin(1 / x), x).doit(), x, Integer(-1), Integer(1)) is None


def test_order_at_infinity_of_functions_with_an_exponential_decay() -> None:
    y = Symbol('y', positive=True)
    # was None: their expansions at infinity have a factor exp(-c*x) beside the power
    assert _order_at_infinity(besselk(0, y), y) == oo
    assert _order_at_infinity(airyai(y), y) == oo
    # the oscillations keep their order
    assert _order_at_infinity(besselj(0, y), y) == Rational(3, 2)


# ---------------------------------------------------------------------------
# 17. poles at root objects


def test_divergence_at_a_pole_which_is_a_root_object() -> None:
    P = x**3 - 3 * x + 1
    root = CRootOf(P, 1)
    middle = _mp(root).real
    for f, lower, upper in ((1 / P, Integer(0), Integer(1)), (P**-2, Integer(0), Integer(1)),
                            (x / P, Integer(0), Integer(1)), (1 / P, Integer(0), root), (P**-2, root, Integer(1))):
        # was None: the value at the pole, the reciprocal of a hidden zero, a large finite number
        verdict = integral_divergence(f, (x, lower, upper))
        assert verdict is not None and verdict.kind == 'singularity' and isinstance(verdict.condition, BooleanTrue)
        assert _close(_mp(verdict.point), middle)
    verdict = integral_divergence(1 / (x**5 - x + 1), (x, -2, 0))
    assert verdict is not None and verdict.kind == 'singularity'
    assert _close(_mp(verdict.point), mpmath.findroot(lambda v: v**5 - v + 1, -1.17))
    # the divergence is real: the integral up to the pole grows like log(1/delta)/|P'(root)|
    quad = [mpmath.quad(lambda v: 1 / (v**3 - 3 * v + 1), [0, middle - mpmath.mpf(10)**-k]) for k in (4, 8)]
    slope = abs(3 * middle**2 - 3)
    assert _close(abs(quad[1] - quad[0]), mpmath.log(10**4) / slope, 1e-3)


def test_no_divergence_where_a_root_object_is_no_pole() -> None:
    P = x**3 - 3 * x + 1
    root = CRootOf(P, 1)
    assert integral_divergence(P / (x + 5), (x, Integer(0), root)) is None
    assert integral_divergence(1 / (x**2 + 1), (x, root, Integer(1))) is None
    assert local_divergence(P**2 / (P * (x + 5)), x, root, '-') is None
    assert integral_divergence(1 / P, (x, Integer(2), Integer(3))) is None
    assert integral_divergence(1 / P, (x, Integer(0), IndexedRoot(P, x, 1))) is not None
