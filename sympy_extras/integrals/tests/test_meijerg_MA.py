"""Tests of the lookup tables of the Meijer G-function method: the
representations of :func:`~sympy_extras.integrals.meijerint.rewrite_single`
added to the table (checked against mpmath's own evaluation of the
functions and of the G-functions, at real and complex points), the
generic rewriting of a function by its ``meijerg`` rule and of the
hypergeometric functions, the definite integrals they give (against
quadrature), and the kernels added to the Mellin table of
:mod:`sympy_extras.integrals.mellin`."""
from __future__ import annotations

from typing import Callable, Optional, Sequence

import mpmath

from sympy_extras.core import I, Integer, Rational, Symbol, oo, sqrt
from sympy_extras.core.basic import Basic, MatchDict
from sympy_extras.core.evalf import to_complex
from sympy_extras.core.expr import Expr
from sympy_extras.core.logic import Boolean, false, true
from sympy_extras.core.relational import eq
from sympy_extras.core.rewriting import RewriteHints, _rules
from sympy_extras.functions import (acos, acosh, acot, airyai, airyaiprime, airybi, airybiprime, asin, asinh,
                                    assoc_laguerre, atan, elliptic_e, elliptic_k, exp, gamma, hankel1,
                                    hankel2, heaviside, hermite, hyper, jacobi, jn, laguerre, legendre,
                                    lowergamma, polylog, uppergamma, yn)
from sympy_extras.functions.elementary.complexes import unpolarify
from sympy_extras.functions.elementary.piecewise import piecewise
from sympy_extras.functions.special.error_functions import Erf2, erf2
from sympy_extras.functions.special.hyper import MeijerG
from sympy_extras.integrals.meijerint import (GTerm, TableEntry, _g, lookup_table, meijerint_definite, rewrite_single,
                                              z as z_dummy)
from sympy_extras.integrals.mellin import mellin_transform

x = Symbol('x', positive=True)
s = Symbol('s')
a, b = Symbol('a'), Symbol('b')
n = Symbol('n', integer=True, nonnegative=True)

MpFunction = Callable[[mpmath.mpc], mpmath.mpc]

POSITIVE = [Rational(1, 10), Rational(7, 10), Rational(3, 2), Integer(4)]
#: points of the right half plane, |arg| < pi/3 (where x**3 stays on the principal sheet)
COMPLEX = [Rational(1, 2) + I * Rational(3, 10), 2 - I * Rational(3, 2), 3 + 2 * I]


def _c(e: Expr) -> mpmath.mpc:
    """The value of ``e`` for mpmath (a real number as a real one: mpmath
    compares the parameters of a G-function)."""
    value = to_complex(unpolarify(e))
    return mpmath.mpf(value.real) if value.imag == 0 else mpmath.mpc(value)


def _g_value(g: MeijerG, values: dict[Basic, Basic]) -> mpmath.mpc:
    """mpmath's value of the G-function, the parameters and the argument
    at the values (the argument on the principal sheet)."""
    def params(ps: Sequence[Expr]) -> list[mpmath.mpc]:
        return [_c(p.xreplace(values)) for p in ps]
    argument = _c(g.argument.xreplace(values))
    return mpmath.meijerg([params(g.an), params(g.aother)], [params(g.bm), params(g.bother)], argument)


def _represented(terms: list[GTerm], values: dict[Basic, Basic]) -> mpmath.mpc:
    total = mpmath.mpc(0)
    for C, power, g in terms:
        total += _c(C.xreplace(values)) * _c((x**power).xreplace(values)) * _g_value(g, values)
    return total


def _check_rewriting(f: Expr, mp_f: MpFunction, points: Sequence[Expr], parameters: Optional[dict[Basic, Basic]] = None
                     ) -> None:
    found = rewrite_single(f, x, False)
    assert found is not None, f
    terms, cond = found
    values: dict[Basic, Basic] = dict(parameters or {})
    assert cond.xreplace(values) is true or cond is true, (f, cond)
    for point in points:
        values[x] = point
        expected = mp_f(_c(point))
        got = _represented(terms, values)
        assert abs(got - expected) < 1e-12 * max(1, abs(expected)), (f, point, got, expected)


def test_inverse_trigonometric_and_hyperbolic() -> None:
    # none of these was in the table (rewrite_single(..., False) gave None)
    _check_rewriting(atan(x), mpmath.atan, POSITIVE + COMPLEX)
    _check_rewriting(acot(2 * x), lambda t: mpmath.acot(2 * t), POSITIVE + COMPLEX)
    _check_rewriting(asinh(x), mpmath.asinh, POSITIVE + COMPLEX)
    _check_rewriting(acosh(x) * heaviside(x - 1), lambda t: mpmath.acosh(t) if t.real > 1 else 0, POSITIVE)
    _check_rewriting(acos(x) * heaviside(1 - x), lambda t: mpmath.acos(t) if t.real < 1 else 0, POSITIVE)
    _check_rewriting(asin(x / 2) * heaviside(2 - x), lambda t: mpmath.asin(t / 2) if t.real < 2 else 0, POSITIVE)
    _check_rewriting(acos(x**2) * heaviside(1 - x), lambda t: mpmath.acos(t**2) if t.real < 1 else 0, POSITIVE)


def test_inverse_functions_conditions() -> None:
    # off the right half plane the G-function of t**2 is not arctan: the condition says so
    found = rewrite_single(atan(a * x), x, False)
    assert found is not None and found[1] != true
    # the step must be where the argument is 1
    assert rewrite_single(acos(x) * heaviside(2 - x), x, False) is None
    assert rewrite_single(acosh(x) * heaviside(x - 2), x, False) is None


def test_airy() -> None:
    _check_rewriting(airyai(x), mpmath.airyai, POSITIVE + COMPLEX)
    _check_rewriting(airyaiprime(x), lambda t: mpmath.airyai(t, 1), POSITIVE + COMPLEX)
    _check_rewriting(airybi(x), mpmath.airybi, POSITIVE + COMPLEX)
    _check_rewriting(airybiprime(x), lambda t: mpmath.airybi(t, 1), POSITIVE + COMPLEX)
    _check_rewriting(airyai(2 * x), lambda t: mpmath.airyai(2 * t), POSITIVE)


def test_polylog_of_negative_argument() -> None:
    _check_rewriting(polylog(2, -x), lambda t: mpmath.polylog(2, -t), POSITIVE + COMPLEX)
    _check_rewriting(polylog(3, -2 * x), lambda t: mpmath.polylog(3, -2 * t), POSITIVE + COMPLEX)
    # Li_2(x) for x > 1 is on the cut: no formula
    assert rewrite_single(polylog(2, x), x, False) is None


def test_incomplete_gamma() -> None:
    for value in (Rational(7, 3), Rational(-3, 2), Rational(1, 2) + I):
        A = _c(value)
        _check_rewriting(uppergamma(a, x), lambda t: mpmath.gammainc(A, t), POSITIVE + COMPLEX, {a: value})
        _check_rewriting(lowergamma(a, x), lambda t: mpmath.gammainc(A, 0, t), POSITIVE + COMPLEX, {a: value})
    # gamma(0, x) is infinite: no formula at a nonpositive integer
    assert rewrite_single(lowergamma(-2, x), x, False) is None


def test_spherical_bessel_and_hankel() -> None:
    _check_rewriting(jn(1, x), lambda t: mpmath.sqrt(mpmath.pi / (2 * t)) * mpmath.besselj(1.5, t), POSITIVE + COMPLEX)
    _check_rewriting(yn(2, 3 * x), lambda t: mpmath.sqrt(mpmath.pi / (6 * t)) * mpmath.bessely(2.5, 3 * t),
                     POSITIVE + COMPLEX)
    _check_rewriting(hankel1(a, x), lambda t: mpmath.hankel1(mpmath.mpf(1) / 3, t), POSITIVE, {a: Rational(1, 3)})
    _check_rewriting(hankel2(a, x), lambda t: mpmath.hankel2(mpmath.mpf(1) / 3, t), POSITIVE, {a: Rational(1, 3)})


def test_orthogonal_polynomials_with_weights() -> None:
    three: dict[Basic, Basic] = {n: Integer(3)}
    _check_rewriting(exp(-x) * laguerre(n, x), lambda t: mpmath.exp(-t) * mpmath.laguerre(3, 0, t),
                     POSITIVE + COMPLEX, three)
    _check_rewriting(exp(-2 * x) * assoc_laguerre(n, b, 2 * x),
                     lambda t: mpmath.exp(-2 * t) * mpmath.laguerre(3, mpmath.mpf(5) / 4, 2 * t),
                     POSITIVE + COMPLEX, {n: Integer(3), b: Rational(5, 4)})
    _check_rewriting(exp(-x**2) * hermite(n, x), lambda t: mpmath.exp(-t**2) * mpmath.hermite(3, t),
                     POSITIVE + COMPLEX, three)
    _check_rewriting(exp(-x**2) * hermite(n, x), lambda t: mpmath.exp(-t**2) * mpmath.hermite(4, t),
                     POSITIVE + COMPLEX, {n: Integer(4)})
    # Jacobi and Legendre on (0, 1), zero beyond
    A, B = Rational(1, 3), Rational(5, 4)
    _check_rewriting((1 - x)**a * jacobi(n, a, b, 2 * x - 1) * heaviside(1 - x),
                     lambda t: (1 - t)**(mpmath.mpf(1) / 3) * mpmath.jacobi(3, mpmath.mpf(1) / 3, 1.25, 2 * t - 1)
                     if t.real < 1 else 0, POSITIVE, {n: Integer(3), a: A, b: B})
    _check_rewriting(legendre(n, x - 1) * heaviside(2 - x),
                     lambda t: mpmath.legendre(3, t - 1) if t.real < 2 else 0, POSITIVE, three)


def test_complementary_elliptic_integrals() -> None:
    _check_rewriting(elliptic_k(1 - x) * heaviside(1 - x), lambda t: mpmath.ellipk(1 - t) if t.real < 1 else 0,
                     POSITIVE)
    _check_rewriting(elliptic_e(1 - x**2) * heaviside(1 - x),
                     lambda t: mpmath.ellipe(1 - t**2) if t.real < 1 else 0, POSITIVE)


def _numeric(e: Expr) -> complex:
    """The value of ``e``; a G-function at 1 (where p = q makes it a
    singular point) taken at 1 - 10**-25, at a precision where the
    difference is invisible."""
    replacements: dict[Basic, Basic] = {}
    for g in e.atoms(MeijerG):
        assert isinstance(g, MeijerG)
        point = g.argument
        with mpmath.workdps(40):
            argument = _c(point)
            if abs(argument - 1) < 1e-30:
                argument = mpmath.mpf(1) - mpmath.mpf(10)**-25
            value = mpmath.meijerg([[_c(p) for p in g.an], [_c(p) for p in g.aother]],
                                   [[_c(p) for p in g.bm], [_c(p) for p in g.bother]], argument)
        scale = 10**25
        replacements[g] = (Rational(int(mpmath.nint(value.real * scale)), scale)
                           + I * Rational(int(mpmath.nint(value.imag * scale)), scale))
    return to_complex(unpolarify(e.xreplace(replacements)))


def _check_integral(f: Expr, lower: Expr, upper: Expr, expected: complex) -> None:
    found = meijerint_definite(f, x, lower, upper)
    assert found is not None, f
    value, cond = found
    assert cond is true, (f, cond)
    got = _numeric(value)
    assert abs(got - expected) < 1e-9 * max(1, abs(expected)), (f, value, got, expected)


def _quad(f: MpFunction, points: Sequence[mpmath.mpf]) -> complex:
    return complex(mpmath.quad(f, points))


def test_definite_integral_targets() -> None:
    # the targets of the task: each gave None
    _check_integral(airyai(x), Integer(0), oo, 1 / 3)
    _check_integral(polylog(2, -x) / x**Rational(3, 2), Integer(0), oo, complex(-4 * mpmath.pi))
    _check_integral(atan(x) / (x * (1 + x**2)), Integer(0), oo, complex(mpmath.pi * mpmath.log(2) / 2))
    # Gamma(a, x) x: Gamma(a + 2)/2 for Re a > -2
    a_ = Symbol('a', positive=True)
    found = meijerint_definite(uppergamma(a_, x) * x, x, Integer(0), oo)
    assert found is not None
    assert _numeric((found[0] - gamma(a_ + 2) / 2).xreplace({a_: Rational(7, 3)})) == 0
    _check_integral(uppergamma(Rational(-3, 2), x) * x, Integer(0), oo, complex(mpmath.gamma(0.5) / 2))


def test_definite_integrals_of_the_new_entries() -> None:
    _check_integral(airyaiprime(x) * x, Integer(0), oo, -1 / 3)
    _check_integral(airyai(x) * x**2, Integer(0), oo, _quad(lambda t: mpmath.airyai(t) * t**2, [0, mpmath.inf]))
    _check_integral(asinh(x) / x**Rational(3, 2), Integer(0), oo, complex(mpmath.gamma(0.25)**2 / mpmath.sqrt(mpmath.pi)))
    _check_integral(atan(x) / x**Rational(3, 2), Integer(0), oo, complex(mpmath.sqrt(2) * mpmath.pi))
    _check_integral(exp(-x) * atan(x) / x, Integer(0), oo,
                    _quad(lambda t: mpmath.exp(-t) * mpmath.atan(t) / t, [0, 1, mpmath.inf]))
    _check_integral(polylog(3, -x) * exp(-x), Integer(0), oo,
                    _quad(lambda t: mpmath.polylog(3, -t) * mpmath.exp(-t), [0, 1, mpmath.inf]))
    _check_integral(lowergamma(Rational(7, 3), x) * exp(-x), Integer(0), oo,
                    _quad(lambda t: mpmath.gammainc(mpmath.mpf(7) / 3, 0, t) * mpmath.exp(-t), [0, 1, mpmath.inf]))
    _check_integral(acosh(x) * exp(-x), Integer(1), oo, complex(mpmath.besselk(0, 1)))
    _check_integral(acosh(x) / x**3, Integer(1), oo, 0.5)
    _check_integral(asin(x), Integer(0), Integer(1), complex(mpmath.pi / 2 - 1))
    _check_integral(asin(x) * x**2, Integer(0), Integer(1), complex(mpmath.pi / 6 - mpmath.mpf(2) / 9))
    # acos(x)*Heaviside(1 - x) times exp(-x): a product of two G-functions, one of them known with its step only
    _check_integral(acos(x) * exp(-x), Integer(0), Integer(1),
                    _quad(lambda t: mpmath.acos(t) * mpmath.exp(-t), [0, 1]))
    _check_integral(elliptic_k(1 - x), Integer(0), Integer(1), 2.0)
    _check_integral(elliptic_e(1 - x**2) * x, Integer(0), Integer(1), 2 / 3)
    _check_integral(jn(1, x) / x, Integer(0), oo, complex(mpmath.pi / 4))


def test_orthogonal_polynomial_integrals() -> None:
    # integral of x**(7/3) exp(-x) L_n(x) over (0, oo): Gamma(10/3) (-7/3)_n / n!, at n = 3
    found = meijerint_definite(exp(-x) * laguerre(n, x) * x**Rational(7, 3), x, Integer(0), oo)
    assert found is not None
    expected = complex(mpmath.quad(lambda t: mpmath.exp(-t) * mpmath.laguerre(3, 0, t) * t**(mpmath.mpf(7) / 3),
                                   [0, 1, mpmath.inf]))
    assert abs(_numeric(found[0].xreplace({n: Integer(3)})) - expected) < 1e-9
    # Hermite: exp(-x**2) H_3(x) x is odd times even ... its integral over (0, oo) is 0
    _check_integral(exp(-x**2) * hermite(Integer(3), x) * x, Integer(0), oo, 0)
    found = meijerint_definite(exp(-x**2) * hermite(n, x) * x**2, x, Integer(0), oo)
    assert found is not None
    for degree in (2, 3, 4):
        expected = complex(mpmath.quad(lambda t: mpmath.exp(-t**2) * mpmath.hermite(degree, t) * t**2,
                                       [0, 1, mpmath.inf]))
        assert abs(_numeric(found[0].xreplace({n: Integer(degree)})) - expected) < 1e-9


def test_rewriting_by_the_meijerg_rule() -> None:
    # erf2 has a rewrite rule to meijerg and no formula in the table
    assert lookup_table().get((Erf2,)) is None
    _check_rewriting(erf2(1, x), lambda t: mpmath.erf(t) - mpmath.erf(1), POSITIVE)
    _check_integral(erf2(1, x) * exp(-x), Integer(0), oo,
                    _quad(lambda t: (mpmath.erf(t) - mpmath.erf(1)) * mpmath.exp(-t), [0, 1, mpmath.inf]))


def test_piecewise_rule_gives_its_generic_case() -> None:
    # the rules of the Struve, Whittaker and Lommel functions (task MB) are Piecewise((v1, c1), ...,
    # (generic, True)), the isolated values of the parameters first: the generic case is taken, under the
    # negated conditions (here a rule for erf2 so written, with a case b = 3 which is no G-function)
    table = _rules()
    key = (Erf2, 'meijerg')
    original = table[key]

    def rule(e: Expr, args: tuple[Expr, ...], hints: RewriteHints) -> Optional[Expr]:
        generic = original(e, args, hints)
        if generic is None:
            return None
        return piecewise((Integer(0), eq(args[0], 3)), (generic, True))
    table[key] = rule
    try:
        found = rewrite_single(erf2(b, 7 * x), x, False)
        assert found is not None
        terms, cond = found
        assert cond.subs(b, Integer(3)) is false and cond.subs(b, Rational(1, 2)) is true
        values: dict[Basic, Basic] = {b: Rational(1, 2)}
        for point in POSITIVE:
            values[x] = point
            expected = mpmath.erf(7 * _c(point)) - mpmath.erf(0.5)
            assert abs(_represented(terms, values) - expected) < 1e-12
    finally:
        table[key] = original


def test_elliptic_integrals_of_a_negative_argument() -> None:
    # K(-x) was a G-function of -polar_lift(-1)*x, of polar angle 2*pi, which no theorem took (None)
    _check_rewriting(elliptic_k(-x), lambda t: mpmath.ellipk(-t), POSITIVE + COMPLEX)
    _check_rewriting(elliptic_e(-2 * x), lambda t: mpmath.ellipe(-2 * t), POSITIVE + COMPLEX)
    _check_integral(elliptic_k(-x) * exp(-x), Integer(0), oo,
                    _quad(lambda t: mpmath.ellipk(-t) * mpmath.exp(-t), [0, 1, 10, mpmath.inf]))
    _check_integral(elliptic_e(-x) * exp(-x), Integer(0), oo,
                    _quad(lambda t: mpmath.ellipe(-t) * mpmath.exp(-t), [0, 1, 10, mpmath.inf]))
    _check_integral(elliptic_k(-x**2) / (1 + x**2), Integer(0), oo,
                    _quad(lambda t: mpmath.ellipk(-t**2) / (1 + t**2), [0, 1, 10, 100, mpmath.inf]))


def test_rewriting_hypergeometric_functions() -> None:
    _check_rewriting(hyper([1, 1], [2], -x), lambda t: mpmath.hyp2f1(1, 1, 2, -t), POSITIVE + COMPLEX)
    _check_rewriting(hyper([Rational(1, 2)], [Rational(3, 2)], -x**2),
                     lambda t: mpmath.hyp1f1(0.5, 1.5, -t**2), POSITIVE)
    _check_rewriting(hyper([], [Rational(3, 2)], x), lambda t: mpmath.hyp0f1(1.5, t), POSITIVE)
    # 2F1 of a positive argument is on its cut beyond 1; a polynomial (a nonpositive integer parameter) is not a G
    assert rewrite_single(hyper([1, 1], [2], x), x, False) is None
    assert rewrite_single(hyper([-2], [1], -x), x, False) is None
    _check_integral(hyper([1, 1], [2], -x) / sqrt(x), Integer(0), oo, complex(2 * mpmath.pi))
    _check_integral(hyper([Rational(1, 2)], [Rational(3, 2)], -x) * exp(-x), Integer(0), oo, complex(mpmath.pi / 4))
    _check_integral(hyper([], [1], -x) * exp(-x), Integer(0), oo, complex(mpmath.exp(-1)))


def test_a_failed_term_fails_the_formula() -> None:
    # a formula whose second term cannot be written C*x**s*G (its factor exp(z) is not a power of z) gave the
    # first term alone, exp(-x), which is not the function (SymPy's behaviour, a wrong representation)
    def terms(subs: MatchDict) -> list[tuple[Expr, MeijerG]]:
        return [(Integer(1), _g([], [], [0], [], z_dummy)), (exp(z_dummy), _g([], [], [0], [], z_dummy))]

    def always(subs: MatchDict) -> bool:
        return True
    key = (Erf2,)
    condition: Boolean = true
    lookup_table()[key] = [TableEntry(erf2(Integer(5), z_dummy), terms, condition, always)]
    try:
        # (erf2(5, x) is erf(x) - erf(5) by its own rule after the formula fails)
        found = rewrite_single(erf2(Integer(5), x), x, False)
        assert found is None or all(g.argument != x or C != 1 or g.bm != (0,) for C, _, g in found[0])
    finally:
        del lookup_table()[key]


def _mellin_check(f: Expr, mp_f: MpFunction, s0: Expr, points: Sequence[mpmath.mpf]) -> None:
    found = mellin_transform(f, x, s)
    assert found is not None, f
    lower, upper = found.strip
    assert (s0 > lower) is true and (s0 < upper) is true or (lower == -oo or s0 > lower) is true, (f, found.strip)
    value = _c(found.transform.xreplace({s: s0}))
    sf = _c(s0)
    with mpmath.workdps(30):
        expected = mpmath.quad(lambda t: t**(sf - 1) * mp_f(t), points)
    assert abs(value - expected) < 1e-10 * max(1, abs(expected)), (f, value, expected)


def test_mellin_kernels() -> None:
    inf = mpmath.inf
    _mellin_check(acot(x), mpmath.acot, Rational(1, 2), [0, 1, 10, 100, inf])
    _mellin_check(asinh(x), mpmath.asinh, Rational(-1, 2), [0, 1, 10, 100, inf])
    _mellin_check(asinh(x**2), lambda t: mpmath.asinh(t**2), Rational(-1, 2), [0, 1, 10, 100, inf])
    _mellin_check(acosh(x) * heaviside(x - 1), mpmath.acosh, Rational(-1, 2), [1, 2, 10, 100, inf])
    _mellin_check(acos(x) * heaviside(1 - x), mpmath.acos, Rational(1, 2), [0, 1])
    _mellin_check(acos(x**2) * heaviside(1 - x), lambda t: mpmath.acos(t**2), Rational(3, 2), [0, 1])
    _mellin_check(airyaiprime(x), lambda t: mpmath.airyai(t, 1), Rational(3, 2), [0, 1, 10, inf])
    _mellin_check(uppergamma(Rational(5, 3), x), lambda t: mpmath.gammainc(mpmath.mpf(5) / 3, t), Rational(1, 2),
                  [0, 1, 10, inf])
    _mellin_check(uppergamma(Rational(-5, 3), x), lambda t: mpmath.gammainc(-mpmath.mpf(5) / 3, t), Rational(5, 2),
                  [0, 1, 10, inf])
    _mellin_check(lowergamma(Rational(5, 3), x), lambda t: mpmath.gammainc(mpmath.mpf(5) / 3, 0, t), Rational(-1, 2),
                  [0, 1, 10, 100, inf])
    # K(-x) decays like log(x)/sqrt(x): the quadrature in log(x)
    found = mellin_transform(elliptic_k(-x), x, s)
    assert found is not None
    with mpmath.workdps(30):
        expected = mpmath.quad(lambda u: mpmath.exp(u / 4) * mpmath.ellipk(-mpmath.exp(u)), [-inf, 0, 20, inf])
    assert abs(_c(found.transform.xreplace({s: Rational(1, 4)})) - expected) < 1e-10 * abs(expected)
    _mellin_check(elliptic_k(1 - x) * heaviside(1 - x), lambda t: mpmath.ellipk(1 - t), Rational(1, 2), [0, 1])
    _mellin_check(elliptic_e(1 - x) * heaviside(1 - x), lambda t: mpmath.ellipe(1 - t), Rational(1, 2), [0, 1])
    # j_1: an oscillating integrand, compared with the transform of J_{3/2}
    found = mellin_transform(jn(1, x), x, s)
    assert found is not None
    value = _c(found.transform.xreplace({s: Rational(1, 2)}))
    expected = mpmath.sqrt(mpmath.pi / 2) * 2**(-1.0) * mpmath.gamma(0.75) / mpmath.gamma(1.75)
    assert abs(value - expected) < 1e-12
