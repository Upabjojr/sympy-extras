"""The Struve, Anger, Weber, Lommel, Kelvin, Whittaker and parabolic
cylinder functions (task MB of the Meijer G work): values, evaluation
rules, derivatives, series, rewrites to ``hyper`` and ``meijerg``,
conjugates, printing and the Struve formula of ``hyperexpand``, every
identity checked against mpmath's own functions (an independent oracle:
mpmath sums their series or integrals, the forms here go through
``hyper``, ``meijerg`` and the core)."""
from __future__ import annotations

from typing import Callable, Optional, Sequence

import mpmath

from sympy_extras.core import I, Integer, Rational, Symbol, pi
from sympy_extras.core.evalf import numeric_value
from sympy_extras.core.expr import Expr
from sympy_extras.core.function import expand_func
from sympy_extras.core.parsing import parse
from sympy_extras.functions import (AngerJ, Conjugate, Hyper, KelvinBer, MeijerG, Piecewise, StruveH, angerj, bei, ber,
                                    besseli, besselj, conjugate, exp, hyper, kei, ker, lommels1, lommels2, meijerg,
                                    pcfd, pcfu, pcfv, struveh, struvel, webere, whitm, whitw)
from sympy_extras.functions.special._mb_common import g_function
from sympy_extras.printing import latex
from sympy_extras.simplify.hyperexpand import hyperexpand

R = Rational
z, x, nu, mu, k, m = Symbol('z'), Symbol('x'), Symbol('nu'), Symbol('mu'), Symbol('k'), Symbol('m')
p = Symbol('p', positive=True)

#: points of the cut plane: both half planes, the negative axis, the imaginary axis
POINTS: list[Expr] = [R(17, 10), R(2, 5), R(4, 5) + R(13, 10) * I, R(-6, 5) + I / 2, R(-21, 10),
                      R(-9, 10) - R(2, 5) * I, 3 * I]

#: the function here and mpmath's, by name
MPMATH: dict[str, Callable[..., mpmath.mpc]] = {
    'struveh': mpmath.struveh, 'struvel': mpmath.struvel, 'angerj': mpmath.angerj, 'webere': mpmath.webere,
    'lommels1': mpmath.lommels1, 'lommels2': mpmath.lommels2, 'ber': mpmath.ber, 'bei': mpmath.bei,
    'ker': mpmath.ker, 'kei': mpmath.kei, 'whitm': mpmath.whitm, 'whitw': mpmath.whitw, 'pcfd': mpmath.pcfd,
    'pcfv': mpmath.pcfv}
OURS: dict[str, Callable[..., Expr]] = {
    'struveh': struveh, 'struvel': struvel, 'angerj': angerj, 'webere': webere, 'lommels1': lommels1,
    'lommels2': lommels2, 'ber': ber, 'bei': bei, 'ker': ker, 'kei': kei, 'whitm': whitm, 'whitw': whitw,
    'pcfd': pcfd, 'pcfv': pcfv}


def value(e: Expr) -> mpmath.mpc:
    found = numeric_value(e, 120)
    assert found is not None, e
    return found


def oracle(name: str, args: Sequence[Expr]) -> mpmath.mpc:
    """mpmath's value of the function at exact arguments."""
    with mpmath.workprec(120):
        return mpmath.mpc(MPMATH[name](*[value(a) for a in args]))


def close(a: mpmath.mpc, b: mpmath.mpc, tolerance: float = 1e-25) -> bool:
    with mpmath.workprec(120):
        return bool(abs(a - b) <= tolerance * max(1, abs(a)))


def agrees(e: Expr, name: str, args: Sequence[Expr]) -> bool:
    return close(value(e), oracle(name, args))


#: (name, parameters) of the cases checked, noninteger, integer, negative, complex
CASES: list[tuple[str, tuple[Expr, ...]]] = []
for _order in [R(3, 10), R(-7, 10), Integer(2), Integer(0), Integer(-1), R(2, 5) + R(3, 10) * I]:
    CASES += [(name, (_order,)) for name in ('struveh', 'struvel', 'angerj', 'webere', 'ber', 'bei', 'ker', 'kei',
                                              'pcfd', 'pcfv')]
for _pair in [(R(3, 10), R(9, 10)), (R(3, 2), R(1, 4)), (R(1, 2) + I / 5, R(5, 4)), (Integer(3), Integer(1))]:
    CASES += [('lommels1', _pair), ('lommels2', _pair)]
for _pair in [(R(3, 10), R(1, 5)), (R(-11, 10), R(3, 4)), (R(1, 2) + 2 * I / 5, R(13, 10)), (Integer(-1), R(1, 2)),
              (Integer(2), Integer(1)), (R(-3, 2), Integer(1))]:
    CASES += [('whitm', _pair), ('whitw', _pair)]


def test_values_are_mpmath_values() -> None:
    for name, parameters in CASES:
        for point in POINTS[:4]:
            e = OURS[name](*parameters, point)
            assert agrees(e, name, parameters + (point,)), (name, parameters, point)


def test_evaluation_rules() -> None:
    # every rule against mpmath at a point; the forms themselves are not pinned
    t = R(7, 5) + R(1, 3) * I
    checks: list[tuple[Expr, str, tuple[Expr, ...]]] = [
        (angerj(2, t), 'angerj', (Integer(2), t)), (angerj(-3, t), 'angerj', (Integer(-3), t)),
        (webere(0, t), 'webere', (Integer(0), t)), (webere(1, t), 'webere', (Integer(1), t)),
        (angerj(R(1, 3), -t), 'angerj', (R(1, 3), -t)), (webere(R(1, 3), -t), 'webere', (R(1, 3), -t)),
        (struveh(R(-1, 2), t), 'struveh', (R(-1, 2), t)), (struveh(R(-7, 2), t), 'struveh', (R(-7, 2), t)),
        (struvel(R(-5, 2), t), 'struvel', (R(-5, 2), t)), (struveh(R(7, 2), t), 'struveh', (R(7, 2), t)),
        (struvel(R(5, 2), -t), 'struvel', (R(5, 2), -t)), (struveh(R(1, 3), -t), 'struveh', (R(1, 3), -t)),
        (struveh(2, I * t), 'struveh', (Integer(2), I * t)), (struvel(3, I * t), 'struvel', (Integer(3), I * t)),
        (lommels1(R(1, 2), R(-1, 3), -t), 'lommels1', (R(1, 2), R(1, 3), -t)),
        (lommels2(R(1, 2), R(-1, 3), t), 'lommels2', (R(1, 2), R(1, 3), t)),
        (ber(-2, t), 'ber', (Integer(-2), t)), (bei(-3, t), 'bei', (Integer(-3), t)),
        (ker(-1, t), 'ker', (Integer(-1), t)), (kei(-2, t), 'kei', (Integer(-2), t)),
        (ber(R(1, 3), -t), 'ber', (R(1, 3), -t)), (bei(R(1, 3), -t), 'bei', (R(1, 3), -t)),
        (whitw(R(1, 3), R(-1, 4), t), 'whitw', (R(1, 3), R(-1, 4), t)),
        (pcfd(3, t), 'pcfd', (Integer(3), t)), (pcfu(R(-7, 2), t), 'pcfd', (Integer(3), t))]
    for e, name, args in checks:
        assert agrees(e, name, args), (e, name, args)
    assert struveh(R(-1, 2), z) == besselj(R(1, 2), z) and struvel(R(-3, 2), z) == besseli(R(3, 2), z)
    assert angerj(3, z) == besselj(3, z) and webere(0, z) == -struveh(0, z)
    assert not struveh(R(3, 2), z).has(StruveH) and not ber(-2, z).has(Integer(-2))
    assert pcfd(0, z) == exp(-z**2 / 4)
    assert lommels1(mu, -nu, z) == lommels1(mu, nu, z) and whitw(k, -m, z) == whitw(k, m, z)


def test_values_at_zero() -> None:
    small = R(1, 10**30)
    for e, name, args in [(struveh(R(1, 3), 0), 'struveh', (R(1, 3), small)),
                          (struveh(-1, 0), 'struveh', (Integer(-1), small)),
                          (angerj(R(1, 3), 0), 'angerj', (R(1, 3), Integer(0))),
                          (webere(R(1, 3), 0), 'webere', (R(1, 3), Integer(0))),
                          (lommels1(R(1, 3), R(1, 5), 0), 'lommels1', (R(1, 3), R(1, 5), small)),
                          (ber(0, 0), 'ber', (Integer(0), Integer(0))), (bei(0, 0), 'bei', (Integer(0), Integer(0))),
                          (ber(R(1, 2), 0), 'ber', (R(1, 2), small)),
                          # (mpmath's kei(0, 0) is -inf: the limit, kei(0, x) = -pi/4 + O(x**2*log(x)))
                          (kei(0, 0), 'kei', (Integer(0), R(1, 10**8))),
                          (whitm(R(1, 3), R(1, 5), 0), 'whitm', (R(1, 3), R(1, 5), small)),
                          (pcfd(R(1, 3), 0), 'pcfd', (R(1, 3), Integer(0))),
                          (pcfv(R(1, 3), 0), 'pcfv', (R(1, 3), Integer(0))),
                          # (mpmath's pcfv(-5/2, 0) does not converge; its limit)
                          (pcfv(R(-5, 2), 0), 'pcfv', (R(-5, 2) + R(1, 10**25), Integer(0)))]:
        assert close(value(e), oracle(name, args), 1e-12), (e, name)
    assert ker(0, 0).is_infinite


def test_derivatives() -> None:
    t = R(7, 5) + R(1, 3) * I
    for name, parameters in CASES:
        e = OURS[name](*parameters, z)
        if e.diff(z).has(z) is False:
            continue
        derivative = e.diff(z).subs(z, t)
        with mpmath.workprec(120):
            f = MPMATH[name]
            values = [value(a) for a in parameters]
            expected = mpmath.diff(lambda u: f(*values, u), value(t))
        assert isinstance(derivative, Expr) and close(value(derivative), expected, 1e-20), (name, parameters)
    # the recurrence whose coefficient vanishes is not used (lommels1(mu - 1, nu - 1, z) is undefined at mu + nu = 1)
    d = lommels1(R(3, 10), R(7, 10), z).diff(z).subs(z, t)
    assert isinstance(d, Expr) and close(value(d), mpmath.diff(lambda u: mpmath.lommels1(0.3, 0.7, u), value(t)), 1e-15)


def test_rewrites_hold_on_the_whole_cut_plane() -> None:
    for name, parameters in CASES:
        e = OURS[name](*parameters, z)
        for target in (Hyper, MeijerG):
            rewritten = e.rewrite(target)
            assert isinstance(rewritten, Expr)
            if rewritten == e:
                continue
            for point in POINTS:
                assert close(value(rewritten.subs(z, point)), oracle(name, parameters + (point,)), 1e-20), \
                    (name, parameters, target.__name__, point)


def _cases_at(e: Expr, substitution: dict[Symbol, Expr]) -> Expr:
    found = e.subs(substitution)
    assert isinstance(found, Expr)
    return found


def test_rewrites_have_cases_at_isolated_parameters() -> None:
    # the generic hyper form of struveh is not defined at nu = -5/2 (a lower parameter -1): a case there
    form = struveh(nu, z).rewrite(Hyper)
    assert isinstance(form, Piecewise)
    at = _cases_at(form, {nu: R(-5, 2), z: R(3, 2)})
    assert close(value(at), oracle('struveh', (R(-5, 2), R(3, 2))))
    # webere at the integers: one of the two parts of DLMF 11.10.9 is 0*undefined there
    form = webere(nu, z).rewrite(Hyper)
    for order in [Integer(2), Integer(3), Integer(-3)]:
        at = _cases_at(form, {nu: order, z: R(3, 2)})
        assert close(value(at), oracle('webere', (order, R(3, 2)))), order
    # whitm's G-form is not defined where m + k + 1/2 is an integer <= 0
    form = whitm(k, m, z).rewrite(MeijerG)
    at = _cases_at(form, {k: R(-3, 2), m: Integer(1), z: R(1, 3) + I})
    assert close(value(at), oracle('whitm', (R(-3, 2), Integer(1), R(1, 3) + I)))
    # lommels2's G-form is not defined where mu - nu is an odd positive integer
    form = lommels2(mu, nu, z).rewrite(MeijerG)
    at = _cases_at(form, {mu: R(17, 10), nu: R(7, 10), z: R(13, 10)})
    assert close(value(at), oracle('lommels2', (R(17, 10), R(7, 10), R(13, 10))))
    # ber at the negative integers
    form = ber(nu, z).rewrite(Hyper)
    at = _cases_at(form, {nu: Integer(-3), z: R(13, 10)})
    assert close(value(at), oracle('ber', (Integer(-3), R(13, 10))))
    # no case where the parameters exclude them
    assert not isinstance(struveh(p, z).rewrite(Hyper), Piecewise)


def test_g_forms_for_the_lookup_table() -> None:
    # positive argument: a coefficient, a power and G-functions of a power of the argument
    assert struveh(nu, p).rewrite(MeijerG) \
        == (p / 2)**(nu + 1) * meijerg([0], [], [0], [R(-1, 2), -nu - R(1, 2)], p**2 / 4)
    # (G(w | ; 1/2; 0, 1/2, 0, 1/2; 1/2) with the 1/2 of the second list and one of the third cancelled)
    assert ker(0, p).rewrite(MeijerG) == meijerg([], [], [0, 0, R(1, 2)], [R(1, 2)], p**4 / 256) / 4
    assert whitw(k, m, p).rewrite(MeijerG) \
        == exp(p / 2) * meijerg([], [1 - k], [m + R(1, 2), R(1, 2) - m], [], p)
    assert pcfd(nu, p).rewrite(MeijerG) \
        == 2**(nu / 2) * exp(p**2 / 4) * meijerg([], [R(1, 2) - nu / 2], [0, R(1, 2)], [], p**2 / 2)


def test_mpmath_meijerg_with_cancelling_parameters() -> None:
    # mpmath's meijerg([[], [1]], [[1/2, 1, -1/2, 0], [1]], w) is wrong (it does not cancel the a = 1 of the
    # second list with the b = 1 of the third): the G-form of kei(2, x) was 0.6497 at x = 17/10, kei is 0.5137
    g = g_function([], [1], [R(1, 2), 1, R(-1, 2), 0], [1], Symbol('w'))
    assert g == meijerg([], [], [R(-1, 2), 0, R(1, 2)], [1], Symbol('w'))
    assert close(value(kei(2, z).rewrite(MeijerG).subs(z, R(17, 10))), oracle('kei', (Integer(2), R(17, 10))))


def _series_matches(e: Expr, n: int = 8) -> bool:
    s = e.series(x, 0, n).removeO()
    point = R(1, 20)
    return close(value(e.subs(x, point)), value(s.subs(x, point)), 1e-8)


def test_series_at_zero() -> None:
    for e in [struveh(0, x), struveh(R(1, 3), x), struvel(1, 2 * x), angerj(R(1, 3), x), webere(R(1, 2), x),
              lommels1(R(1, 2), R(1, 3), x), lommels2(R(5, 2), R(1, 3), x), ber(0, x), bei(1, x), ber(R(1, 3), x),
              ker(0, x), kei(0, x), kei(2, x), ker(R(1, 3), x), whitm(R(1, 3), R(1, 4), x),
              whitw(R(1, 3), R(1, 4), x), pcfd(R(1, 3), x), pcfv(R(1, 3), x), struveh(0, x + 1)]:
        assert _series_matches(e), e
    assert str(ber(0, x).series(x, 0, 9)) == '1 - x**4/64 + x**8/147456 + O(x**9)'


def test_conjugates() -> None:
    t = R(7, 5) + R(1, 3) * I
    for name, parameters in CASES:
        c = conjugate(OURS[name](*parameters, t))
        # the rule applies off the negative axis (no Conjugate node left) and gives the conjugate value
        assert not c.has(Conjugate), (name, parameters)
        with mpmath.workprec(120):
            expected = mpmath.conj(oracle(name, parameters + (t,)))
        assert close(value(c), expected), (name, parameters)
    # not on the cut: no rule for an argument which may be negative, unless the function is entire there
    assert isinstance(conjugate(struveh(R(1, 3), z)), Conjugate)
    assert conjugate(struveh(2, z)) == struveh(2, conjugate(z))
    assert conjugate(struveh(R(1, 3), p)) == struveh(R(1, 3), p)
    assert conjugate(angerj(nu, z)) == angerj(conjugate(nu), conjugate(z))


def test_facts() -> None:
    r = Symbol('r', real=True)
    assert struveh(R(1, 3), p).is_extended_real and struveh(2, r).is_extended_real
    assert angerj(nu, z).is_extended_real is None and struveh(R(1, 3), r).is_extended_real is None
    assert pcfd(R(1, 3), r).is_extended_real and whitw(k, R(1, 3), p).is_extended_real is None


def test_printing() -> None:
    assert str(struveh(nu, z)) == 'struveh(nu, z)' and str(whitw(k, m, z)) == 'whitw(k, m, z)'
    assert latex(struveh(nu, z)) == r'\mathbf{H}_{\nu}\left(z\right)'
    assert latex(struveh(nu, z)**2) == r'\mathbf{H}^{2}_{\nu}\left(z\right)'
    assert latex(whitm(k, m, z)) == r'M_{k,m}\left(z\right)'
    assert latex(ber(0, z)) == r'\operatorname{ber}_{0}\left(z\right)'
    assert latex(pcfv(nu, z)) == r'V\left(\nu, z\right)'
    assert parse('struveh(1, x)') == struveh(1, x) and parse('pcfu(a, x)') == pcfu(Symbol('a'), x)
    assert isinstance(parse('ber(nu, x)'), KelvinBer) and isinstance(AngerJ(nu, z), AngerJ)


def test_expand_func() -> None:
    expanded = expand_func(pcfd(-1, z))
    assert not expanded.has(pcfd(-1, z))
    assert close(value(expanded.subs(z, R(7, 5))), oracle('pcfd', (Integer(-1), R(7, 5))))


def test_hyperexpand_struve() -> None:
    # hyper([1], [3/2, b], z) stayed unexpanded; it is a struvel (DLMF 11.2.2)
    for h in [hyper([1], [R(3, 2), R(5, 2)], z), hyper([1], [R(3, 2), R(4, 3)], z), hyper([2], [R(1, 2), R(7, 4)], z),
              hyper([1], [R(3, 2), R(5, 2)], -x**2 / 4)]:
        expanded = hyperexpand(h)
        assert not expanded.has(Hyper), h
        for point in [R(7, 10), R(-13, 10), R(1, 2) + I]:
            variable = z if h.has(z) else x
            assert close(value(expanded.subs(variable, point)), value(h.subs(variable, point)), 1e-20), (h, point)
    assert hyperexpand(hyper([1], [R(3, 2), R(5, 2)], -x**2 / 4)) == 3 * pi * struveh(1, x) / (2 * x**2)
    # the half-integer orders stay elementary (they were cosh, sinh before the formula)
    assert not hyperexpand(hyper([1], [R(3, 2), 2], z)).has(struvel(R(1, 2), 2 * z))
    assert hyperexpand(hyper([1], [R(3, 2), 2], z)).atoms(StruveH) == set()


def test_unknown_parameters_keep_the_node() -> None:
    # no value at the parameters where no form is known: whitw at an integer 2*m has logarithmic terms
    form = whitw(k, m, z).rewrite(Hyper)
    assert isinstance(form, Piecewise) and form.has(whitw(k, m, z))
    ours: Optional[Expr] = whitw(k, 1, z).rewrite(Hyper)
    assert ours == whitw(k, 1, z)
