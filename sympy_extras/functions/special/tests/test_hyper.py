"""The typed hyper and meijerg against SymPy (the oracle), compared
without letting SymPy re-evaluate the results."""
from __future__ import annotations

import mpmath
import pytest
import sympy

from sympy_extras._typing_sympy import as_expr as sympy_expr
from sympy_extras.core import Integer, Rational, Symbol, oo
from sympy_extras.interop import to_sympy
from sympy_extras.core.expr import Expr
from sympy_extras.interop import from_sympy
from sympy_extras.functions import Hyper, MeijerG, hyper, meijerg

a, b, c, z, x = Symbol('a'), Symbol('b'), Symbol('c'), Symbol('z'), Symbol('x')


def sympy_value(e: Expr) -> sympy.Expr:
    return sympy_expr(to_sympy(e))


def same(ours: Expr, theirs: sympy.Basic) -> bool:
    return str(to_sympy(ours, evaluate=False)) == str(theirs)


def test_construction_and_radius_match_sympy() -> None:
    sa, sb, sc, sz = sympy.symbols('a b c z')
    cases: list[tuple[list[Expr], list[Expr], list[sympy.Expr], list[sympy.Expr]]] = [
        ([b, a], [c], [sb, sa], [sc]), ([a, c], [c], [sa, sc], [sc]), ([a, a, c], [a, c], [sa, sa, sc], [sa, sc]),
        ([], [], [], []), ([Integer(-2), a], [c], [sympy.Integer(-2), sa], [sc]), ([Integer(-2)], [Integer(-3)], [sympy.Integer(-2)], [sympy.Integer(-3)]),
        ([Integer(-3)], [Integer(-2)], [sympy.Integer(-3)], [sympy.Integer(-2)]), ([a, b, c], [Integer(1)], [sa, sb, sc], [sympy.Integer(1)]), ([a], [b, c], [sa], [sb, sc])]
    for ap, bq, sap, sbq in cases:
        ours, theirs = hyper(ap, bq, z), sympy.hyper(sap, sbq, sz)
        assert same(ours, theirs), (ours, theirs)
        assert isinstance(ours, Hyper)
        assert str(to_sympy(ours.radius_of_convergence)) == str(theirs.radius_of_convergence), ours
    ours_g = meijerg([b, a], [c], [Integer(1)], [], z)
    assert same(ours_g, sympy.meijerg([sb, sa], [sc], [1], [], sz))
    with pytest.raises(ValueError):
        meijerg([Integer(3)], [], [Integer(1)], [], z)
    with pytest.raises(ValueError):
        meijerg([oo], [], [], [], z)


def test_derivatives_numbers_round_trip() -> None:
    sa, sb, sc, sz, sx = sympy.symbols('a b c z x')
    for ours, theirs in [(hyper([a, b], [c], x**2), sympy.hyper([sa, sb], [sc], sx**2)),
                         (hyper([a, x], [c], x), sympy.hyper([sa, sx], [sc], sx)),
                         (meijerg([a], [b], [c], [], x**2), sympy.meijerg([sa], [sb], [sc], [], sx**2)),
                         (meijerg([], [b], [c], [], x), sympy.meijerg([], [sb], [sc], [], sx)),
                         (meijerg([], [], [], [b], x), sympy.meijerg([], [], [], [sb], sx))]:
        assert same(ours.diff(x), theirs.diff(sx)), ours
        assert from_sympy(to_sympy(ours)) == ours
    for ours, theirs in [(hyper([Rational(1, 2), 1], [Rational(3, 2)], Rational(1, 4)),
                          sympy.hyper([sympy.Rational(1, 2), 1], [sympy.Rational(3, 2)], sympy.Rational(1, 4))),
                         (meijerg([], [], [0], [], Rational(1, 3)), sympy.meijerg([], [], [0], [], sympy.Rational(1, 3)))]:
        assert abs(complex(sympy_value(ours.evalf(20))) - complex(sympy.N(theirs, 20))) < 1e-14, ours
    f = hyper([a, b], [c], z)
    assert same(f.subs(a, c), sympy.hyper([sympy.Symbol('c'), sympy.Symbol('b')], [sympy.Symbol('c')], sympy.Symbol('z')))


def test_meijerg_with_half_integer_parameters_has_a_value() -> None:
    # the bug: the parameters went to mpmath's meijerg as complex numbers,
    # which it compares with integers to find the poles: TypeError, so the
    # G-function (and any reliable value of an expression with it) had none
    from sympy_extras.core.evalf import numeric_value
    h = Rational(1, 2)
    g = meijerg([], [h], [Rational(-7, 2), -h, Rational(7, 2)], [], Rational(9, 100))
    value = numeric_value(g, 120)
    half = sympy.Rational(1, 2)
    expected = sympy.meijerg(((), (half,)), ((-7 * half, -half, 7 * half), ()), sympy.Rational(9, 100)).evalf(30)
    assert value is not None and abs(complex(value) - complex(expected)) < 1e-6 * abs(complex(value))


def test_meijerg_is_evaluated_on_the_sheet_of_its_polar_argument() -> None:
    # the bug: meijerg(..., polar_lift(-1 + I)**2), of argument 3*pi/2,
    # was evaluated at -2*I on the principal sheet (argument -pi/2), so
    # that G^{1,0}_{0,1}(z | 1/2) = sqrt(z)*exp(-z) came out with
    # sqrt(z) = 1 - I instead of -1 + I (SymPy's evalf does the same)
    from sympy_extras.core import I, pi
    from sympy_extras.core.evalf import numeric_value
    from sympy_extras.functions import exp_polar, polar_lift
    h = Rational(1, 2)
    for z, root in [(polar_lift(-1 + I)**2, mpmath.mpc(-1, 1)), (polar_lift(-1 - I)**2, mpmath.mpc(-1, -1)),
                    (2 * exp_polar(3 * I * pi / 2), mpmath.mpc(-1, 1)), (polar_lift(1 + I)**2, mpmath.mpc(1, 1))]:
        value = numeric_value(meijerg([], [], [h], [], z), 60)
        expected = root * mpmath.exp(-root**2)
        assert value is not None and abs(value - expected) < 1e-12, (z, value)
    # on the principal sheet nothing changes
    value = numeric_value(meijerg([], [], [h], [], Rational(1, 4)), 60)
    assert value is not None and abs(value - mpmath.mpf(1) / 2 * mpmath.exp(-mpmath.mpf(1) / 4)) < 1e-12


def test_polar_arguments_are_unpolarified_where_single_valued() -> None:
    # the bug: hyper kept exp_polar(I*pi) where SymPy's hyper.eval writes
    # -1 (p <= q, or p = q + 1 and |z| <= 1), so that simplify, through a
    # hyperexpand which found no formula, returned a polar number which
    # the Marichev-Adamchik method then refused as an unresolved branch
    from sympy_extras.core import I, pi
    from sympy_extras.functions import exp_polar
    w = exp_polar(I * pi)
    assert hyper([Rational(1, 6)], [Rational(1, 2)], w) == hyper([Rational(1, 6)], [Rational(1, 2)], -1)
    assert hyper([1, 1], [2], w) == hyper([1, 1], [2], -1)
    # p = q + 2: multivalued, the polar number stays (as in SymPy)
    assert hyper([1, 1, 1], [2], w).args[-1] == w


def test_meijerg_convergence_quantities_match_sympy() -> None:
    # nu, delta and get_period, used by the Meijer G-function integrator
    h, third, zero, one = Rational(1, 2), Rational(1, 3), Integer(0), Integer(1)
    cases: list[tuple[list[Expr], list[Expr], list[Expr], list[Expr]]] = [
        ([a], [], [b, zero], [h]), ([], [], [h], [zero]), ([one], [], [h, third], []), ([], [], [zero, one], []),
        ([third], [h], [h], [third])]
    for an, aother, bm, bother in cases:
        g = meijerg(an, aother, bm, bother, z)
        assert isinstance(g, MeijerG)
        expected = sympy.meijerg([to_sympy(e) for e in an], [to_sympy(e) for e in aother],
                                 [to_sympy(e) for e in bm], [to_sympy(e) for e in bother], to_sympy(z))
        assert to_sympy(g.nu) == expected.nu
        assert to_sympy(g.delta) == expected.delta
        assert to_sympy(g.get_period()) == expected.get_period()
        assert tuple(to_sympy(e) for e in g.ap) == tuple(expected.ap)
        assert tuple(to_sympy(e) for e in g.bq) == tuple(expected.bq)


def test_meijerg_xreplace_and_is_constant() -> None:
    # issue #25: x**2*meijerg(..., x**-2)*besselj(0, x) is not constant;
    # rebuilding the node by xreplace raised TypeError
    from sympy_extras.functions import besselj
    h = Rational(1, 2)
    g = meijerg((h, h), (1, Rational(3, 2), Rational(3, 2), 2), (h, 1, 1), (1,), x**-2)
    assert isinstance(g.xreplace({x: Integer(2)}), MeijerG)
    assert str(g.xreplace({x: Integer(2)})) == \
        'meijerg(((1/2, 1/2), (1, 3/2, 3/2, 2)), ((1/2, 1, 1), (1,)), 2**(-2))'
    assert (x**2*g*besselj(0, x)).is_constant(x) is False


def test_expansion_at_the_singular_point_one() -> None:
    # hyper had its leading term at 1 only: the limit of hyper((1/2, 1/2), (1,), x) + log(1 - x)/pi at 1
    # stayed. The terms of the expansion in w = 1 - z below an order, against the function on both sides of
    # 1 (w < 0 is the cut, where the function is the limit from below): the rest is of the order asked
    import mpmath
    from sympy_extras.core.expr import as_expr
    from sympy_extras.functions import log
    from sympy_extras.core import pi
    w = Symbol('w')
    R = Rational
    cases: list[tuple[tuple[Rational, Rational], Rational, int]] = [
        ((R(1, 2), R(1, 2)), Integer(1), 2), ((R(1, 3), R(1, 2)), Integer(2), 2), ((Integer(1), Integer(1)), Integer(3), 3),
        ((Integer(1), Integer(1)), R(3, 2), 1), ((R(1, 2), R(3, 2)), Integer(1), 1), ((R(-1, 2), R(1, 2)), Integer(1), 2),
        ((R(1, 3), R(1, 4)), R(1, 5), 1), ((R(5, 2), R(3, 2)), Integer(2), 1), ((R(1, 2), R(3, 2)), R(5, 2), 2),
        ((R(-1, 2), R(1, 3)), R(5, 6), 2), ((Integer(1), Integer(2)), Integer(2), 1)]
    with mpmath.workdps(30):
        for ap, lower, order in cases:
            expansion = Hyper(ap, (lower,), 1 - w).expansion_at_one(w, Integer(order))
            assert expansion is not None
            for side in (1, -1):
                errors: list[float] = []
                for digits in (3, 6):
                    at = Rational(side, 10**digits)
                    value = mpmath.hyp2f1(mpmath.mpf(ap[0].p)/ap[0].q, mpmath.mpf(ap[1].p)/ap[1].q,
                                          mpmath.mpf(lower.p)/lower.q, 1 - mpmath.mpf(at.p)/at.q)
                    approximation = complex(as_expr(expansion.subs(w, at)).evalf(30))
                    errors.append(abs(complex(value) - approximation)/float(abs(at))**(order - 0.5))
                # (the rest over w**(order - 1/2) tends to 0)
                assert errors[1] < 0.15*errors[0] + 1e-20, (ap, lower, side, errors)
    # the constant after the logarithm: C*(2*psi(1) - psi(a) - psi(b))
    first = Hyper((R(1, 2), R(1, 2)), (1,), 1 - w).expansion_at_one(w, Integer(1))
    assert first is not None and (first - (4*log(2) - log(w))/pi).expand() == 0
    # p > 2: the value and the derivatives at 1 below the excess, the logarithm of an integer excess; no more
    f = Hyper((1, 1, 1), (2, 2), 1 - w)
    assert f.expansion_at_one(w, R(1, 2)) == pi**2/6 and f.expansion_at_one(w, Integer(1)) == pi**2/6 + w*log(w)
    # (the term of w was not known: polylog(2, z)/z has -1 + pi**2/6 there)
    assert f.expansion_at_one(w, Integer(2)) == pi**2/6 + w*log(w) + w*(pi**2/6 - 1)
    with mpmath.workdps(30):
        for at in (mpmath.mpf(10)**-4, -mpmath.mpf(10)**-4):
            # (polylog(2, z)/z)
            value = mpmath.polylog(2, 1 - at)/(1 - at)
            assert abs(value - mpmath.pi**2/6 - at*mpmath.log(at)) < 3*abs(at)
    g = Hyper((R(1, 3), R(1, 2), 1), (2, R(5, 2)), 1 - w)
    # (the excess is 8/3)
    assert g.expansion_at_one(w, Integer(3)) is not None and g.expansion_at_one(w, Integer(4)) is not None
    # (a parameter common to the two lists is cancelled: a 3F2 of the excess 0)
    assert Hyper((1, 1, 1, 1), (R(3, 2), R(3, 2), 1), 1 - w).expansion_at_one(w, Integer(1)) == \
        Hyper((1, 1, 1), (R(3, 2), R(3, 2)), 1 - w).expansion_at_one(w, Integer(1))
    # the constant of a 4F3 of an integer excess (it was not known: None), the series of the gamma quotients
    # (test_constants_of_integer_excess_for_p_above_3)
    assert Hyper((1, 1, 1, 1), (R(4, 3), R(4, 3), R(4, 3)), 1 - w).expansion_at_one(w, Integer(1)) is not None
    # the values at 1
    assert Hyper((1, 1), (3,), 1).value_at_one() == 2 and Hyper((1, 1, 1), (2, 2), 1).value_at_one() == pi**2/6
    assert Hyper((1, 1), (2,), 1).value_at_one() is None and Hyper((1, 1), (3,), R(1, 2)).value_at_one() is None
    # parameters which are not constant
    assert Hyper((1, x), (3,), 1 - w).expansion_at_one(w, Integer(1)) is None


def _series_near_one(ap: tuple[Rational, ...], bq: tuple[Rational, ...], at: Rational) -> mpmath.mpf:
    """``hyper(ap, bq, 1 - at)`` by its series (mpmath answers 0.0 for some parameters next to 1)."""
    z = 1 - mpmath.mpf(at.p)/at.q
    total, term, k = mpmath.mpf(0), mpmath.mpf(1), 0
    while k < 200 or abs(term) > mpmath.mpf(10)**-25*abs(total)*(1 - z):
        total += term
        ratio = z/(k + 1)
        for a in ap:
            ratio *= mpmath.mpf(a.p)/a.q + k
        for b in bq:
            ratio /= mpmath.mpf(b.p)/b.q + k
        term *= ratio
        k += 1
    return total


def test_every_term_at_the_singular_point_one_for_p_above_2() -> None:
    # hyper((1, 1, 1), (2, 2), 1 - w) had its terms up to w*log(w) only (the limit of (hyper((1, 1, 1),
    # (2, 2), x) - pi**2/6)/(1 - x) at 1 stayed): the terms of p > 2 come from the differential equation
    # at its singular point, with the constants of a function of a larger excess (the values of its
    # derivatives at 1) and Buehring's constant of a 3F2 of the excess 0. Against the series next to 1:
    # the rest is of the order asked (parameters of both signs, every kind of excess)
    import mpmath
    from sympy_extras.core.expr import as_expr
    from sympy_extras.functions import log
    from sympy_extras.core import pi
    w = Symbol('w')
    R = Rational
    one, two = Integer(1), Integer(2)
    cases: list[tuple[tuple[Rational, ...], tuple[Rational, ...], int]] = [
        # 3F2: the excess 1, 0, 2, 3, -1, -1 (integers), 1/3, -7/6, 13/6, 0
        ((one, one, one), (two, two), 3), ((one, one, R(1, 2)), (R(3, 2), one), 2),
        ((R(1, 2), R(1, 3), one), (R(11, 6), two), 4), ((R(1, 2), one, R(3, 2)), (two, Integer(4)), 5),
        ((two, R(3, 2), R(5, 2)), (Integer(3), two), 1), ((R(1, 2), R(-1, 2), R(3, 2)), (R(-1, 2), one), 1),
        ((R(1, 2), R(1, 2), one), (R(4, 3), one), 2), ((two, R(3, 2), R(2, 3)), (one, two), 1),
        ((R(1, 3), R(1, 2), one), (two, two), 4), ((R(1, 2), R(-1, 2), R(3, 2)), (R(-1, 3), R(11, 6)), 2),
        # 4F3 of an excess which is no integer: -3/2
        ((one, two, R(3, 2), two), (one, R(5, 2), R(3, 2)), 1)]
    with mpmath.workdps(25):
        for ap, bq, order in cases:
            expansion = Hyper(ap, bq, 1 - w).expansion_at_one(w, Integer(order))
            assert expansion is not None, (ap, bq)
            errors: list[float] = []
            for at in (R(1, 20), R(1, 320)):
                approximation = mpmath.mpmathify(str(as_expr(expansion.subs(w, at)).evalf(20)))
                errors.append(float(abs(_series_near_one(ap, bq, at) - approximation))/float(at)**(order - 0.5))
            # (the rest over w**(order - 1/2) tends to 0)
            assert errors[1] < 0.5*errors[0] + 1e-15, (ap, bq, errors)
    # polylog(2, z)/z, whose expansion is elementary
    found = Hyper((1, 1, 1), (2, 2), 1 - w).expansion_at_one(w, Integer(3))
    assert found is not None
    expected = pi**2/6 + w*log(w) + w*(pi**2/6 - 1) + 3*w**2*log(w)/2 + w**2*(pi**2/6 - R(5, 4))
    assert (found - expected).expand() == 0
    # the constant below the excess is the value at 1 as value_at_one writes it (it cancels in a limit)
    h = Hyper((one, one, R(1, 2)), (two, R(3, 2)), 1 - w)
    found = h.expansion_at_one(w, Integer(2))
    assert found is not None and found.as_independent(w, as_Add=True)[0] == Hyper((one, one, R(1, 2)), (two, R(3, 2)), 1).value_at_one()
    # p > 3 and an integer excess: the terms below the constant, with the logarithm (the constant was not
    # known and the terms ended there: test_constants_of_integer_excess_for_p_above_3)
    f = Hyper((1, 1, 1, 1), (2, 2, 2), 1 - w)
    found = f.expansion_at_one(w, Integer(2))
    assert found is not None and found.coeff(w**2*log(w)) == R(-1, 2)
    # (the excess -1: the pole; the rest is a logarithm)
    ap4, bq4 = (one, one, R(3, 2), R(3, 2)), (two, R(5, 4), R(3, 4))
    found = Hyper(ap4, bq4, 1 - w).expansion_at_one(w, Integer(0))
    assert found is not None
    with mpmath.workdps(25):
        differences = [_series_near_one(ap4, bq4, at) - mpmath.mpmathify(str(as_expr(found.subs(w, at)).evalf(20)))
                       for at in (R(1, 10), R(1, 80), R(1, 640))]
        steps = (differences[1] - differences[0], differences[2] - differences[1])
        assert abs(steps[1] - steps[0]) < abs(steps[0])/4 and abs(steps[0]) < 10
    # (the engine gives the logarithm and the constant at the next order: the rest tends to 0)
    from sympy_extras.functions.special._hyper_at_one import frobenius_at_one
    whole = frobenius_at_one(ap4, bq4, w, Integer(1))
    assert whole is not None and whole.logarithmic and whole.terms.has(log(w))
    with mpmath.workdps(25):
        differences = [_series_near_one(ap4, bq4, at) - mpmath.mpmathify(str(as_expr(whole.terms.subs(w, at)).evalf(20)))
                       for at in (R(1, 10), R(1, 80), R(1, 640))]
        assert abs(differences[2]) < abs(differences[1])/4 < abs(differences[0])/16 < 1


def test_constants_of_integer_excess_for_p_above_3() -> None:
    # hyper(ap, bq, 1 - w) for p > 3 and an integer excess was expanded below the exponent max(s, 0) only:
    # the constant of the function of the excess 0 was not known (None). It is 1 + C*Sum(g(n) - 1/n) with
    # the gamma quotients g, a Sum which is evaluated by the expansion of g in 1/n
    from sympy_extras.concrete.expr_with_limits import Sum
    from sympy_extras.core.evalf import numeric_value
    from sympy_extras.functions.special._hyper_at_one import _excess_zero_constant
    from sympy_extras.core.expr import as_expr
    from sympy_extras.functions import log
    from sympy_extras.functions.special.gamma_functions import digamma, gamma
    w = Symbol('w')
    R = Rational
    one = Integer(1)

    def number(e: Expr) -> mpmath.mpf:
        value = numeric_value(e, 140)
        assert value is not None
        return mpmath.re(value)

    with mpmath.workdps(40):
        # the function of the docstring of _hyper_at_one, whose limit near 1 is 0.93800430819
        ap, bq = (R(1, 2), R(1, 3), R(3, 4), R(5, 4)), (R(7, 6), one, R(2, 3))
        found = Hyper(ap, bq, 1 - w).expansion_at_one(w, Integer(1))
        assert found is not None and found.has(Sum)
        constant = as_expr(found.subs(log(w), 0))
        assert abs(number(constant) - mpmath.mpf('0.938004308181564178028742499817203915398')) < mpmath.mpf(10)**-36
        errors = [abs(_series_near_one(ap, bq, at) - number(as_expr(found.subs(w, at))))
                  for at in (R(1, 100), R(1, 1000))]
        assert errors[1] < errors[0]/5 and errors[1] < 1e-3
        # a closed form: hyper((1, 1, 1, 1), (2, 2, 2), z) is polylog(3, z)/z, whose term of w**2 is
        # zeta(3) + 3/4 - pi**2/4 (the series there is that of (n + 2)/(n + 1)**2 - 1/n: pi**2/6 - 2)
        f = Hyper((1, 1, 1, 1), (2, 2, 2), 1 - w)
        third = f.expansion_at_one(w, Integer(3))
        assert third is not None and third.coeff(w**2*log(w)) == R(-1, 2)
        second = f.expansion_at_one(w, Integer(2))
        assert second is not None
        rest = as_expr((third - second + w**2*log(w)/2).expand().subs(w, 1))
        assert abs(number(rest) - (mpmath.zeta(3) + mpmath.mpf(3)/4 - mpmath.pi**2/4)) < mpmath.mpf(10)**-36
        # the series for p = 2 is 2*psi(1) - psi(a) - psi(b), and for p = 3 Buehring's constant
        index = Symbol('n', integer=True, positive=True)
        for a, b in ((R(1, 2), R(1, 2)), (R(1, 3), R(5, 4)), (R(-1, 2), R(7, 3))):
            series = Sum(gamma(index + a)*gamma(index + b)/(gamma(index + a + b)*gamma(index + 1)) - 1/index, (index, 1, oo))
            exact = 2*digamma(one) - digamma(a) - digamma(b) - gamma(a)*gamma(b)/gamma(a + b)
            assert abs(number(series) - number(exact)) < mpmath.mpf(10)**-36, (a, b)
        for ap3, bq3 in (((R(1, 2), R(1, 3), R(3, 4)), (one, R(7, 12))), ((R(1, 4), R(2, 3), R(3, 2)), (R(5, 4), R(7, 6)))):
            buehring = _excess_zero_constant(ap3, bq3)
            general = _excess_zero_constant(ap3 + (R(5, 7),), bq3 + (R(5, 7),))
            assert buehring is not None and general is not None and general.has(Sum)
            assert abs(number(buehring) - number(general)) < mpmath.mpf(10)**-36, (ap3, bq3)
        # the excess 1, 2, -1 and p = 5: the rest of the terms below w**2 is of the order w**2*log(w)
        cases: list[tuple[tuple[Rational, ...], tuple[Rational, ...]]] = [
                 ((R(1, 2), R(1, 3), R(3, 4), R(5, 4)), (R(7, 6), Integer(2), R(2, 3))),
                 ((R(1, 2), R(4, 3), R(3, 4), R(5, 4)), (R(7, 6), one, R(2, 3))),
                 ((R(1, 2), R(1, 3), R(3, 4), R(5, 4), R(1, 5)), (R(7, 6), one, R(2, 3), R(11, 5))),
                 ((one, one, one, one), (R(4, 3), R(4, 3), R(4, 3)))]
        for upper, lower in cases:
            found = Hyper(upper, lower, 1 - w).expansion_at_one(w, Integer(2))
            assert found is not None, (upper, lower)
            errors = [abs(_series_near_one(upper, lower, at) - number(as_expr(found.subs(w, at))))
                      for at in (R(1, 100), R(1, 1000))]
            assert errors[1] < errors[0]/40 and errors[1] < 1e-5, (upper, lower, errors)


def test_terminating_series_are_summed_exactly() -> None:
    # hyper((-3, -3/2), (-1/2,), -1) is exactly 0 and had no numerical value (mpmath: hypsum did not converge)
    import random
    from fractions import Fraction
    from sympy_extras.core.evalf import numeric_value
    half = Rational(1, 2)
    for e in (hyper((-3, -3*half), (-half,), -1), -2*hyper((-3, -3*half), (-half,), -1)/3):
        value = numeric_value(e, 60)
        assert value is not None and abs(value) < 1e-15, e
    rng = random.Random(5)

    def rational() -> Fraction:
        return Fraction(rng.randint(-9, 9), rng.randint(1, 4))
    for _ in range(60):
        degree = rng.randint(0, 9)
        upper = [Fraction(-degree), rational()]
        # (also -degree and below, where each of the terms is a number)
        lower = [Fraction(-degree - rng.randint(0, 2)) if rng.random() < 0.4 else rational() + Fraction(1, 7)]
        z = rational()
        degree = min(-a.numerator for a in upper if a.denominator == 1 and a <= 0)
        term, total = Fraction(1), Fraction(1)
        for j in range(degree):
            term *= (upper[0] + j)*(upper[1] + j)*z/((lower[0] + j)*(j + 1))
            total += term
        ap, bq = [[Rational(c.numerator, c.denominator) for c in p] for p in (upper, lower)]
        value = numeric_value(Hyper(ap, bq, Rational(z.numerator, z.denominator)), 80)
        expected = mpmath.mpf(total.numerator)/total.denominator
        assert value is not None and abs(value - expected) <= 1e-13*(1 + abs(expected)), (upper, lower, z)
    # a term 1/0: no finite value
    undefined = numeric_value(Hyper([Integer(-3), half], [Integer(-2)], Integer(2)), 60)
    assert undefined is None or not mpmath.isfinite(undefined)


def test_equal_nonpositive_integer_parameters_are_not_cancelled() -> None:
    # the bug: hyper((0,), (0,), z) was hyper((), (), z), exp(z), where the series ends at its first term, 1 (mpmath
    # agrees, and the sum of (-1)**k*binomial(n, k)/RisingFactorial(a, k) from 0 to n, hyper((-n,), (a,), 1), is 1
    # at a = 0, n = 0); SymPy cancels them as well
    from sympy_extras._numeric import reliable_value
    from sympy_extras.simplify.hyperexpand import hyperexpand
    for ap, bq in (([Integer(0)], [Integer(0)]), ([Integer(-1)], [Integer(-1)]), ([Integer(-2), Integer(3)], [Integer(-2)])):
        h = hyper(ap, bq, z)
        assert isinstance(h, Hyper) and len(h.ap) == len(ap), h
        assert h.radius_of_convergence == oo, h
        for value in (Rational(1, 2), Integer(2)):
            expected = mpmath.hyper([int(p) for p in ap], [int(p) for p in bq], float(value))
            at = hyper(ap, bq, value)
            assert abs(float(sympy_value(hyperexpand(at))) - expected) < 1e-12, at
            numeric = reliable_value(at, 20)
            assert numeric is not None and abs(float(sympy_value(numeric)) - expected) < 1e-12, at
    # (the parameters which may be equal to others stay cancelled as in SymPy)
    cancelled = hyper([a, Integer(1)], [a], z)
    assert isinstance(cancelled, Hyper) and len(cancelled.ap) == 1
