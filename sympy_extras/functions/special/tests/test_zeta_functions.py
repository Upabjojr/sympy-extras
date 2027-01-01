"""The typed zeta, dirichlet_eta and polylog against SymPy (the oracle),
compared without letting SymPy re-evaluate the results."""
from __future__ import annotations

import itertools

import sympy

from sympy_extras._typing_sympy import as_expr as sympy_expr
from sympy_extras.core import I, Integer, Rational, Symbol, oo, zoo
from sympy_extras.interop import to_sympy
from sympy_extras.core.expr import Expr
from sympy_extras.core.numbers import nan
from sympy_extras.core.power import sqrt
from sympy_extras.functions import dirichlet_eta, polylog, zeta
from sympy_extras.functions.special.zeta_functions import bernoulli_number

x, s = Symbol('x'), Symbol('s')
n = Symbol('n', integer=True)
p = Symbol('p', positive=True)


def orders() -> list[Expr]:
    return [Integer(-3), Integer(-2), Integer(-1), Integer(0), Integer(1), Integer(2), Integer(3), Integer(4),
            Integer(6), Rational(1, 2), oo, nan, s, n, p]


def points() -> list[Expr]:
    return [Integer(1), Integer(2), Integer(3), Integer(0), Integer(-1), Integer(-2), Rational(1, 2), Rational(1, 3),
            oo, nan, x, p, 2*x]


def sympy_value(e: Expr) -> sympy.Expr:
    return sympy_expr(to_sympy(e))


def test_zeta_and_eta_match_sympy() -> None:
    different = []
    for a in orders():
        sa = sympy_value(a)
        cases = [(zeta(a), sympy.zeta(sa)), (dirichlet_eta(a), sympy.dirichlet_eta(sa))]
        for b in points():
            if b == oo and a != oo and a != nan:
                continue  # (0 for every order in SymPy: test_hurwitz_zeta_at_infinity)
            if a == oo and b != 1 and b != nan:
                continue  # (1 for every b in SymPy: sympy/sympy#31281, Z1)
            sb = sympy_value(b)
            cases.append((zeta(a, b), sympy.zeta(sa, sb)))
            if a.is_positive and b.is_integer and b.is_nonpositive:
                assert dirichlet_eta(a, b) == zoo
                continue  # (an infinite term; SymPy: nan or no value, test_values_at_singular_points)
            cases.append((dirichlet_eta(a, b), sympy.dirichlet_eta(sa, sb)))
        for ours, theirs in cases:
            if str(to_sympy(ours, evaluate=False)) != str(theirs) and not (
                    isinstance(theirs, (sympy.zeta, sympy.dirichlet_eta)) and _same_number(ours, theirs)):
                different.append((str(ours), str(theirs)))
    assert not different, different


def test_polylog_matches_sympy() -> None:
    five = sqrt(Integer(5))
    arguments: list[Expr] = points() + [I, -I, 1 + I, 1 - I, (1 - I)/2, (five - 1)/2, -(five - 1)/2,
                                        -(five + 1)/2, (3 - five)/2, Integer(2)]
    different = []
    for a, b in itertools.product(orders(), arguments):
        value, sympy_polylog = polylog(a, b), sympy.polylog(sympy_value(a), sympy_value(b))
        ours, theirs = str(to_sympy(value, evaluate=False)), str(sympy_polylog)
        if b == 1 and a.is_extended_real is True and a.is_number and a <= 1:
            # (noon round, task SF: SymPy's zeta(s) for every s; the series diverges at 1 for re(s) <= 1, where the
            # function is unbounded: polylog(0, 1) was -1/2, polylog(0, z) being z/(1 - z))
            assert value == zoo, (a, value)
            continue
        if ours != theirs and not (isinstance(sympy_polylog, sympy.polylog) and _same_number(value, sympy_polylog)):
            different.append((str(a), str(b), ours, theirs))
    assert not different, different


def _same_number(ours: Expr, theirs: sympy.Expr) -> bool:
    """Whether ``ours``, a closed form which SymPy does not give (noon round,
    task SF: ``polylog(-2, 1/2) = 6``, ``polylog(3, I) = -3*zeta(3)/32 +
    I*pi**3/32``), has the value of SymPy's unevaluated node."""
    from sympy_extras._numeric import reliable_complex
    value = reliable_complex(ours, 30)
    return value is not None and abs(value - complex(sympy.N(theirs, 30))) < 1e-25*max(1.0, abs(value))


def test_derivatives_numbers_and_bernoulli() -> None:
    sx, ss = sympy.Symbol('x'), sympy.Symbol('s')
    for ours, theirs, v, sv in [(zeta(s, x), sympy.zeta(ss, sx), x, sx), (zeta(s, x), sympy.zeta(ss, sx), s, ss),
                                (polylog(s, x**2), sympy.polylog(ss, sx**2), x, sx), (zeta(s**2), sympy.zeta(ss**2), s, ss)]:
        assert str(to_sympy(ours.diff(v), evaluate=False)) == str(theirs.diff(sv)), (ours, v)
    for e, t in [(zeta(Integer(3)), sympy.zeta(3)), (dirichlet_eta(Integer(3)), sympy.dirichlet_eta(3)),
                 (polylog(Integer(3), Rational(1, 3)), sympy.polylog(3, sympy.Rational(1, 3))),
                 (zeta(Rational(3, 2), Integer(-2) + I), sympy.zeta(sympy.Rational(3, 2), -2 + sympy.I))]:
        value = complex(sympy_value(e.evalf(20)))
        assert abs(value - complex(sympy.N(t, 20))) < 1e-14, e
    for k in range(30):
        b = bernoulli_number(k)
        assert sympy.bernoulli(k) == sympy.Rational(b.numerator, b.denominator), k


def test_expansions_at_the_argument_one_and_at_the_pole() -> None:
    # polylog(s, x) was expanded at x = 1 by its derivatives, zeta(s) + zeta(s - 1)*(x - 1) + ..., whatever s:
    # the series sum(x**n/n**s) converges at 1 only for re(s) > 1, and the function has the singular term
    # gamma(1 - s)*(-log(x))**(s - 1) there (Erdélyi 1.11 (8), (9)); checked against mpmath near 1
    import mpmath
    from sympy_extras._numeric import reliable_complex
    from sympy_extras.functions import lerchphi
    from sympy_extras.functions.special.zeta_functions import lerch_expansion_at_one
    w = Symbol('w')
    one = Integer(1)
    for order in (Rational(1, 2), Rational(-5, 2), Integer(-3), Integer(1), Integer(2), Integer(3), Rational(7, 3)):
        for shift in (Integer(1), Rational(5, 2)):
            expansion = lerch_expansion_at_one(order, shift, w, 12)
            assert expansion is not None
            for point in (Rational(9, 10), Rational(11, 10), Rational(21, 20) + I/10, Rational(21, 20) - I/10):
                found = reliable_complex(expansion, 30, {w: point})
                z = complex(mpmath.mpmathify(str(point.evalf(20)).replace('*I', 'j').replace(' ', '')))
                exact = mpmath.polylog(float(order), z) if shift == one \
                    else z**float(shift)*mpmath.lerchphi(z, float(order), float(shift))
                assert found is not None and abs(found - complex(exact)) < 1e-9*max(1.0, abs(exact))
    # (not for an order which may or may not be a positive integer, nor for a shift not known positive)
    assert lerch_expansion_at_one(s, one, w, 2) is None and lerch_expansion_at_one(Rational(1, 2), s, w, 2) is None
    assert lerch_expansion_at_one(-p, one, w, 2) is not None
    half = Rational(1, 2)
    series = polylog(half, 1 - x).series(x, 0, 2).removeO()
    for small in (Rational(1, 100), Rational(1, 1000)):
        value = reliable_complex(series, 30, {x: small})
        assert value is not None and abs(value - complex(mpmath.polylog(0.5, 1 - float(small)))) < 30*float(small)**2
    series = lerchphi(1 - x, 2, half).series(x, 0, 2).removeO()
    value = reliable_complex(series, 30, {x: Rational(1, 1000)})
    assert value is not None and abs(value - complex(mpmath.lerchphi(0.999, 2, 0.5))) < 1e-4
    # zeta(x) had no series at its pole (the limits there were zoo or not found): the Laurent series with the
    # Stieltjes constants
    series = zeta(1 + x).series(x, 0, 3).removeO()
    for small in (Rational(1, 50), Rational(-1, 50)):
        value = reliable_complex(series, 30, {x: small})
        assert value is not None and abs(value - complex(mpmath.zeta(1 + float(small)))) < 1e-5
    series = zeta(1 + x, Rational(1, 3)).series(x, 0, 2).removeO()
    value = reliable_complex(series, 30, {x: Rational(1, 100)})
    assert value is not None and abs(value - complex(mpmath.zeta(1.01, mpmath.mpf(1)/3))) < 1e-3


def test_hurwitz_zeta_at_infinity() -> None:
    # 0 for every s (in SymPy 1.14 too), so that the limits of zeta(1/2, x) and of zeta(1/2, x)/sqrt(x) at oo were 0
    import mpmath
    from sympy_extras.core import Integer, Rational, Symbol, oo, sqrt
    from sympy_extras.core.evalf import numeric_value
    from sympy_extras.core.limits import Limit, limit
    from sympy_extras.core.numbers import I
    from sympy_extras.functions import dirichlet_eta, zeta
    x, s = Symbol('x'), Symbol('s')
    half = Rational(1, 2)
    assert dirichlet_eta(half, oo) == 0 and dirichlet_eta(0, oo) == half and dirichlet_eta(-1, oo) == oo
    assert zeta(half, oo) == -oo and zeta(2, oo) == 0 and zeta(2 + I, oo) == 0
    assert zeta(s, oo) != 0 and zeta(1 + I, oo) != 0
    assert limit(zeta(half, x), x, oo) == -oo and limit(zeta(Rational(-3, 2), x)/x**2, x, oo) == -oo
    assert isinstance(limit(zeta(1 + I, x), x, oo), Limit)
    for e in (zeta(half, x)/sqrt(x), sqrt(x)*(zeta(half, x) + 2*sqrt(x)), sqrt(x)*zeta(Rational(3, 2), x),
              x*(x*zeta(2, x) - 1), x**2*zeta(3, 2*x + 1)):
        value = numeric_value(limit(e, x, oo) - e.subs(x, Integer(20000)), 100)
        assert value is not None and abs(value) < mpmath.mpf(10)**-3, e


def test_lerchphi_of_order_one_at_roots_of_unity() -> None:
    # the bug (SymPy 1.14 has it too): the expansion at z = -1, I, -I was
    # a sum of infinite zeta(1, a), nan; their poles cancel
    import mpmath
    from sympy_extras.core.evalf import numeric_value
    from sympy_extras.core.function import expand_func
    from sympy_extras.functions import lerchphi
    shift = Symbol('shift')
    for z, at in ((Integer(-1), mpmath.mpc(-1)), (I, mpmath.mpc(0, 1)), (-I, mpmath.mpc(0, -1))):
        expanded = expand_func(lerchphi(z, 1, shift))
        for point in (Rational(1, 3), Rational(-5, 7), Rational(9, 4)):
            found = numeric_value(expanded.subs(shift, point), 60)
            assert found is not None, expanded
            assert abs(complex(found) - complex(mpmath.lerchphi(at, 1, mpmath.mpf(point.p) / point.q))) < 1e-12


def test_numerical_lerchphi_of_the_alternating_series() -> None:
    # lerchphi(-1, s, a), s a positive integer, by the digamma and Hurwitz zeta functions: mpmath's lerchphi took 50 to
    # 140 ms a value, and the checks of sums with (-1)**k (which evaluate it often) minutes; the values are the same
    import mpmath
    from sympy_extras._timeout import clock
    from sympy_extras.functions.special.zeta_functions import LerchPhi
    from sympy_extras.settings import settings
    with mpmath.workdps(40):
        node = LerchPhi(Integer(-1), Integer(1), x)
        for order in (1, 2, 3):
            for a in (mpmath.mpf(1)/3 + 5, mpmath.mpf(-7)/2, mpmath.mpc(2, -3), mpmath.mpc(-5.25, 0.5)):
                values = [mpmath.mpc(-1), mpmath.mpc(order), mpmath.mpc(a)]
                found = node.numeric(values)
                assert found is not None
                assert abs(found - mpmath.lerchphi(-1, order, a)) < mpmath.mpf(10)**-35*max(1, abs(found))
        start = clock()
        for j in range(300):
            node.numeric([mpmath.mpc(-1), mpmath.mpc(1), mpmath.mpf(j)/7 + 1])
        assert clock() - start < 2*settings.time_scale


def test_hurwitz_zeta_at_nonpositive_integers_of_issue_78() -> None:
    # mpmath.zeta(s, a) is nan at an integer a <= 0 for re(s) < 0: the terms
    # before 0 (principal powers) and zeta(s), 0**(-s) being 0; the values
    # are the limits from the right in a
    import mpmath
    s0 = mpmath.mpc(-1, 1)
    eps = mpmath.mpf('1e-30')
    for a in [0, -1, -2]:
        with mpmath.workdps(40):
            reference = mpmath.zeta(s0, a + eps)
            eta = reference - 2**(1 - s0)*mpmath.zeta(s0, (a + eps + 1)/2)
        for e, ref in [(zeta(-1 + I, a), reference), (dirichlet_eta(-1 + I, a), eta)]:
            value = complex(e.evalf(20))
            assert abs(value - complex(ref)) < 1e-12, (e, value, ref)
    assert abs(complex(dirichlet_eta(-1 + I, 0).evalf()) - (-0.256715263691222 - 0.280230771876496j)) < 1e-12
    assert abs(float(dirichlet_eta(Rational(-3, 2), 0).evalf()) + 0.118680870719840) < 1e-12
    assert isinstance(zeta(2, 0).evalf(), Expr)  # a pole term: unchanged
