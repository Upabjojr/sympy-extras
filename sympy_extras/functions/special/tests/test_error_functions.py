"""The typed error functions against SymPy (the oracle), compared without
letting SymPy re-evaluate the results."""
from __future__ import annotations

from typing import Callable

import sympy

from sympy_extras._typing_sympy import as_expr as sympy_expr
from sympy_extras.core import I, Integer, Rational, Symbol, oo, pi
from sympy_extras.interop import to_sympy
from sympy_extras.core.expr import Expr
from sympy_extras.core.numbers import Float, nan
from sympy_extras.functions import Erf, Erfc, Erfi, erf, erfc, erfcinv, erfi, erfinv

x, y = Symbol('x'), Symbol('y')
r = Symbol('r', real=True)
p = Symbol('p', positive=True)

FUNCTIONS: list[tuple[Callable[[Expr], Expr], Callable[[sympy.Expr], sympy.Expr]]] = [
    (erf, sympy.erf), (erfc, sympy.erfc), (erfi, sympy.erfi), (erfinv, sympy.erfinv), (erfcinv, sympy.erfcinv)]


def values() -> list[Expr]:
    base: list[Expr] = [Integer(0), Integer(1), Integer(-1), Integer(2), Rational(1, 2), Float('0.25'), oo, -oo, nan,
                        I*oo, -I*oo, I, x, -x, 2*x, -2*x, I*x, -I*x, r, -r, p, -p, x + y, -x - y, 1 - x]
    return base + [erfinv(x), erfcinv(x), erf(r), -erf(r), erf(x), I*erfinv(x), I*erfcinv(x)]


def sympy_value(e: Expr) -> sympy.Expr:
    return sympy_expr(to_sympy(e))


def test_values_match_sympy() -> None:
    different = []
    for a in values():
        sa = sympy_value(a)
        for ours_f, theirs_f in FUNCTIONS:
            ours, theirs = str(to_sympy(ours_f(a), evaluate=False)), str(theirs_f(sa))
            if ours != theirs:
                different.append((ours_f.__name__, str(a), ours, theirs))
    # erfcinv of a float is evaluated here; SymPy has no numerical erfcinv
    accepted = [d for d in different if d[0] == 'erfcinv' and isinstance(sympy_value(Float(d[1])), sympy.Float)]
    assert different == accepted and len(accepted) == 1, different


def test_facts_and_parts_agree_with_sympy() -> None:
    for a in values():
        for node, s in [(Erf(a), sympy.erf(sympy_value(a), evaluate=False)),
                        (Erfc(a), sympy.erfc(sympy_value(a), evaluate=False)),
                        (Erfi(a), sympy.erfi(sympy_value(a), evaluate=False))]:
            for name in ['real', 'extended_real', 'finite', 'zero', 'positive', 'negative']:
                got = node._ask(name)
                if isinstance(node, Erfc) and node._ask('real') and name in ('zero', 'positive', 'negative'):
                    # sympy/sympy#32168 EC21: erfc of a real argument is positive (SymPy does not say;
                    # erfc(10**400) > 0 raised through mpmath's OverflowError)
                    assert {'zero': s.is_zero, 'positive': s.is_positive, 'negative': s.is_negative}[name] in \
                        (None, name == 'positive'), (node, name)
                    assert got == (name == 'positive'), (node, name)
                    continue
                if got is not None:
                    assert got == getattr(s, 'is_' + name), (node, name)
    for e in [erf(x + I*y), erfc(r), erfi(2 + I*r), erf(I*x)]:
        ours = tuple(str(to_sympy(part, evaluate=False)) for part in e.as_real_imag())
        theirs = tuple(str(part) for part in sympy_value(e).as_real_imag())
        assert ours == theirs, e


def test_derivatives_and_numbers() -> None:
    sx = sympy.Symbol('x')
    for f, g in FUNCTIONS:
        assert str(to_sympy(f(x**2).diff(x), evaluate=False)) == str(g(sx**2).diff(sx)), f
        for value in [Rational(1, 3), Rational(3, 5)]:
            ours = complex(sympy_value(f(value).evalf(20)))
            if f is erfcinv:
                theirs = complex(sympy.N(sympy.erfinv(1 - sympy_value(value)), 20))
            else:
                theirs = complex(sympy.N(g(sympy_value(value)), 20))
            assert abs(ours - theirs) < 1e-14, (f, value)
    assert str(erf(Float('0.5'))) == str(sympy.erf(sympy.Float('0.5'))) and erfc(pi).is_real is True


def test_ei_of_a_polar_negative_argument_is_above_the_cut() -> None:
    # Ei(x*exp_polar(I*pi)) evaluated as Ei(-x), without the I*pi of the
    # branch above the cut (SymPy's Ei._eval_evalf adds it): the Meijer
    # G-function antiderivative of expint(1, x) failed its check
    from sympy_extras._numeric import reliable_value
    from sympy_extras.functions import Ei, exp_polar
    value = reliable_value(Ei(Rational(7, 10) * exp_polar(I * pi)), 15)
    expected = sympy.Ei(sympy.Rational(7, 10) * sympy.exp_polar(sympy.I * sympy.pi)).evalf(20)
    assert value is not None and abs(complex(value) - complex(expected)) < 1e-12
    value = reliable_value(Ei(-Rational(7, 10)), 15)
    assert value is not None and abs(complex(value) - complex(sympy.Ei(-sympy.Rational(7, 10)).evalf(20))) < 1e-12


def sympy_free(e: object) -> Expr:
    assert isinstance(e, Expr)
    return e


def test_expint_at_infinity() -> None:
    # sympy/sympy#31275 V307, seventh pass: expint(1, x).series(x, oo) raised PoleError('Asymptotic expansion
    # of ChiNode around [oo] is not implemented.'): the series of expint with an integer order was that of
    # its rewriting with Shi - Chi, also at an argument going to infinity, where the class has the
    # expansion exp(-z)/z*sum((-1)**k*(nu)_k/z**k) (DLMF 8.20.2). SymPy 1.14 raises the same PoleError
    import mpmath
    from sympy_extras.core.limits import limit
    from sympy_extras.core.order import Order
    from sympy_extras.functions import exp, expint
    x = Symbol('x')
    assert expint(1, x).series(x, oo, 3) == exp(-x)/x*(1 - 1/x + 2/x**2 + Order(1/x**3, (x, oo)))
    assert expint(3, x).series(x, oo, 3) == exp(-x)/x*(1 - 3/x + 12/x**2 + Order(1/x**3, (x, oo)))
    assert expint(1, x).series(x, oo).has(Order(1/x**6, (x, oo)))
    for nu in (1, 2, 3):
        series = expint(nu, x).series(x, oo, 5)
        without = sympy_free(series.replace(lambda node: isinstance(node, Order), lambda node: Integer(0)).subs(x, 40))
        assert abs(complex(without.evalf(25))/complex(mpmath.expint(nu, 40)) - 1) < 1e-4, nu
    assert limit(x*exp(x)*expint(1, x), x, oo) == 1 and limit(expint(1, x), x, oo) == 0
    # at 0 as before
    assert expint(2, x).series(x, 0, 2).removeO().subs(x, Rational(1, 100)).evalf(10) is not None
    # an order which grows with the argument has not this expansion (expint(x, x) is exp(-x)/(2*x)*(1 + ...),
    # and (1 + 1/x + O(x**(-3)))*exp(-x)/x was returned; SymPy 1.14 returns it): refused
    refused = False
    try:
        found = expint(x, x).series(x, oo, 3)
    except (NotImplementedError, ValueError):
        refused = True
    assert refused or found == expint(x, x)
    with mpmath.workdps(30):
        assert abs(50*mpmath.exp(50)*mpmath.expint(50, 50) - 0.5) < 0.01


def test_erf2_of_two_numbers_where_erf_is_near_one() -> None:
    # audit of 2026-12-19: erf2(x, y) was erf(y) - erf(x) at the working precision, 0.0 for erf2(55/2, 12) =
    # -1.36e-64 (erf(12) and erf(55/2) are 1 to 64 digits) and for erf2(1/3, 1/3 + 10**-30) = 1.0097e-30
    import mpmath
    from sympy_extras.core import I, Integer, Rational
    from sympy_extras.core.evalf import to_complex
    from sympy_extras.functions import Erf2, erf2
    with mpmath.workdps(100):
        third = mpmath.mpf(1)/3
        cases = [(Rational(55, 2), Integer(12), mpmath.erfc(27.5) - mpmath.erfc(12)),
                 (Integer(-12), Rational(-55, 2), mpmath.erfc(27.5) - mpmath.erfc(12)),
                 (Rational(1, 3), Rational(1, 3) + Rational(1, 10**30), mpmath.erf(third + mpmath.mpf(10)**-30) - mpmath.erf(third)),
                 (2 + I, 3 - I, mpmath.erf(3 - 1j) - mpmath.erf(2 + 1j))]
    for x, y, expected in cases:
        for node in (erf2(x, y), Erf2(x, y)):
            value = to_complex(node.evalf(20))
            assert abs(value - complex(expected)) <= 1e-15*abs(complex(expected)), (x, y)


def test_ei_series_from_the_left_of_a_real_argument_is_real() -> None:
    # the bug: Ei is real on the negative half-line, and its series at a real argument with a negative
    # leading coefficient, of unknown sign as an expression (-sin(x) on the positive dummy of the left side),
    # had the I*pi of the logarithm: Ei(sin(x)).series(x, 0, 3, '-') was I*pi + EulerGamma + log(-x) + ...
    from sympy_extras.core.evalf import numeric_value
    from sympy_extras.core.numbers import EulerGamma
    from sympy_extras.core.order import order
    from sympy_extras.functions import Ei, log, sin, tan
    assert Ei(sin(x)).series(x, 0, 3, '-') == EulerGamma + log(-x) + x + x**2/12 + order(x**3, x)
    for e in (Ei(sin(x)), Ei(tan(x) + x**2), Ei(x - x**3)):
        found = e.series(x, 0, 4, '-').removeO()
        value = numeric_value((e - found).subs(x, Rational(-1, 10**6)), 60)
        assert value is not None and abs(value) < 1e-10, (e, found)
