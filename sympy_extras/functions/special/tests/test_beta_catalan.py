"""The typed beta and catalan against SymPy (the oracle), compared
without letting SymPy re-evaluate the results."""
from __future__ import annotations

import itertools

import mpmath
import sympy

from sympy_extras._typing_sympy import as_expr as sympy_expr
from sympy_extras.core import I, Integer, Rational, Symbol, oo
from sympy_extras.interop import to_sympy
from sympy_extras.core.expr import Expr
from sympy_extras.core.numbers import Float, nan, zoo
from sympy_extras.functions import Beta, Catalan, beta, catalan

x, y = Symbol('x'), Symbol('y')
n = Symbol('n', integer=True)
m = Symbol('m', integer=True, nonnegative=True)
p = Symbol('p', positive=True)
q = Symbol('q', noninteger=True, negative=True)


def values() -> list[Expr]:
    return [Integer(0), Integer(1), Integer(2), Integer(3), Integer(-1), Integer(-2), Integer(-5), Rational(1, 2),
            Rational(3, 2), Rational(-1, 2), Rational(-3, 2), Rational(5, 2), Float('2.5'), oo, nan, I, x, n, m, p, q]


def sympy_value(e: Expr) -> sympy.Expr:
    return sympy_expr(to_sympy(e))


def test_catalan_matches_sympy() -> None:
    different = []
    for a in values():
        ours, theirs = str(to_sympy(catalan(a), evaluate=False)), str(sympy.catalan(sympy_value(a)))
        if ours != theirs:
            different.append((str(a), ours, theirs))
    assert not different, different


def _is_pole(a: Expr, b: Expr) -> bool:
    def nonpositive_integer(v: Expr) -> bool:
        return isinstance(v, Integer) and v.p <= 0
    total = a + b
    return (nonpositive_integer(a) or nonpositive_integer(b)) and total.is_Number and not nonpositive_integer(total)


def test_beta_at_its_poles() -> None:
    # sympy/sympy#31275 (V93): beta(5, -3) = gamma(5)*gamma(-3)/gamma(2) is a pole, not a real number
    assert beta(Integer(5), Integer(-3)) == zoo and beta(Integer(-1), Rational(1, 2)) == zoo
    assert Beta(Integer(5), Integer(-3)).is_real is False and Beta(Integer(5), Integer(-3)).is_finite is False
    assert abs(mpmath.beta(5, mpmath.mpf(-3) + mpmath.mpf(10)**-8)) > 1e8
    # the poles of the numerator cancelled by one of the denominator: not decided here
    assert beta(Integer(2), Integer(-3)) == Beta(Integer(2), Integer(-3))
    assert beta(Integer(-3), Integer(1)) == Rational(-1, 3)
    # real arguments which may be poles: not known to be real
    r = Symbol('r', real=True)
    assert Beta(r, p).is_real is None and Beta(p, p).is_real is True


def test_beta_matches_sympy() -> None:
    different = []
    for a in values():
        if str(to_sympy(beta(a), evaluate=False)) != str(sympy.beta(sympy_value(a))):
            different.append((str(a), str(beta(a)), str(sympy.beta(sympy_value(a)))))
    for a, b in itertools.product(values(), repeat=2):
        ours, theirs = str(to_sympy(beta(a, b), evaluate=False)), str(sympy.beta(sympy_value(a), sympy_value(b)))
        if ours == 'zoo' and theirs.startswith('beta('):
            # sympy/sympy#31275 (V93): a pole of gamma(a)*gamma(b)/gamma(a + b), which SymPy leaves alone
            assert _is_pole(a, b), (a, b)
            continue
        if ours != theirs:
            different.append((str((a, b)), ours, theirs))
    assert not different, different[:20]


def test_facts_derivatives_numbers() -> None:
    for a in values():
        node = Catalan(a)
        s = sympy.catalan(sympy_value(a), evaluate=False)
        for name in ['integer', 'positive', 'composite']:
            got = node._ask(name)
            if got is not None:
                assert got == getattr(s, 'is_' + name), (node, name)
    for a, b in itertools.product([p, x, I, Integer(2)], repeat=2):
        got = Beta(a, b)._ask('real')
        if got is not None:
            assert got == sympy.beta(sympy_value(a), sympy_value(b), evaluate=False).is_real, (a, b)
    sx, sy = sympy.Symbol('x'), sympy.Symbol('y')
    for v, sv in [(x, sx), (y, sy)]:
        assert str(to_sympy(beta(x, y).diff(v), evaluate=False)) == str(sympy.beta(sx, sy).diff(sv))
    assert str(to_sympy(catalan(x**2).diff(x), evaluate=False)) == str(sympy.catalan(sx**2).diff(sx))
    for e, s in [(Beta(Rational(1, 3), Rational(2, 7)), sympy.beta(sympy.Rational(1, 3), sympy.Rational(2, 7))),
                 (Catalan(Rational(1, 2)), sympy.catalan(sympy.Rational(1, 2)))]:
        assert abs(complex(sympy_value(e.evalf(20))) - complex(sympy.N(s, 20))) < 1e-14, e


def test_incomplete_beta_is_real_on_the_unit_interval_only() -> None:
    # audit of 2026-12-19 (SymPy too): betainc and betainc_regularized were real for any real arguments:
    # betainc(12, -11, 0, 7) is -4.16 + 3.14*I, betainc_regularized(4, 23/8, 3, -3) is 8804 + 854*I,
    # betainc(48/5, -4, 1, -7) is infinite
    from sympy_extras.core.evalf import to_complex
    from sympy_extras.functions import betainc, betainc_regularized
    r, s, u, v = (Symbol(name, real=True) for name in 'rsuv')
    p, q = Symbol('p', positive=True), Symbol('q', positive=True)
    assert betainc(r, s, u, v).is_real is None and betainc_regularized(r, s, u, v).is_real is None
    cases: list[tuple[Expr, int, int, int]] = [(Integer(12), -11, 0, 7), (Rational(48, 5), -4, 1, -7),
                                               (Rational(3, 2), -3, -9, 13)]
    for a, b, x1, x2 in cases:
        node = betainc(a, Integer(b), Integer(x1), Integer(x2))
        assert node.is_real is not True, node
    value = to_complex(betainc(Integer(12), Integer(-11), Integer(0), Integer(7)))
    assert abs(value.imag) > 1
    value = to_complex(betainc_regularized(Integer(4), Rational(23, 8), Integer(3), Integer(-3)))
    assert abs(value.imag) > 1
    # on [0, 1], finite at 0 for a > 0 and at 1 for b > 0
    half = Rational(1, 2)
    assert betainc(p, q, Integer(0), half).is_real is True
    assert betainc(p, Integer(-1), Integer(0), half).is_real is True
    assert betainc(p, Integer(-1), Integer(0), Integer(1)).is_real is not True
    assert betainc(r, s, Rational(1, 3), half).is_real is True
    assert betainc_regularized(p, q, Integer(0), Integer(1)).is_real is True
    assert betainc_regularized(r, s, Rational(1, 3), half).is_real is None
