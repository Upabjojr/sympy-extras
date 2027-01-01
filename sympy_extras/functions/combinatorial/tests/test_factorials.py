"""The typed factorial, binomial, rf and ff against SymPy (the oracle),
compared without letting SymPy re-evaluate the results."""
from __future__ import annotations

import itertools

import mpmath
import sympy

from sympy_extras._typing_sympy import as_expr as sympy_expr
from sympy_extras.core import I, Integer, Rational, Symbol, oo, pi
from sympy_extras.interop import to_sympy
from sympy_extras.core.expr import Expr
from sympy_extras.core.numbers import nan
from sympy_extras.functions import Binomial, Factorial, binomial, factorial, ff, rf

x = Symbol('x')
n = Symbol('n', integer=True)
m = Symbol('m', integer=True, nonnegative=True)
k = Symbol('k', integer=True, negative=True)
q = Symbol('q', noninteger=True)
p = Symbol('p', positive=True)


def values() -> list[Expr]:
    return [Integer(0), Integer(1), Integer(2), Integer(5), Integer(-1), Integer(-3), Rational(1, 2), Rational(-5, 2),
            Integer(25), oo, -oo, nan, I, pi, x, n, m, k, q, p, n + 1, m + 2, x - 1]


def sympy_value(e: Expr) -> sympy.Expr:
    return sympy_expr(to_sympy(e))


def test_factorial_matches_sympy() -> None:
    different = []
    for a in values():
        ours, theirs = str(to_sympy(factorial(a), evaluate=False)), str(sympy.factorial(sympy_value(a)))
        if ours != theirs:
            different.append((str(a), ours, theirs))
    assert not different, different


def test_binary_functions_match_sympy() -> None:
    different = []
    for a, b in itertools.product(values(), repeat=2):
        for ours_f, theirs_f, name in ((binomial, sympy.binomial, 'binomial'), (rf, sympy.rf, 'rf'),
                                       (ff, sympy.ff, 'ff')):
            theirs = str(theirs_f(sympy_value(a), sympy_value(b)))
            if 'gamma' in theirs:
                continue
            ours = str(to_sympy(ours_f(a, b), evaluate=False))
            if name != 'binomial' and a in (oo, -oo) and isinstance(b, Integer) and b.p < 0:
                # sympy/sympy#31275 (V70): the reciprocal of a polynomial tends to 0, SymPy has oo
                assert (ours, theirs) == ('0', 'oo'), (name, a, b)
                continue
            if name == 'binomial' and a.is_integer is True and a.is_negative is True and b.is_integer is None:
                # SymPy's zoo for a k which may be an integer is not ours (binomial(-1, 2) = 1): the node stays
                assert theirs == 'zoo' and ours in ('nan', f'binomial({a}, {b})'), (a, b, ours)
                continue
            if b.is_integer is False and b.is_finite and ours != theirs and theirs.startswith(('RisingFactorial',
                                                                                               'FallingFactorial')):
                # sympy/sympy#32168 EC16: rf(x, k) = gamma(x + k)/gamma(x) and ff(x, k) = gamma(x + 1)/gamma(x - k + 1)
                # at a pole of the numerator (zoo) or of the denominator (0) for a k which is no integer, where
                # SymPy keeps the node
                if name == 'rf':
                    assert (ours, a.is_integer and a.is_nonpositive) == ('0', True) or \
                        (ours == 'zoo' and (a + b).is_integer and (a + b).is_nonpositive), (a, b, ours)
                else:
                    assert (ours, (a + 1).is_nonpositive) == ('zoo', True) or \
                        (ours == '0' and (a - b + 1).is_integer and (a - b + 1).is_nonpositive), (a, b, ours)
                continue
            if ours != theirs:
                different.append((name, str(a), str(b), ours, theirs))
    assert not different, different[:20]


def test_factorial_powers_of_negative_order_at_infinity() -> None:
    # sympy/sympy#31275 (V70): rf(x, -k) = 1/((x - 1)...(x - k)), ff(x, -k) = 1/((x + 1)...(x + k))
    for f in (rf, ff):
        assert f(oo, Integer(-6)) == 0 and f(-oo, Integer(-7)) == 0
        assert f(oo, Integer(3)) == oo and f(-oo, Integer(3)) == -oo and f(-oo, Integer(2)) == oo
    assert abs(float(mpmath.rf(1e8, -6)) - 1e-48) < 1e-50


def test_facts_agree_with_sympy() -> None:
    names = ['integer', 'positive', 'nonnegative', 'even', 'composite', 'real']
    for a in values():
        node = Factorial(a)
        s = sympy.factorial(sympy_value(a), evaluate=False)
        for name in names:
            got = node._ask(name)
            if got is not None:
                assert got == getattr(s, 'is_' + name), (node, name)
    for a, b in itertools.product(values(), repeat=2):
        node2 = Binomial(a, b)
        s2 = sympy.binomial(sympy_value(a), sympy_value(b), evaluate=False)
        for name in ['integer', 'nonnegative']:
            got, theirs = node2._ask(name), getattr(s2, 'is_' + name)
            # a numerical node may be decided here by evaluation where SymPy
            # leaves it open (binomial(0, 1/2) = 2/pi > 0); no contradiction
            if got is not None and theirs is not None:
                assert got == theirs, (node2, name)


def test_numbers() -> None:
    for e, s in [(Factorial(Rational(1, 2)), sympy.factorial(sympy.Rational(1, 2))),
                 (Binomial(Rational(7, 2), Rational(3, 2)), sympy.binomial(sympy.Rational(7, 2), sympy.Rational(3, 2))),
                 (rf(x, Rational(1, 3)).subs(x, Integer(2)), sympy.rf(2, sympy.Rational(1, 3)))]:
        ours = complex(sympy_value(e.evalf(20)))
        assert abs(ours - complex(sympy.N(s, 20))) < 1e-15, e
    assert factorial(30) == Integer(265252859812191058636308480000000)


def test_binomial_of_a_negative_integer_and_a_symbol_is_not_zoo() -> None:
    # binomial(-4, k) was zoo for a symbol k (SymPy 1.14 too), although it is (-1)**k*binomial(k + 3, 3) at every
    # integer k >= 0: zoo only when k is known to be no integer
    from fractions import Fraction
    from sympy_extras.core.numbers import zoo
    j = Symbol('j')
    for top in (-1, -4):
        value = binomial(Integer(top), j)
        assert value != zoo
        for i in range(6):
            expected = Fraction(1)
            for t in range(i):
                expected = expected*(top - t)/(t + 1)
            assert value.subs(j, Integer(i)) == Rational(expected.numerator, expected.denominator)
    assert binomial(Integer(-4), Symbol('t', integer=False)) == zoo


def test_binomial_with_an_odd_k_is_negative_only_for_a_negative_n() -> None:
    # binomial(i2 - i, 3) for negative integers i, i2 was negative (SymPy's rule: n integer, k odd), but it is
    # binomial(1, 3) = 0 at i = -4, i2 = -3; binomial(n, -1) = 0 as well
    i = Symbol('i', integer=True, negative=True)
    i2 = Symbol('i2', integer=True, negative=True)
    odd = Symbol('o', odd=True)
    for e in (binomial(i2 - i, 3), binomial(n, 3), binomial(i, odd)):
        assert e.is_negative is None and e.is_nonnegative is None, e
    assert binomial(i2 - i, 3).subs({i: -4, i2: -3}) == 0
    assert binomial(i, -1) == 0
    # a negative n and an odd positive k: (-1)**k*binomial(k - n - 1, k) < 0
    assert binomial(i, 3).is_negative is True and binomial(i, Symbol('k', odd=True, positive=True)).is_negative is True
    assert binomial(-2, 3) == -4


def test_factorial_powers_and_binomials_of_noninteger_arguments_may_be_integers() -> None:
    # audit of 2026-12-19 (SymPy too): rf(x, k), ff(x, k) were not integers when x or k was not one, nor binomial(n, k)
    # for a noninteger k, and so not zero: rf(x, 0) = ff(x, 0) = 1, rf(-26, -19/3) = ff(-1/2, 27/2) = 0,
    # binomial(k, k) = 1, binomial(-49/2, 59/2) = 0
    from sympy_extras.core.evalf import to_complex
    from sympy_extras.functions import FallingFactorial, RisingFactorial
    h = Symbol('h', positive=True, noninteger=True)
    k = Symbol('k', integer=True, nonnegative=True)
    g = Symbol('g', negative=True)
    i = Symbol('i', imaginary=True)
    j = Symbol('j', integer=True, negative=True)
    q = Symbol('q', noninteger=True)
    cases: list[tuple[Expr, dict[Symbol, Expr]]] = [
                        (RisingFactorial(h, k), {h: Rational(55, 2), k: Integer(0)}),
                        (FallingFactorial(h, k), {h: Rational(55, 2), k: Integer(0)}),
                        (RisingFactorial(i, k), {i: 3*I, k: Integer(0)}),
                        (RisingFactorial(j, q), {j: Integer(-26), q: Rational(-19, 3)}),
                        (FallingFactorial(g, h), {g: Rational(-1, 2), h: Rational(27, 2)}),
                        (Binomial(q, h), {q: Rational(1, 2), h: Rational(1, 2)}),
                        (Binomial(g, h), {g: Rational(-49, 2), h: Rational(59, 2)})]
    for node, point in cases:
        value = to_complex(node.xreplace(point))
        assert min(abs(value), abs(value - 1)) < 1e-12, (node, value)
        assert node.is_integer is not False and node.is_zero is not False, node
    assert RisingFactorial(Symbol('n', integer=True), k).is_integer is True
