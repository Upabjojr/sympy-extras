"""Infinite products of rational terms (products.infinite_rational_product)
against known values (Euler's sine product, Wallis, the hyperbolic
products) and quotients of gamma functions computed by mpmath from the
roots mpmath finds."""
from __future__ import annotations

from fractions import Fraction

import mpmath

from sympy_extras._numeric import reliable_complex
from sympy_extras.concrete.expr_with_limits import Product
from sympy_extras.concrete.products import infinite_rational_product, product
from sympy_extras.core import Integer, Rational, Symbol, oo
from sympy_extras.core.numbers import NegativeInfinity
from sympy_extras.core.relational import Eq
from sympy_extras.functions.elementary.piecewise import Piecewise

k = Symbol('k', integer=True)
a = Symbol('a')


def _close(value: complex, expected: complex) -> bool:
    return abs(value - expected) <= 1e-12*max(1.0, abs(expected))


def _number(e: object) -> complex:
    from sympy_extras.core.expr import Expr
    assert isinstance(e, Expr) and not e.free_symbols, e
    z = reliable_complex(e, 25)
    assert z is not None, e
    return z


def test_infinite_products_of_rational_terms_without_parameters() -> None:
    # the products were left unevaluated: prod(Gamma(m - beta))/prod(Gamma(m - alpha)) over the roots
    assert product(1 - 1/k**2, (k, 2, oo)) == Rational(1, 2)
    assert product(k*(k + 2)/(k + 1)**2, (k, 1, oo)) == Rational(1, 2)
    pi = mpmath.pi
    known = [((k**2 + 1)/(k**2 - 1), 2, mpmath.sinh(pi)/pi),
             (1 + 1/k**3, 1, mpmath.cosh(mpmath.sqrt(3)*pi/2)/pi),
             (1 - 1/(4*k**2), 1, 2/pi),
             (1 + 1/k**2, 1, mpmath.sinh(pi)/pi)]
    for term, lower, value in known:
        found = product(term, (k, lower, oo))
        assert not found.has(Product), term
        assert _close(_number(found), complex(value)), (term, found)


def test_infinite_product_with_roots_as_crootof() -> None:
    # the roots of k**3 + 4*k**2 - 3*k + 6 and k**3 + 4*k**2 - 5*k + 10 are no radicals of one quadratic: CRootOf
    term = (k**3 + 4*k**2 - 5*k + 10)/(k**3 + 4*k**2 - 3*k + 6)
    found = product(term, (k, -3, oo))
    assert not found.has(Product)
    alphas = mpmath.polyroots([1, 4, -5, 10], maxsteps=200, extraprec=200)
    betas = mpmath.polyroots([1, 4, -3, 6], maxsteps=200, extraprec=200)
    m = -3
    expected = mpmath.fprod([mpmath.gamma(m - r) for r in betas])/mpmath.fprod([mpmath.gamma(m - r) for r in alphas])
    assert _close(_number(found), complex(expected))
    # (the partial products up to 200000 agree to five digits: the tail is of the order of 1/N)
    partial = Fraction(1)
    for j in range(-3, 2001):
        partial *= Fraction(j**3 + 4*j**2 - 5*j + 10, j**3 + 4*j**2 - 3*j + 6)
    assert abs(float(partial) - complex(expected).real) < 1e-2


def test_infinite_product_with_a_zero_factor_or_a_pole_in_the_range() -> None:
    # a zero factor: the partial products are 0 from it on
    assert product((k - 3)/(k + 1), (k, 1, oo)) == 0
    assert product(k - 3, (k, 1, oo)) == 0
    # a pole at k = 2: no value (0/0 too: (k**2 - 4)/(k**2 - k - 2) at k = 2)
    assert isinstance(product((k**2 - 1)/(k**2 - 4), (k, 1, oo)), Product)
    assert isinstance(product((k**2 - 4)/(k**2 - k - 2), (k, 1, oo)), Product)
    # divergent products stay
    assert isinstance(product(1 + 1/k, (k, 1, oo)), Product)
    assert isinstance(product((2*k + 2)/k, (k, 1, oo)), Product)


def test_infinite_product_over_the_negative_integers() -> None:
    assert product(1 - 1/k**2, (k, NegativeInfinity(), -2)) == Rational(1, 2)


def test_euler_sine_product_has_the_case_of_its_isolated_value() -> None:
    found = product(1 - a**2/k**2, (k, 1, oo))
    assert isinstance(found, Piecewise)
    assert found.args[0].cond == Eq(a, 0) and found.args[0].expr == 1
    for value in (Rational(1, 3), Rational(-7, 5), Rational(5, 2)):
        at = found._xreplace_evaluated({a: value})
        x = mpmath.mpf(value.p)/value.q
        assert _close(_number(at), complex(mpmath.sin(mpmath.pi*x)/(mpmath.pi*x)))
    # an integer a: a zero factor
    assert found._xreplace_evaluated({a: Integer(2)}) == 0


def test_infinite_product_convergent_at_isolated_values_only() -> None:
    # (k + a)/k diverges unless a = 0; (a + k - 4)/(k - 4) has a pole at k = 4 unless a = 0
    for term, lower in (((a + k)/k, 1), ((a + k - 4)/(k - 4), -1)):
        found = product(term, (k, lower, oo))
        assert isinstance(found, Piecewise), term
        assert found.args[0].cond == Eq(a, 0) and found.args[0].expr == 1
        assert isinstance(found.args[-1].expr, Product)


def test_infinite_product_with_a_parameter_is_defined_at_integer_roots() -> None:
    # gammasimp wrote the gamma functions of the roots -2 + sqrt(-a - 7)... as pi/sin(...): nan at a = -8, where
    # the roots of the numerator are -1 and -3 and the product is a number
    term = (a + k**2 + 4*k + 11)/(k**2 + 4*k + 6)
    found = product(term, (k, 3, oo))
    at = found._xreplace_evaluated({a: Integer(-8)})
    betas = [-2 + mpmath.sqrt(2)*1j, -2 - mpmath.sqrt(2)*1j]
    expected = mpmath.fprod([mpmath.gamma(3 - r) for r in betas])/(mpmath.gamma(4)*mpmath.gamma(6))
    assert _close(_number(at), complex(expected)), at


def test_infinite_rational_product_directly() -> None:
    assert infinite_rational_product(1 + 1/k, k, Integer(1)) is None
    assert infinite_rational_product((k - 3)/(k + 1), k, Integer(1)) == 0


def test_infinite_product_with_cardano_roots_of_a_parameter_evaluates() -> None:
    # the bug: the product of (a*k + k**3 + 4*k**2 - k - 4)/(k**3 + 4*k**2 - 2*k - 2) over k >= 0 is a gamma
    # quotient of the roots of the numerator, Cardano's in a, with complex cube roots where the cubic has
    # three real roots: no value at a = 1, -6, 1/3 was reliable (imaginary parts which are hidden zeros), and
    # at a = 0, where the root 1 makes the product 0 (1/gamma(-1)), none either. Checked against mpmath's nprod
    value = product((a*k + k**3 + 4*k**2 - k - 4)/(k**3 + 4*k**2 - 2*k - 2), (k, Integer(0), oo))
    for point in (Integer(0), Integer(1), Integer(-6), Rational(1, 3)):
        got = reliable_complex(value.subs(a, point), 20)
        assert got is not None, point
        v = mpmath.mpf(point.p) / point.q
        with mpmath.workdps(30):
            want = complex(mpmath.nprod(lambda j: (v*j + j**3 + 4*j**2 - j - 4)/(j**3 + 4*j**2 - 2*j - 2),
                                        [0, mpmath.inf]))
        assert abs(got - want) < 1e-12 * max(1.0, abs(want)), (point, got, want)
