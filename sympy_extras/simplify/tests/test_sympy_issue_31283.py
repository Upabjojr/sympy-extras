"""Regression tests of the bugs of SymPy's ``sympy.simplify`` listed in
sympy/sympy#31283 which the port shared. A simplification must keep the
value: the results are compared with the input at points on both sides of
the branch cuts, and with mpmath."""
from __future__ import annotations

from fractions import Fraction

import mpmath
import pytest

from sympy_extras.concrete.expr_with_limits import Product, Sum
from sympy_extras.concrete.gosper import gosper_sum, hypersimp
from sympy_extras.core import E, Expr, Float, I, Integer, Rational, Symbol, oo, pi
from sympy_extras.core.basic import Basic
from sympy_extras.core.expr import ExprLike, to_expr
from sympy_extras.core.numbers import number_from_fraction, zoo
from sympy_extras.core.relational import eq
from sympy_extras.functions import (Hyper, MeijerG, cos, exp, ff, hyper, log, meijerg, piecewise, rf, sin, sqrt, tan)
from sympy_extras.simplify.fu import TR2i, TR5, TR11, TR15, TR16
from sympy_extras.simplify.gammasimp import combsimp
from sympy_extras.simplify.hyperexpand import hyperexpand
from sympy_extras.simplify.radsimp import rad_rationalize, radsimp, split_surds
from sympy_extras.simplify.simplify import logcombine, nc_simplify, nsimplify, simplify
from sympy_extras.simplify.sqrtdenest import sqrtdenest
from sympy_extras.simplify.trigsimp import exptrigsimp
from sympy_extras.solvers._special_values import dotprodsimp

R = Rational
x, y, z = Symbol('x'), Symbol('y'), Symbol('z')


def _complex(e: Basic) -> complex:
    assert isinstance(e, Expr)
    return complex(e.evalf(20))


def _same(a: Expr, b: Expr, point: dict[Basic, Basic]) -> bool:
    u, v = _complex(a.subs(point)), _complex(b.subs(point))
    return abs(u - v) < 1e-10*max(1.0, abs(u))


def test_three_products_keep_their_factors() -> None:
    # S1: the second product was lost (360 instead of 8640 at n = 3)
    k, n = Symbol('k', integer=True, positive=True), Symbol('n', integer=True, positive=True)
    e = Product(k, (k, 1, n))*Product(k + 1, (k, 1, n))*Product(k + 2, (k, 1, n))
    found = simplify(e)
    for value, want in ((1, 6), (2, 2*6*12), (3, 8640), (4, 24*120*360)):
        assert found.subs(n, value).doit() == want


def test_a_free_factor_is_not_captured_by_the_index_of_a_sum() -> None:
    # S2: x*Sum(x, (x, 1, m)) became Sum(x**2, (x, 1, m)): 8 instead of 18 at x = 5, m = 2
    m = Symbol('m')
    e = x*Sum(x, (x, 1, m)) + Sum(x, (x, 1, m))
    for point, want in (((5, 2), 18), ((-3, 4), -20), ((R(1, 2), 3), 9)):
        assert simplify(e).subs({x: point[0], m: point[1]}).doit() == want


def test_nc_simplify_does_not_count_a_power_of_a_sum() -> None:
    # S3: (a + b)**2 counted as (a*b)**2: (a*b)**4
    a, b = Symbol('a', commutative=False), Symbol('b', commutative=False)
    assert nc_simplify(a*b*a*b*(a + b)**2) == (a*b)**2*(a + b)**2
    assert nc_simplify(a*b*(a + b)**2) == a*b*(a + b)**2
    assert nc_simplify((a + b)**2*a*b) == (a + b)**2*a*b
    assert nc_simplify(a*b*a*b*(a*b)**2) == (a*b)**4


def test_nsimplify_of_small_numbers() -> None:
    # S4: 0 for every number below 10**(-30)
    assert nsimplify(exp(-100)) == exp(-100)
    assert nsimplify(exp(-100), (E,)) == exp(-100)
    assert nsimplify(Float('1e-32')) == Integer(10)**-32
    assert nsimplify(Float('3.7e-40')*(1 + I)).expand() == (R(37, 10)*Integer(10)**-40*(1 + I)).expand()
    # a zero in disguise is still 0
    assert nsimplify((sqrt(2) + sqrt(3))**2 - 5 - 2*sqrt(6)) == 0


@pytest.mark.parametrize('text', ['1.0000000001', '0.33333333333', '2.71828174691059', '1.41421356', '0.500000001'])
def test_nsimplify_keeps_to_the_tolerance(text: str) -> None:
    # S5: the quadratic relations of mpmath.identify hold for numbers 1e-10 away
    want = number_from_fraction(Fraction(text))
    assert nsimplify(Float(text)) == want
    assert nsimplify(Float(text), tolerance=1e-15) == want
    assert nsimplify(Float(text)*x) == want*x


def test_nsimplify_still_finds_the_numbers_within_the_tolerance() -> None:
    assert nsimplify(Float('3.14159265'), (pi,), tolerance=1e-15) == R(314159265, 100000000)
    assert nsimplify(Float('3.14159265'), (pi,), tolerance=1e-8) == pi
    assert nsimplify(Float('3.14159265358979'), (pi,)) == pi
    assert nsimplify(Float('1.4142135623731')) == sqrt(2)


def test_nsimplify_with_a_zero_tolerance() -> None:
    # S9: ZeroDivisionError
    assert nsimplify(Float(0.2)*x, tolerance=0) == x/5
    assert nsimplify(Float(0.2), tolerance=0, rational=True) == R(1, 5)
    with pytest.raises(ValueError):
        nsimplify(Float(0.2), tolerance=-1)


def test_the_ratio_of_a_term_with_cases() -> None:
    # S6: the ratio of the last piece was taken for the whole term (gosper_sum was 23/2 at n = 3)
    k, n = Symbol('k', integer=True, nonnegative=True), Symbol('n', integer=True, nonnegative=True)
    f = piecewise((2**k, k < 5), (3**k, True))
    assert hypersimp(f, k) is None
    assert gosper_sum(f, (k, Integer(0), n)) is None
    assert hypersimp(piecewise((2**k, k < 5), (7*2**k, True)), k) is None
    assert hypersimp(piecewise((2**k, x > 0), (7*2**k, True)), k) == 2
    assert hypersimp(piecewise((2**k, x > 0), (3**k, True)), k) is None
    g = piecewise((2**(-k), k < 3), (3**(-k), True))
    assert abs(_complex(Sum(g, (k, 0, oo))) - (7/4 + 1/18)) < 1e-12


def test_logcombine_keeps_the_logarithms_of_negative_numbers() -> None:
    # S7: log(p*q) for negative p and q, 2*I*pi less
    p, q = Symbol('p', negative=True), Symbol('q', negative=True)
    assert logcombine(log(p) + log(q), force=True) == log(p) + log(q)
    assert logcombine(x*log(p), force=True) == x*log(p)
    assert logcombine(log(x) + log(y), force=True) == log(x*y)


def test_dotprodsimp_of_noncommutative_factors() -> None:
    # S8: the commutator a*b - b*a was cancelled
    a, b = Symbol('a', commutative=False), Symbol('b', commutative=False)
    fa, fb = sin(a), sin(b)
    e = x*fa*fb/(x - 1) + fa*fb/(x - 1) - fb*fa/(x - 1) + 1/(x - 1)
    assert (dotprodsimp(e) - e).expand() == 0


@pytest.mark.parametrize('e, values', [
    ((exp(x) - 1)**R(1, 3)*exp(x), (R(7, 10), -1, 1 + 2*I)),
    (x*(exp(x) - 1)**R(1, 3), (R(7, 10), -1, 1 + 2*I)),
    (sqrt(1 - exp(2*x))/sqrt(2*exp(2*x) + 2), (R(7, 10), -1, 1 + 2*I)),
    (sqrt(exp(x) + 1)*exp(-x/4), (R(7, 10), R(3, 10) + 4*I, -4*I)),
    (sqrt(exp(2*I*x) + 1)*exp(-I*x/2), (R(1, 2), R(13, 5), -R(13, 5)))])
def test_exptrigsimp_does_not_split_fractional_powers(e: Expr, values: tuple[ExprLike, ...]) -> None:
    # F1: (exp(x) - 1)**(1/3) became (-1)**(1/3)*(1 - exp(x))**(1/3), the wrong root for x > 0
    for simplified in (exptrigsimp(e), simplify(e)):
        for value in values:
            assert _same(e, simplified, {x: to_expr(value)})


def test_exptrigsimp_of_a_real_variable() -> None:
    # exp(-x/4) is positive: the fractional power is still that of a hyperbolic cosine
    r = Symbol('r', real=True)
    found = exptrigsimp(sqrt(exp(r) + 1)*exp(-r/4))
    assert not found.has(exp(r)) and _same(found, sqrt(exp(r) + 1)*exp(-r/4), {r: Integer(-2)})


def test_tr2i_keeps_the_exponent_of_a_factored_sum() -> None:
    # F2: (2*cos(x) + 2)**2 counted as 2*(cos(x) + 1)
    for e in (sin(x)/(2*cos(x) + 2)**2, sin(x)/((2*cos(x) + 2)**2*cos(x)), sin(x)**2/(2*cos(x) + 2)**2):
        for value in (R(2, 5), Integer(-2), 1 + I):
            assert _same(e, TR2i(e, half=True), {x: to_expr(value)})
    assert TR2i(sin(x)**2/(2*cos(x) + 2)**2, half=True) == tan(x/2)**2/4


def test_tr11_with_a_base_whose_double_is_a_cofunction() -> None:
    # F3: sin(pi/2 + 2*x) is cos(2*x), whose formula was returned for sin(2*x)
    assert TR11(sin(2*x), pi/4 + x) == sin(2*x)
    assert TR11(cos(2*x), pi/4 + x) == cos(2*x)
    assert TR11(sin(2*x), -x) == 2*sin(x)*cos(x)


def test_powers_of_two_in_tr5_and_odd_powers_in_tr16() -> None:
    # F7: 36, a perfect power but no power of 2, was accepted
    assert TR5(sin(x)**36, max=40, pow=True) == sin(x)**36
    assert TR5(sin(x)**8, max=40, pow=True) == (1 - cos(x)**2)**4
    # F8: the rule of the sine was applied to an odd power of the cosine, and nothing happened
    assert TR16(1/cos(x)**3) == (tan(x)**2 + 1)/cos(x)
    assert TR15(1/cos(x)**3) == cos(x)**-3


@pytest.mark.parametrize('e', [
    sqrt(1 + sqrt(3)) + 1/sqrt(3 + 3*sqrt(3)),
    sqrt(-1 - sqrt(3)) + sqrt(-3 - 3*sqrt(3)),
    sqrt(1 + sqrt(3)) + sqrt(3 + 3*sqrt(3)),
    # R4: TypeError, a comparison of numbers which are not real
    sqrt(1 + sqrt(2) + I),
    sqrt(2*sqrt(1 - sqrt(2)) + sqrt(3 + sqrt(2)) + 1),
    # R5: IndexError, fourth roots among the square roots
    sqrt(((3*sqrt(7) + 5)*(3*sqrt(10) + 3*sqrt(6) + 3)).expand()),
    3*sqrt(3*sqrt(2)/2 + 1)/2 + 7*sqrt(3*sqrt(7) + 5) + sqrt(3*sqrt(10) + 3*sqrt(6) + 3)/2])
def test_sqrtdenest_keeps_the_value(e: Expr) -> None:
    # R1: 1/sqrt(b) was counted as sqrt(b)
    assert _same(e, sqrtdenest(e), {})


@pytest.mark.parametrize('e', [
    # R3: did not end
    1/(1 + sqrt(1 + I)*sqrt(1 - I)), 1/(1 + sqrt(2)*sqrt(2 + I)), 1/(3*sqrt(5)*sqrt(2 + I) + 2)])
def test_radsimp_of_products_of_radicals(e: Expr) -> None:
    found = radsimp(e)
    assert _same(e, found, {})
    assert found.as_numer_denom()[1].is_Rational


def test_generic_radsimp_keeps_the_radicals_of_the_denominator() -> None:
    # R2: the conjugate had sqrt(x*y) for sqrt(x)*sqrt(y), of the other sign for negative x and y
    for e in (1/(1 + sqrt(x)*sqrt(y)), 1/(x**R(3, 2) + 5), 1/(3 + 5*I*sqrt(x)), 1/(x/sqrt(y) - sqrt(x))):
        found = radsimp(e, generic=True)
        for point in ((-1, -2), (3, -2), (-3, 5), (2, 7)):
            assert _same(e, found, {x: Integer(point[0]), y: Integer(point[1])})


def test_surds_without_square_roots() -> None:
    # IndexError
    e = sqrt(7)*3**R(1, 4) + sqrt(7)*3**R(3, 4)
    g, a, b = split_surds(e)
    assert (a*sqrt(g) + b - e).expand() == 0
    n, d = rad_rationalize(Integer(1), 1 + sqrt(2)*I + sqrt(3))
    assert d.is_Rational and _same(n/d, 1/(1 + sqrt(2)*I + sqrt(3)), {})


def test_combsimp_at_the_boundary_of_the_rising_and_falling_factorials() -> None:
    # W4: the quotient of gamma functions is 0/0 where the base is a nonpositive integer
    # (combsimp(ff(m - 1, m)) was 0, 1 at m = 0; combsimp(rf(m, m)) was 1/2 there, where it is 1)
    m = Symbol('m', integer=True, nonnegative=True)
    k = Symbol('k', integer=True, nonnegative=True)
    n = Symbol('n', integer=True)
    for e in (ff(m - 1, m), rf(m, m), rf(2*m, m), 1/rf(2*m, 2*m - 1), ff(m - 3, m), rf(m, m)*ff(m - 1, m)):
        found = combsimp(e)
        for value in range(6):
            assert found.subs(m, value) == e.subs(m, value)
    assert combsimp(ff(m - 1, m)) == piecewise((1, eq(m, 0)), (0, True))
    # infinitely many points
    assert combsimp(rf(n, k)) == rf(n, k)
    for e in (rf(m, k), rf(-m, k), ff(n, k)):
        found = combsimp(e)
        for i in range(5):
            for j in range(5):
                assert found.subs({m: i, n: -i, k: j}) == e.subs({m: i, n: -i, k: j})


def test_meijerg_at_zero() -> None:
    # H1: the factor z**b of G(z) = z**b*exp(-z) was dropped: 1 for every b
    for b in (Integer(1), R(1, 2), Integer(2)):
        assert hyperexpand(meijerg([], [], [b], [], 0)) == 0
    assert hyperexpand(meijerg([], [], [1], [R(1, 2)], 0)) == 0
    assert hyperexpand(meijerg([R(1, 3)], [], [1], [], 0)) == 0
    assert hyperexpand(meijerg([], [], [0], [], 0)) == 1
    # infinite: not expanded
    assert hyperexpand(meijerg([], [], [-R(1, 2)], [], 0)).has(MeijerG)


def _mpmath_hyper(ap: list[Rational], bq: list[Rational], w: complex) -> complex:
    def number(r: Rational) -> mpmath.mpf:
        return mpmath.mpf(r.p)/r.q
    return complex(mpmath.hyper([number(a) for a in ap], [number(b) for b in bq], w))


@pytest.mark.parametrize('ap, bq', [
    # H2: Ei(z) - log(z), off by I*pi/z on the negative axis
    ([R(1), R(1)], [R(2), R(2)]),
    # H5: log(1 - exp_polar(4*I*pi/3)*z**(1/3)) had no numerical value
    ([R(1), R(1, 3)], [R(4, 3)]), ([R(1), R(3, 4)], [R(7, 4)]), ([R(2), R(-1, 4)], [R(11, 4)])])
def test_hyperexpand_on_every_side_of_the_cuts(ap: list[Rational], bq: list[Rational]) -> None:
    found = hyperexpand(hyper(ap, bq, z))
    assert not found.has(Hyper)
    for point, w in ((R(-7, 10), -0.7), (R(3, 10), 0.3), (R(1, 5) + 2*I/5, 0.2 + 0.4j), (R(1, 5) - 2*I/5, 0.2 - 0.4j),
                     (-R(1, 5) + 2*I/5, -0.2 + 0.4j)):
        want = _mpmath_hyper(ap, bq, w)
        assert abs(_complex(found.subs(z, to_expr(point))) - want) < 1e-11
        if len(ap) == len(bq):
            # expanded at the number
            assert abs(_complex(hyperexpand(hyper(ap, bq, point))) - want) < 1e-11


def test_gauss_formula_only_for_convergent_series() -> None:
    # H4: 4/7 for a divergent series of positive terms
    assert hyperexpand(hyper([R(1, 2), 1], [R(1, 3)], 1)) == zoo
    assert hyperexpand(hyper([R(1, 2), R(1, 3)], [R(1, 5)], 1)) == zoo
    assert abs(_complex(hyperexpand(hyper([R(1, 2), R(1, 3)], [2], 1)))
               - _mpmath_hyper([R(1, 2), R(1, 3)], [R(2)], 1)) < 1e-12
    # a polynomial
    assert hyperexpand(hyper([-2, 1], [R(1, 3)], 1)) == 1 - 6 + R(9, 2)


@pytest.mark.parametrize('an, aother, bm, bother', [
    ([], [], [R(1, 3)], []), ([R(-3, 4), R(2)], [R(5)], [], [R(1), R(2)]), ([R(1, 2)], [], [R(0)], []),
    ([R(1), R(1)], [], [R(1)], [R(0)])])
def test_meijerg_at_negative_numbers(an: list[Rational], aother: list[Rational], bm: list[Rational],
                                     bother: list[Rational]) -> None:
    # the complex conjugate: z**(1/3)*exp(-z) had (-1)**(-1/3) for (-1)**(1/3)
    def numbers(params: list[Rational]) -> list[mpmath.mpf]:
        return [mpmath.mpf(p.p)/p.q for p in params]
    for point in (R(-7, 10), R(-2)):
        want = complex(mpmath.meijerg([numbers(an), numbers(aother)], [numbers(bm), numbers(bother)],
                                      mpmath.mpf(point.p)/point.q))
        assert abs(_complex(hyperexpand(meijerg(an, aother, bm, bother, point))) - want) < 1e-9*max(1.0, abs(want))
