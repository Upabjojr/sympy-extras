"""The Rust port of the fixes of sympy/sympy#31283 (``sympy.simplify``)
against the Python one, on the calls of
``sympy_extras/simplify/tests/test_sympy_issue_31283.py``."""
from __future__ import annotations

from typing import Any, Callable, Optional

import pytest

from sympy_extras.concrete.expr_with_limits import Product, Sum
from sympy_extras.concrete.gosper import gosper_sum, hypersimp
from sympy_extras.core import Dummy, E, Expr, Float, I, Integer, Mul, Rational, Symbol, Tuple, pi, zoo
from sympy_extras.core.basic import Basic
from sympy_extras.core.logic import false, true
from sympy_extras.functions import cos, exp, exp_polar, expint, ff, hyper, log, meijerg, piecewise, rf, sin, sqrt, tan
from sympy_extras.functions.combinatorial.factorials import binomial, factorial
from sympy_extras.functions.elementary.complexes import polarify
from sympy_extras.functions.special.gamma_functions import gamma
from sympy_extras.simplify.fu import TR2i, TR5, TR10i, TR11, TR15, TR16
from sympy_extras.simplify.gammasimp import combsimp, gammasimp
from sympy_extras.simplify.hyperexpand import hyperexpand
from sympy_extras.simplify.powsimp import powsimp
from sympy_extras.simplify.radsimp import rad_rationalize, radsimp, split_surds
from sympy_extras.simplify.simplify import logcombine, nsimplify, simplify
from sympy_extras.simplify.sqrtdenest import sqrtdenest
from sympy_extras.simplify.trigsimp import exptrigsimp
from sympy_extras.solvers._special_values import dotprodsimp

from ..conftest import load

rc = load("sympy_extras_rs.core")
R = Rational
NONE = Symbol('NONE')
x, y, z = Symbol('x'), Symbol('y'), Symbol('z')


def outcome(f: Callable[[], Any]) -> Any:
    """The value of ``f()``, or the name of the error it raises."""
    try:
        found = f()
    except NotImplementedError as e:
        if 'not ported' in str(e):
            pytest.skip(str(e))
        return 'NotImplementedError'
    except (ArithmeticError, TypeError, ValueError) as e:
        return type(e).__name__
    if isinstance(found, tuple):
        return Tuple(*found)
    return NONE if found is None else found


def agree(rust: Callable[[], Any], python: Callable[[], Any]) -> None:
    """The same value, up to the names of the bound variables."""
    got, wanted = outcome(rust), outcome(python)
    if isinstance(got, Basic) and isinstance(wanted, Basic):
        assert got == wanted or got.dummy_eq(wanted), (got, wanted)
    else:
        assert got == wanted


def call(group: str, *args: Any) -> Any:
    return rc.logic_call(group, [Symbol(a) if isinstance(a, str) else a for a in args])


def test_products_and_sums() -> None:
    # S1: the second of three products was lost; S2: a free factor was captured by the index
    k, n = Symbol('k', integer=True, positive=True), Symbol('n', integer=True, positive=True)
    m = Symbol('m')
    for e in (Product(k, (k, 1, n))*Product(k + 1, (k, 1, n))*Product(k + 2, (k, 1, n)),
              Product(k, (k, 1, n))*Product(k + 1, (k, 1, n)),
              x*Sum(x, (x, 1, m)) + Sum(x, (x, 1, m)), y*Sum(x, (x, 1, m)) + Sum(x, (x, 1, m))):
        agree(lambda: call('simplify', 'simplify', e), lambda: simplify(e))


NUMBERS: list[tuple[Expr, tuple[Expr, ...], Optional[float], Optional[bool]]] = [
    # S4: 0 for every number below 10**(-30)
    (exp(-100), (), None, None), (exp(-100), (E,), None, None), (Float('1e-32'), (), None, None),
    (Float('3.7e-40')*(1 + I), (), None, None), ((sqrt(2) + sqrt(3))**2 - 5 - 2*sqrt(6), (), None, None),
    # the numbers within the tolerance are still found
    (Float('3.14159265'), (pi,), 1e-15, None), (Float('3.14159265'), (pi,), 1e-8, None),
    (Float('3.14159265358979'), (pi,), None, None), (Float('1.4142135623731'), (), None, None),
    # S9: a zero tolerance raised ZeroDivisionError
    (Float(0.2)*x, (), 0, None), (Float(0.2), (), 0, True), (Float(0.2), (), -1, None)]
# S5: the quadratic relations of mpmath.identify hold for numbers 1e-10 away
for text in ('1.0000000001', '0.33333333333', '2.71828174691059', '1.41421356', '0.500000001'):
    NUMBERS += [(Float(text), (), None, None), (Float(text), (), 1e-15, None), (Float(text)*x, (), None, None)]


@pytest.mark.parametrize('case', range(len(NUMBERS)))
def test_nsimplify(case: int) -> None:
    e, constants, tolerance, rational = NUMBERS[case]
    given: Expr = Integer(0) if tolerance is None else \
        Integer(int(tolerance)) if tolerance == int(tolerance) else Float(tolerance)
    options = [] if rational is None else [true if rational else false]
    agree(lambda: call('simplify', 'nsimplify', e, Tuple(*constants), given, false, *options),
          lambda: nsimplify(e, constants, tolerance=tolerance, rational=rational))


def test_the_ratio_of_a_term_with_cases() -> None:
    # S6: the ratio of the last piece was taken for the whole term
    k, n = Symbol('k', integer=True, nonnegative=True), Symbol('n', integer=True, nonnegative=True)
    for f in (piecewise((2**k, k < 5), (3**k, True)), piecewise((2**k, k < 5), (7*2**k, True)),
              piecewise((2**k, x > 0), (7*2**k, True)), piecewise((2**k, x > 0), (3**k, True)),
              k*piecewise((2**k, x > 0), (7*2**k, True))):
        agree(lambda: call('gosper', 'hypersimp', f, k), lambda: hypersimp(f, k))
        agree(lambda: call('gosper', 'sum', f, Tuple(k, Integer(0), n)), lambda: gosper_sum(f, (k, Integer(0), n)))


def test_logcombine() -> None:
    # S7: log(p*q) for negative p and q, 2*I*pi less
    p, q = Symbol('p', negative=True), Symbol('q', negative=True)
    for e in (log(p) + log(q), x*log(p), log(x) + log(y), log(x) - log(p), 2*log(p) + 3*log(x)):
        for force in (True, False):
            agree(lambda: call('powsimp', 'logcombine', e, true if force else false),
                  lambda: logcombine(e, force=force))


def test_dotprodsimp_of_noncommutative_factors() -> None:
    # S8: the commutator a*b - b*a was cancelled
    a, b = Symbol('a', commutative=False), Symbol('b', commutative=False)
    fa, fb = sin(a), sin(b)
    for e in (x*fa*fb/(x - 1) + fa*fb/(x - 1) - fb*fa/(x - 1) + 1/(x - 1), x/(x - 1) - 1/(x - 1)):
        agree(lambda: call('simplify', 'dotprodsimp', e), lambda: dotprodsimp(e))


r = Symbol('r', real=True)


@pytest.mark.parametrize('e', [
    # F1: (exp(x) - 1)**(1/3) became (-1)**(1/3)*(1 - exp(x))**(1/3)
    (exp(x) - 1)**R(1, 3)*exp(x), x*(exp(x) - 1)**R(1, 3), sqrt(1 - exp(2*x))/sqrt(2*exp(2*x) + 2),
    sqrt(exp(x) + 1)*exp(-x/4), sqrt(exp(2*I*x) + 1)*exp(-I*x/2), sqrt(exp(r) + 1)*exp(-r/4)])
def test_exptrigsimp_does_not_split_fractional_powers(e: Expr) -> None:
    agree(lambda: call('trigsimp', 'exptrigsimp', e), lambda: exptrigsimp(e))
    agree(lambda: call('simplify', 'simplify', e), lambda: simplify(e))


def test_rules_of_fu() -> None:
    # F2: (2*cos(x) + 2)**2 counted as 2*(cos(x) + 1)
    for e in (sin(x)/(2*cos(x) + 2)**2, sin(x)/((2*cos(x) + 2)**2*cos(x)), sin(x)**2/(2*cos(x) + 2)**2):
        agree(lambda: call('fu', 'TR2i_half', e), lambda: TR2i(e, half=True))
    # F3: sin(pi/2 + 2*x) is cos(2*x), whose formula was returned for sin(2*x)
    for e, base in ((sin(2*x), pi/4 + x), (cos(2*x), pi/4 + x), (sin(2*x), -x)):
        agree(lambda: call('fu', 'TR11_base', e, base), lambda: TR11(e, base))
    # F7: 36, a perfect power but no power of 2, was accepted
    for power in (4, 6, 8, 16, 32, 36):
        agree(lambda: call('fu', 'TR5_pow', sin(x)**power), lambda: TR5(sin(x)**power, max=40, pow=True))
    # F8: the rule of the sine was applied to an odd power of the cosine
    for e in (cos(x)**-3, sin(x)**-3, cos(x)**-2, tan(x)/cos(x)**5):
        agree(lambda: call('fu', 'TR15', e), lambda: TR15(e))
        agree(lambda: call('fu', 'TR16', e), lambda: TR16(e))
    for e in (sqrt(2)*cos(x) + sqrt(6)*sin(x), cos(x) + sqrt(3)*sin(x), cos(x)*sin(y) + sin(x)*cos(y)):
        agree(lambda: call('fu', 'TR10i', e), lambda: TR10i(e))


@pytest.mark.parametrize('e', [
    # R1: 1/sqrt(b) was counted as sqrt(b)
    sqrt(1 + sqrt(3)) + 1/sqrt(3 + 3*sqrt(3)), sqrt(-1 - sqrt(3)) + sqrt(-3 - 3*sqrt(3)),
    sqrt(1 + sqrt(3)) + sqrt(3 + 3*sqrt(3)),
    # R4: TypeError, a comparison of numbers which are not real
    sqrt(1 + sqrt(2) + I), sqrt(2*sqrt(1 - sqrt(2)) + sqrt(3 + sqrt(2)) + 1),
    # R5: IndexError, fourth roots among the square roots
    sqrt(((3*sqrt(7) + 5)*(3*sqrt(10) + 3*sqrt(6) + 3)).expand()),
    3*sqrt(3*sqrt(2)/2 + 1)/2 + 7*sqrt(3*sqrt(7) + 5) + sqrt(3*sqrt(10) + 3*sqrt(6) + 3)/2])
def test_sqrtdenest(e: Expr) -> None:
    agree(lambda: call('radsimp', 'sqrtdenest', e, Integer(3)), lambda: sqrtdenest(e))


@pytest.mark.parametrize('e', [
    # R3: did not end
    1/(1 + sqrt(1 + I)*sqrt(1 - I)), 1/(1 + sqrt(2)*sqrt(2 + I)), 1/(3*sqrt(5)*sqrt(2 + I) + 2)])
def test_radsimp_of_products_of_radicals(e: Expr) -> None:
    agree(lambda: call('radsimp', 'radsimp', e, true, Integer(4)), lambda: radsimp(e))


def test_generic_radsimp() -> None:
    # R2: the conjugate had sqrt(x*y) for sqrt(x)*sqrt(y)
    for e in (1/(1 + sqrt(x)*sqrt(y)), 1/(x**R(3, 2) + 5), 1/(3 + 5*I*sqrt(x)), 1/(x/sqrt(y) - sqrt(x))):
        agree(lambda: call('radsimp', 'radsimp', e, true, Integer(4), true), lambda: radsimp(e, generic=True))


def test_surds_without_square_roots() -> None:
    # IndexError
    for e in (sqrt(7)*3**R(1, 4) + sqrt(7)*3**R(3, 4), sqrt(6) + sqrt(10) + sqrt(7)):
        agree(lambda: call('radsimp', 'split_surds', e), lambda: split_surds(e))
    for d in (1 + sqrt(2)*I + sqrt(3), sqrt(2) + sqrt(5), 1 + I*sqrt(2)):
        agree(lambda: call('radsimp', 'rad_rationalize', Integer(1), d), lambda: rad_rationalize(Integer(1), d))


def test_combsimp_at_the_boundary() -> None:
    # W4: the quotient of gamma functions is 0/0 where the base is a nonpositive integer
    m, k = Symbol('m', integer=True, nonnegative=True), Symbol('k', integer=True, nonnegative=True)
    n = Symbol('n', integer=True)
    for e in (ff(m - 1, m), rf(m, m), rf(2*m, m), 1/rf(2*m, 2*m - 1), ff(m - 3, m), rf(m, m)*ff(m - 1, m), rf(n, k),
              rf(m, k), rf(-m, k), ff(n, k), rf(x, k), binomial(n, k)/factorial(k)):
        agree(lambda: call('combsimp', e), lambda: combsimp(e))


def test_gammasimp_with_cases() -> None:
    # the cases at the zeros of the denominator, of an earlier commit
    n = Symbol('n', integer=True)
    for e in (gamma(x + 1)/gamma(x), gamma(n + 1)/gamma(n), gamma(n)/gamma(n + 2), gamma(x)*gamma(1 - x),
              gamma(n + 3)/(n*gamma(n + 1))):
        agree(lambda: call('gammasimp', e), lambda: gammasimp(e))


def expand(f: Expr) -> Any:
    return call('hyperexpand', f, false, 'default', NONE)


@pytest.mark.parametrize('f', [
    # H1: the factor z**b of z**b*exp(-z) was dropped at 0
    meijerg([], [], [Integer(1)], [], 0), meijerg([], [], [R(1, 2)], [], 0), meijerg([], [], [1], [R(1, 2)], 0),
    meijerg([R(1, 3)], [], [1], [], 0), meijerg([], [], [0], [], 0), meijerg([], [], [-R(1, 2)], [], 0),
    # H2: Ei(z) - log(z), off by I*pi/z on the negative axis
    hyper([1, 1], [2, 2], z), hyper([1, 1], [2, 2], R(-7, 10)), hyper([1, 1], [2, 2], R(1, 5) - 2*I/5),
    # H4: 4/7 for a divergent series of positive terms
    hyper([R(1, 2), 1], [R(1, 3)], 1), hyper([R(1, 2), R(1, 3)], [R(1, 5)], 1), hyper([R(1, 2), R(1, 3)], [2], 1),
    hyper([-2, 1], [R(1, 3)], 1),
    # the complex conjugate at negative numbers
    meijerg([], [], [R(1, 3)], [], R(-7, 10)), meijerg([R(1, 2)], [], [0], [], R(-2)),
    meijerg([R(-3, 4), 2], [5], [], [1, 2], R(-7, 10)), meijerg([1, 1], [], [1], [0], R(-2))])
def test_hyperexpand(f: Expr) -> None:
    agree(lambda: expand(f), lambda: hyperexpand(f))


@pytest.mark.parametrize('ap, bq', [
    # H5: log(1 - exp_polar(4*I*pi/3)*z**(1/3)) had no numerical value
    ([R(1), R(1, 3)], [R(4, 3)]), ([R(1), R(3, 4)], [R(7, 4)]), ([R(2), R(-1, 4)], [R(11, 4)])])
def test_hyperexpand_with_roots_of_unity(ap: list[Expr], bq: list[Expr]) -> None:
    agree(lambda: expand(hyper(ap, bq, z)), lambda: hyperexpand(hyper(ap, bq, z)))


@pytest.mark.parametrize('argument', [-z, -z/2, z, 2*z])
def test_hyperexpand_with_an_exponential_integral(argument: Expr) -> None:
    # nan at -z: expint(exp_polar(0), z*exp_polar(2*I*pi)) of the polarified expint(1, -z)
    f = hyper([1, 1, R(3, 2)], [2, 2, R(5, 2)], argument)
    agree(lambda: expand(f), lambda: hyperexpand(f))
    for point in (R(7, 10), R(-7, 10), R(1, 2) + I/3, R(-1, 2) - I/3):
        value = complex(expand(f).subs(z, point).evalf())
        assert abs(value - complex(f.subs(z, point).evalf())) < 1e-9, point


def test_expint_of_a_polar_order() -> None:
    # expint(1, -z) polarified has the order exp_polar(0): nan
    for order in (1, 2, 3):
        e = expint(order, -z*exp_polar(I*pi))
        polar = rc.logic_call('polarify', [e, true, false]).args[0]
        assert str(polar) == str(polarify(e)[0])


def test_polarify_replaces_dummies() -> None:
    # sqrt(-t) stayed for a dummy t: hyperexpand of a function of 2*z had the wrong sign on a half plane
    t = Dummy('t')
    e = sqrt(-t)*exp(t)
    polar, back = rc.logic_call('polarify', [e, true, false]).args
    assert str(polar) == str(polarify(e)[0]) and back.args[0].args[1] == t


def test_powsimp_of_a_base_which_is_its_own_negative() -> None:
    n = Symbol('n')
    # a panic: the exponent of -b was read after b, the same base, had been removed
    base = zoo*n + zoo*n**2
    f = Mul(base, exp(z))
    agree(lambda: rc.logic_call('powsimp', [Symbol('powsimp'), f, false, Symbol('all'), false]), lambda: powsimp(f))
