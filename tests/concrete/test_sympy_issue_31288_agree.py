"""The Rust port of the fixes of sympy/sympy#31288 and
sympy/sympy#31294 in ``sympy_extras.concrete`` against the Python one, on
the calls of the tests of the Python package."""
from __future__ import annotations

from typing import Any, Callable, Optional

import pytest

from sympy_extras.concrete._evalf import euler_maclaurin
from sympy_extras.concrete.delta import deltaproduct
from sympy_extras.concrete.expr_with_limits import Product, Sum
from sympy_extras.concrete.gosper import gosper_sum
from sympy_extras.concrete.karr import karr_sum, summation
from sympy_extras.concrete.summations import summation as native_summation
from sympy_extras.core import Expr, Float, I, Integer, Rational, Symbol, Tuple, oo, sqrt
from sympy_extras.core.basic import Basic
from sympy_extras.functions import abs_, binomial, ceiling, exp, factorial, floor, harmonic, sin
from sympy_extras.functions.special.beta_functions import beta
from sympy_extras.functions.special.tensor_functions import KroneckerDelta

from ..conftest import load

rc = load("sympy_extras_rs.core")
NONE = Symbol('NONE')
k, n, j, m = (Symbol(name, integer=True) for name in 'knjm')
x, s = Symbol('x'), Symbol('s')
HALF, THIRD = Rational(1, 2), Rational(1, 3)


def outcome(f: Callable[[], Optional[Basic]]) -> Any:
    """The value of ``f()``, or the name of the error it raises."""
    try:
        found = f()
    except NotImplementedError as e:
        if 'not ported' in str(e):
            pytest.skip(str(e))
        return 'NotImplementedError'
    except (ArithmeticError, TypeError, ValueError) as e:
        return type(e).__name__
    return NONE if found is None else found


def agree(rust: Callable[[], Any], python: Callable[[], Optional[Basic]]) -> None:
    """The same value, up to the names of the bound variables."""
    got, wanted = outcome(rust), outcome(python)
    if isinstance(got, Basic) and isinstance(wanted, Basic):
        assert got == wanted or got.dummy_eq(wanted), (got, wanted)
    else:
        assert got == wanted


def evaluated(node: Basic) -> None:
    """The sum or product evaluated by both; one which its constructor
    already evaluates has nothing to compare."""
    if isinstance(node, (Sum, Product)):
        name = 'sum_doit' if isinstance(node, Sum) else 'product_doit'
        agree(lambda: rc.logic_call(name, [node]), lambda: node.doit())


@pytest.mark.parametrize('node', [
    # S2: oo for every degree
    Sum(k**3, (k, -oo, 0)), Sum(k, (k, -oo, 5)), Sum(-k, (k, -oo, 0)), Sum(3 + k, (k, -oo, 0)),
    Sum(k**2, (k, -oo, -1)), Sum(k**3 + k**2, (k, -oo, 0)), Sum(k**2 + k, (k, -oo, oo)), Sum(k**2 - k**3, (k, 1, oo)),
    # S7: the branch of the zeta function
    Sum((-k - I)**Rational(-3, 2), (k, 1, oo)), Sum((-2*k - 3*I)**Rational(-5, 2), (k, 1, oo)),
    Sum((-k + I)**Rational(-5, 2), (k, 1, oo)), Sum((3*k + I)**Rational(-5, 2), (k, 1, oo)),
    # S8: zeta(s, -oo)
    Sum(k**(-s), (k, -oo, oo)), Sum((k + HALF)**(-s), (k, -oo, oo)),
    # P2: the limits as they were
    Sum(sin(k)/k, (k, n, n - Symbol('p', integer=True, positive=True))),
    # G2: nan in the conditions at a = 0
    Sum(k*KroneckerDelta(Symbol('a', integer=True)*k, j), (k, 0, 3)),
    Sum(1/k, (k, -oo, -1)), Sum(1/((k - Rational(3, 2))**2*(k + 2)**2), (k, 2, oo))])
def test_sums(node: Sum) -> None:
    evaluated(node)


@pytest.mark.parametrize('base', [k - 5, -k, k, 2*k, -2*k - 1, k**2 - 9, k**2 + 1, k + HALF, k/(k + 1)])
def test_powers_of_a_base_which_changes_its_sign(base: Expr) -> None:
    # P1: sqrt(RisingFactorial(-4, n)), 2*sqrt(3) at n = 2, for -2*sqrt(3)
    for power in (HALF, THIRD, -HALF, Integer(2)):
        for low in (1, 4):
            evaluated(Product(base**power, (k, low, n)))


def test_products() -> None:
    evaluated(Product((k + 1)**x, (k, 0, n)))
    evaluated(Product((k - 5)**(I/100), (k, 6, 120)))
    evaluated(Product(sin(k)/k, (k, n, n - Symbol('p', integer=True, positive=True))))
    # P9: RecursionError
    inner = Product(sin(j*k), (j, 1, n))
    for f in (inner**2, 2*inner, sin(k)*inner):
        evaluated(Product(f, (k, 1, m)))


def test_free_symbol_named_as_a_bound_one() -> None:
    # P3: 6**k and 6*k: the free k of the outer limit was taken for positive
    t = Symbol('k')
    evaluated(Product(t, (t, 1, 3), (j, 1, abs_(t))))
    evaluated(Sum(t, (t, 1, 3), (j, 1, abs_(t))))


def test_product_with_two_deltas() -> None:
    # G1: the position of a delta was taken without the range
    a, b = KroneckerDelta(k, j), KroneckerDelta(k, m)
    evaluated(Product(1 + a + b, (k, 1, n)))
    for f in (a + b + 2, 1 + a + b + a*b, k + a + b):
        agree(lambda: rc.logic_call('deltaproduct', [f, Tuple(k, 0, 3)]),
              lambda: deltaproduct(f, (k, Integer(0), Integer(3))))


@pytest.mark.parametrize('f', [1/k**2, 1/k**3, exp(-k)/k, x/k**2, exp(-(k - 20)**2)])
def test_euler_maclaurin(f: Expr) -> None:
    # S3: the direct summation ended at the first term below eps
    for eps in (0.5, 0.1, 1e-6):
        found = rc.logic_call('floats', [Symbol('euler_maclaurin'), f, Tuple(k, 1, oo), Integer(10), Integer(2),
                                         Float(eps)])
        approximation, error = Sum(f, (k, 1, oo)).euler_maclaurin(m=10, n=2, eps=eps)
        assert found.args[0] == approximation, (f, eps)
        got = found.args[1]
        if got != error:
            # (the bound of the tail is a float)
            assert abs(float(got) - float(error)) <= 1e-9*abs(float(error)), (f, eps)


def test_euler_maclaurin_with_an_undefined_correction() -> None:
    # a correction term which is nan: (nan, nan)
    f = 1/k
    found = rc.logic_call('floats', [Symbol('euler_maclaurin'), f, Tuple(k, 0, 0), Integer(0), Integer(1), Float(0.1)])
    assert str(found) == str(Tuple(*euler_maclaurin(f, k, Integer(0), Integer(0), 0, 1, Float(0.1)) or ())) \
        == '(nan, nan)'


def karr(name: str, f: Expr, a: Expr, b: Expr, special: bool = True) -> Any:
    return rc.logic_call('karr', [Symbol(name), f, k, a, b, Symbol('auto'),
                                  Symbol('special' if special else 'nospecial')])


@pytest.mark.parametrize('f', [
    # D1: 1 - oo*beta(oo, 3/2), for oo
    k*beta(k, 3*HALF)/2, k**2*beta(k, 5*HALF), beta(k, HALF), 3*HALF*k*beta(k, 5*HALF)])
def test_infinite_moments(f: Expr) -> None:
    agree(lambda: karr('summation', f, Integer(1), oo), lambda: summation(f, (k, 1, oo)))
    agree(lambda: rc.logic_call('gosper', [Symbol('sum'), f, Tuple(k, 1, oo)]),
          lambda: gosper_sum(f, (k, Integer(1), oo)))


def test_antidifferences_at_infinity_by_limits() -> None:
    # oo was substituted: nan
    w = Symbol('w')
    cases: list[tuple[Expr, Expr, Expr]] = [
        (k**2/2**k, Integer(1), oo), (harmonic(k)/(k*(k + 1)), Integer(1), oo), (harmonic(k), Integer(1), oo),
        (2**k*k, -oo, Integer(-1)), ((-1)**k*k, Integer(1), oo), (w**k, Integer(1), oo)]
    for f, a, b in cases:
        agree(lambda: karr('karr_sum', f, a, b), lambda: karr_sum(f, (k, a, b)))
    f = 1/((k + w)*(k + w + 1))
    agree(lambda: karr('karr_sum', f, Integer(1), oo, False), lambda: karr_sum(f, (k, 1, oo), special_values=False))


def test_sums_up_to_floor() -> None:
    # C10: CoercionFailed
    z, r = Symbol('z', real=True), Symbol('r', real=True)
    cases: list[tuple[Expr, Expr]] = [((-1)**k*binomial(2, k)*(z - k)**2/2, floor(z)),
                                      ((-1)**k*binomial(3, k)*(z - k)**2/2, floor(z)),
                                      (1/(k + 1), ceiling(z/2)), (k*r**k, ceiling(z/2)),
                                      (2**k/factorial(k), Integer(5))]
    for f, top in cases:
        agree(lambda: rc.logic_call('summation', [f, Tuple(k, 0, top)]), lambda: native_summation(f, (k, 0, top)))


def test_square_roots_over_a_fixed_range() -> None:
    evaluated(Product(sqrt(k - 5*HALF), (k, 1, 120)))
