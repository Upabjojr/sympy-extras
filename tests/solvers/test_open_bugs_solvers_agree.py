"""The open bugs fixed in the solvers, the sums, the products and the sets in
the Rust port, against the Python on the inputs of its regression tests
(``solvers/tests/test_open_bugs_c.py``, ``test_open_bugs_f.py``,
``test_complex_exponentials_over_reals.py``, ``test_solveset_native.py``,
``concrete/tests/test_open_bugs_c.py``, ``test_open_bugs_e.py``,
``test_open_bugs_g.py``, ``test_delta.py``, ``test_products.py``,
``sets/tests/test_sympy_issue_31275_sweep_v216_v311.py`` and
``assumptions/tests/test_open_bugs_c.py``)."""
from __future__ import annotations

import re
from typing import Callable, Optional, Sequence, Union

import pytest

from sympy_extras.assumptions.solve import solve
from sympy_extras.concrete.delta import deltaproduct, deltasummation
from sympy_extras.concrete.expr_with_limits import Product, Sum, product_, sum_
from sympy_extras.concrete.products import product
from sympy_extras.concrete.summations import summation
from sympy_extras.core import (Eq, Expr, Float, Function, Ge, I, Integer, Le, Rational, Symbol, Tuple, oo, pi, sqrt)
from sympy_extras.core.basic import Basic
from sympy_extras.core.function import AppliedUndef
from sympy_extras.core.logic import Boolean
from sympy_extras.core.mod import Mod
from sympy_extras.functions import Abs, binomial, exp, factorial, gamma, log, real_root, sign
from sympy_extras.functions.elementary.piecewise import Piecewise
from sympy_extras.functions.special.tensor_functions import KroneckerDelta
from sympy_extras.sets.conditionset import ConditionSet
from sympy_extras.sets.fancysets import Complexes, Integers, image_set
from sympy_extras.sets.sets import FiniteSet, Interval, Reals, Set, intersection, interval
from sympy_extras.solvers.recurr import rsolve_linear
from sympy_extras.solvers.solveset import solveset

from ..conftest import load

rc = load("sympy_extras_rs.core")
NONE = Symbol('NONE')
x, y, t, c, n = (Symbol(name) for name in 'xytcn')
k, m, a = Symbol('k'), Symbol('m'), Symbol('a')
real_x = Symbol('x', real=True)
i, j, p, q = (Symbol(name, integer=True) for name in 'ijpq')


def _call(name: str, *args: Basic) -> Optional[Basic]:
    found = rc.logic_call(name, list(args))
    assert isinstance(found, Basic)
    return None if found == NONE else found


def _text(f: Callable[[], Optional[Basic]]) -> str:
    """The result as text, the numbers of the dummies left out, or the name
    of the exception."""
    try:
        found = f()
    except (ArithmeticError, NotImplementedError, TypeError, ValueError) as error:
        assert 'not ported' not in str(error), error
        return type(error).__name__
    text = re.sub(r'\b_?([a-zA-Z]+)_?\d+\b', r'\1', str(found))
    # (the images a + b*n and a - b*n of the integers are the same set: the Python has one or the other after the
    # hash seed, exp(I*x) + exp(-I*x) + 1 = 0 solved for exp(I*x) or for exp(-I*x))
    return re.sub(r'Lambda\(_n, -(2\*)?_n\*pi', r'Lambda(_n, \1_n*pi', text)


def _agree(rust: Callable[[], Optional[Basic]], python: Callable[[], Optional[Basic]]) -> str:
    text = _text(rust)
    assert text == _text(python)
    return text


# ---------------------------------------------------------------------------
# the sums and the products

def _summed(f: Expr, *limits: Union[tuple[Symbol, Expr, Expr], tuple[Symbol, Interval]]) -> str:
    def rust() -> Optional[Basic]:
        node = _call('sum_', f, *[Tuple(*limit) for limit in limits])
        return None if node is None else _call('sum_doit', node)
    # (Sum.doit evaluates the sums inside the summand too, summation does not)
    text = _agree(rust, lambda: sum_(f, *limits).doit())
    if len(limits) == 1:
        return _agree(lambda: _call('summation', f, Tuple(*limits[0])), lambda: summation(f, *limits))
    return text


zero, one = Integer(0), Integer(1)

SUPPORTED: list[tuple[Expr, Expr, Expr]] = [
    (binomial(6, k), zero, m), (k*2**k*binomial(4, k - 1), a, m), (binomial(5, k), -oo, oo),
    (binomial(5, 3 - k), a, oo), (binomial(3, k)*binomial(4, k + 6), a, m), (binomial(3, k)*binomial(4, 2 - k), -oo, m),
    (binomial(3, k)/k, zero, m)]


@pytest.mark.parametrize('case', SUPPORTED, ids=str)
def test_sums_of_a_finite_support(case: tuple[Expr, Expr, Expr]) -> None:
    f, low, high = case
    _summed(f, (k, low, high))


def test_sum_of_binomials_to_a_symbolic_limit_is_evaluated() -> None:
    assert 'Sum' not in _summed(binomial(6, k), (k, zero, m))


INTERVALS: list[Interval] = [
    Interval(2, 5, True, True), Interval(2, 5), Interval(Rational(3, 2), Rational(11, 2)),
    Interval(Rational(3, 2), 6, False, True), Interval(0, 4, True),
    Interval(Rational(1, 2), Rational(7, 2), True, True)]


@pytest.mark.parametrize('over', INTERVALS, ids=str)
def test_sums_and_products_over_an_interval(over: Interval) -> None:
    _summed(x, (x, over))
    assert _call('sum_', x, Tuple(x, over)) == sum_(x, (x, over))
    assert _call('summation', x, Tuple(x, over)) == summation(x, (x, over))
    assert _call('product_', x, Tuple(x, over)) == product_(x, (x, over))
    assert _call('product', x, Tuple(x, over)) == product(x, (x, over))


def test_infinite_sum_over_an_interval() -> None:
    _summed(1/x**2, (x, Interval(0, oo, True, True)))


def test_outer_sum_of_wester_r23() -> None:
    inner = summation(factorial(n)/(factorial(k)**2*factorial(n - 2*k))*(x/y)**k*(x*y)**(n - k), (n, 2*k, oo))
    _summed(inner, (k, zero, oo))
    assert 'Sum' in _summed(Piecewise((gamma(2*k + 1)/factorial(k)**2/8**k, a > 0), (Sum(1/k, (k, 1, a)), True)),
                            (k, zero, oo))


def test_sums_of_exponentials() -> None:
    l1, l2 = Symbol('l1'), Symbol('l2')
    assert 'Sum' not in _summed(exp(-l1*i - l2*j), (j, zero, i), (i, zero, n))
    for f in [(i + 1)*exp(-l1)**i, exp(l1*i)*exp(l2*i), exp(2*i + 1), exp(i**2), exp(l1*i)*binomial(n, i)]:
        _summed(f, (i, zero, n))


DELTAS: list[tuple[Expr, Symbol, Expr, Expr]] = [
    (KroneckerDelta(i, 1), i, Integer(2), p), (i*KroneckerDelta(i, 1), i, p + 3, p), (KroneckerDelta(i, j), i, zero, p),
    (KroneckerDelta(i, j), i, Integer(5), one), (KroneckerDelta(i, j) + i, i, one, p),
    (KroneckerDelta(2*i, j), i, zero, p), (KroneckerDelta(q*i, j), i, zero, p),
    (KroneckerDelta(i, j), i, one, Integer(3)), (KroneckerDelta(i, j), i, p, p - 1),
    (KroneckerDelta(i, j)*x**i, i, -oo, p), (KroneckerDelta(i, j), i, -oo, oo)]


@pytest.mark.parametrize('case', DELTAS, ids=str)
def test_sums_and_products_of_deltas(case: tuple[Expr, Symbol, Expr, Expr]) -> None:
    f, index, low, high = case
    limit = (index, low, high)
    _agree(lambda: _call('deltasummation', f, Tuple(*limit)), lambda: deltasummation(f, limit))
    _summed(f, limit)
    if low != -oo:
        for g in (f, f + 1):
            _agree(lambda: _call('deltaproduct', g, Tuple(*limit)), lambda: deltaproduct(g, limit))


def test_products_with_algebraic_and_pi_coefficients() -> None:
    for f in (i - sqrt(2), i - pi, i**2 - 2, i**2 - sqrt(2)*i - 1):
        _agree(lambda: _call('product', f, Tuple(i, one, p)), lambda: product(f, (i, one, p)))
    _summed(1/((i + pi)*(i + pi + 1)), (i, one, p))


def test_numerical_value_of_a_product_with_integer_bounds() -> None:
    for node, digits in [(Product(n, (n, 1, 4)), 15), (Product(n, (n, 1, 0)), 15), (Product(1/n, (n, 1, 30)), 30),
                         (Product(1 + 1/n**2, (n, 1, oo)), 15), (Product(n, (n, 4, 1)), 15),
                         (Product(n + x, (n, 1, 3)), 15)]:
        found = rc.logic_call('evalf', [node, Integer(digits), Tuple()])
        expected = node.evalf(digits)
        if isinstance(expected, Float):
            assert isinstance(found, Float), node
            assert abs(found - expected) <= abs(expected)*Rational(1, 10**(digits - 1)), node
        else:
            assert found == expected, node


# ---------------------------------------------------------------------------
# the sets

def test_images_of_intervals_under_monotone_polynomials() -> None:
    base = intersection(interval(-2, 0), interval(real_x, Symbol('y', real=True)))
    ends = interval(real_x, Symbol('y', real=True))
    cases: list[tuple[Expr, Set]] = [
        (t**2, base), (t**2, interval(-2, 0)), (t**3, ends), (1 - t**3, ends), (t**3 - 2*t, interval(1, 2)),
        (t**2, interval(-2, 3)), (t**3 - 2*t, interval(-1, 2)), (t**2, Interval(0, 1, True)), (t**2, interval(x, y)),
        (t**2, Reals), (t**2 + a, interval(0, 1)), (t**5 - t, interval(sqrt(2), 3)), (exp(t), interval(0, 1))]
    for f, s in cases:
        text = _agree(lambda: _call('image_set', Tuple(t), f, s), lambda: image_set(Tuple(t), f, s))
        if (f, s) == cases[0]:
            assert text.startswith('ConditionSet')


# ---------------------------------------------------------------------------
# the solvers

def _solved(relation: Boolean, unknown: Symbol, domain: Set, generic: bool = False) -> str:
    return _agree(
        lambda: _call('transcendental', Symbol('solveset'), relation, unknown, domain,
                      Symbol('yes' if generic else 'no')),
        lambda: solveset(relation, unknown, domain, generic=generic))


def _statements_solved(statements: Sequence[Boolean], unknown: Symbol, domain: Optional[Set] = None) -> str:
    return _agree(
        lambda: _call('assume_solve', Tuple(*statements), Tuple(unknown), Tuple(), NONE if domain is None else domain,
                      Symbol('False'), Symbol('formula')),
        lambda: solve(statements, unknown, domain=domain))


LOGARITHMS: list[Expr] = [
    log(x) - log(2*x) + log(2), log(2*x) - log(x) - log(2) + x + 1, log(2*x) - log(x) - log(2) + x,
    log(x) - log(3*x) + log(3) + x**2 - 1, log(x - 3) + log(x + 3), log(x + 1) - log(2*x - 1)]


@pytest.mark.parametrize('f', LOGARITHMS, ids=str)
def test_logarithms_cancelled_by_expansion_keep_their_domain(f: Expr) -> None:
    for domain in (Reals, Complexes):
        _solved(Eq(f, 0), x, domain)
        _statements_solved([Eq(f, 0)], x, domain)
    _solved(Eq(f, 0), x, Complexes, generic=True)
    _statements_solved([Eq(f.subs(x, real_x), 0)], real_x)


EXPONENTIALS: list[Boolean] = [
    Eq(exp(I*x) + 1 + exp(-I*x), 0), Eq(exp(I*x), 1), Eq(exp(2*I*x) + exp(-2*I*x), 1), Eq(exp(I*x) + exp(-I*x), 3),
    Eq(x*exp(I*x), 0), exp(I*x) + exp(-I*x) > 1, Eq(exp(I*x) + x, 1)]


@pytest.mark.parametrize('relation', EXPONENTIALS, ids=str)
def test_exponentials_of_imaginary_arguments_over_the_reals(relation: Boolean) -> None:
    _solved(relation, x, Reals)


def test_exponentials_of_imaginary_arguments_in_a_range() -> None:
    text = _statements_solved([Eq(exp(I*x) + 1 + exp(-I*x), 0), Ge(x, zero), Le(x, 2*pi)], x, Reals)
    assert text == str(FiniteSet(2*pi/3, 4*pi/3))


MODULAR: list[tuple[Expr, Expr, Expr, Expr, Expr]] = [
    (Integer(2), Integer(2), Integer(-1), Integer(42), zero), (one, Integer(2), zero, Integer(7), one),
    (Integer(3), Integer(2), Integer(5), Integer(10), one), (Rational(1, 3), Integer(3), zero, one, zero),
    (Integer(8), Integer(2), zero, Integer(3), Integer(2)),
    (Integer(5), Integer(10), Integer(3), Integer(8), Integer(3)),
    (Integer(-3), Integer(2), one, Integer(6), Integer(4)),
    (Rational(7, 4), Integer(2), Rational(1, 4), Integer(3), Integer(2)),
    (one, Integer(2), zero, Integer(7), Integer(9)),
    (one, Rational(1, 2), zero, Integer(7), one), (one, Integer(3), zero, Integer(10**6), one)]


@pytest.mark.parametrize('case', MODULAR, ids=str)
def test_modular_equations_with_a_power(case: tuple[Expr, Expr, Expr, Expr, Expr]) -> None:
    factor, base, constant, modulus, value = case
    _solved(Eq(Mod(factor*base**x + constant, modulus), value), x, Integers)


SIGNED: list[Expr] = [
    -2*real_x/(3*real_root(real_x**2 - 1, 3)**2) + 2*real_root(real_x, 3)**2/(3*real_x),
    Abs(real_x**2 - 1)**Rational(2, 3) - real_x, Abs(real_x - 1) + Abs(real_x + 1) - 4, Abs(real_x)*sign(real_x - 1),
    Abs(real_x) + sqrt(real_x - 2) - 3, Abs(real_x - 1)*sqrt(4 - real_x**2) - 1]


@pytest.mark.parametrize('f', SIGNED, ids=str)
def test_real_roots_of_expressions_with_signs(f: Expr) -> None:
    assert not _solved(Eq(f, 0), real_x, Reals).startswith('ConditionSet')


def test_integer_solutions_in_a_bounded_range() -> None:
    s = Symbol('s', integer=True)
    assert _statements_solved([Ge(s, 2), Eq(Mod(2*s + 3, s - 3), 0), Le(s, 100)], s) == '{2, 4, 6, 12}'
    unknown = Function('P')
    statements = [Ge(s, 2), Eq(unknown(2*s + 3, s - 3), 0), Le(s, 100)]
    _statements_solved(statements, s)
    assert isinstance(solve(statements, s), ConditionSet)


F, r = Function('F'), Function('r')
Init = Optional[dict[AppliedUndef, Union[Expr, int]]]

RECURRENCES: list[tuple[Union[Expr, Eq], AppliedUndef, Init]] = [
    # functions of more arguments
    (F(n + 1, t) - F(n, 2*t), F(n, t), {F(0, t): t}), (F(n + 1, y, t) - F(n, y + 1, y*t), F(n, y, t), {F(0, y, t): t}),
    (F(n + 1, t) - (n + 1)*F(n, t/2 + 1), F(n, t), {F(0, t): t**3}), (F(n + 1, t) - 3*F(n, t + 2), F(n, t), None),
    (F(n + 1, t) - t*F(n, 2*t), F(n, t), None), (F(n + 1, t) - F(n, t**2), F(n, t), None),
    (F(n + 1, t) - F(n, t + n), F(n, t), None), (F(n + 2, t) - F(n, t), F(n, t), None),
    (F(n + 1, t) - F(n, 2*t), F(n, t), {F(1, t): t}), (F(n + 1, t) - F(n, 2*t) - 1, F(n, t), None),
    # coefficients rational in c**n
    (Eq(r(n), (1 + c - c**(n - 1) - c**(n + 1))/(1 - c**n)*r(n - 1) - c*(1 - c**(n - 2))/(1 - c**(n - 1))*r(n - 2) + 1),
     r(n), {r(1): Integer(1), r(2): (2 + 2*c + c**2)/(1 + c)}),
    ((2**n + 1)*r(n + 1) - (2**(n + 1) + 1)*r(n), r(n), None),
    ((c**(n + 1) - 1)*r(n + 1) - (c**n - 1)*r(n) - n, r(n), None),
    ((c**(n + 1) - 1)*r(n + 1) - (c**n - 1)*r(n) - 1, r(n), None),
    (r(n + 1) - c**n*r(n), r(n), None), (r(n + 1) - (n + c**n)*r(n), r(n), None)]


@pytest.mark.parametrize('case', RECURRENCES, ids=str)
def test_recurrences(case: tuple[Union[Expr, Eq], AppliedUndef, Init]) -> None:
    equation, unknown, init = case
    given: Basic = NONE if init is None else Tuple(*[Tuple(point, value) for point, value in init.items()])
    _agree(lambda: _call('recurr', Symbol('rsolve_linear'), equation, unknown, given, zero, zero, Integer(6)),
           lambda: rsolve_linear(equation, unknown, init))
