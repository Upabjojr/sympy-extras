"""The asymptotic expansions of sequences (series round, task ST) in the Rust
port against the Python: the Euler-Maclaurin expansions of sums and products
with their constants (:mod:`~sympy_extras.series.eulermaclaurin`), the
coefficients of generating functions by singularity analysis
(:mod:`~sympy_extras.series.singularityanalysis`), their common entry
(:mod:`~sympy_extras.series.discreteasymptotic`) and the limits of sequences
which use them (:func:`~sympy_extras.series.limitseq.limit_seq`, recursive
sequences too). The Python regression tests run with the functions of the Rust
port in the place of the Python ones, then the answers of the two are
compared."""
from __future__ import annotations

from typing import Callable, Final, Optional, Union

import pytest

from sympy_extras.concrete.expr_with_limits import Product, Sum
from sympy_extras.core import Dummy, Integer, Rational, Symbol, Tuple, oo, sqrt
from sympy_extras.core.basic import Basic
from sympy_extras.core.expr import Expr, ExprLike, as_expr, to_expr
from sympy_extras.core.function import Function
from sympy_extras.functions import atan, binomial, cos, exp, factorial, gamma, log, sin
from sympy_extras.series.discreteasymptotic import discrete_asymptotic
from sympy_extras.series.eulermaclaurin import product_expansion, sum_expansion
from sympy_extras.series.limitseq import limit_seq
from sympy_extras.series.sequences import RecursiveSeq
from sympy_extras.series.singularityanalysis import coefficient_asymptotic
from sympy_extras.series.tests import test_series_round_ST as regression
from sympy_extras.solvers.holonomic_sequences import HolonomicSequence

from .conftest import load

rc = load("sympy_extras_rs.core")

n = Symbol('n', integer=True, positive=True)
k = Symbol('k', integer=True, positive=True)
x, N = Symbol('x'), Symbol('N')
M = Symbol('M', positive=True)
y = Function('y')
NONE: Final[Symbol] = Symbol('NONE')


# ---------------------------------------------------------------------------
# the functions of the Rust port under the signatures of the Python ones

def _call(name: str, *args: Basic) -> Basic:
    found = rc.logic_call(name, list(args))
    assert isinstance(found, Basic)
    return found


def _optional(found: Basic) -> Optional[Expr]:
    return None if found == NONE else as_expr(found)


class _Sum:
    """What the tests read of a :class:`SumExpansion`."""

    def __init__(self, found: Basic) -> None:
        expansion, constant, exact, convergent = found.args
        self.expansion: Final[Expr] = as_expr(expansion)
        self.constant: Final[Expr] = as_expr(constant)
        self.exact: Final[bool] = exact == Integer(1)
        self.convergent: Final[bool] = convergent == Integer(1)

    def as_expr(self) -> Expr:
        return self.expansion


class _Product:
    """What the tests read of a :class:`ProductExpansion`."""

    def __init__(self, found: Expr) -> None:
        self.expansion: Final[Expr] = found

    def as_expr(self) -> Expr:
        return self.expansion


def _sum_expansion(f: ExprLike, index: Symbol, a: ExprLike, upper: ExprLike, order: int = 3,
                   constant: Optional[Expr] = None) -> Optional[_Sum]:
    found = _call('limit_seq', Symbol('sum_expansion'), to_expr(f), index, to_expr(a), to_expr(upper), Integer(order),
                  NONE if constant is None else constant)
    return None if found == NONE else _Sum(found)


def _product_expansion(f: ExprLike, index: Symbol, a: ExprLike, upper: Symbol, order: int = 3) -> Optional[_Product]:
    found = _optional(_call('limit_seq', Symbol('product_expansion'), to_expr(f), index, to_expr(a), upper,
                            Integer(order)))
    return None if found is None else _Product(found)


def _coefficient_asymptotic(f: ExprLike, variable: Symbol, index: Symbol, order: int = 3) -> Optional[Expr]:
    return _optional(_call('limit_seq', Symbol('coefficient_asymptotic'), to_expr(f), variable, index,
                           Integer(order)))


def _encoded(s: HolonomicSequence) -> Tuple:
    def numbers(values: list[Expr]) -> Tuple:
        return Tuple(*values)
    operator = [numbers([Rational(c.numerator, c.denominator) for c in p]) for p in s.coefficients]
    initial = [Rational(c.numerator, c.denominator) for c in s.terms(s.order + s.start + 3)]
    return Tuple(Tuple(*operator), numbers(list(initial)), Integer(s.start))


def _discrete_asymptotic(sequence: Union[ExprLike, HolonomicSequence], index: Symbol, order: int = 3) -> Optional[Expr]:
    name = Symbol('discrete_asymptotic')
    if isinstance(sequence, HolonomicSequence):
        return _optional(_call('holonomic', name, _encoded(sequence), index, Integer(order)))
    return _optional(_call('limit_seq', name, to_expr(sequence), index, Integer(order)))


def _limit_seq(e: Union[ExprLike, RecursiveSeq], index: Optional[Symbol] = None, trials: int = 5) -> Optional[Expr]:
    argument: Basic = e if isinstance(e, RecursiveSeq) else to_expr(e)
    return _optional(_call('limit_seq', Symbol('limit'), argument, NONE if index is None else index, Integer(trials)))


# ---------------------------------------------------------------------------
# the Python regression tests

REGRESSION: Final[list[str]] = sorted(name for name in dir(regression) if name.startswith('test_'))


@pytest.mark.parametrize('name', REGRESSION)
def test_regression(name: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(regression, 'limit_seq', _limit_seq)
    monkeypatch.setattr(regression, 'sum_expansion', _sum_expansion)
    monkeypatch.setattr(regression, 'product_expansion', _product_expansion)
    monkeypatch.setattr(regression, 'coefficient_asymptotic', _coefficient_asymptotic)
    monkeypatch.setattr(regression, 'discrete_asymptotic', _discrete_asymptotic)
    test: Callable[[], None] = getattr(regression, name)
    test()


# ---------------------------------------------------------------------------
# the two on the same inputs

SUMS: Final[list[tuple[Expr, Expr, Expr, int]]] = [
    (1/k, Integer(1), N, 4),
    (1/k, Integer(5), N, 2),
    (1/k, Integer(1), 2*n + 1, 3),
    (1/k**2, Integer(1), N, 4),
    (log(k), Integer(1), N, 2),
    (log(k)**2, Integer(1), N, 2),
    (log(k)/k, Integer(2), N, 2),
    (k*log(k), Integer(1), N, 3),
    (k**2*log(k), Integer(1), N, 3),
    (1/sqrt(k), Integer(1), N, 3),
    (sqrt(k)*log(k), Integer(1), N, 1),
    (k**2, Integer(0), N, 2),
    (k**3 - 2*k, Integer(-2), N, 2),
    (1/(k + Rational(1, 2)), Integer(1), N, 2),
    (1/(k**2 + 1), Integer(-3), N, 3),
    (1/k - log(1 + 1/k), Integer(1), N, 2),
    # no expansion, a pole at a term, a lower limit which is not an integer
    (sin(k), Integer(1), N, 2),
    (1/log(k), Integer(2), N, 2),
    (1/k, Integer(0), N, 2),
    (1/k, Rational(1, 2), N, 2),
]


@pytest.mark.parametrize('case', range(len(SUMS)))
def test_sum_expansion(case: int) -> None:
    f, a, upper, order = SUMS[case]
    python, rust = sum_expansion(f, k, a, upper, order), _sum_expansion(f, k, a, upper, order)
    if python is None or rust is None:
        assert python is None and rust is None
        return
    assert rust.as_expr() == python.as_expr()
    assert rust.constant == python.constant
    assert (rust.exact, rust.convergent) == (python.exact, python.convergent)


def test_sum_expansion_with_a_given_constant() -> None:
    constant = Dummy('C', real=True)
    for f in (1/k, 1/k**2, k**2, log(k)/k**2):
        python, rust = sum_expansion(f, k, 1, N, 2, constant), _sum_expansion(f, k, 1, N, 2, constant)
        assert python is not None and rust is not None
        assert rust.as_expr() == python.as_expr()


PRODUCTS: Final[list[tuple[Expr, int, int]]] = [
    (k**k, 1, 2),
    (k, 1, 3),
    (1 + 1/k, 1, 3),
    (1 + 1/k**2, 1, 2),
    ((2*k - 1)/(2*k), 1, 2),
    (k**(1/k), 1, 2),
    # a factor which is not positive
    (k - 2, 1, 2),
]


@pytest.mark.parametrize('case', range(len(PRODUCTS)))
def test_product_expansion(case: int) -> None:
    f, a, order = PRODUCTS[case]
    python, rust = product_expansion(f, k, a, M, order), _product_expansion(f, k, a, M, order)
    if python is None or rust is None:
        assert python is None and rust is None
        return
    assert rust.as_expr() == python.as_expr()


COEFFICIENTS: Final[list[tuple[Expr, int]]] = [
    # poles
    (1/(1 - x)**3, 3),
    (1/(1 - x**2), 3),
    (1/((1 - x)**2*(1 - 2*x)), 3),
    (1/(1 - x - x**2), 3),
    (1/(1 - x - x**2 - x**3), 3),
    (exp(-x)/(1 - x), 3),
    (1/((1 - x)*sqrt(1 - x/2)), 2),
    # branch points
    ((1 - sqrt(1 - 4*x))/(2*x), 2),
    (1/sqrt(1 - 4*x), 3),
    (1/sqrt(1 - 6*x + x**2), 2),
    ((1 - x - sqrt(1 - 2*x - 3*x**2))/(2*x**2), 3),
    ((1 - x)**Rational(1, 3), 2),
    (exp(x)/sqrt(1 - x), 2),
    (1/sqrt(1 - x**2), 2),
    # logarithms
    (log(1/(1 - x)), 3),
    (log(1 - x)/(1 - x), 3),
    (log(1 - x)**2, 2),
    (log(1 - x)/sqrt(1 - x), 2),
    # no singularity, a pole at 0, a branch point off the real axis, other functions
    (1 + x**2, 3),
    (exp(x), 3),
    (1/x, 3),
    (sqrt(1 + x**2), 2),
    (atan(x), 2),
]


@pytest.mark.parametrize('case', range(len(COEFFICIENTS)))
def test_coefficient_asymptotic(case: int) -> None:
    f, order = COEFFICIENTS[case]
    assert _coefficient_asymptotic(f, x, n, order) == coefficient_asymptotic(f, x, n, order)


SEQUENCES: Final[list[tuple[Union[Expr, HolonomicSequence], int]]] = [
    (Sum(1/k**2, (k, 1, n)), 4),
    (Sum(log(k), (k, 1, n)), 2),
    (Product(k, (k, 1, n)), 2),
    (binomial(2*n, n), 2),
    (gamma(n + Rational(1, 2))/gamma(n), 2),
    (Sum(2**k/k, (k, 1, n)), 3),
    (Sum(3**k*k**2, (k, 0, n)), 3),
    (Sum(factorial(k), (k, 1, n)), 3),
    (Sum(binomial(n, k)**2, (k, 0, n)), 3),
    (n**2, 3),
    (HolonomicSequence([[-1], [-1], [1]], [0, 1]), 3),
    (HolonomicSequence([[2], [-3], [1]], [1, 5]), 3),
    (HolonomicSequence([[1, 1], [-6, -9], [1, 2]], [1, 3]), 2),
    (HolonomicSequence([[1, 3, 3, 1], [-34, -153, -231, -117], [1, 6, 12, 8]], [1, 5]), 3),
]


@pytest.mark.parametrize('case', range(len(SEQUENCES)))
def test_discrete_asymptotic(case: int) -> None:
    sequence, order = SEQUENCES[case]
    assert _discrete_asymptotic(sequence, n, order) == discrete_asymptotic(sequence, n, order)


LIMITS: Final[list[Expr]] = [
    Sum(1/k, (k, 1, 2*n)) - log(n),
    (Sum(1/k, (k, 1, n)) - log(n))*n,
    Sum(sqrt(k), (k, 1, n))/n**Rational(3, 2),
    n*(Sum(1/k**2, (k, 1, oo)) - Sum(1/k**2, (k, 1, n))),
    Sum(1/sqrt(k), (k, 1, n)) - 2*sqrt(n),
    (Sum(log(k), (k, 1, n)) - n*log(n) + n)/log(n),
    Product((2*k - 1)/(2*k), (k, 1, n))*sqrt(n),
]


@pytest.mark.parametrize('case', range(len(LIMITS)))
def test_limits_by_expansions(case: int) -> None:
    assert _limit_seq(LIMITS[case], n) == limit_seq(LIMITS[case], n)


RECURSIVE: Final[list[tuple[Expr, Expr]]] = [
    (sqrt(2 + y(n - 1)), Integer(0)),
    (sqrt(2 + y(n - 1)), Integer(100)),
    (1 + 1/y(n - 1), Integer(1)),
    ((y(n - 1) + 2/y(n - 1))/2, Integer(1)),
    (y(n - 1)/2 + 1, sqrt(3)),
    (2*y(n - 1) - 1, Integer(1)),
    (2*y(n - 1), Integer(1)),
    (1 - y(n - 1), Integer(0)),
    (cos(y(n - 1)), Integer(1)),
    (n*y(n - 1), Integer(1)),
]


@pytest.mark.parametrize('case', range(len(RECURSIVE)))
def test_recursive_sequences(case: int) -> None:
    recurrence, first = RECURSIVE[case]
    sequence = RecursiveSeq(recurrence, y(n), n, [first])
    assert _limit_seq(sequence) == limit_seq(sequence)
