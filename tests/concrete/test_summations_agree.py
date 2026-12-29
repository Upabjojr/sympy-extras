"""The Rust port of ``concrete/summations.py``, ``products.py`` and
``delta.py`` against the Python one on the sums and products of their
tests (read with the core's parser: plain symbols; the numbers of the
dummies are not compared)."""
from __future__ import annotations

import re
from typing import Callable

import pytest

from sympy_extras.concrete.delta import deltaproduct, deltasummation
from sympy_extras.concrete.expr_with_limits import Product, Sum, product_, sum_
from sympy_extras.concrete.products import product_doit
from sympy_extras.concrete.summations import sum_doit
from sympy_extras.core import Symbol, Tuple
from sympy_extras.core.expr import Expr
from sympy_extras.core.parsing import parse

from ..conftest import load
from .values import has_hidden_zero, same_values

rc = load("sympy_extras_rs.core")


def outcome(f: Callable[[], object]) -> str:
    try:
        r = f()
    except NotImplementedError as e:
        return 'SKIP' if 'not ported' in str(e) else 'NotImplementedError'
    except Exception as e:
        return type(e).__name__
    return 'None' if r is None or str(r) == 'NONE' else re.sub(r'\b_?([a-zA-Z]+)\d+\b', r'\1', str(r))


#: (kind, the function, the limits (variable, lower, upper))
CASES: list[tuple[str, str, list[list[str]]]] = [
    ('sum', 'i**2', [['i', '1', 'n']]),
    ('sum', 'i**3', [['i', '0', 'n']]),
    ('sum', 'x**i', [['i', '0', 'n']]),
    ('sum', '2**i', [['i', '1', 'n']]),
    ('sum', '1/(i*(i + 1))', [['i', '1', 'n']]),
    ('sum', 'i', [['i', '1', '4']]),
    ('sum', 'i**(-2)', [['i', '1', 'oo']]),
    ('sum', '1/i', [['i', '1', 'n']]),
    ('sum', 'i**(-3)', [['i', '1', 'n']]),
    ('sum', 'binomial(n, i)', [['i', '0', 'n']]),
    ('sum', 'i*binomial(n, i)', [['i', '0', 'n']]),
    ('sum', 'x**i/factorial(i)', [['i', '0', 'oo']]),
    ('sum', 'i*x**i', [['i', '0', 'n']]),
    ('sum', '1/(i**2 - 1)', [['i', '2', 'n']]),
    ('sum', 'sin(i)', [['i', '0', '3']]),
    ('sum', 'i**2 + 3*i + 1', [['i', '0', 'm']]),
    ('sum', 'y', [['i', '1', 'n']]),
    ('sum', 'i*j', [['i', '1', 'n']]),
    ('sum', 'KroneckerDelta(i, k)', [['i', '0', 'n']]),
    ('sum', '1/((i + 1)*(i + 2))', [['i', '0', 'oo']]),
    ('sum', '(1/2)**i', [['i', '0', 'oo']]),
    ('sum', 'factorial(i)', [['i', '0', 'n']]),
    ('sum', 'i**4', [['i', '1', 'n']]),
    ('sum', 'i**(-2)', [['i', '1', 'n']]),
    ('sum', '(-1)**i/i', [['i', '1', 'oo']]),
    ('sum', 'exp(i)', [['i', '0', 'n']]),
    ('sum', 'i/(i + 1)', [['i', '0', '5']]),
    ('sum', 'x', [['i', 'n', 'n']]),
    ('sum', 'i', [['i', '5', '3']]),
    ('sum', 'i', [['i', '1', '0']]),
    ('sum', 'i**2', [['i', '-n', 'n']]),
    ('sum', '1/(2*i + 1)', [['i', '0', 'n']]),
    ('sum', 'j**i', [['i', '1', 'n']]),
    ('sum', 'i*(i - 1)*binomial(n, i)', [['i', '0', 'n']]),
    ('sum', 'binomial(m, i)*binomial(m, -i + m)', [['i', '0', 'm']]),
    ('sum', 'sqrt(i)', [['i', '1', 'n']]),
    ('sum', 'i**(-x - 1)', [['i', '1', 'oo']]),
    ('sum', '(i + 1)**(-2)', [['i', '0', 'oo']]),
    ('sum', '(-1)**i/(2*i + 1)', [['i', '0', 'oo']]),
    ('sum', 'i*x**i', [['i', '0', 'oo']]),
    ('sum', 'x**(2*i)/factorial(2*i)', [['i', '0', 'oo']]),
    ('sum', 'x**i*RisingFactorial(a, i)/factorial(i)', [['i', '0', 'oo']]),
    ('sum', 'binomial(n, i)**2', [['i', '0', 'n']]),
    ('sum', '1/factorial(i)', [['i', '1', 'oo']]),
    ('sum', 'x**i/factorial(i)', [['i', '2', 'oo']]),
    ('sum', 'x**i/(i + 1)', [['i', '0', 'oo']]),
    ('sum', 'x**i*binomial(2*i, i)', [['i', '0', 'oo']]),
    ('sum', '2**i/factorial(i)', [['i', '-oo', '0']]),
    ('sum', 'x**i/factorial(i)', [['i', '0', 'n']]),
    ('sum', '2**(-i)', [['i', '3', 'oo']]),
    ('sum', 'x**i', [['i', '-oo', 'oo']]),
    ('sum', 'factorial(i)**(-2)', [['i', '0', 'oo']]),
    ('sum', '1/(i**2 + 1)', [['i', '0', 'oo']]),
    ('sum', '1/(i**2 + 1)', [['i', '-oo', 'oo']]),
    ('sum', '(-1)**i/(i**2 + 1)', [['i', '-oo', 'oo']]),
    ('sum', '1/(i**2 + 4)', [['i', '1', 'oo']]),
    ('sum', '1/(i**4 + 1)', [['i', '-oo', 'oo']]),
    ('sum', '1/((i + 1)**2 + 1)', [['i', '0', 'oo']]),
    ('sum', '1/(i**2 - 1/4)', [['i', '1', 'oo']]),
    ('sum', '1/(i**2 + i + 1)', [['i', '-oo', 'oo']]),
    ('sum', '(i**2 + 1)**(-2)', [['i', '-oo', 'oo']]),
    ('sum', '1/(4*i**2 + 1)', [['i', '0', 'oo']]),
    ('sum', 'i**2/(i**4 + 4)', [['i', '1', 'oo']]),
    ('sum', '1/(i**3 + 2)', [['i', '1', 'oo']]),
    ('sum', '1/(i**2 + 2)', [['i', '3', 'oo']]),
    ('sum', '1/((i - 2)**2 + 1)', [['i', '5', 'oo']]),
    ('sum', '(-1)**i/(i**2 + 1)', [['i', '2', 'oo']]),
    ('sum', '(-1)**(2*k)', [['k', '0', 'n']]),
    ('sum', 'binomial(k, j)', [['j', '0', 'k']]),
    ('sum', '(-2*j + k)*binomial(k, j)', [['j', '0', 'k']]),
    ('sum', 'j*binomial(0, j)', [['j', '0', '0']]),
    ('sum', '(-2*j + k)**2*binomial(k, j)', [['j', '0', 'k']]),
    ('sum', 'j**2*binomial(0, j)', [['j', '0', '0']]),
    ('sum', 'j**2*binomial(1, j)', [['j', '0', '1']]),
    ('sum', '(-2*j + k)**3*binomial(k, j)', [['j', '0', 'k']]),
    ('sum', 'j**3*binomial(0, j)', [['j', '0', '0']]),
    ('sum', 'j**3*binomial(1, j)', [['j', '0', '1']]),
    ('sum', 'j**3*binomial(2, j)', [['j', '0', '2']]),
    ('sum', '(-2*j + k)**4*binomial(k, j)', [['j', '0', 'k']]),
    ('sum', 'j**4*binomial(0, j)', [['j', '0', '0']]),
    ('sum', 'j**4*binomial(1, j)', [['j', '0', '1']]),
    ('sum', 'j**4*binomial(2, j)', [['j', '0', '2']]),
    ('sum', 'j**4*binomial(3, j)', [['j', '0', '3']]),
    ('sum', 'j*binomial(k, j)', [['j', '0', 'k']]),
    ('sum', 'j**2*binomial(k, j)', [['j', '0', 'k']]),
    ('sum', 'j**3*binomial(k, j)', [['j', '0', 'k']]),
    ('sum', 'j**4*binomial(k, j)', [['j', '0', 'k']]),
    ('sum', '(-1)**j*binomial(k, j)', [['j', '0', 'k']]),
    ('sum', '(-1)**j*(-2*j + k)*binomial(k, j)', [['j', '0', 'k']]),
    ('sum', '(-1)**j*(-2*j + k)**2*binomial(k, j)', [['j', '0', 'k']]),
    ('sum', '(-1)**j*(-2*j + k)**3*binomial(k, j)', [['j', '0', 'k']]),
    ('sum', '(-1)**j*(-2*j + k)**4*binomial(k, j)', [['j', '0', 'k']]),
    ('sum', '(-1)**j*j*binomial(k, j)', [['j', '0', 'k']]),
    ('sum', '(-1)**j*j**2*binomial(k, j)', [['j', '0', 'k']]),
    ('sum', '(-1)**j*j**3*binomial(k, j)', [['j', '0', 'k']]),
    ('sum', '(-1)**j*j**4*binomial(k, j)', [['j', '0', 'k']]),
    ('product', 'k', [['k', '1', 'n']]),
    ('product', 'x**k', [['k', '1', 'n']]),
    ('product', 'k**2 + k', [['k', '1', '3']]),
    ('product', '2', [['k', '1', 'n']]),
    ('product', 'k + 1', [['k', '0', 'n']]),
    ('product', 'k**2', [['k', '1', 'n']]),
    ('product', '2*k', [['k', '1', 'n']]),
    ('product', 'k*x', [['k', '1', 'm']]),
    ('product', '1 + 1/k', [['k', '1', 'n']]),
    ('product', 'k/(k + 1)', [['k', '1', 'n']]),
    ('product', 'exp(k)', [['k', '1', 'n']]),
    ('product', 'k**2 - 1', [['k', '2', 'n']]),
    ('product', 'k**3 + 2', [['k', '1', 'n']]),
    ('product', 'sin(k)', [['k', '1', '4']]),
    ('product', 'k', [['k', '5', '3']]),
    ('product', 'k', [['k', '1', '0']]),
    ('product', 'y', [['k', '1', 'n']]),
    ('product', 'KroneckerDelta(j, k)', [['k', '1', 'n']]),
    ('product', 'k*(k + 1)', [['k', '1', 'n']]),
    ('product', '2**k*k', [['k', '1', 'n']]),
    ('product', 'x**(2*k + 1)', [['k', '0', 'n']]),
    ('product', 'sqrt(k)', [['k', '1', 'n']]),
    ('product', '1 - 1/(4*k**2)', [['k', '1', 'oo']]),
    ('product', 'factorial(k)', [['k', '1', '3']]),
    ('product', 'k + x', [['k', '1', 'n']]),
    ('product', '(k + 1)**2/k**2', [['k', '1', 'n']]),
    ('dsum', 'KroneckerDelta(i, k)', [['k', '0', 'n']]),
    ('sum', 'KroneckerDelta(i, k)', [['k', '0', 'n']]),
    ('dprod', 'KroneckerDelta(i, k)', [['k', '0', 'n']]),
    ('product', 'KroneckerDelta(i, k)', [['k', '0', 'n']]),
    ('dsum', 'KroneckerDelta(i, k)', [['k', '1', '3']]),
    ('sum', 'KroneckerDelta(i, k)', [['k', '1', '3']]),
    ('dprod', 'KroneckerDelta(i, k)', [['k', '1', '3']]),
    ('product', 'KroneckerDelta(i, k)', [['k', '1', '3']]),
    ('dsum', 'KroneckerDelta(i, k)', [['k', '1', 'n']]),
    ('sum', 'KroneckerDelta(i, k)', [['k', '1', 'n']]),
    ('dprod', 'KroneckerDelta(i, k)', [['k', '1', 'n']]),
    ('product', 'KroneckerDelta(i, k)', [['k', '1', 'n']]),
    ('dsum', 'KroneckerDelta(i, k)', [['k', '-oo', 'oo']]),
    ('sum', 'KroneckerDelta(i, k)', [['k', '-oo', 'oo']]),
    ('dsum', 'KroneckerDelta(i, k)', [['k', '0', '5']]),
    ('sum', 'KroneckerDelta(i, k)', [['k', '0', '5']]),
    ('dprod', 'KroneckerDelta(i, k)', [['k', '0', '5']]),
    ('product', 'KroneckerDelta(i, k)', [['k', '0', '5']]),
    ('dsum', 'k*KroneckerDelta(i, k)', [['k', '0', 'n']]),
    ('sum', 'k*KroneckerDelta(i, k)', [['k', '0', 'n']]),
    ('dprod', 'k*KroneckerDelta(i, k)', [['k', '0', 'n']]),
    ('product', 'k*KroneckerDelta(i, k)', [['k', '0', 'n']]),
    ('dsum', 'k*KroneckerDelta(i, k)', [['k', '1', '3']]),
    ('sum', 'k*KroneckerDelta(i, k)', [['k', '1', '3']]),
    ('dprod', 'k*KroneckerDelta(i, k)', [['k', '1', '3']]),
    ('product', 'k*KroneckerDelta(i, k)', [['k', '1', '3']]),
    ('dsum', 'k*KroneckerDelta(i, k)', [['k', '1', 'n']]),
    ('sum', 'k*KroneckerDelta(i, k)', [['k', '1', 'n']]),
    ('dprod', 'k*KroneckerDelta(i, k)', [['k', '1', 'n']]),
    ('product', 'k*KroneckerDelta(i, k)', [['k', '1', 'n']]),
    ('dsum', 'k*KroneckerDelta(i, k)', [['k', '-oo', 'oo']]),
    ('sum', 'k*KroneckerDelta(i, k)', [['k', '-oo', 'oo']]),
    ('dsum', 'k*KroneckerDelta(i, k)', [['k', '0', '5']]),
    ('sum', 'k*KroneckerDelta(i, k)', [['k', '0', '5']]),
    ('dprod', 'k*KroneckerDelta(i, k)', [['k', '0', '5']]),
    ('product', 'k*KroneckerDelta(i, k)', [['k', '0', '5']]),
    ('dsum', 'KroneckerDelta(i, 2*k)', [['k', '0', 'n']]),
    ('sum', 'KroneckerDelta(i, 2*k)', [['k', '0', 'n']]),
    ('dprod', 'KroneckerDelta(i, 2*k)', [['k', '0', 'n']]),
    ('product', 'KroneckerDelta(i, 2*k)', [['k', '0', 'n']]),
    ('dsum', 'KroneckerDelta(i, 2*k)', [['k', '1', '3']]),
    ('sum', 'KroneckerDelta(i, 2*k)', [['k', '1', '3']]),
    ('dprod', 'KroneckerDelta(i, 2*k)', [['k', '1', '3']]),
    ('product', 'KroneckerDelta(i, 2*k)', [['k', '1', '3']]),
    ('dsum', 'KroneckerDelta(i, 2*k)', [['k', '1', 'n']]),
    ('sum', 'KroneckerDelta(i, 2*k)', [['k', '1', 'n']]),
    ('dprod', 'KroneckerDelta(i, 2*k)', [['k', '1', 'n']]),
    ('product', 'KroneckerDelta(i, 2*k)', [['k', '1', 'n']]),
    ('dsum', 'KroneckerDelta(i, 2*k)', [['k', '-oo', 'oo']]),
    ('sum', 'KroneckerDelta(i, 2*k)', [['k', '-oo', 'oo']]),
    ('dsum', 'KroneckerDelta(i, 2*k)', [['k', '0', '5']]),
    ('sum', 'KroneckerDelta(i, 2*k)', [['k', '0', '5']]),
    ('dprod', 'KroneckerDelta(i, 2*k)', [['k', '0', '5']]),
    ('product', 'KroneckerDelta(i, 2*k)', [['k', '0', '5']]),
    ('dsum', 'KroneckerDelta(i, k)*KroneckerDelta(j, k)', [['k', '0', 'n']]),
    ('sum', 'KroneckerDelta(i, k)*KroneckerDelta(j, k)', [['k', '0', 'n']]),
    ('dprod', 'KroneckerDelta(i, k)*KroneckerDelta(j, k)', [['k', '0', 'n']]),
    ('product', 'KroneckerDelta(i, k)*KroneckerDelta(j, k)', [['k', '0', 'n']]),
    ('dsum', 'KroneckerDelta(i, k)*KroneckerDelta(j, k)', [['k', '1', '3']]),
    ('sum', 'KroneckerDelta(i, k)*KroneckerDelta(j, k)', [['k', '1', '3']]),
    ('dprod', 'KroneckerDelta(i, k)*KroneckerDelta(j, k)', [['k', '1', '3']]),
    ('product', 'KroneckerDelta(i, k)*KroneckerDelta(j, k)', [['k', '1', '3']]),
    ('dsum', 'KroneckerDelta(i, k)*KroneckerDelta(j, k)', [['k', '1', 'n']]),
    ('sum', 'KroneckerDelta(i, k)*KroneckerDelta(j, k)', [['k', '1', 'n']]),
    ('dprod', 'KroneckerDelta(i, k)*KroneckerDelta(j, k)', [['k', '1', 'n']]),
    ('product', 'KroneckerDelta(i, k)*KroneckerDelta(j, k)', [['k', '1', 'n']]),
    ('dsum', 'KroneckerDelta(i, k)*KroneckerDelta(j, k)', [['k', '-oo', 'oo']]),
    ('sum', 'KroneckerDelta(i, k)*KroneckerDelta(j, k)', [['k', '-oo', 'oo']]),
    ('dsum', 'KroneckerDelta(i, k)*KroneckerDelta(j, k)', [['k', '0', '5']]),
    ('sum', 'KroneckerDelta(i, k)*KroneckerDelta(j, k)', [['k', '0', '5']]),
    ('dprod', 'KroneckerDelta(i, k)*KroneckerDelta(j, k)', [['k', '0', '5']]),
    ('product', 'KroneckerDelta(i, k)*KroneckerDelta(j, k)', [['k', '0', '5']]),
    ('dsum', 'x**k*KroneckerDelta(3, k)', [['k', '0', 'n']]),
    ('sum', 'x**k*KroneckerDelta(3, k)', [['k', '0', 'n']]),
    ('dprod', 'x**k*KroneckerDelta(3, k)', [['k', '0', 'n']]),
    ('product', 'x**k*KroneckerDelta(3, k)', [['k', '0', 'n']]),
    ('dsum', 'x**k*KroneckerDelta(3, k)', [['k', '1', '3']]),
    ('sum', 'x**k*KroneckerDelta(3, k)', [['k', '1', '3']]),
    ('dprod', 'x**k*KroneckerDelta(3, k)', [['k', '1', '3']]),
    ('product', 'x**k*KroneckerDelta(3, k)', [['k', '1', '3']]),
    ('dsum', 'x**k*KroneckerDelta(3, k)', [['k', '1', 'n']]),
    ('sum', 'x**k*KroneckerDelta(3, k)', [['k', '1', 'n']]),
    ('dprod', 'x**k*KroneckerDelta(3, k)', [['k', '1', 'n']]),
    ('product', 'x**k*KroneckerDelta(3, k)', [['k', '1', 'n']]),
    ('dsum', 'x**k*KroneckerDelta(3, k)', [['k', '-oo', 'oo']]),
    ('sum', 'x**k*KroneckerDelta(3, k)', [['k', '-oo', 'oo']]),
    ('dsum', 'x**k*KroneckerDelta(3, k)', [['k', '0', '5']]),
    ('sum', 'x**k*KroneckerDelta(3, k)', [['k', '0', '5']]),
    ('dprod', 'x**k*KroneckerDelta(3, k)', [['k', '0', '5']]),
    ('product', 'x**k*KroneckerDelta(3, k)', [['k', '0', '5']]),
    ('dsum', 'k + KroneckerDelta(i, k)', [['k', '0', 'n']]),
    ('sum', 'k + KroneckerDelta(i, k)', [['k', '0', 'n']]),
    ('dprod', 'k + KroneckerDelta(i, k)', [['k', '0', 'n']]),
    ('product', 'k + KroneckerDelta(i, k)', [['k', '0', 'n']]),
    ('dsum', 'k + KroneckerDelta(i, k)', [['k', '1', '3']]),
    ('sum', 'k + KroneckerDelta(i, k)', [['k', '1', '3']]),
    ('dprod', 'k + KroneckerDelta(i, k)', [['k', '1', '3']]),
    ('product', 'k + KroneckerDelta(i, k)', [['k', '1', '3']]),
    ('dsum', 'k + KroneckerDelta(i, k)', [['k', '1', 'n']]),
    ('sum', 'k + KroneckerDelta(i, k)', [['k', '1', 'n']]),
    ('dprod', 'k + KroneckerDelta(i, k)', [['k', '1', 'n']]),
    ('product', 'k + KroneckerDelta(i, k)', [['k', '1', 'n']]),
    ('dsum', 'k + KroneckerDelta(i, k)', [['k', '-oo', 'oo']]),
    ('sum', 'k + KroneckerDelta(i, k)', [['k', '-oo', 'oo']]),
    ('dsum', 'k + KroneckerDelta(i, k)', [['k', '0', '5']]),
    ('sum', 'k + KroneckerDelta(i, k)', [['k', '0', '5']]),
    ('dprod', 'k + KroneckerDelta(i, k)', [['k', '0', '5']]),
    ('product', 'k + KroneckerDelta(i, k)', [['k', '0', '5']]),
    ('dsum', 'k*(KroneckerDelta(i, k) + 1)', [['k', '0', 'n']]),
    ('sum', 'k*(KroneckerDelta(i, k) + 1)', [['k', '0', 'n']]),
    ('dprod', 'k*(KroneckerDelta(i, k) + 1)', [['k', '0', 'n']]),
    ('product', 'k*(KroneckerDelta(i, k) + 1)', [['k', '0', 'n']]),
    ('dsum', 'k*(KroneckerDelta(i, k) + 1)', [['k', '1', '3']]),
    ('sum', 'k*(KroneckerDelta(i, k) + 1)', [['k', '1', '3']]),
    ('dprod', 'k*(KroneckerDelta(i, k) + 1)', [['k', '1', '3']]),
    ('product', 'k*(KroneckerDelta(i, k) + 1)', [['k', '1', '3']]),
    ('dsum', 'k*(KroneckerDelta(i, k) + 1)', [['k', '1', 'n']]),
    ('sum', 'k*(KroneckerDelta(i, k) + 1)', [['k', '1', 'n']]),
    ('dprod', 'k*(KroneckerDelta(i, k) + 1)', [['k', '1', 'n']]),
    ('product', 'k*(KroneckerDelta(i, k) + 1)', [['k', '1', 'n']]),
    ('dsum', 'k*(KroneckerDelta(i, k) + 1)', [['k', '-oo', 'oo']]),
    ('sum', 'k*(KroneckerDelta(i, k) + 1)', [['k', '-oo', 'oo']]),
    ('dsum', 'k*(KroneckerDelta(i, k) + 1)', [['k', '0', '5']]),
    ('sum', 'k*(KroneckerDelta(i, k) + 1)', [['k', '0', '5']]),
    ('dprod', 'k*(KroneckerDelta(i, k) + 1)', [['k', '0', '5']]),
    ('product', 'k*(KroneckerDelta(i, k) + 1)', [['k', '0', '5']]),
    ('dsum', 'k**2*KroneckerDelta(i, k + 1)', [['k', '0', 'n']]),
    ('sum', 'k**2*KroneckerDelta(i, k + 1)', [['k', '0', 'n']]),
    ('dprod', 'k**2*KroneckerDelta(i, k + 1)', [['k', '0', 'n']]),
    ('product', 'k**2*KroneckerDelta(i, k + 1)', [['k', '0', 'n']]),
    ('dsum', 'k**2*KroneckerDelta(i, k + 1)', [['k', '1', '3']]),
    ('sum', 'k**2*KroneckerDelta(i, k + 1)', [['k', '1', '3']]),
    ('dprod', 'k**2*KroneckerDelta(i, k + 1)', [['k', '1', '3']]),
    ('product', 'k**2*KroneckerDelta(i, k + 1)', [['k', '1', '3']]),
    ('dsum', 'k**2*KroneckerDelta(i, k + 1)', [['k', '1', 'n']]),
    ('sum', 'k**2*KroneckerDelta(i, k + 1)', [['k', '1', 'n']]),
    ('dprod', 'k**2*KroneckerDelta(i, k + 1)', [['k', '1', 'n']]),
    ('product', 'k**2*KroneckerDelta(i, k + 1)', [['k', '1', 'n']]),
    ('dsum', 'k**2*KroneckerDelta(i, k + 1)', [['k', '-oo', 'oo']]),
    ('sum', 'k**2*KroneckerDelta(i, k + 1)', [['k', '-oo', 'oo']]),
    ('dsum', 'k**2*KroneckerDelta(i, k + 1)', [['k', '0', '5']]),
    ('sum', 'k**2*KroneckerDelta(i, k + 1)', [['k', '0', '5']]),
    ('dprod', 'k**2*KroneckerDelta(i, k + 1)', [['k', '0', '5']]),
    ('product', 'k**2*KroneckerDelta(i, k + 1)', [['k', '0', '5']]),
    ('dsum', 'KroneckerDelta(2, k) + KroneckerDelta(3, k)', [['k', '0', 'n']]),
    ('sum', 'KroneckerDelta(2, k) + KroneckerDelta(3, k)', [['k', '0', 'n']]),
    ('dprod', 'KroneckerDelta(2, k) + KroneckerDelta(3, k)', [['k', '0', 'n']]),
    ('product', 'KroneckerDelta(2, k) + KroneckerDelta(3, k)', [['k', '0', 'n']]),
    ('dsum', 'KroneckerDelta(2, k) + KroneckerDelta(3, k)', [['k', '1', '3']]),
    ('sum', 'KroneckerDelta(2, k) + KroneckerDelta(3, k)', [['k', '1', '3']]),
    ('dprod', 'KroneckerDelta(2, k) + KroneckerDelta(3, k)', [['k', '1', '3']]),
    ('product', 'KroneckerDelta(2, k) + KroneckerDelta(3, k)', [['k', '1', '3']]),
    ('dsum', 'KroneckerDelta(2, k) + KroneckerDelta(3, k)', [['k', '1', 'n']]),
    ('sum', 'KroneckerDelta(2, k) + KroneckerDelta(3, k)', [['k', '1', 'n']]),
    ('dprod', 'KroneckerDelta(2, k) + KroneckerDelta(3, k)', [['k', '1', 'n']]),
    ('product', 'KroneckerDelta(2, k) + KroneckerDelta(3, k)', [['k', '1', 'n']]),
    ('dsum', 'KroneckerDelta(2, k) + KroneckerDelta(3, k)', [['k', '-oo', 'oo']]),
    ('sum', 'KroneckerDelta(2, k) + KroneckerDelta(3, k)', [['k', '-oo', 'oo']]),
    ('dsum', 'KroneckerDelta(2, k) + KroneckerDelta(3, k)', [['k', '0', '5']]),
    ('sum', 'KroneckerDelta(2, k) + KroneckerDelta(3, k)', [['k', '0', '5']]),
    ('dprod', 'KroneckerDelta(2, k) + KroneckerDelta(3, k)', [['k', '0', '5']]),
    ('product', 'KroneckerDelta(2, k) + KroneckerDelta(3, k)', [['k', '0', '5']]),
    ('dsum', 'k*KroneckerDelta(i, j)', [['k', '0', 'n']]),
    ('sum', 'k*KroneckerDelta(i, j)', [['k', '0', 'n']]),
    ('dprod', 'k*KroneckerDelta(i, j)', [['k', '0', 'n']]),
    ('product', 'k*KroneckerDelta(i, j)', [['k', '0', 'n']]),
    ('dsum', 'k*KroneckerDelta(i, j)', [['k', '1', '3']]),
    ('sum', 'k*KroneckerDelta(i, j)', [['k', '1', '3']]),
    ('dprod', 'k*KroneckerDelta(i, j)', [['k', '1', '3']]),
    ('product', 'k*KroneckerDelta(i, j)', [['k', '1', '3']]),
    ('dsum', 'k*KroneckerDelta(i, j)', [['k', '1', 'n']]),
    ('sum', 'k*KroneckerDelta(i, j)', [['k', '1', 'n']]),
    ('dprod', 'k*KroneckerDelta(i, j)', [['k', '1', 'n']]),
    ('product', 'k*KroneckerDelta(i, j)', [['k', '1', 'n']]),
    ('dsum', 'k*KroneckerDelta(i, j)', [['k', '-oo', 'oo']]),
    ('sum', 'k*KroneckerDelta(i, j)', [['k', '-oo', 'oo']]),
    ('dsum', 'k*KroneckerDelta(i, j)', [['k', '0', '5']]),
    ('sum', 'k*KroneckerDelta(i, j)', [['k', '0', '5']]),
    ('dprod', 'k*KroneckerDelta(i, j)', [['k', '0', '5']]),
    ('product', 'k*KroneckerDelta(i, j)', [['k', '0', '5']]),
    ('dsum', 'k*KroneckerDelta(1, pi*k)', [['k', '0', 'n']]),
]


@pytest.mark.parametrize('kind, source, limits', CASES)
def test_agrees(kind: str, source: str, limits: list[list[str]]) -> None:
    f = parse(source)
    lims: list[tuple[Symbol, Expr, Expr]] = []
    for v, a, b in limits:
        var, lo, hi = parse(v), parse(a), parse(b)
        assert isinstance(var, Symbol) and isinstance(lo, Expr) and isinstance(hi, Expr)
        lims.append((var, lo, hi))
    if kind == 'sum':
        e = sum_(f, *lims)
        py = outcome(lambda: sum_doit(e) if isinstance(e, Sum) else e)
        rs = outcome(lambda: rc.logic_call('sum_doit', [e]))
        if py != rs and has_hidden_zero(py):
            assert same_values(sum_doit(e) if isinstance(e, Sum) else e, rc.logic_call('sum_doit', [e]))
            return
    elif kind == 'product':
        e = product_(f, *lims)
        py = outcome(lambda: product_doit(e) if isinstance(e, Product) else e)
        rs = outcome(lambda: rc.logic_call('product_doit', [e]))
    else:
        python = deltasummation if kind == 'dsum' else deltaproduct
        op = 'deltasummation' if kind == 'dsum' else 'deltaproduct'
        py = outcome(lambda: python(f, lims[0]))
        rs = outcome(lambda: rc.logic_call(op, [f, Tuple(*lims[0])]))
    if rs == 'SKIP':
        pytest.skip('not ported')
    assert py == rs


def test_no_geometric_sum_with_a_zero_or_infinite_base() -> None:
    from sympy_extras.core import Integer, zoo
    n = Symbol('n', positive=True, integer=True)
    k = Symbol('k', nonnegative=True, integer=True)
    for term in [zoo**k, zoo**(k - n), Integer(0)**(n - k), Integer(2)**k, zoo**(k - 3)]:
        for last in [n, Integer(3)]:
            e = sum_(term, (k, Integer(0), last))
            py = outcome(lambda: sum_doit(e) if isinstance(e, Sum) else e)
            assert outcome(lambda: rc.logic_call('sum_doit', [e])) == py != '0', e
