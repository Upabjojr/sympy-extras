"""Factorials and binomial coefficients on the typed core: ``Factorial``,
``Binomial``, ``RisingFactorial``, ``FallingFactorial`` (unevaluated
nodes) and ``factorial``, ``binomial``, ``rf``, ``ff`` (evaluating).

Ported from SymPy's ``sympy.functions.combinatorial.factorials``: integer
values computed exactly, ``factorial`` of a negative integer is ``zoo``,
``binomial`` with ``k`` or ``n - k`` equal to 0 or 1, zero for a negative
integer ``k``, the product formula for a numerical ``n`` and an integer
``k``, ``rf(x, k)`` and ``ff(x, k)`` expanded into products for an
integer ``k``, the gamma form for a non-integer numerical ``k``
(``binomial(5, 1/2) = 512/(63*pi)``), the derivatives with ``polygamma``.

Examples
========

>>> from sympy_extras.core import Symbol, Rational
>>> from sympy_extras.functions.combinatorial.factorials import factorial, binomial, rf, ff, Factorial
>>> x, n = Symbol('x'), Symbol('n', integer=True)
>>> factorial(5), factorial(-1), binomial(10, 3), binomial(n, 1), binomial(Rational(1, 2), 2), binomial(n, -2)
(120, zoo, 120, n, -1/8, 0)
>>> rf(x, 3), ff(x, 2), rf(x, -2), ff(n, n), Factorial(3)
(x*(x + 1)*(x + 2), x*(x - 1), 1/((x - 2)*(x - 1)), factorial(n), factorial(3))
"""
# ---------------------------------------------------------------------
# PORTED FROM SYMPY: sympy/functions/combinatorial/factorials.py (SymPy 1.14)
# Copyright (c) 2006-2023 SymPy Development Team. BSD 3-clause license,
# see sympy_extras/LICENSE-SymPy.
# Changes: unevaluating classes with evaluating functions, strict typing,
# math.factorial and math.comb for the integer values; the gamma forms
# and the Poly arguments not ported.
# ---------------------------------------------------------------------

from __future__ import annotations

import math
from fractions import Fraction
from typing import Optional, Sequence

import mpmath

from sympy_extras.core.add import add, sub
from sympy_extras.core.assumptions import facts_of
from sympy_extras.core.expr import Expr, ExprLike, to_expr
from sympy_extras.core.function import DefinedFunction, expand
from sympy_extras.core.mul import mul
from sympy_extras.core.numbers import (Infinity, Integer, NaN, NegativeInfinity, Rational, nan,
                                       number_from_fraction, oo, zoo)
from sympy_extras.core.power import pow

__all__ = ['Factorial', 'Binomial', 'RisingFactorial', 'FallingFactorial', 'Subfactorial', 'Factorial2', 'factorial',
           'binomial', 'rf', 'ff', 'subfactorial', 'factorial2', 'EXACT_FACTORIAL_LIMIT',
           'EXACT_PRODUCT_LIMIT']

ONE = Integer(1)
ZERO = Integer(0)

#: the largest integer whose factorial is computed exactly when the
#: function is built: beyond it (hundreds of thousands of digits, seconds
#: for each, and ``math.factorial`` raises for the integers beyond 2**63)
#: ``factorial(n)`` stays, with its numerical value (``binomial(10**20 +
#: 1/2, 7/2)`` raised OverflowError through ``gamma(10**20 - 2)``,
#: sympy/sympy#32168 EC23)
EXACT_FACTORIAL_LIMIT = 10**5

#: the largest number of factors of ``rf(x, k)``, ``ff(x, k)`` and of the
#: numerator of ``binomial(n, k)`` multiplied out when the function is
#: built: beyond it the function stays (``expand_func(gamma(10**20 + 1/2))``,
#: which is ``gamma(1/2)*rf(1/2, 10**20)``, multiplied 10**20 factors,
#: sympy/sympy#32168 EC23)
EXACT_PRODUCT_LIMIT = 10**4


def _int(e: Expr) -> Optional[int]:
    """``e`` as a Python integer when it is an ``Integer``."""
    if isinstance(e, Rational) and e.q == 1:
        return e.p
    return None


def _gamma_numeric(z: mpmath.mpc) -> Optional[mpmath.mpc]:
    """``gamma(z)``, ``None`` at the poles."""
    if mpmath.im(z) == 0 and mpmath.re(z) <= 0 and mpmath.re(z) == mpmath.floor(mpmath.re(z)):
        return None
    return mpmath.mpc(mpmath.gamma(z))


# PORTED FROM SYMPY: sympy/functions/combinatorial/factorials.py:factorial
class Factorial(DefinedFunction):
    """``n!``, unevaluated (``factorial`` evaluates); an integer up to
    ``EXACT_FACTORIAL_LIMIT`` is evaluated exactly, a larger one stays
    (sympy/sympy#32168 EC23; docs/conventions.md)."""

    function_name = 'factorial'

    @classmethod
    def eval(cls, *args: Expr) -> Optional[Expr]:
        [n] = args
        if n.is_zero:
            return ONE
        if isinstance(n, Infinity):
            return oo
        value = _int(n)
        if value is not None:
            if value < 0:
                return zoo
            return Integer(math.factorial(value)) if value <= EXACT_FACTORIAL_LIMIT else None
        return None

    def fdiff(self, argindex: int) -> Expr:
        from sympy_extras.functions.special.gamma_functions import gamma, polygamma
        n = add(self.args[0], ONE)
        return mul(gamma(n), polygamma(ZERO, n))

    def numeric(self, values: Sequence[mpmath.mpc]) -> Optional[mpmath.mpc]:
        return _gamma_numeric(values[0] + 1)

    def _eval_facts(self) -> dict[str, bool]:
        a = facts_of(self.args[0])
        facts: dict[str, bool] = {'commutative': True}
        if a.get('integer') and a.get('nonnegative'):
            facts.update(integer=True, positive=True)
            n = self.args[0]
            even = sub(n, Integer(2)).is_nonnegative
            if even is not None:
                facts['even'] = even
            composite = sub(n, Integer(3)).is_nonnegative
            if composite is not None:
                facts['composite'] = composite
        if a.get('nonnegative') or a.get('noninteger'):
            facts['real'] = True
        return facts


# PORTED FROM SYMPY: sympy/functions/combinatorial/factorials.py:binomial
class Binomial(DefinedFunction):
    """The binomial coefficient ``binomial(n, k)``, unevaluated
    (``binomial`` evaluates); of a number ``n`` and an integer ``k`` it is
    exact up to ``EXACT_PRODUCT_LIMIT`` factors, and stays beyond
    (sympy/sympy#32168 EC23; docs/conventions.md)."""

    function_name = 'binomial'
    generic_nseries = True
    nargs = frozenset({2})
    call_nargs = frozenset({2})

    @classmethod
    def _numerical(cls, n: Expr, k: Expr) -> Optional[Expr]:
        """SymPy's ``binomial._eval`` for a number ``n`` and an integer
        ``k``."""
        kk = _int(k)
        if kk is None:
            return None
        nn = _int(n)
        if nn is not None and nn >= 0:
            if kk > nn:
                return ZERO
            return Integer(math.comb(nn, kk)) if min(kk, nn - kk) <= EXACT_PRODUCT_LIMIT else None
        if kk > EXACT_PRODUCT_LIMIT:
            return None
        result = _product(sub(n, k), range(1, kk + 1), 1)
        return mul(result, pow(Integer(math.factorial(kk)), Integer(-1)))

    @classmethod
    def eval(cls, *args: Expr) -> Optional[Expr]:
        n, k = args
        d = sub(n, k)
        n_nonnegative, n_integer = n.is_nonnegative, n.is_integer
        if k.is_zero or ((n_nonnegative or n_integer is False) and d.is_zero):
            return ONE
        if sub(k, ONE).is_zero or ((n_nonnegative or n_integer is False) and sub(d, ONE).is_zero):
            return n
        if k.is_integer:
            if k.is_negative or (n_nonnegative and n_integer and d.is_negative):
                return ZERO
            if n.is_number:
                result = cls._numerical(n, k)
                if result is None:
                    return None
                return expand(result) if result != 0 else result
            return None
        if n_nonnegative is False and n_integer and k.is_integer is False:
            # (only for a k which is no integer: binomial(-4, k) is (-1)**k*binomial(k + 3, 3), finite, at every
            # integer k >= 0; SymPy 1.14 gives zoo for a symbol k)
            return zoo
        if k.is_number:
            from sympy_extras.functions.special.gamma_functions import gamma
            return mul(gamma(add(n, ONE)), pow(mul(gamma(add(k, ONE)), gamma(add(sub(n, k), ONE))), Integer(-1)))
        return None

    def fdiff(self, argindex: int) -> Expr:
        from sympy_extras.functions.special.gamma_functions import polygamma
        n, k = self.args
        if argindex == 1:
            return mul(binomial(n, k), sub(polygamma(ZERO, add(n, ONE)), polygamma(ZERO, add(sub(n, k), ONE))))
        return mul(binomial(n, k), sub(polygamma(ZERO, add(sub(n, k), ONE)), polygamma(ZERO, add(k, ONE))))

    def numeric(self, values: Sequence[mpmath.mpc]) -> Optional[mpmath.mpc]:
        n, k = values
        if mpmath.isint(k) and k.real < 0:
            return mpmath.mpc(0)  # the convention of eval (mpmath has 1 for binomial(-1, -1))
        try:
            return mpmath.mpc(mpmath.binomial(n, k))
        except (ValueError, ZeroDivisionError):
            return None

    def _eval_facts(self) -> dict[str, bool]:
        n, k = (facts_of(a) for a in self.args)
        facts: dict[str, bool] = {'commutative': True}
        if n.get('integer') and k.get('integer'):
            facts['integer'] = True
            if n.get('nonnegative') or k.get('negative') or k.get('even'):
                facts['nonnegative'] = True
            elif k.get('even') is False and k.get('nonnegative') and n.get('negative'):
                # not SymPy's rule (an odd k, whatever n): binomial(1, 3) = 0 and binomial(n, -1) = 0;
                # a negative n and an odd positive k give (-1)**k*binomial(k - n - 1, k) < 0
                facts['nonnegative'] = False
        # (not SymPy's integer False for a noninteger k: binomial(k, k) is 1,
        # binomial(-49/2, 59/2) is 0, which is_zero False denied)
        return facts


def _integer_product(first: int, step: int, count: int) -> int:
    """``first*(first + step)*...*(first + (count - 1)*step)`` by binary
    splitting."""
    if count <= 8:
        return math.prod(first + i*step for i in range(count))
    half = count//2
    return _integer_product(first, step, half)*_integer_product(first + half*step, step, count - half)


def _product(x: Expr, offsets: range, sign: int) -> Expr:
    """``(x + sign*i)`` multiplied over ``i`` in ``offsets``, evaluated as
    SymPy's ``reduce`` does it (a rational ``x`` by binary splitting: ten
    thousand factors took minutes one at a time)."""
    if isinstance(x, Rational) and len(offsets) > 8:
        p, q = x.as_fraction().numerator, x.as_fraction().denominator
        numerator = _integer_product(p + sign*offsets.start*q, sign*q, len(offsets))
        return number_from_fraction(Fraction(numerator, q**len(offsets)))
    result: Expr = ONE
    for i in offsets:
        result = mul(result, add(x, Integer(sign*i)))
    return result


def _factorial_power(x: Expr, k: Expr, rising: bool) -> Optional[Expr]:
    """SymPy's ``RisingFactorial.eval`` (``rising``) and
    ``FallingFactorial.eval`` for an integer ``k``."""
    kk = _int(k)
    if kk is None:
        return None
    if kk == 0:
        return ONE
    if abs(kk) > EXACT_PRODUCT_LIMIT and not isinstance(x, (Infinity, NegativeInfinity)):
        return None
    if kk > 0:
        if isinstance(x, Infinity):
            return oo
        if isinstance(x, NegativeInfinity):
            return NegativeInfinity() if kk % 2 else oo
        return _product(x, range(kk), 1 if rising else -1)
    if isinstance(x, (Infinity, NegativeInfinity)):
        # the reciprocal of a polynomial of degree -k (SymPy returns oo)
        return Integer(0)
    return pow(_product(x, range(1, -kk + 1), -1 if rising else 1), Integer(-1))


def _factorial_power_facts(args: tuple[Expr, ...]) -> dict[str, bool]:
    x, k = (facts_of(a) for a in args)
    facts: dict[str, bool] = {'commutative': True}
    values = (x.get('integer'), k.get('integer'), k.get('nonnegative'))
    if all(v is True for v in values):
        facts['integer'] = True
    # (not SymPy's False when one of them fails: rf(x, 0) is 1 for any x,
    # rf(-26, -19/3) is 0, x*(x + 1) is 1 at the noninteger (sqrt(5) - 1)/2;
    # integer False made is_zero False too)
    return facts


# PORTED FROM SYMPY: sympy/functions/combinatorial/factorials.py:RisingFactorial
class RisingFactorial(DefinedFunction):
    """The rising factorial ``x*(x + 1)*...*(x + k - 1)``, unevaluated
    (``rf`` evaluates).

    Of an integer ``k`` it is multiplied out up to ``EXACT_PRODUCT_LIMIT``
    factors (EC23); of a ``k`` which is no integer it is ``gamma(x +
    k)/gamma(x)``: 0 at an integer ``x <= 0``, ``zoo`` where only ``x + k``
    is an integer ``<= 0`` (sympy/sympy#32168 EC16; SymPy keeps the node;
    docs/conventions.md)."""

    function_name = 'RisingFactorial'
    generic_nseries = True
    nargs = frozenset({2})
    call_nargs = frozenset({2})

    @classmethod
    def eval(cls, *args: Expr) -> Optional[Expr]:
        x, k = args
        if isinstance(x, NaN) or isinstance(k, NaN):
            return nan
        if x == ONE:
            return factorial(k)
        value = _factorial_power(x, k, True)
        if value is not None:
            return value
        if k.is_integer is False:
            # gamma(x + k)/gamma(x) for a k which is no integer: zero at a pole of gamma(x) (x + k is then no
            # integer), zoo at a pole of gamma(x + k) (not SymPy's, which leaves rf(1/3, -7/3) and returns the
            # rounding noise of mpmath around the pole, sympy/sympy#32168 EC16)
            if x.is_integer and (x.is_negative or (x.is_zero and k.is_finite)):
                return ZERO
            shifted = add(x, k)
            if x.is_integer is False and k.is_finite and shifted.is_integer and shifted.is_nonpositive:
                return zoo
        return None

    def numeric(self, values: Sequence[mpmath.mpc]) -> Optional[mpmath.mpc]:
        try:
            return mpmath.mpc(mpmath.rf(values[0], values[1]))
        except (ValueError, ZeroDivisionError):
            return None

    def _eval_facts(self) -> dict[str, bool]:
        return _factorial_power_facts(self.args)


# PORTED FROM SYMPY: sympy/functions/combinatorial/factorials.py:FallingFactorial
class FallingFactorial(DefinedFunction):
    """The falling factorial ``x*(x - 1)*...*(x - k + 1)``, unevaluated
    (``ff`` evaluates).

    Of an integer ``k`` it is multiplied out up to ``EXACT_PRODUCT_LIMIT``
    factors (EC23); of a finite ``k`` which is no integer it is ``gamma(x +
    1)/gamma(x - k + 1)``: ``zoo`` at an integer ``x <= -1``, 0 where only
    ``x - k + 1`` is an integer ``<= 0`` (sympy/sympy#32168 EC16; SymPy
    keeps the node; docs/conventions.md)."""

    function_name = 'FallingFactorial'
    generic_nseries = True
    nargs = frozenset({2})
    call_nargs = frozenset({2})

    @classmethod
    def eval(cls, *args: Expr) -> Optional[Expr]:
        x, k = args
        if isinstance(x, NaN) or isinstance(k, NaN):
            return nan
        if k.is_integer and x == k:
            return factorial(x)
        value = _factorial_power(x, k, False)
        if value is not None or k.is_integer is not False:
            return value
        # gamma(x + 1)/gamma(x - k + 1) for a k which is no integer: zoo at a pole of gamma(x + 1), zero at a
        # pole of gamma(x - k + 1) (ff(1/3, 7/3) was 1.4e-22, sympy/sympy#32168 EC16)
        if not k.is_finite:
            return None
        if x.is_integer and add(x, ONE).is_nonpositive:
            return zoo
        shifted = add(sub(x, k), ONE)
        if x.is_integer is False and shifted.is_integer and shifted.is_nonpositive:
            return ZERO
        return None

    def numeric(self, values: Sequence[mpmath.mpc]) -> Optional[mpmath.mpc]:
        try:
            return mpmath.mpc(mpmath.ff(values[0], values[1]))
        except (ValueError, ZeroDivisionError):
            return None

    def _eval_facts(self) -> dict[str, bool]:
        return _factorial_power_facts(self.args)


def factorial(n: ExprLike) -> Expr:
    """``n!``, evaluated."""
    return Factorial.apply(to_expr(n))


def binomial(n: ExprLike, k: ExprLike) -> Expr:
    """The binomial coefficient, evaluated."""
    return Binomial.apply(to_expr(n), to_expr(k))


def rf(x: ExprLike, k: ExprLike) -> Expr:
    """The rising factorial, evaluated."""
    return RisingFactorial.apply(to_expr(x), to_expr(k))


def ff(x: ExprLike, k: ExprLike) -> Expr:
    """The falling factorial, evaluated."""
    return FallingFactorial.apply(to_expr(x), to_expr(k))




# PORTED FROM SYMPY: sympy/functions/combinatorial/factorials.py:subfactorial
class Subfactorial(DefinedFunction):
    """The number of derangements ``subfactorial(n)``, unevaluated
    (``subfactorial`` evaluates)."""

    function_name = 'subfactorial'
    generic_nseries = True

    @classmethod
    def eval(cls, *args: Expr) -> Optional[Expr]:
        [n] = args
        value = _int(n)
        if value is not None and value >= 0:
            if value == 0:
                return ONE
            previous, current = 1, 0
            for i in range(2, value + 1):
                previous, current = current, (i - 1) * (current + previous)
            return Integer(current)
        if isinstance(n, NaN):
            return nan
        if isinstance(n, Infinity):
            return oo
        return None

    def numeric(self, values: Sequence[mpmath.mpc]) -> Optional[mpmath.mpc]:
        n = values[0]
        try:
            return mpmath.mpc(mpmath.gammainc(n + 1, -1) / mpmath.e)
        except (ValueError, ZeroDivisionError):
            return None

    def _eval_facts(self) -> dict[str, bool]:
        a = facts_of(self.args[0])
        facts: dict[str, bool] = {'commutative': True}
        if a.get('odd') and a.get('nonnegative'):
            facts['even'] = True
        if a.get('integer') and a.get('nonnegative'):
            facts.update(integer=True, nonnegative=True)
        if a.get('even') and a.get('nonnegative'):
            facts['odd'] = True
        return facts


# PORTED FROM SYMPY: sympy/functions/combinatorial/factorials.py:factorial2
class Factorial2(DefinedFunction):
    """The double factorial ``factorial2(n) = n*(n - 2)*(n - 4)*...``,
    unevaluated (``factorial2`` evaluates)."""

    function_name = 'factorial2'
    generic_nseries = True

    @classmethod
    def eval(cls, *args: Expr) -> Optional[Expr]:
        [n] = args
        if not n.is_Number:
            return None
        value = _int(n)
        if value is None:
            raise ValueError("argument must be nonnegative integer or negative odd integer")
        if value >= 0:
            if value % 2 == 0:
                k = Integer(value // 2)
                return mul(pow(Integer(2), k), factorial(k))
            return div_(factorial(n), factorial2(sub(n, ONE)))
        if value % 2:
            return div_(mul(n, pow(Integer(-1), div_(sub(ONE, n), Integer(2)))), factorial2(mul(Integer(-1), n)))
        raise ValueError("argument must be nonnegative integer or negative odd integer")

    def numeric(self, values: Sequence[mpmath.mpc]) -> Optional[mpmath.mpc]:
        try:
            return mpmath.mpc(mpmath.fac2(values[0]))
        except (ValueError, ZeroDivisionError):
            return None

    def _eval_facts(self) -> dict[str, bool]:
        n = self.args[0]
        facts: dict[str, bool] = {'commutative': True}
        if n.is_integer:
            if n.is_odd:
                facts['even'] = False
            elif n.is_even:
                if n.is_positive:
                    facts['even'] = True
                elif n.is_zero:
                    facts['even'] = False
            if add(n, ONE).is_nonnegative:
                facts.update(integer=True, positive=True)
            elif n.is_odd:
                integer = add(n, Integer(3)).is_nonnegative
                if integer is not None:
                    facts['integer'] = integer
                positive = div_(add(n, ONE), Integer(2)).is_even
                if positive is not None:
                    facts['positive'] = positive
        if n.is_odd:
            odd = add(n, Integer(3)).is_nonnegative
            if odd is not None:
                facts['odd'] = odd
        elif n.is_even:
            if n.is_positive:
                facts['odd'] = False
            elif n.is_zero:
                facts['odd'] = True
        return facts


def div_(a: Expr, b: Expr) -> Expr:
    return mul(a, pow(b, Integer(-1)))


def subfactorial(n: ExprLike) -> Expr:
    """``subfactorial(n)``, evaluated."""
    return Subfactorial.apply(to_expr(n))


def factorial2(n: ExprLike) -> Expr:
    """``factorial2(n)``, evaluated."""
    return Factorial2.apply(to_expr(n))
