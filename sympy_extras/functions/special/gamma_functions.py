"""The gamma functions on the typed core: ``Gamma``, ``LogGamma``,
``PolyGamma``, ``DiGamma``, ``TriGamma`` (unevaluated nodes) and
``gamma``, ``loggamma``, ``polygamma``, ``digamma``, ``trigamma``
(evaluating).

Ported from SymPy's ``sympy.functions.special.gamma_functions``:
``gamma`` at the integers (factorials, ``zoo`` at the poles) and at the
half-integers (rational multiples of ``sqrt(pi)``); ``loggamma`` at the
integers and the positive half-integers; ``polygamma(0, n) =
harmonic(n - 1) - EulerGamma`` at the positive integers (the harmonic
number computed exactly), the poles, ``oo``, and ``polygamma(-1, z)``;
``digamma`` and ``trigamma`` are ``polygamma(0, z)`` and
``polygamma(1, z)``; ``polygamma(n, z)`` at the integers and at ``1/2``
through ``zeta`` (``trigamma(2) = pi**2/6 - 1``, ``polygamma(2, 3) =
-2*zeta(3) + 9/4``); ``polygamma(0, p/q)`` for ``q <= 6`` by Gauss'
digamma theorem. Not ported: lowergamma, uppergamma, multigamma, the
series, the general ``expand_func``.

Examples
========

>>> from sympy_extras.core import Symbol, Rational, Integer
>>> from sympy_extras.functions.special.gamma_functions import gamma, loggamma, polygamma, digamma, Gamma
>>> x = Symbol('x')
>>> gamma(5), gamma(0), gamma(Rational(1, 2)), gamma(Rational(-3, 2)), gamma(Rational(7, 2))
(24, zoo, sqrt(pi), 4*sqrt(pi)/3, 15*sqrt(pi)/8)
>>> polygamma(0, 4), digamma(1), loggamma(3), gamma(x).diff(x), Gamma(1)
(11/6 - EulerGamma, -EulerGamma, log(2), gamma(x)*polygamma(0, x), gamma(1))
"""
# ---------------------------------------------------------------------
# PORTED FROM SYMPY: sympy/functions/special/gamma_functions.py (SymPy 1.14)
# Copyright (c) 2006-2023 SymPy Development Team. BSD 3-clause license,
# see sympy_extras/LICENSE-SymPy.
# Changes: unevaluating classes with evaluating functions, strict typing;
# the general expand_func of lowergamma, uppergamma and multigamma not
# ported; the asymptotic series of loggamma, polygamma, digamma, trigamma
# and lowergamma ported.
# ---------------------------------------------------------------------

from __future__ import annotations

from fractions import Fraction
from math import prod
from typing import Optional, Sequence, Union

import mpmath

from sympy_extras.core.add import add, sub
from sympy_extras.core.assumptions import facts_of, open_interval
from sympy_extras.core.expr import Expr, ExprLike, to_expr
from sympy_extras.core.function import DefinedFunction
from sympy_extras.core.mul import div, mul
from sympy_extras.core.numbers import (ComplexInfinity, EulerGamma, Float, I, Infinity, Integer, NaN, NegativeInfinity,
                                       Rational, nan, number_from_fraction, oo, pi, zoo)
from sympy_extras.core.power import pow, sqrt
from sympy_extras.core.symbol import Symbol
from sympy_extras.functions.combinatorial.factorials import factorial
from sympy_extras.functions.elementary.exponential import exp, log

__all__ = ['Gamma', 'LogGamma', 'PolyGamma', 'DiGamma', 'TriGamma', 'LowerGamma', 'UpperGamma', 'gamma', 'loggamma',
           'polygamma', 'digamma', 'trigamma', 'lowergamma', 'uppergamma', 'MultiGamma', 'multigamma']

ONE = Integer(1)
ZERO = Integer(0)


def _integer_valued(e: Expr) -> Optional[int]:
    """SymPy's ``intlike``: an ``Integer`` or a ``Float`` with an integer
    value, as a Python integer."""
    if isinstance(e, (Rational, Float)):
        value = e.as_fraction()
        if value.denominator == 1:
            return value.numerator
    return None


def _poles(z: mpmath.mpc) -> bool:
    return bool(mpmath.im(z) == 0 and mpmath.re(z) <= 0 and mpmath.re(z) == mpmath.floor(mpmath.re(z)))


# PORTED FROM SYMPY: sympy/functions/special/gamma_functions.py:gamma
class Gamma(DefinedFunction):
    """The gamma function, unevaluated (``gamma`` evaluates)."""

    unbranched = True

    function_name = 'gamma'
    # PORTED FROM SYMPY: _singularities
    singularities: Union[None, bool, tuple[Expr, ...]] = (zoo,)

    @classmethod
    def eval(cls, *args: Expr) -> Optional[Expr]:
        [z] = args
        if isinstance(z, NaN):
            return nan
        if isinstance(z, Infinity):
            return oo
        value = _integer_valued(z)
        if value is not None:
            return factorial(sub(z, ONE)) if value > 0 else zoo
        if isinstance(z, Rational) and z.q == 2:
            n = abs(z.p) // 2
            if z.p > 0:
                k, coefficient = n, 1
            else:
                n = k = n + 1
                coefficient = 1 if n % 2 == 0 else -1
            coefficient *= prod(range(3, 2*k, 2))
            if z.p > 0:
                return mul(number_from_fraction(Fraction(coefficient, 2**n)), sqrt(pi))
            return mul(number_from_fraction(Fraction(2**n, coefficient)), sqrt(pi))
        return None

    def fdiff(self, argindex: int) -> Expr:
        return mul(gamma(self.args[0]), polygamma(ZERO, self.args[0]))

    def _eval_aseries(self, n: int, args0: Sequence[Expr], x: Symbol, logx: Optional[Expr]) -> Expr:
        """Stirling's series for ``|arg(z)| < pi``, through the reflection
        formula on the negative axis (not SymPy's, which has none:
        ``gamma(1/x)`` and ``gamma(I*x)`` at ``oo`` raised PoleError;
        :func:`~sympy_extras.functions._asymptotic_rules.gamma_at_infinity`)."""
        from sympy_extras.functions._asymptotic_rules import gamma_at_infinity
        found = gamma_at_infinity(self._args[0], args0[0], n, x, logx)
        return DefinedFunction._eval_aseries(self, n, args0, x, logx) if found is None else found

    def _eval_conjugate(self) -> Optional[Expr]:
        from sympy_extras.functions.elementary.complexes import conjugate
        return gamma(conjugate(self.args[0]))

    def numeric(self, values: Sequence[mpmath.mpc]) -> Optional[mpmath.mpc]:
        return None if _poles(values[0]) else mpmath.mpc(mpmath.gamma(values[0]))

    def _eval_facts(self) -> dict[str, bool]:
        from sympy_extras.functions.elementary.integers import floor
        x = self.args[0]
        a = facts_of(x)
        facts: dict[str, bool] = {'commutative': True}
        value = _integer_valued(x)
        if (a.get('nonpositive') and a.get('integer')) or (value is not None and value <= 0):
            facts['real'] = False
        elif a.get('positive') or a.get('noninteger'):
            facts['real'] = True
        if a.get('positive'):
            facts['positive'] = True
        elif a.get('noninteger'):
            even = floor(x).is_even
            if even is not None:
                facts['positive'] = even
                if a.get('negative') and a.get('finite'):
                    # (not SymPy's, which leaves is_negative open: gamma has no real zero)
                    facts['negative'] = not even
        if 'positive' not in facts:
            # not SymPy's: an argument known to lie between two consecutive integers which are not positive
            # (1 - d for a BoundedDummy d of (1, 2)): the sign of gamma there is the parity of the lower one
            interval = open_interval(x)
            if interval is not None and interval[1] <= 0 and interval[0] >= interval[1].__ceil__() - 1:
                facts['real'] = True
                facts['positive'] = (interval[1].__ceil__() - 1) % 2 == 0
                facts['negative'] = not facts['positive']
        return facts


# PORTED FROM SYMPY: sympy/functions/special/gamma_functions.py:loggamma
class LogGamma(DefinedFunction):
    """``log(gamma(z))`` continued analytically (the principal branch),
    unevaluated (``loggamma`` evaluates)."""

    function_name = 'loggamma'

    # PORTED FROM SYMPY: sympy/functions/special/gamma_functions.py:loggamma._eval_aseries
    def _eval_aseries(self, n: int, args0: Sequence[Expr], x: Symbol, logx: Optional[Expr]) -> Expr:
        """Stirling's series at an argument going to ``oo``:
        ``(z - 1/2)*log(z) - z + log(2*pi)/2 + sum B_2k/(2k(2k - 1) z**(2k - 1))``;
        not SymPy's along another ray off the negative axis too (``z``
        going to ``c*oo``, ``c`` not a negative number: the series holds
        for ``|arg(z)| < pi``, DLMF 5.11.1; ``loggamma(I*x)`` had none)."""
        from sympy_extras.core.order import order
        from sympy_extras.functions.combinatorial.numbers import bernoulli
        if not _stirling_ray(args0[0]):
            if isinstance(args0[0], NegativeInfinity):
                # not SymPy's (PoleError): beside the negative axis, with the oscillating term of the reflection
                # formula (task AS1)
                from sympy_extras.functions._asymptotic_rules import loggamma_on_negative_axis
                found = loggamma_on_negative_axis(self._args[0], n, x, logx)
                if found is not None:
                    return found
            return DefinedFunction._eval_aseries(self, n, args0, x, logx)
        z = self.args[0]
        assert isinstance(z, Expr)
        r = log(z) * (z - Rational(1, 2)) - z + log(2 * pi) / 2
        terms = [bernoulli(Integer(2 * k)) / (2 * k * (2 * k - 1) * z**(2 * k - 1)) for k in range(1, n)]
        o = order(Integer(1), x) if n == 0 else order(1 / z**n, x)
        # it is very inefficient to add the order first and then do the nseries
        return add(r, *terms)._eval_nseries(x, n, logx, Integer(0)) + o

    @classmethod
    def eval(cls, *args: Expr) -> Optional[Expr]:
        [z] = args
        if z.is_integer:
            if z.is_nonpositive:
                return oo
            if z.is_positive:
                return log(gamma(z))
        elif z.is_rational:
            p, q = z.as_numer_denom()
            if p.is_positive and q == 2:
                return log(mul(sqrt(pi), pow(Integer(2), sub(ONE, p)), gamma(p),
                               pow(gamma(mul(add(p, ONE), Rational(1, 2))), Integer(-1))))
        if isinstance(z, Infinity):
            return oo
        if isinstance(z, (NegativeInfinity, ComplexInfinity)) or (z.is_number and z.is_infinite):
            return zoo
        if isinstance(z, NaN):
            return nan
        return None

    def fdiff(self, argindex: int) -> Expr:
        return polygamma(ZERO, self.args[0])

    def _eval_conjugate(self) -> Optional[Expr]:
        from sympy_extras.functions.elementary.complexes import conjugate
        z = self.args[0]
        # (not SymPy's loggamma(conjugate(z)) for every z but 0 and -oo: on the cut, the negative axis,
        # conjugate(loggamma(-1/2)) was loggamma(-1/2) = 1.27 - 3.14*I)
        return loggamma(conjugate(z)) if _off_negative_axis(z) else None

    def numeric(self, values: Sequence[mpmath.mpc]) -> Optional[mpmath.mpc]:
        return None if _poles(values[0]) else mpmath.mpc(mpmath.loggamma(values[0]))

    def _eval_facts(self) -> dict[str, bool]:
        a = facts_of(self.args[0])
        facts: dict[str, bool] = {'commutative': True}
        if a.get('positive'):
            facts['real'] = True
        elif a.get('nonpositive'):
            facts['real'] = False
        return facts


def infinite_direction(point: Expr) -> Optional[Expr]:
    """The number ``c`` of a point ``c*oo`` (``1`` for ``oo``, ``-1`` for
    ``-oo``); ``None`` for another point."""
    if isinstance(point, Infinity):
        return ONE
    if isinstance(point, NegativeInfinity):
        return Integer(-1)
    from sympy_extras.core.mul import Mul
    infinite = [f for f in point.args if isinstance(f, (Infinity, NegativeInfinity))] if isinstance(point, Mul) else []
    if len(infinite) != 1:
        return None
    from sympy_extras.functions.elementary.complexes import Sign
    c: Expr = ONE
    for f in point.args:
        if isinstance(f, Sign) and isinstance(f.args[0], Expr) and f.args[0].is_zero is False:
            # (sign(u) is u divided by its modulus: the direction of oo*sign(1 + I) is 1 + I)
            c = mul(c, f.args[0])
        elif isinstance(f, Expr) and f not in infinite:
            c = mul(c, f)
    if isinstance(infinite[0], NegativeInfinity):
        c = mul(Integer(-1), c)
    if not c.is_number or c.is_zero is not False or c.is_finite is not True:
        return None
    return c


def within_sector(point: Expr, angle: Rational, closed: bool = False) -> bool:
    """Whether ``point`` is ``c*oo`` with ``|arg(c)| < angle*pi`` (``<=``
    with ``closed``: an exact boundary, ``arg(c) = angle*pi`` proved, is
    inside then, a numerical one outside)."""
    c = infinite_direction(point)
    if c is None:
        return False
    if c.is_positive is True:
        return True
    from sympy_extras.core.evalf import numeric_value
    value = numeric_value(c, 60)
    if value is None or value == 0:
        return False
    bound = mpmath.mpf(angle.p) / angle.q * mpmath.pi
    if closed:
        from sympy_extras.functions.elementary.complexes import abs_, arg
        edge = sub(abs_(arg(c)), mul(angle, pi)).expand()
        if edge.is_zero is True:
            return True
    return bool(abs(mpmath.arg(value)) < bound - mpmath.mpf(10)**-12)


def _stirling_ray(point: Expr) -> bool:
    """Whether ``point`` is ``oo`` or ``c*oo`` with a number ``c`` off the
    negative real axis (the directions of Stirling's series)."""
    return within_sector(point, ONE)


def _off_negative_axis(z: Expr) -> bool:
    """Whether ``z`` is known to be off the cut of ``loggamma``,
    ``lowergamma`` and ``uppergamma`` and no branch point."""
    return z.is_extended_nonpositive is False or (z.is_extended_real is False and z.is_infinite is not True)


def _fuzzy_and(values: Sequence[Optional[bool]]) -> Optional[bool]:
    if any(v is False for v in values):
        return False
    if all(v is True for v in values):
        return True
    return None


def _harmonic(n: int) -> Fraction:
    return sum((Fraction(1, k) for k in range(1, n + 1)), Fraction(0))




# PORTED FROM SYMPY: sympy/functions/special/gamma_functions.py:polygamma._eval_expand_func (n = 0, z rational)
def _digamma_rational(z: Rational) -> Expr:
    """``polygamma(0, p/q)`` by Gauss' digamma theorem (Choi, *Values of
    the polygamma functions at rational arguments*, 2007)."""
    from sympy_extras.functions.elementary.integers import floor
    from sympy_extras.functions.elementary.trigonometric import cos, cot, sin
    p, q = z.p, z.q
    part = add(mul(Integer(-1), EulerGamma), mul(Integer(-1), pi, cot(mul(Rational(p, q), pi)), Rational(1, 2)),
               mul(Integer(-1), log(Integer(q))),
               add(*[mul(cos(mul(Rational(2*k*p, q), pi)), log(mul(Integer(2), sin(mul(Rational(k, q), pi)))))
                     for k in range(1, q)]))
    if z.p > 0:
        count = floor(z)
        assert isinstance(count, Rational)
        z0 = sub(z, count)
        return add(part, add(*[pow(add(z0, Integer(k)), Integer(-1)) for k in range(count.p)]))
    count = floor(sub(ONE, z))
    assert isinstance(count, Rational)
    z0 = add(z, count)
    return sub(part, add(*[pow(sub(sub(z0, ONE), Integer(k)), Integer(-1)) for k in range(count.p)]))


# PORTED FROM SYMPY: sympy/functions/special/gamma_functions.py:polygamma
class PolyGamma(DefinedFunction):
    """``polygamma(n, z)``, the ``n``-th derivative of ``digamma``,
    unevaluated (``polygamma`` evaluates)."""

    function_name = 'polygamma'
    generic_nseries = True
    nargs = frozenset({2})
    call_nargs = frozenset({2})

    # PORTED FROM SYMPY: sympy/functions/special/gamma_functions.py:polygamma._eval_aseries
    def _eval_aseries(self, n: int, args0: Sequence[Expr], x: Symbol, logx: Optional[Expr]) -> Expr:
        """The asymptotic series at an argument going to ``oo`` of a
        nonnegative integer order (Abramowitz & Stegun 6.3.18, 6.4.10);
        not SymPy's along the other rays off the negative axis too, where
        it holds (DLMF 5.11.2, 5.15.8; ``digamma(I*x) - log(x)`` had no
        limit)."""
        from sympy_extras.core.order import order
        from sympy_extras.functions.combinatorial.numbers import bernoulli
        order_, z = self.args
        assert isinstance(order_, Expr) and isinstance(z, Expr)
        if isinstance(args0[1], NegativeInfinity) and isinstance(order_, Integer) and order_.p >= 0:
            # not SymPy's: the reflection formula, the poles in the exact cotangent (PoleError before)
            from sympy_extras.functions._asymptotic_rules import polygamma_on_negative_axis
            return polygamma_on_negative_axis(order_, z, n, x, logx)
        if not _stirling_ray(args0[1]) or not (isinstance(order_, Integer) and order_.p >= 0):
            return DefinedFunction._eval_aseries(self, n, args0, x, logx)
        N = order_
        if N.p == 0:
            # the digamma function
            r = log(z) - 1/(2*z)
            if n < 2:
                o = order(1/z, x)
            else:
                m = (n + 1)//2
                r = r - add(*[bernoulli(Integer(2*k)) / (2*k*z**(2*k)) for k in range(1, m)])
                o = order(1/z**n, x)
            return r._eval_nseries(x, n, logx, Integer(0)) + o
        # the proper polygamma functions; terms beyond O(x**n) on purpose
        fac = gamma(N)
        e0 = fac + N*fac/(2*z)
        m = (n + 1)//2
        for k in range(1, m):
            fac = fac*(2*k + N - 1)*(2*k + N - 2) / ((2*k)*(2*k - 1))
            e0 = e0 + bernoulli(Integer(2*k))*fac/z**(2*k)
        o = order(1/z**(2*m), x)
        if n == 0:
            o = order(1/z, x)
        elif n == 1:
            o = order(1/z**2, x)
        # SymPy expands e0 in z first: a finite sum in 1/z already
        r = e0 + o
        return (-1 * (-1/z)**N * r)._eval_nseries(x, n, logx, Integer(0))

    @classmethod
    def eval(cls, *args: Expr) -> Optional[Expr]:
        n, z = args
        if isinstance(n, NaN) or isinstance(z, NaN):
            return nan
        if isinstance(z, Infinity):
            # the derivatives of digamma go to 0, digamma and its integrals to oo (SymPy: 0 for every n but
            # 0; polygamma(-1, z) is loggamma(z) - log(2*pi)/2)
            if n.is_zero or (n.is_integer and n.is_nonpositive):
                return z
            return ZERO if n.is_positive else None
        if isinstance(z, Rational) and z.q == 1 and z.p <= 0:
            return zoo
        if n == -1:
            return sub(loggamma(z), mul(log(mul(Integer(2), pi)), Rational(1, 2)))
        if n.is_zero:
            # no value at -oo: digamma has a pole at every nonpositive
            # integer and a zero between any two of them (SymPy returns oo)
            imaginary = z.extract_multiplicatively(I)
            if imaginary is not None and isinstance(imaginary, (Infinity, NegativeInfinity)):
                return oo
            if isinstance(z, Rational) and z.q == 1:
                return sub(number_from_fraction(_harmonic(z.p - 1)), EulerGamma)
            if isinstance(z, Rational) and z.q <= 6:
                return _digamma_rational(z)
            return None
        if n.is_integer and n.is_nonnegative:
            from .zeta_functions import zeta
            sign = pow(Integer(-1), add(n, ONE))
            if isinstance(z, Rational) and z.q == 1:
                return mul(sign, factorial(n), zeta(add(n, ONE), z))
            if z == Rational(1, 2):
                return mul(sign, factorial(n), sub(pow(Integer(2), add(n, ONE)), ONE), zeta(add(n, ONE)))
        return None

    def fdiff(self, argindex: int) -> Expr:
        n, z = self.args
        if argindex == 2:
            return polygamma(add(n, ONE), z)
        return DefinedFunction.fdiff(self, argindex)

    def numeric(self, values: Sequence[mpmath.mpc]) -> Optional[mpmath.mpc]:
        n, z = values
        if _poles(z) or mpmath.im(n) != 0 or mpmath.re(n) != mpmath.floor(mpmath.re(n)) or mpmath.re(n) < 0:
            return None
        return mpmath.mpc(mpmath.polygamma(int(mpmath.re(n)), z))

    def _eval_facts(self) -> dict[str, bool]:
        n, z = (facts_of(a) for a in self.args)
        facts: dict[str, bool] = {'commutative': True}
        if n.get('positive') and z.get('positive'):
            facts['real'] = True
        # SymPy: fuzzy_and([z.is_complex, fuzzy_not(fuzzy_and([z.is_negative, z.is_integer]))])
        # (nonpositive: 0 is a pole as well)
        pole = _fuzzy_and([z.get('nonpositive'), z.get('integer')])
        complex_ = _fuzzy_and([z.get('complex'), None if pole is None else not pole])
        if complex_ is not None:
            facts['complex'] = complex_
        if n.get('positive'):
            if n.get('odd') and z.get('real') and pole is False:  # (SymPy: at the poles too)
                facts.update(positive=True, negative=False)
            elif n.get('even') and z.get('positive'):
                facts.update(positive=False, negative=True)
        return facts


# PORTED FROM SYMPY: sympy/functions/special/gamma_functions.py:digamma
class DiGamma(DefinedFunction):
    """``digamma(z) = polygamma(0, z)``, unevaluated (``digamma``
    evaluates, to ``polygamma(0, z)``)."""

    function_name = 'digamma'
    generic_nseries = True

    @classmethod
    def eval(cls, *args: Expr) -> Optional[Expr]:
        return polygamma(ZERO, args[0])

    def fdiff(self, argindex: int) -> Expr:
        return polygamma(ONE, self.args[0])

    # PORTED FROM SYMPY: sympy/functions/special/gamma_functions.py:digamma._eval_aseries
    def _eval_aseries(self, n: int, args0: Sequence[Expr], x: Symbol, logx: Optional[Expr]) -> Expr:
        """The asymptotic series of ``polygamma(0, z)``."""
        return PolyGamma(ZERO, self.args[0])._eval_aseries(n, [ZERO, *args0], x, logx)

    def numeric(self, values: Sequence[mpmath.mpc]) -> Optional[mpmath.mpc]:
        return None if _poles(values[0]) else mpmath.mpc(mpmath.digamma(values[0]))

    def _eval_facts(self) -> dict[str, bool]:
        return PolyGamma(ZERO, self.args[0])._eval_facts()


# PORTED FROM SYMPY: sympy/functions/special/gamma_functions.py:trigamma
class TriGamma(DefinedFunction):
    """``trigamma(z) = polygamma(1, z)``, unevaluated (``trigamma``
    evaluates, to ``polygamma(1, z)``)."""

    function_name = 'trigamma'
    generic_nseries = True

    @classmethod
    def eval(cls, *args: Expr) -> Optional[Expr]:
        return polygamma(ONE, args[0])

    def fdiff(self, argindex: int) -> Expr:
        return polygamma(Integer(2), self.args[0])

    # PORTED FROM SYMPY: sympy/functions/special/gamma_functions.py:trigamma._eval_aseries
    def _eval_aseries(self, n: int, args0: Sequence[Expr], x: Symbol, logx: Optional[Expr]) -> Expr:
        """The asymptotic series of ``polygamma(1, z)``."""
        return PolyGamma(ONE, self.args[0])._eval_aseries(n, [ONE, *args0], x, logx)

    def numeric(self, values: Sequence[mpmath.mpc]) -> Optional[mpmath.mpc]:
        return None if _poles(values[0]) else mpmath.mpc(mpmath.polygamma(1, values[0]))

    def _eval_facts(self) -> dict[str, bool]:
        return PolyGamma(ONE, self.args[0])._eval_facts()


def gamma(z: ExprLike) -> Expr:
    """The gamma function of ``z``, evaluated."""
    return Gamma.apply(to_expr(z))


def loggamma(z: ExprLike) -> Expr:
    """``loggamma(z)``, evaluated."""
    return LogGamma.apply(to_expr(z))


def polygamma(n: ExprLike, z: ExprLike) -> Expr:
    """``polygamma(n, z)``, evaluated."""
    return PolyGamma.apply(to_expr(n), to_expr(z))


def digamma(z: ExprLike) -> Expr:
    """``digamma(z)``, evaluated."""
    return DiGamma.apply(to_expr(z))


def trigamma(z: ExprLike) -> Expr:
    """``trigamma(z)``, evaluated."""
    return TriGamma.apply(to_expr(z))


def _range_to(e: Expr) -> int:
    """``e`` (an integer, as SymPy's ``range(a + S.Half)`` has it) as a
    Python integer."""
    if isinstance(e, Rational) and e.q == 1:
        return e.p
    raise ValueError("an integer is expected, not %s" % (e,))


def _real_part_sign(a: Expr) -> Optional[int]:
    """``1`` or ``-1`` for a positive or negative real part of ``a``,
    ``0`` for none, ``None`` when it is not known."""
    from sympy_extras.functions.elementary.complexes import re
    part = re(a)
    return 1 if part.is_positive is True else -1 if part.is_negative is True else 0 if part.is_zero is True else None


def _lower_at_zero(a: Expr) -> Optional[Expr]:
    """``lowergamma(a, 0)``: ``z**a/a + ...`` at ``z = 0`` is 0 for
    ``re(a) > 0`` and infinite for ``re(a) < 0`` and at ``a = 0`` (SymPy
    has 0 for every ``a``: ``lowergamma(-1/2, 0)``)."""
    side = _real_part_sign(a)
    if side == 1:
        return ZERO
    return zoo if side == -1 or a.is_zero is True else None


# PORTED FROM SYMPY: sympy/functions/special/gamma_functions.py:lowergamma
class LowerGamma(DefinedFunction):
    """The lower incomplete gamma ``lowergamma(a, x)``, unevaluated
    (``lowergamma`` evaluates); a polar argument loses its branch factor
    (``exp_polar(2*pi*I*n)``) as SymPy's rules say."""

    function_name = 'lowergamma'
    generic_nseries = True
    nargs = frozenset({2})
    call_nargs = frozenset({2})

    @classmethod
    def eval(cls, *args: Expr) -> Optional[Expr]:
        from sympy_extras.functions.special.error_functions import erf
        a, x = args
        if x.is_zero:
            return _lower_at_zero(a)
        from sympy_extras.functions.elementary.complexes import unpolarify
        nx, n = x.extract_branch_factor()
        if a.is_integer is True and a.is_positive is True:
            nx = unpolarify(x)
            if nx != x:
                return lowergamma(a, nx)
        elif a.is_integer is True and a.is_nonpositive is True:
            if n != 0:
                return add(div(mul(Integer(2), pi, I, n, pow(Integer(-1), mul(Integer(-1), a))),
                               factorial(mul(Integer(-1), a))), lowergamma(a, nx))
            if x.is_number and x.is_zero is False:
                # not SymPy's: a pole, the term x**0/0 of the series (0*lowergamma(0, 1) was 0, the value of
                # E*(a - 1)*lowergamma(a - 1, 1) in the sum of 1/RisingFactorial(a, k) from 0 to n at a = 1;
                # SymPy leaves lowergamma(0, 1) and evaluates it to +inf numerically)
                return zoo
        elif n != 0:
            return mul(exp(mul(Integer(2), pi, I, n, a)), lowergamma(a, nx))
        half = Rational(1, 2)
        if isinstance(a, Rational):
            if a == ONE:
                return sub(ONE, exp(mul(Integer(-1), x)))
            if a == half:
                return mul(sqrt(pi), erf(sqrt(x)))
            if a.q == 1 or a.q == 2:
                b = sub(a, ONE)
                if b.is_positive:
                    if a.q == 1:
                        terms = add(*[div(pow(x, Integer(k)), factorial(Integer(k))) for k in range(a.p)])
                        return sub(factorial(b), mul(exp(mul(Integer(-1), x)), factorial(b), terms))
                    terms = add(*[div(pow(x, sub(Integer(k), half)), gamma(add(half, Integer(k))))
                                  for k in range(1, _range_to(add(a, half)))])
                    return mul(gamma(a), sub(div(lowergamma(half, x), sqrt(pi)), mul(exp(mul(Integer(-1), x)), terms)))
                if a.q != 1:
                    terms = add(*[div(mul(pow(x, add(Integer(k), sub(a, ONE))), gamma(a)), gamma(add(a, Integer(k))))
                                  for k in range(1, _range_to(sub(Rational(3, 2), a)))])
                    return add(div(mul(pow(Integer(-1), sub(half, a)), pi, erf(sqrt(x))), gamma(sub(ONE, a))),
                               mul(exp(mul(Integer(-1), x)), terms))
        return None

    def fdiff(self, argindex: int) -> Expr:
        a, z = self.args
        if argindex == 2:
            return mul(exp(mul(Integer(-1), z)), pow(z, sub(a, ONE)))
        if argindex == 1:
            from sympy_extras.functions.special.hyper import meijerg
            return (gamma(a) * digamma(a) - log(z) * uppergamma(a, z)
                    - meijerg([], [ONE, ONE], [ZERO, ZERO, a], [], z))
        return DefinedFunction.fdiff(self, argindex)

    def _eval_conjugate(self) -> Optional[Expr]:
        from sympy_extras.functions.elementary.complexes import conjugate
        a, x = self.args
        return lowergamma(conjugate(a), conjugate(x)) if _off_negative_axis(x) else None

    # PORTED FROM SYMPY: sympy/functions/special/gamma_functions.py:lowergamma._eval_aseries
    def _eval_aseries(self, n: int, args0: Sequence[Expr], x: Symbol, logx: Optional[Expr]) -> Expr:
        """The asymptotic series as the order ``s`` goes to ``oo`` with the
        argument ``z`` fixed: ``z**s*exp(-z)`` times the sum of
        ``z**k/rf(s, k + 1)`` (Abramowitz & Stegun 6.5.29)."""
        from sympy_extras.core.order import order
        from sympy_extras.functions.combinatorial.factorials import rf
        s, z = self.args
        if isinstance(args0[0], Infinity) and not z.has(x):
            coeff = z**s * exp(-z)
            sum_expr = add(*[z**k / rf(s, Integer(k + 1)) for k in range(n - 1)])
            # SymPy's O with the free symbols of the expression
            return coeff * sum_expr + order(z**s * s**(-n))
        if not s.has(x):
            # not SymPy's: the argument going to an infinity, gamma(s) - uppergamma(s, z) (PoleError before)
            from sympy_extras.functions._asymptotic_rules import lowergamma_at_infinity
            found = lowergamma_at_infinity(s, z, args0[1], n, x, logx)
            if found is not None:
                return found
        return DefinedFunction._eval_aseries(self, n, args0, x, logx)

    def _eval_as_leading_term(self, x: Symbol, logx: Optional[Expr], cdir: Expr) -> Expr:
        """Where the argument goes to an infinity with ``a`` fixed:
        :func:`~sympy_extras.functions._asymptotic_rules.incomplete_gamma_leading`
        (not SymPy's, which had the function itself); elsewhere the rule of
        functions."""
        from sympy_extras.core.coreerrors import PoleError
        from sympy_extras.core.limits import limit
        from sympy_extras.functions._asymptotic_rules import incomplete_gamma_leading
        a, z = self._args
        if z.has(x) and not a.has(x):
            try:
                point = limit(z, x, ZERO, '-' if cdir.is_negative is True else '+')
            except (NotImplementedError, PoleError, ValueError):
                point = ZERO
            if point.is_infinite is True:
                found = incomplete_gamma_leading(True, a, z, point, x)
                if found is not None:
                    return found
        return DefinedFunction._eval_as_leading_term(self, x, logx, cdir)

    def numeric(self, values: Sequence[mpmath.mpc]) -> Optional[mpmath.mpc]:
        s, z = mpmath.mpc(values[0]), mpmath.mpc(values[1])
        try:
            if z.real < 0:
                # mpmath's gammainc(s, 0, z) recursed without end (or ran
                # for minutes) at a negative z, gammainc(12.6, 0, -1) at
                # any precision (mpmath 1.3.0): Kummer's z**s/s*1F1(s; s +
                # 1; -z), the principal branch of z**s as mpmath's
                if s.imag == 0 and mpmath.isint(s.real) and s.real <= 0:
                    return None
                return mpmath.mpc(mpmath.power(z, s)/s*mpmath.hyp1f1(s, s + 1, -z))
            return mpmath.mpc(mpmath.gammainc(s, 0, z))
        except (ValueError, ZeroDivisionError):
            return None

    def _numeric_node(self, prec: int) -> Optional[mpmath.mpc]:
        """The value at a polar argument: ``exp(2*pi*I*n*a)`` times the one
        of the principal sheet on the sheet ``n``."""
        from sympy_extras.core.evalf import numeric_value
        from sympy_extras.functions.elementary.complexes import polar_sheet
        sheet = polar_sheet(self.args[1], prec)
        a = numeric_value(self.args[0], prec) if sheet is not None else None
        value = self.numeric([a, sheet[0]]) if sheet is not None and a is not None else None
        if sheet is None or a is None or value is None or mpmath.isint(a):
            return value
        return mpmath.mpc(value * mpmath.exp(2j * mpmath.pi * sheet[1] * a))

    def _eval_facts(self) -> dict[str, bool]:
        facts: dict[str, bool] = {'commutative': True}
        if facts_of(self.args[1]).get('zero') and _real_part_sign(self.args[0]) == 1:
            facts['zero'] = True
        return facts


# PORTED FROM SYMPY: sympy/functions/special/gamma_functions.py:uppergamma
class UpperGamma(DefinedFunction):
    """The upper incomplete gamma ``uppergamma(a, z)``, unevaluated
    (``uppergamma`` evaluates); a polar argument loses its branch factor
    as SymPy's rules say."""

    function_name = 'uppergamma'
    generic_nseries = True
    nargs = frozenset({2})
    call_nargs = frozenset({2})

    @classmethod
    def eval(cls, *args: Expr) -> Optional[Expr]:
        from sympy_extras.functions.elementary.complexes import re
        from sympy_extras.functions.special.error_functions import Ei, erfc, expint
        a, z = args
        half = Rational(1, 2)
        minus_z = mul(Integer(-1), z)
        if isinstance(z, NaN):
            return nan
        if isinstance(z, Infinity):
            return ZERO
        if isinstance(z, Rational) and z.p == 0 and re(a).is_positive:
            return gamma(a)
        # the branch factor of a polar argument (C/f lowergamma)
        from sympy_extras.functions.elementary.complexes import PolarLift, unpolarify
        from sympy_extras.functions.elementary.exponential import ExpPolar
        nx, n = z.extract_branch_factor()
        if a.is_integer is True and a.is_positive is True:
            nx = unpolarify(z)
            if z != nx:
                return uppergamma(a, nx)
        elif a.is_integer is True and a.is_nonpositive is True:
            if n != 0:
                return add(div(mul(Integer(-2), pi, I, n, pow(Integer(-1), mul(Integer(-1), a))),
                               factorial(mul(Integer(-1), a))), uppergamma(a, nx))
        elif n != 0:
            branch = exp(mul(Integer(2), pi, I, n, a))
            return add(mul(gamma(a), sub(ONE, branch)), mul(branch, uppergamma(a, nx)))
        if isinstance(a, Rational):
            if a.p == 0 and z.is_positive and not z.has(ExpPolar, PolarLift):
                return mul(Integer(-1), Ei(minus_z))
            if a == ONE:
                return exp(minus_z)
            if a == half:
                return mul(sqrt(pi), erfc(sqrt(z)))
            if a.q == 1 or a.q == 2:
                b = sub(a, ONE)
                if b.is_positive:
                    if a.q == 1:
                        terms = add(*[div(pow(z, Integer(k)), factorial(Integer(k))) for k in range(a.p)])
                        return mul(exp(minus_z), factorial(b), terms)
                    terms = add(*[div(mul(gamma(sub(Rational(-1, 2), Integer(k))), pow(minus_z, Integer(k))),
                                      gamma(sub(ONE, a))) for k in range(_range_to(sub(a, half)))])
                    return add(mul(gamma(a), erfc(sqrt(z))),
                               mul(pow(Integer(-1), sub(a, Rational(3, 2))), exp(minus_z), sqrt(z), terms))
                if isinstance(b, Rational) and b.q == 1:
                    return mul(expint(mul(Integer(-1), b), z), pow(unpolarify(z), add(b, ONE)))
                if a.q != 1:
                    terms = add(*[div(mul(pow(z, Integer(k)), gamma(a)), gamma(add(a, Integer(k + 1))))
                                  for k in range(_range_to(sub(half, a)))])
                    return sub(div(mul(pow(Integer(-1), sub(half, a)), pi, erfc(sqrt(z))), gamma(sub(ONE, a))),
                               mul(pow(z, a), exp(minus_z), terms))
        if a.is_zero and z.is_positive and not z.has(ExpPolar, PolarLift):
            return mul(Integer(-1), Ei(minus_z))
        if z.is_zero and re(a).is_positive:
            return gamma(a)
        return None

    def fdiff(self, argindex: int) -> Expr:
        a, z = self.args
        if argindex == 2:
            return mul(Integer(-1), exp(mul(Integer(-1), z)), pow(z, sub(a, ONE)))
        if argindex == 1:
            from sympy_extras.functions.special.hyper import meijerg
            return uppergamma(a, z) * log(z) + meijerg([], [ONE, ONE], [ZERO, ZERO, a], [], z)
        return DefinedFunction.fdiff(self, argindex)

    def _eval_conjugate(self) -> Optional[Expr]:
        from sympy_extras.functions.elementary.complexes import conjugate
        a, z = self.args
        return uppergamma(conjugate(a), conjugate(z)) if _off_negative_axis(z) else None

    def _eval_aseries(self, n: int, args0: Sequence[Expr], x: Symbol, logx: Optional[Expr]) -> Expr:
        """The asymptotic series as the argument goes to an infinity with
        ``a`` fixed (DLMF 8.11.2), and as ``a`` goes to ``oo`` with ``z``
        fixed: Stirling's series of ``gamma(a)``, ``lowergamma(a, z)`` being
        smaller than every term (not SymPy's, which has none;
        :mod:`sympy_extras.functions._asymptotic_rules`)."""
        from sympy_extras.functions._asymptotic_rules import gamma_at_infinity, uppergamma_at_infinity
        a, z = self._args
        found: Optional[Expr] = None
        if not a.has(x):
            found = uppergamma_at_infinity(a, z, args0[1], n, x, logx)
        elif not z.has(x) and isinstance(args0[0], Infinity):
            found = gamma_at_infinity(a, args0[0], n, x, logx)
        return DefinedFunction._eval_aseries(self, n, args0, x, logx) if found is None else found

    def _eval_as_leading_term(self, x: Symbol, logx: Optional[Expr], cdir: Expr) -> Expr:
        """Where the argument goes to an infinity with ``a`` fixed:
        :func:`~sympy_extras.functions._asymptotic_rules.incomplete_gamma_leading`
        (not SymPy's, which had the function itself); elsewhere the rule of
        functions."""
        from sympy_extras.core.coreerrors import PoleError
        from sympy_extras.core.limits import limit
        from sympy_extras.functions._asymptotic_rules import incomplete_gamma_leading
        a, z = self._args
        if z.has(x) and not a.has(x):
            try:
                point = limit(z, x, ZERO, '-' if cdir.is_negative is True else '+')
            except (NotImplementedError, PoleError, ValueError):
                point = ZERO
            if point.is_infinite is True:
                found = incomplete_gamma_leading(False, a, z, point, x)
                if found is not None:
                    return found
        return DefinedFunction._eval_as_leading_term(self, x, logx, cdir)

    def numeric(self, values: Sequence[mpmath.mpc]) -> Optional[mpmath.mpc]:
        if values[1] == 0 and mpmath.re(values[0]) <= 0:
            return None  # infinite (mpmath has gamma(a), a finite number at a = -1/2)
        try:
            return mpmath.mpc(mpmath.gammainc(values[0], values[1]))
        except (ValueError, ZeroDivisionError):
            return None

    def _numeric_node(self, prec: int) -> Optional[mpmath.mpc]:
        """The value at a polar argument beyond the principal sheet, the
        rules of :meth:`eval` on numbers."""
        from sympy_extras.core.evalf import numeric_value
        from sympy_extras.functions.elementary.complexes import polar_sheet
        sheet = polar_sheet(self.args[1], prec)
        a = numeric_value(self.args[0], prec) if sheet is not None else None
        value = self.numeric([a, sheet[0]]) if sheet is not None and a is not None else None
        if sheet is None or a is None or value is None or sheet[1] == 0:
            return value
        if mpmath.isint(a):
            return mpmath.mpc(value - 2j * mpmath.pi * sheet[1] * (-1)**int(mpmath.re(a)) * mpmath.rgamma(1 - a))
        turn = mpmath.expm1(2j * mpmath.pi * sheet[1] * a)
        return mpmath.mpc(value * (1 + turn) - mpmath.gamma(a) * turn)

    def _eval_facts(self) -> dict[str, bool]:
        return {'commutative': True}


def lowergamma(a: ExprLike, x: ExprLike) -> Expr:
    """``lowergamma(a, x)``, evaluated."""
    return LowerGamma.apply(to_expr(a), to_expr(x))


def uppergamma(a: ExprLike, z: ExprLike) -> Expr:
    """``uppergamma(a, z)``, evaluated."""
    return UpperGamma.apply(to_expr(a), to_expr(z))



# PORTED FROM SYMPY: sympy/functions/special/gamma_functions.py:multigamma
class MultiGamma(DefinedFunction):
    """The multivariate gamma function ``multigamma(x, p)``, unevaluated
    (``multigamma`` evaluates for a numerical order ``p``)."""

    unbranched = True

    function_name = 'multigamma'
    generic_nseries = True
    nargs = frozenset({2})
    call_nargs = frozenset({2})

    @classmethod
    def eval(cls, *args: Expr) -> Optional[Expr]:
        x, p = args
        if p.is_positive is False or p.is_integer is False:
            raise ValueError('Order parameter p must be positive integer.')
        order = _integer_valued(p)
        if order is None or not isinstance(p, Rational):
            return None  # SymPy: an unevaluated Product, not ported
        factors = [gamma(add(x, div(sub(ONE, Integer(k)), Integer(2)))) for k in range(1, order + 1)]
        return mul(pow(pi, div(mul(p, sub(p, ONE)), Integer(4))), *factors)

    def fdiff(self, argindex: int) -> Expr:
        return DefinedFunction.fdiff(self, argindex)  # SymPy: a Sum, not ported

    def _eval_conjugate(self) -> Optional[Expr]:
        from sympy_extras.functions.elementary.complexes import conjugate
        x, p = self.args
        return multigamma(conjugate(x), p)

    def _eval_facts(self) -> dict[str, bool]:
        from sympy_extras.core.logic import true
        from sympy_extras.core.relational import gt, le
        x, p = self.args
        y = mul(Integer(2), x)
        facts: dict[str, bool] = {'commutative': True}
        if y.is_extended_real is False or sub(p, ONE).is_extended_real is False:
            # no comparison with zoo or a non-real order (issue #78: the
            # limits of multigamma(1/X, a) at X = 0)
            return facts
        if (y.is_integer or _integer_valued(y) is not None) and le(y, sub(p, ONE)) == true:
            facts['real'] = False
        elif gt(y, sub(p, ONE)) == true or y.is_noninteger:
            facts['real'] = True
        return facts


def multigamma(x: ExprLike, p: ExprLike) -> Expr:
    """``multigamma(x, p)``, evaluated."""
    return MultiGamma.apply(to_expr(x), to_expr(p))
