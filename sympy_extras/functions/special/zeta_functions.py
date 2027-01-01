"""The zeta functions on the typed core: ``Zeta`` (Riemann and Hurwitz),
``DirichletEta``, ``PolyLog`` (unevaluated nodes) and ``zeta``,
``dirichlet_eta``, ``polylog`` (evaluating).

Ported from SymPy's ``sympy.functions.special.zeta_functions``:
``zeta(s, a)`` at the nonpositive integers (Bernoulli polynomials,
``zeta(0) = -1/2``), at the even positive integers (``zeta(4) =
pi**4/90``), the Hurwitz zeta at a positive integer ``a`` reduced to the
Riemann zeta minus a generalised harmonic number, the pole at ``s = 1``,
``oo``; ``dirichlet_eta`` through ``zeta``; ``polylog(s, z)`` at ``z = 0,
1, -1``, the table of the dilogarithm, ``s = 0, -1``. Not SymPy's: the
Hurwitz zeta at the rationals of denominators 2, 3, 4, 6, more special
values of the polylogarithm, and no ``zeta(s)`` for ``polylog(s, 1)``
where the series diverges (the docstrings of ``Zeta`` and ``PolyLog``). The Bernoulli
numbers follow SymPy's convention ``B_1 = 1/2``. Also ``lerchphi`` (a
node with its derivatives, as in SymPy), ``riemann_xi`` (through
``zeta``) and the Stieltjes constants ``stieltjes(n, a)``. Not ported:
the polar arguments of ``polylog``, the expansions.

Examples
========

>>> from sympy_extras.core import Symbol, Rational, Integer
>>> from sympy_extras.functions.special.zeta_functions import zeta, dirichlet_eta, polylog, Zeta
>>> x, s = Symbol('x'), Symbol('s')
>>> zeta(0), zeta(-1), zeta(2), zeta(4), zeta(2, 3), zeta(3, 3), zeta(1), zeta(-2, x)
(-1/2, -1/12, pi**2/6, pi**4/90, -5/4 + pi**2/6, -9/8 + zeta(3), zoo, -x**3/3 + x**2/2 - x/6)
>>> dirichlet_eta(1), dirichlet_eta(2), polylog(s, 1), polylog(2, Rational(1, 2)), polylog(0, x), Zeta(2)
(log(2), pi**2/12, zeta(s), -log(2)**2/2 + pi**2/12, x/(1 - x), zeta(2))
"""
# ---------------------------------------------------------------------
# PORTED FROM SYMPY: sympy/functions/special/zeta_functions.py (SymPy 1.14),
# with the Bernoulli numbers and polynomials and the harmonic numbers of
# sympy/functions/combinatorial/numbers.py
# Copyright (c) 2006-2023 SymPy Development Team. BSD 3-clause license,
# see sympy_extras/LICENSE-SymPy.
# Changes: unevaluating classes with evaluating functions, strict typing;
# the polar arguments, lerchphi, stieltjes, riemann_xi not ported.
# ---------------------------------------------------------------------

from __future__ import annotations

from fractions import Fraction
from functools import lru_cache
from math import comb, factorial as integer_factorial
from typing import Optional, Sequence

import mpmath

from sympy_extras.core._precision import working_precision
from sympy_extras.core.add import add, sub
from sympy_extras.core.assumptions import facts_of, open_interval
from sympy_extras.core.basic import Basic
from sympy_extras.core.expr import Expr, ExprLike, to_expr
from sympy_extras.core.function import DefinedFunction
from sympy_extras.core.mul import div, mul
from sympy_extras.core.numbers import (Catalan, Float, I, Infinity, Integer, NaN, NegativeInfinity, Rational, nan,
                                       number_from_fraction, pi, zoo)
from sympy_extras.core.power import pow, sqrt
from sympy_extras.core.symbol import Symbol
from sympy_extras.functions.elementary.exponential import log
from sympy_extras.functions._confirmed import confirmed

__all__ = ['Zeta', 'DirichletEta', 'PolyLog', 'LerchPhi', 'RiemannXi', 'Stieltjes', 'zeta', 'dirichlet_eta', 'polylog',
           'lerchphi', 'riemann_xi', 'stieltjes', 'bernoulli_number', 'bernoulli_polynomial',
           'lerch_expansion_at_one', 'harmonic_number', 'EXACT_BERNOULLI_LIMIT', 'EXACT_TERMS_LIMIT']

ONE = Integer(1)
ZERO = Integer(0)


def _real_part(s: Expr) -> Expr:
    from sympy_extras.functions.elementary.complexes import re
    return re(s)


#: the largest index of a Bernoulli number or polynomial computed exactly
#: when a function is built (``bernoulli(n)``, ``bernoulli(n, x)``,
#: ``zeta(n)`` at an even ``n``, ``zeta(-n, a)``, ``harmonic(x, -n)``):
#: ``zeta(10**6)`` computed ``bernoulli(10**6)`` for minutes before it
#: was evaluated numerically (sympy/sympy#32168 EC23); beyond it the
#: function stays, with its numerical value (``B_10000`` takes 0.4 s)
EXACT_BERNOULLI_LIMIT = 10**4

#: the largest number of terms of a harmonic number (``harmonic(n, m)``,
#: ``zeta(s, n)``, ``polygamma`` at the integers and at the rationals)
#: and of factors of ``gamma`` at a half-integer computed exactly when a
#: function is built: ``gamma(10**20 + 1/2)`` and ``digamma(1/2 - 10**30)``
#: never returned (sympy/sympy#32168 EC23); beyond it the function stays,
#: with its numerical value (``harmonic(10**4)`` takes 0.02 s, ``harmonic(10**5)`` 1 s)
EXACT_TERMS_LIMIT = 10**4


@lru_cache(maxsize=None)
def bernoulli_number(n: int) -> Fraction:
    """The Bernoulli number ``B_n`` with SymPy's convention ``B_1 = 1/2``
    (``B_n = B_n(1)``): mpmath's exact ``bernfrac`` (the recurrence in
    fractions took 7 s for ``B_1000``)."""
    if n == 1:
        return Fraction(1, 2)
    p, q = mpmath.bernfrac(n)
    return Fraction(int(p), int(q))


def bernoulli_polynomial(n: int, x: Expr) -> Expr:
    """The Bernoulli polynomial ``B_n(x) = sum(binomial(n, k)*b_k*x**(n - k))``
    with ``b_1 = -1/2``, evaluated."""
    terms: list[Expr] = []
    for k in range(n + 1):
        b = -Fraction(1, 2) if k == 1 else bernoulli_number(k)
        if b:
            terms.append(mul(number_from_fraction(comb(n, k)*b), pow(x, Integer(n - k))))
    return add(*terms)


def _power_sum(first: int, last: int, m: int) -> tuple[int, int]:
    """``sum(1/k**m, k = first..last - 1)`` as a numerator and a
    denominator (not reduced), by binary splitting."""
    if last - first == 1:
        return 1, first**m
    middle = (first + last) // 2
    p1, q1 = _power_sum(first, middle, m)
    p2, q2 = _power_sum(middle, last, m)
    return p1*q2 + p2*q1, q1*q2


@lru_cache(maxsize=4096)
def harmonic_number(n: int, m: int) -> Fraction:
    """The generalised harmonic number ``sum(1/k**m, k = 1..n)`` (cached:
    the Euler-Maclaurin corrections of a sum of harmonic numbers need
    ``zeta(m, n + 1)`` for many orders ``m`` at one ``n``), summed by
    binary splitting (``harmonic(10**5)`` in 1 s rather than minutes)."""
    if n <= 0:
        return Fraction(0)
    p, q = _power_sum(1, n + 1, m)
    return Fraction(p, q)


def _int(e: Expr) -> Optional[int]:
    if isinstance(e, Rational) and e.q == 1:
        return e.p
    return None


def _infinite_at(s: mpmath.mpc, a: mpmath.mpc) -> bool:
    """:func:`_infinite_term` on numbers (mpmath leaves the infinite term
    out: ``zeta(3/2, 0)`` is ``zeta(3/2)``)."""
    return bool(mpmath.isint(a) and a.real <= 0 and s.real > 0)


def _mp_hurwitz(s: mpmath.mpc, a: mpmath.mpc) -> mpmath.mpc:
    """``mpmath.zeta(s, a)``, also at an integer ``a <= 0`` with ``re(s) < 0``,
    where mpmath gives ``nan``: the terms ``(a + k)**(-s)`` before ``k = -a``
    (principal powers) and ``zeta(s, 1)``, the term ``0**(-s)`` being 0
    (issue #78: ``zeta(-1 + I, 0)`` is ``zeta(-1 + I)``)."""
    if mpmath.isint(a) and a.real <= 0 and s.real < 0:
        m = -int(a.real)
        return mpmath.mpc(mpmath.zeta(s, 1) + mpmath.fsum((a + k)**(-s) for k in range(m)))
    return mpmath.mpc(mpmath.zeta(s, a))


def _has_zeta(e: Basic) -> bool:
    stack: list[Basic] = [e]
    while stack:
        node = stack.pop()
        if isinstance(node, Zeta):
            return True
        stack.extend(node.args)
    return False


# PORTED FROM SYMPY: sympy/functions/special/zeta_functions.py:zeta
def _residue_modulo_four(e: Expr) -> Optional[int]:
    """The residue modulo 4 of an integer expression ``c + 4*(an integer
    expression)`` with a number ``c``; ``None`` when it is not of this
    form."""
    constant, rest = e.as_coeff_Add()
    if not isinstance(constant, Integer) or div(rest, Integer(4)).is_integer is not True:
        return None
    return constant.p % 4


class Zeta(DefinedFunction):
    """The Riemann zeta ``zeta(s)`` and the Hurwitz zeta ``zeta(s, a)``,
    unevaluated (``zeta`` evaluates).

    At an integer ``a <= 0`` with ``re(s) < 0`` the numerical value is the
    limit from the right in ``a``: the terms ``(a + k)**(-s)`` before
    ``k = -a`` (principal powers) and ``zeta(s)``, ``0**(-s)`` being 0
    (docs/conventions.md).

    The exact values at the even integers and the integers below 0 are
    computed up to the index ``EXACT_BERNOULLI_LIMIT``, the shift of
    ``zeta(s, a)`` to ``zeta(s)`` for ``a`` up to ``EXACT_TERMS_LIMIT``;
    beyond, the function stays (sympy/sympy#32168 EC23). The numerical
    value at a complex ``a`` is confirmed at a higher precision (mpmath's
    sum lost digits silently, EC14).

    Not SymPy's, which keeps them: at the rationals ``a`` of the
    denominators 2 (every rational ``s``), 3, 4 and 6 (the odd integers
    ``s`` from 3 to ``_REFLECTION_LIMIT``, and ``zeta(2, 1/4)``) the
    value is written with ``zeta(s)``, ``pi`` and ``Catalan``
    (:func:`_zeta_at_rational`; docs/conventions.md, "Closed forms of
    the zeta functions at special points")."""

    function_name = 'zeta'
    generic_nseries = True
    nargs = frozenset({1, 2})
    call_nargs = frozenset({1, 2})

    @classmethod
    def eval(cls, *args: Expr) -> Optional[Expr]:
        s = args[0]
        given: Optional[Expr] = args[1] if len(args) > 1 else None
        if given is not None and given == ONE:
            return zeta(s)
        if isinstance(s, NaN) or isinstance(given, NaN):
            return nan
        if s == ONE:
            return zoo
        if isinstance(s, Infinity):
            # the first term a**(-s) (SymPy has 1 for every a)
            return ONE if given is None else _power_at_infinity(given)
        if isinstance(given, Infinity) and sub(_real_part(s), ONE).is_positive is True:
            # a**(1 - s)/(s - 1) next to oo (DLMF 25.11.43): SymPy's value is 0 for every s
            return ZERO
        if isinstance(given, Infinity) and sub(s, ONE).is_negative is True:
            return mul(Integer(-1), given)
        a: Expr = ONE if given is None else given
        n = _int(s)
        if n is not None and n <= 0:
            if 1 - n > EXACT_BERNOULLI_LIMIT:
                return None
            return div(bernoulli_polynomial(1 - n, a), sub(s, ONE))
        if a == ONE:
            if n is None and s.is_even is True and s.is_negative is True:
                # a trivial zero given by its properties (-4*j with a positive integer j): the expansions
                # took zeta(-4*j) for the leading term of zeta(-4*j, 1 + x)
                return ZERO
            if n is not None and n % 2 == 0 and n <= EXACT_BERNOULLI_LIMIT:
                coefficient = -Fraction(bernoulli_number(n)) / (2*integer_factorial(n))
                return mul(number_from_fraction(coefficient), pow(mul(Integer(2), pi, I), s))
            return None
        k = _int(a)
        if n is not None and k is not None and 0 < k <= EXACT_TERMS_LIMIT:
            return sub(zeta(s), number_from_fraction(harmonic_number(k - 1, n)))
        if k is not None and k <= 0 and _real_part(s).is_negative is not True \
                and (s.is_integer is False or s.is_nonpositive is False):
            # (not for re(s) < 0, where the series has no infinite term: SymPy has nan for
            # zeta(-1/2, -1) = zeta(-1/2) + I)
            return nan
        if isinstance(a, Rational) and isinstance(s, Rational):
            # (not SymPy's, which keeps them: zeta(3, 1/2) is 7*zeta(3), zeta(2, 1/4) is pi**2 + 8*Catalan)
            return _zeta_at_rational(s, a)
        return None

    def fdiff(self, argindex: int) -> Expr:
        if argindex == 2:
            s, a = self.args
            return mul(Integer(-1), s, zeta(add(s, ONE), a))
        return DefinedFunction.fdiff(self, argindex)

    def _pole_distance(self, x: Symbol, cdir: Expr) -> Optional[Expr]:
        """``s - 1`` when ``s`` depends on ``x`` and tends to the pole 1
        at ``x = 0`` while ``a`` is a positive constant."""
        s = self._args[0]
        a: Expr = self._args[1] if len(self._args) > 1 else ONE
        if x in a.free_symbols or a.is_positive is not True:
            return None
        if not _argument_at_one(ZERO, a, s, x, cdir):
            return None
        return sub(s, ONE)

    def _without_singular_terms(self, x: Symbol, cdir: Expr) -> Optional[Expr]:
        """``zeta(s, a)`` written ``sum((a + k)**(-s), k = 0 ... n) +
        zeta(s, a + n + 1)`` when ``a`` depends on ``x`` and tends to a
        non-positive integer ``-n`` at ``x = 0`` while ``s`` does not
        depend on it (DLMF 25.11.3): the term ``(a + n)**(-s)`` is
        singular there for ``re(s) > 0``, the rest is regular. ``None``
        otherwise."""
        from sympy_extras.core.coreerrors import PoleError
        from sympy_extras.core.limits import limit
        if len(self._args) < 2:
            return None
        s, a = self._args[0], self._args[1]
        if x in s.free_symbols or x not in a.free_symbols:
            return None
        at = a.subs(x, ZERO)
        if isinstance(at, NaN):
            try:
                at = limit(a, x, ZERO, '-' if cdir.is_negative is True else '+')
            except (NotImplementedError, ValueError, PoleError):
                return None
        n = _int(at)
        if n is None or n > 0 or n < -64:
            return None
        if sub(s, ONE).is_zero is not False:
            # zeta(1, a) is infinite whatever a: the cases are made from the sign (as for x**s at 0)
            from sympy_extras.core.coreerrors import UnknownSignError
            raise UnknownSignError('Not sure of sign of %s' % (sub(s, ONE),))
        terms: list[Expr] = [pow(add(a, Integer(k)), mul(Integer(-1), s)) for k in range(-n + 1)]
        return add(*terms, Zeta(s, add(a, Integer(1 - n))))

    def _eval_as_leading_term(self, x: Symbol, logx: Optional[Expr], cdir: Expr) -> Expr:
        """SymPy's rule, but at the pole ``s = 1``: the leading term of
        ``1/(s - 1)`` (the limit of ``zeta(x)`` at 1 was ``zoo`` from
        either side, and that of ``(x - 1)*zeta(x)`` was not found), and
        where ``a`` tends to a non-positive integer: the terms ``(a +
        k)**(-s)`` apart (the limit of ``zeta(2, x)`` at 0 stayed
        unevaluated)."""
        distance = self._pole_distance(x, cdir)
        if distance is not None:
            return pow(distance, Integer(-1)).as_leading_term(x, logx=logx, cdir=cdir)
        shifted = self._without_singular_terms(x, cdir)
        if shifted is not None:
            return shifted.as_leading_term(x, logx=logx, cdir=cdir)
        expanded = self._at_infinity(x, 0, cdir)
        if expanded is not None:
            return expanded[0].as_leading_term(x, logx=logx, cdir=cdir)
        hurwitz = self._symbolic_order_at_infinity(x, cdir)
        if hurwitz is not None:
            return hurwitz.as_leading_term(x, logx=logx, cdir=cdir)
        vanishing = self._first_term_at_a_zero(x)
        if vanishing is not None:
            return vanishing.as_leading_term(x, logx=logx, cdir=cdir)
        return DefinedFunction._eval_as_leading_term(self, x, logx, cdir)

    def _at_infinity(self, x: Symbol, n: int, cdir: Expr) -> Optional[tuple[Expr, Expr]]:
        """The terms ``a**(1 - s)/(s - 1) + a**(-s)/2 + sum(B(2*k)*rf(s,
        2*k - 1)*a**(1 - s - 2*k)/(2*k)!)`` (DLMF 25.11.43) up to
        ``x**n`` and the next one when ``a`` goes to ``oo`` as ``x`` goes
        to 0, for a real number ``s`` (the function was a constant there:
        ``zeta(1/2, x)`` went to 0 at ``oo``, not to ``-oo``)."""
        from sympy_extras.core.coreerrors import PoleError
        if len(self._args) < 2:
            return None
        s, a = self._args[0], self._args[1]
        if not isinstance(s, Rational) or s == ONE or x not in a.free_symbols:
            return None
        try:
            c, exponent = a.leadterm(x, cdir=cdir)
        except (ValueError, NotImplementedError, PoleError):
            return None
        side = pow(Integer(-1) if cdir.is_negative is True else ONE, exponent)
        if not isinstance(exponent, Rational) or exponent.p >= 0 or mul(c, side).is_positive is not True:
            return None
        terms: list[Expr] = [div(pow(a, sub(ONE, s)), sub(s, ONE)), div(pow(a, mul(Integer(-1), s)), Integer(2))]
        rising: Expr = s
        k = 1
        while True:
            term = div(mul(number_from_fraction(bernoulli_number(2*k)), rising, pow(a, sub(Integer(1 - 2*k), s))),
                       Integer(integer_factorial(2*k)))
            if sub(mul(exponent, sub(Integer(1 - 2*k), s)), Integer(n)).is_nonnegative is True:
                return add(*terms), term
            terms.append(term)
            rising = mul(rising, add(s, Integer(2*k - 1)), add(s, Integer(2*k)))
            k += 1

    def _symbolic_order_at_infinity(self, x: Symbol, cdir: Expr) -> Optional[Expr]:
        """``a**(1 - s)/(s - 1)``, the first term of DLMF 25.11.43, where
        ``a`` goes to an infinity off the negative axis and ``s`` (not 1)
        is not a rational number (``_at_infinity`` takes those); ``None``
        otherwise (task AS1)."""
        from sympy_extras.core.coreerrors import PoleError
        from sympy_extras.core.limits import limit
        from sympy_extras.functions._asymptotic_rules import ray
        if len(self._args) < 2:
            return None
        s, a = self._args[0], self._args[1]
        if isinstance(s, Rational) or x in s.free_symbols or x not in a.free_symbols or sub(s, ONE).is_zero is True:
            return None
        try:
            point = limit(a, x, ZERO, '-' if cdir.is_negative is True else '+')
        except (NotImplementedError, PoleError, ValueError):
            return None
        r = ray(point)
        if r is None or r.compare(ONE) != -1:
            return None
        return div(pow(a, sub(ONE, s)), sub(s, ONE))

    def _first_term_at_a_zero(self, x: Symbol) -> Optional[Expr]:
        """The first term of Taylor's series in ``a`` which is not zero,
        ``(-1)**k*rf(s, k)*zeta(s + k, a0)*(a - a0)**k/k!``, when ``a``
        tends to ``a0`` at ``x = 0`` and the value ``zeta(s, a0)`` is
        known to vanish (``zeta(-4*j, 1 + x)`` with a positive integer
        ``j``: the value was taken for the leading term, and the limit of
        ``x**(-4*j)*zeta(-4*j, 1 + x)`` at 0 was 0). ``None`` otherwise."""
        if len(self._args) < 2:
            return None
        s, a = self._args[0], self._args[1]
        if x in s.free_symbols or x not in a.free_symbols:
            return None
        at = a.subs(x, ZERO)
        if at.is_finite is not True or zeta(s, at).is_zero is not True:
            return None
        factor: Expr = ONE
        for k in range(1, 9):
            factor = div(mul(Integer(-1), factor, add(s, Integer(k - 1))), Integer(k))
            value = mul(factor, zeta(add(s, Integer(k)), at))
            if value.is_zero is False:
                return mul(value, pow(sub(a, at), Integer(k)))
            if value.is_zero is not True:
                break
        raise NotImplementedError('the first term of zeta at a zero is not known')

    def _eval_nseries(self, x: Symbol, n: int, logx: Optional[Expr], cdir: Expr) -> Expr:
        """The generic expansion, but at the pole ``s = 1``: the Laurent
        series ``1/(s - 1) + sum((-1)**k*stieltjes(k, a)*(s - 1)**k/k!)``
        (DLMF 25.2.4, 25.11; ``stieltjes(0, a) = -digamma(a)``)."""
        from sympy_extras.core.coreerrors import PoleError
        from sympy_extras.core.order import order
        from sympy_extras.functions.special.gamma_functions import digamma
        distance = self._pole_distance(x, cdir)
        if distance is None:
            shifted = self._without_singular_terms(x, cdir)
            if shifted is not None:
                return shifted._eval_nseries(x, n, logx, cdir)
            expanded = self._at_infinity(x, n, cdir)
            if expanded is not None:
                return add(expanded[0]._eval_nseries(x, n, logx, cdir), order(pow(x, Integer(n)), x))
            return DefinedFunction._eval_nseries(self, x, n, logx, cdir)
        a: Expr = self._args[1] if len(self._args) > 1 else ONE
        try:
            _, exponent = distance.leadterm(x, logx=logx, cdir=cdir)
        except (ValueError, NotImplementedError, PoleError):
            raise NotImplementedError('no series at the pole for this argument')
        if not isinstance(exponent, Rational) or exponent <= 0:
            raise NotImplementedError('no series at the pole for this argument')
        terms = -((-max(n, 1)*exponent.q)//exponent.p) + 1
        parts: list[Expr] = [pow(distance, Integer(-1))]
        for k in range(terms):
            constant = stieltjes(Integer(k)) if a == ONE else stieltjes(Integer(k), a)
            if k == 0 and a != ONE:
                constant = mul(Integer(-1), digamma(a))
            parts.append(div(mul(Integer((-1)**k), constant, pow(distance, Integer(k))), Integer(integer_factorial(k))))
        return add(add(*parts)._eval_nseries(x, n, logx, cdir), order(pow(x, Integer(n)), x))

    def _eval_aseries(self, n: int, args0: Sequence[Expr], x: Symbol, logx: Optional[Expr]) -> Expr:
        """DLMF 25.11.43 as ``a`` goes to an infinity off the negative axis
        with ``s`` not 1 (not SymPy's, which has none; a rational ``s`` and
        the positive direction are expanded by :meth:`_eval_nseries` first;
        :func:`~sympy_extras.functions._asymptotic_rules.hurwitz_at_infinity`),
        the Dirichlet series of ``zeta(s)`` as ``s`` goes to ``+oo``
        (:func:`~sympy_extras.functions._asymptotic_rules.riemann_at_infinity`)."""
        from sympy_extras.functions._asymptotic_rules import hurwitz_at_infinity, riemann_at_infinity
        found: Optional[Expr] = None
        if len(self._args) == 2 and x in self._args[1].free_symbols:
            found = hurwitz_at_infinity(self._args[0], self._args[1], args0[1], n, x, logx)
        elif len(self._args) == 1 or self._args[1] == ONE:
            # (and the Dirichlet series as s goes to +oo)
            found = riemann_at_infinity(self._args[0], args0[0], n, x)
        return DefinedFunction._eval_aseries(self, n, args0, x, logx) if found is None else found

    def numeric(self, values: Sequence[mpmath.mpc]) -> Optional[mpmath.mpc]:
        s = values[0]
        a = values[1] if len(values) > 1 else mpmath.mpc(1)
        if s == 1 or _infinite_at(s, a):
            return None
        try:
            if mpmath.im(a) != 0:
                # (mpmath's Euler-Maclaurin sum at a complex a of a large modulus is wrong from the 7th
                # digit at zeta(20, 20*I), sympy/sympy#32168 EC14: confirmed at twice the precision)
                return confirmed(lambda: _mp_hurwitz(s, a))
            return _mp_hurwitz(s, a)
        except (ValueError, ZeroDivisionError):
            return None

    def _eval_facts(self) -> dict[str, bool]:
        facts: dict[str, bool] = {'commutative': True}
        pole = sub(self.args[0], ONE).is_zero
        s = self.args[0]
        a: Expr = self.args[1] if len(self.args) > 1 else ONE
        if pole:
            facts['finite'] = False
        elif pole is False and s.is_infinite is not True and (
                a.is_positive is True or a.is_integer is False or _real_part(s).is_nonpositive is True):
            # (not SymPy's, which looks at s = 1 only: zeta(2, a) is infinite at a = 0, -1, ..., and
            # zeta(-oo) has no value)
            facts['finite'] = True
        # a sum of positive terms for s > 1 and a > 0 (not in SymPy: the sign of zeta(q + 1)*oo was asked for)
        if sub(self.args[0], ONE).is_positive is True and (len(self.args) == 1 or self.args[1].is_positive is True):
            facts['positive'] = True
        elif len(self.args) == 1 and _residue_modulo_four(self.args[0]) in (1, 3) \
                and self.args[0].is_negative is True:
            # at a negative odd integer 1 - 2*m the value is -B(2*m)/(2*m), of the sign (-1)**m: positive at
            # the integers which are 1 modulo 4 (zeta(-3) = 1/120), negative at the others (zeta(-1) = -1/12)
            facts['real'] = True
            facts['positive' if _residue_modulo_four(self.args[0]) == 1 else 'negative'] = True
        elif len(self.args) == 1 and self.args[0].is_odd is True and self.args[0].is_negative is True:
            # -B(2*m)/(2*m) at 1 - 2*m, and no Bernoulli number of an even index vanishes
            facts.update(real=True, zero=False)
        elif len(self.args) == 1:
            # the Riemann zeta of an argument known to lie between two consecutive zeros or poles of the real
            # line (a BoundedDummy): negative on (-2, 1), and of alternating sign between the trivial zeros
            # -2, -4, ..., positive on (-4, -2) (the functional equation, DLMF 25.4.1: the sign of
            # sin(pi*s/2) for s < 0)
            interval = open_interval(self.args[0])
            if interval is not None and interval[1] <= 1:
                low, high = interval
                if low >= -2:
                    facts.update(real=True, negative=True)
                elif high <= -2:
                    k = (-high).__floor__()//2
                    if low >= -2*k - 2:
                        facts['real'] = True
                        facts['positive' if k % 2 == 1 else 'negative'] = True
        return facts


#: the largest order of the closed forms by the derivatives of ``cot``
#: (:func:`_reflection_difference`: ``zeta(n, 1/3)``, ``polylog(n, I)``)
_REFLECTION_LIMIT = 200

#: ``cot(pi*r)`` at the fractions ``r`` of the denominators 3, 4, 6 of
#: ``(0, 1)``: a rational factor and the radicand of its square root
_COTANGENTS: dict[tuple[int, int], tuple[Fraction, int]] = {
    (1, 3): (Fraction(1, 3), 3), (2, 3): (Fraction(-1, 3), 3), (1, 4): (Fraction(1), 1), (3, 4): (Fraction(-1), 1),
    (1, 6): (Fraction(1), 3), (5, 6): (Fraction(-1), 3)}


@lru_cache(maxsize=None)
def _cot_derivative(k: int) -> tuple[int, ...]:
    """The coefficients, lowest degree first, of the polynomial ``P_k``
    with ``(d/da)**k cot(pi*a) = pi**k*P_k(cot(pi*a))``: ``P_0 = c``,
    ``P_(k + 1) = -(1 + c**2)*P_k'(c)``."""
    poly = [0, 1]
    for _ in range(k):
        derivative = [i*poly[i] for i in range(1, len(poly))]
        new = [0]*(len(derivative) + 2)
        for i, c in enumerate(derivative):
            new[i] -= c
            new[i + 2] -= c
        poly = new
    return tuple(poly)


def _reflection_difference(n: int, p: int, q: int) -> Expr:
    """``zeta(n, r) - zeta(n, 1 - r)`` for an odd ``n >= 3`` and ``r = p/q``
    of the denominators 3, 4, 6: ``pi/(n - 1)!*(d/da)**(n - 1) cot(pi*a)``
    at ``a = r`` (the reflection formula of the polygamma functions, DLMF
    5.15.6 with ``zeta(n, a) = (-1)**n*polygamma(n - 1, a)/(n - 1)!``,
    25.11.12)."""
    factor, radicand = _COTANGENTS[(p, q)]
    square = factor*factor*radicand
    coefficients = _cot_derivative(n - 1)
    # (an odd polynomial: c times a polynomial in c**2)
    inner = sum((Fraction(coefficients[i])*square**(i//2) for i in range(1, len(coefficients), 2)), Fraction(0))
    rational = factor*inner/integer_factorial(n - 1)
    return mul(number_from_fraction(rational), sqrt(Integer(radicand)), pow(pi, Integer(n)))


def _zeta_at_rational(s: Rational, a: Rational) -> Optional[Expr]:
    """``zeta(s, a)`` at a rational ``a`` of the denominator 2 (every
    rational ``s``: ``zeta(s, 1/2) = (2**s - 1)*zeta(s)``), or 3, 4, 6
    (an odd integer ``s >= 3``, and ``s = 2`` for the denominator 4:
    ``zeta(2, 1/4) = pi**2 + 8*Catalan``), shifted by an integer of at
    most 100 (the terms ``(a + k)**(-s)`` with principal powers); ``None``
    elsewhere (the other values have no closed form in the constants of
    the core).

    For the denominators 3, 4, 6, ``r`` and ``1 - r`` are the fractions
    prime to it, whose sum is ``zeta(s)*q**s*prod(1 - p**(-s), p | q)``
    (the multiplication theorem, DLMF 25.11.15) and whose difference is
    :func:`_reflection_difference` (odd ``s``) or ``16*Catalan``
    (``s = 2``, ``q = 4``: Dirichlet's beta at 2, DLMF 25.11.35)."""
    q = a.q
    if q not in (2, 3, 4, 6) or s == ONE:
        return None
    shift = a.p//q
    if abs(shift) > 100:
        return None
    r = Rational(a.p - shift*q, q)
    n = _int(s)
    base: Expr
    if q == 2:
        base = mul(sub(pow(Integer(2), s), ONE), zeta(s))
    elif n is not None and 3 <= n <= _REFLECTION_LIMIT and n % 2 == 1:
        total = q**n - 1 if q == 3 else 4**n - 2**n if q == 4 else 6**n - 3**n - 2**n + 1
        base = div(add(mul(Integer(total), zeta(s)), _reflection_difference(n, r.p, q)), Integer(2))
    elif n == 2 and q == 4:
        base = add(pow(pi, Integer(2)), mul(Integer(8 if r.p == 1 else -8), Catalan))
    else:
        return None
    if shift >= 0:
        terms = [mul(Integer(-1), pow(add(r, Integer(k)), mul(Integer(-1), s))) for k in range(shift)]
    else:
        terms = [pow(sub(r, Integer(k)), mul(Integer(-1), s)) for k in range(1, -shift + 1)]
    return add(base, *terms)


def _power_at_infinity(a: Expr) -> Optional[Expr]:
    """The limit of ``a**(-s)`` as ``s`` goes to ``oo``, for ``a`` known to
    be above 1 or between 0 and 1."""
    if isinstance(a, NaN):
        return a
    if sub(a, ONE).is_positive is True:
        return ZERO
    if a.is_positive is True and sub(ONE, a).is_positive is True:
        return Infinity()
    return None


def _infinite_term(s: Expr, a: Expr) -> bool:
    """Whether the term ``(a + k)**(-s)`` of a series is infinite: ``a`` an
    integer ``<= 0`` and ``re(s) > 0``."""
    n = _int(a)
    return n is not None and n <= 0 and _real_part(s).is_positive is True


def _terms_at_a_pole(a: Expr, x: Symbol) -> Optional[int]:
    """The number of the terms up to the one which is singular when ``a``
    tends to an integer ``<= 0`` at ``x = 0``; ``None`` elsewhere."""
    n = _int(a.subs(x, ZERO)) if a.has(x) else None
    return 1 - n if n is not None and -64 <= n <= 0 else None


def _shifted_sum(z: Expr, s: Expr, a: Expr, m: int, rest: Expr) -> Expr:
    """``sum(z**k*(a + k)**(-s), k < m) + z**m*rest``."""
    terms = [mul(pow(z, Integer(k)), pow(add(a, Integer(k)), mul(Integer(-1), s))) for k in range(m)]
    return add(*terms, mul(pow(z, Integer(m)), rest))


# PORTED FROM SYMPY: sympy/functions/special/zeta_functions.py:dirichlet_eta
class DirichletEta(DefinedFunction):
    """The Dirichlet eta ``dirichlet_eta(s)`` (and ``dirichlet_eta(s, a)``),
    unevaluated (``dirichlet_eta`` evaluates)."""

    function_name = 'dirichlet_eta'
    generic_nseries = True
    nargs = frozenset({1, 2})
    call_nargs = frozenset({1, 2})

    @classmethod
    def eval(cls, *args: Expr) -> Optional[Expr]:
        s = args[0]
        a: Optional[Expr] = args[1] if len(args) > 1 else None
        if a is not None and a == ONE:
            return dirichlet_eta(s)
        if a is None:
            if s == ONE:
                return log(Integer(2))
            if isinstance(s, Float):
                # (a float: evaluated numerically by mpmath's altzeta, not as (1 - 2**(1 - s))*zeta(s) in the
                # arithmetic of floats, which cancels next to s = 1: dirichlet_eta(1.0000001) was wrong from
                # the 9th digit, sympy/sympy#32168 EC10)
                return None
            z = zeta(s)
            if not _has_zeta(z):
                return mul(sub(ONE, pow(Integer(2), sub(ONE, s))), z)
            return None
        if isinstance(a, Infinity) and s.is_finite is not False and not isinstance(s, NaN):
            # a**(-s)/2 next to oo (the difference of the values of zeta was nan)
            if _real_part(s).is_positive is True:
                return ZERO
            return Rational(1, 2) if s.is_zero is True else a if s.is_negative is True else None
        if isinstance(s, Infinity):
            return _power_at_infinity(a)
        if _infinite_term(s, a):
            return zoo
        if s == ONE:
            from .gamma_functions import digamma
            return add(sub(log(Integer(2)), digamma(a)), digamma(div(add(a, ONE), Integer(2))))
        z1, z2 = zeta(s, a), zeta(s, div(add(a, ONE), Integer(2)))
        if not _has_zeta(z1) and not _has_zeta(z2):
            return sub(z1, mul(pow(Integer(2), sub(ONE, s)), z2))
        return None

    def _regular_form(self, x: Symbol) -> Optional[Expr]:
        if len(self.args) < 2:
            return None
        s, a = self.args
        m = _terms_at_a_pole(a, x)
        if m is None or s.has(x):
            return None
        return _shifted_sum(Integer(-1), s, a, m, dirichlet_eta(s, add(a, Integer(m))))

    def numeric(self, values: Sequence[mpmath.mpc]) -> Optional[mpmath.mpc]:
        s = values[0]
        if len(values) == 1:
            return mpmath.mpc(mpmath.altzeta(s))
        a = values[1]
        if _infinite_at(s, a):
            return None
        if s == 1:  # the poles cancel (mpmath has 0 for the difference)
            return mpmath.mpc(mpmath.log(2) - mpmath.digamma(a) + mpmath.digamma((a + 1)/2))
        try:
            parts = [mpmath.mpc(_mp_hurwitz(s, a)), mpmath.mpc(-2**(1 - s)*_mp_hurwitz(s, (a + 1)/2))]
        except (ValueError, ZeroDivisionError):
            return None
        # (next to s = 1 the two poles cancel: the bits lost recorded for evalf to raise the precision)
        from sympy_extras.core.evalf import record_cancellation
        total = mpmath.mpc(parts[0] + parts[1])
        record_cancellation(parts, total, int(mpmath.mp.prec))
        return total

    def _eval_facts(self) -> dict[str, bool]:
        return {'commutative': True}


@lru_cache(maxsize=None)
def _dilogarithm_table() -> dict[Expr, Expr]:
    """SymPy's ``_dilogtable``: ``polylog(2, z)`` at special points."""
    five = sqrt(Integer(5))
    half = Rational(1, 2)
    log2 = log(Integer(2))
    g = div(sub(five, ONE), Integer(2))
    G = div(add(five, ONE), Integer(2))
    catalan = Catalan
    return {
        half: sub(div(pow(pi, Integer(2)), Integer(12)), div(pow(log2, Integer(2)), Integer(2))),
        Integer(2): sub(div(pow(pi, Integer(2)), Integer(4)), mul(I, pi, log2)),
        mul(Integer(-1), g): add(div(pow(pi, Integer(2)), Integer(-15)), div(pow(log(g), Integer(2)), Integer(2))),
        mul(Integer(-1), G): sub(div(pow(pi, Integer(2)), Integer(-10)), pow(log(G), Integer(2))),
        div(sub(Integer(3), five), Integer(2)): sub(div(pow(pi, Integer(2)), Integer(15)), pow(log(g), Integer(2))),
        g: sub(div(pow(pi, Integer(2)), Integer(10)), pow(log(g), Integer(2))),
        I: sub(mul(I, catalan), div(pow(pi, Integer(2)), Integer(48))),
        mul(Integer(-1), I): sub(mul(Integer(-1), I, catalan), div(pow(pi, Integer(2)), Integer(48))),
        sub(ONE, I): add(div(pow(pi, Integer(2)), Integer(16)), mul(Integer(-1), I, catalan),
                         mul(Integer(-1), div(mul(pi, I), Integer(4)), log2)),
        add(ONE, I): add(div(pow(pi, Integer(2)), Integer(16)), mul(I, catalan), mul(div(mul(pi, I), Integer(4)), log2)),
        div(sub(ONE, I), Integer(2)): add(div(pow(log2, Integer(2)), Integer(-8)), div(mul(pi, I, log2), Integer(8)),
                                          div(mul(Integer(5), pow(pi, Integer(2))), Integer(96)), mul(Integer(-1), I,
                                                                                                         catalan)),
        # (not in SymPy's table: the conjugate of the last one, and the golden ratio G and G**2 on the cut, from
        # the inversion formula Li2(z) + Li2(1/z) = -pi**2/6 - log(-z)**2/2 (DLMF 25.12.4) with the values at
        # 1/G and 1/G**2, the principal log(-z) = log(z) + I*pi: the limit from below the cut, as at 2)
        div(add(ONE, I), Integer(2)): add(div(pow(log2, Integer(2)), Integer(-8)), div(mul(pi, I, log2), Integer(-8)),
                                          div(mul(Integer(5), pow(pi, Integer(2))), Integer(96)), mul(I, catalan)),
        G: add(div(mul(Integer(7), pow(pi, Integer(2))), Integer(30)), div(pow(log(G), Integer(2)), Integer(2)),
               mul(Integer(-1), I, pi, log(G))),
        div(add(Integer(3), five), Integer(2)): add(div(mul(Integer(4), pow(pi, Integer(2))), Integer(15)),
                                                    mul(Integer(-1), pow(log(G), Integer(2))),
                                                    mul(Integer(-2), I, pi, log(G))),
    }


@lru_cache(maxsize=None)
def _trilogarithm_table() -> dict[Expr, Expr]:
    """``polylog(3, z)`` at ``1/2`` (``7*zeta(3)/8 - pi**2*log(2)/12 +
    log(2)**3/6``) and at ``1/G**2 = (3 - sqrt(5))/2`` (``4*zeta(3)/5 +
    2*log(G)**3/3 - 2*pi**2*log(G)/15``), ``G`` the golden ratio: Landen's
    values (L. Lewin, *Polylogarithms and associated functions*, North
    Holland, 1981, section 6.4; not in SymPy)."""
    five = sqrt(Integer(5))
    log2 = log(Integer(2))
    logG = log(div(add(five, ONE), Integer(2)))
    return {
        Rational(1, 2): add(div(mul(Integer(7), zeta(Integer(3))), Integer(8)),
                            div(mul(pow(pi, Integer(2)), log2), Integer(-12)), div(pow(log2, Integer(3)), Integer(6))),
        div(sub(Integer(3), five), Integer(2)): add(div(mul(Integer(4), zeta(Integer(3))), Integer(5)),
                                                    div(mul(Integer(2), pow(logG, Integer(3))), Integer(3)),
                                                    div(mul(Integer(-2), pow(pi, Integer(2)), logG), Integer(15))),
    }


def _polylog_at_one(s: Expr, value: Expr) -> Optional[Expr]:
    """The value at ``z = 1`` of ``polylog(s, z)`` and ``lerchphi(z, s,
    a)``, whose series ``sum(z**k/(k + a)**s)`` converges at 1 for ``re(s)
    > 1`` only: ``value`` (``zeta(s)``, ``zeta(s, a)``) there, ``zoo``
    where the function is unbounded next to 1 (``re(s) < 1`` and ``s = 1``:
    it grows like ``gamma(1 - s)*(1 - z)**(s - 1)``, [Erdelyi]_ 1.11 (8)),
    ``nan`` on the line ``re(s) = 1`` but at 1 (bounded there, with no
    limit: ``(1 - z)**(I*t)`` turns around 0); for an order whose real part
    is not compared with 1, ``value`` when the order is symbolic (the
    analytic continuation in ``s``, SymPy's ``polylog(s, 1) = zeta(s)``,
    as Gauss's formula is the generic value of ``hyper((a, b), (c,), 1)``),
    ``None`` when it is a number (docs/conventions.md).

    SymPy's and mpmath's value is ``zeta(s)`` for every ``s``:
    ``polylog(0, 1)`` was ``-1/2`` (``polylog(0, z) = z/(1 - z)``) and
    ``polylog(1/2, 1)`` was ``zeta(1/2)``."""
    if isinstance(s, NaN):
        return nan
    if isinstance(s, Infinity):
        # (the terms 1/k**s for k > 1 vanish: polylog(oo, z) = z)
        return value
    excess = sub(_real_part(s), ONE)
    if excess.is_positive is True:
        return value
    if excess.is_negative is True or s == ONE or (s.is_extended_real is True and excess.is_nonpositive is True):
        return zoo
    if excess.is_zero is True and sub(s, ONE).is_zero is False:
        return nan
    if s.is_number or excess.is_nonpositive is True:
        return None
    return value


def _diverges_at_one(s: mpmath.mpc) -> bool:
    """Whether the series of ``polylog(s, 1)`` (and ``lerchphi(1, s,
    a)``) diverges: ``re(s) <= 1``; mpmath's value there is ``zeta(s)``,
    which is not the value of the function (:func:`_polylog_at_one`)."""
    return bool(mpmath.re(s) <= 1)


def _polylog_at_special_points(s: Expr, z: Expr) -> Optional[Expr]:
    """``polylog(s, z)`` at the numbers ``z`` where it has a closed form
    which SymPy does not give (SymPy keeps these nodes):

    - a negative integer ``s >= -200`` and a rational ``z``: the rational
      number ``sum(k**(-s)*z**k)`` (:func:`_polylog_of_negative_order`);
    - ``s = 3`` at ``1/2`` and ``(3 - sqrt(5))/2`` (:func:`_trilogarithm_table`);
    - an odd ``s >= 3`` at ``I`` and ``-I``: ``-2**(-s)*dirichlet_eta(s) +-
      I*beta(s)``, the even and the odd terms of the series, with
      Dirichlet's ``beta(s)`` a rational multiple of ``pi**s``
      (:func:`_beta_odd`; ``polylog(3, I) = -3*zeta(3)/32 + I*pi**3/32``).
    """
    n = _int(s)
    if n is None:
        return None
    if -200 <= n <= -2 and isinstance(z, Rational):
        return number_from_fraction(_polylog_of_negative_order(-n, Fraction(z.p, z.q)))
    if n == 3:
        value = _trilogarithm_table().get(z)
        if value is not None:
            return value
    if 3 <= n <= _REFLECTION_LIMIT and n % 2 == 1 and (z == I or z == mul(Integer(-1), I)):
        even = mul(Integer(-1), pow(Integer(2), Integer(-n)), dirichlet_eta(s))
        return add(even, mul(I if z == I else mul(Integer(-1), I), _beta_odd(n)))
    return None


def _beta_odd(n: int) -> Expr:
    """Dirichlet's beta at an odd ``n >= 3``, ``(zeta(n, 1/4) - zeta(n,
    3/4))/4**n`` (DLMF 25.11.35): a rational multiple of ``pi**n``."""
    return div(_reflection_difference(n, 1, 4), pow(Integer(4), Integer(n)))


def _polylog_of_negative_order(m: int, z: Fraction) -> Fraction:
    """``polylog(-m, z) = sum(k**m*z**k)``, the rational function
    ``N_m(z)/(1 - z)**(m + 1)`` with ``N_0 = z`` and ``N_(j + 1) =
    z*((1 - z)*N_j' + (j + 1)*N_j)`` (the operator ``z*d/dz``), at a
    rational ``z != 1``."""
    numerator = [0, 1]
    for j in range(m):
        derivative = [i*numerator[i] for i in range(1, len(numerator))] + [0]
        inner = [0]*(len(numerator) + 1)
        for i, c in enumerate(derivative):
            inner[i] += c
            inner[i + 1] -= c
        for i, c in enumerate(numerator):
            inner[i] += (j + 1)*c
        numerator = [0] + inner
    value = sum((Fraction(c)*z**i for i, c in enumerate(numerator) if c), Fraction(0))
    return value/(1 - z)**(m + 1)


def lerch_expansion_at_one(s: Expr, a: Expr, w: Expr, terms: int) -> Optional[Expr]:
    """The expansion of ``w**a*lerchphi(w, s, a)`` at ``w = 1`` in ``mu =
    log(w)``, with the powers ``mu**k`` for ``k < terms`` and the singular
    term whole ([Erdelyi]_ 1.11 (8), (9); for ``a = 1`` the function is
    ``polylog(s, w)``):

    - ``gamma(1 - s)*(-mu)**(s - 1) + sum(zeta(s - k, a)*mu**k/k!)`` when
      ``s`` is not a positive integer,
    - ``sum(zeta(m - k, a)*mu**k/k!, k != m - 1) + (digamma(m) -
      digamma(a) - log(-mu))*mu**(m - 1)/(m - 1)!`` when it is one, ``m``,

    for ``abs(mu) < 2*pi``, the principal branches being those of the
    function on its cut ``w > 1``. An order which is only known to
    exceed ``terms`` (``s = 2 + q`` with ``q > 0`` and ``terms = 2``)
    gives the powers alone, ``sum(zeta(s - k, a)*mu**k/k!)``: whether it
    is an integer or not, the singular term is ``o(mu**(terms - 1))``
    and none of the coefficients is at the pole of zeta. ``None`` when
    ``s`` is not known to be a positive integer, not one, or above
    ``terms``, or ``a`` is not known to be positive.

    The series ``sum(w**n/(n + a)**s)`` converges at ``w = 1`` only for
    ``re(s) > 1``: the singular term leads for ``re(s) < 1`` (and the
    logarithm at ``s = 1``), where the function is unbounded.

    References
    ==========

    .. [Erdelyi] A. Erdélyi et al., Higher Transcendental Functions, vol.
       1, McGraw-Hill, 1953, section 1.11.

    Examples
    ========

    >>> from sympy_extras.core import Symbol, Rational, Integer
    >>> from sympy_extras.functions.special.zeta_functions import lerch_expansion_at_one
    >>> w = Symbol('w')
    >>> lerch_expansion_at_one(Rational(1, 2), Integer(1), w, 1)
    zeta(1/2) + sqrt(pi)/sqrt(-log(w))
    >>> lerch_expansion_at_one(Integer(1), Integer(1), w, 1)
    -log(-log(w))
    """
    from sympy_extras.functions.special.gamma_functions import digamma, gamma
    if a.is_positive is not True:
        return None
    mu = log(w)
    m = _int(s)
    parts: list[Expr] = []
    if m is not None and m >= 1:
        for k in range(terms):
            if k != m - 1:
                parts.append(div(mul(_hurwitz(sub(s, Integer(k)), a), pow(mu, Integer(k))),
                                 Integer(integer_factorial(k))))
        bracket = sub(sub(digamma(s), digamma(a)), log(mul(Integer(-1), mu)))
        parts.append(div(mul(bracket, pow(mu, Integer(m - 1))), Integer(integer_factorial(m - 1))))
        return add(*parts)
    if not (s.is_integer is False or s.is_positive is False or sub(s, ONE).is_negative is True):
        if sub(s, Integer(terms)).is_positive is True:
            # an order above the number of terms, an integer or not: the singular term, mu**(s - 1) (times
            # log(-mu) at an integer), comes after every power which is kept, and the coefficients
            # zeta(s - k, a) of these have s - k > 1
            for k in range(terms):
                parts.append(div(mul(_hurwitz(sub(s, Integer(k)), a), pow(mu, Integer(k))),
                                 Integer(integer_factorial(k))))
            return add(*parts)
        return None
    parts.append(mul(gamma(sub(ONE, s)), pow(mul(Integer(-1), mu), sub(s, ONE))))
    for k in range(terms):
        parts.append(div(mul(_hurwitz(sub(s, Integer(k)), a), pow(mu, Integer(k))), Integer(integer_factorial(k))))
    return add(*parts)


def _hurwitz(s: Expr, a: Expr) -> Expr:
    return zeta(s) if a == ONE else zeta(s, a)


def _argument_at_one(s: Expr, a: Expr, w: Expr, x: Symbol, cdir: Expr) -> bool:
    """Whether ``w`` depends on ``x`` and tends to 1 at ``x = 0`` while
    ``s`` and ``a`` do not depend on it."""
    from sympy_extras.core.coreerrors import PoleError
    from sympy_extras.core.limits import limit
    if x in s.free_symbols or x in a.free_symbols or x not in w.free_symbols:
        return False
    at = w.subs(x, ZERO)
    if isinstance(at, NaN):
        try:
            at = limit(w, x, ZERO, '-' if cdir.is_negative is True else '+')
        except (NotImplementedError, ValueError, PoleError):
            return False
    return at == ONE


def _leading_term_at_one(s: Expr, a: Expr, w: Expr, x: Symbol, logx: Optional[Expr], cdir: Expr) -> Optional[Expr]:
    """The leading term of ``lerchphi(w, s, a)`` where ``w`` tends to 1:
    ``zeta(s, a)`` for ``re(s) > 1`` only, the singular term of
    :func:`lerch_expansion_at_one` for ``re(s) < 1`` and at ``s = 1``;
    ``None`` when ``w`` does not tend to 1. With the sign of ``re(s) - 1``
    unknown ``UnknownSignError`` is raised (the limits under assumptions
    make the cases from it)."""
    from sympy_extras.core.coreerrors import UnknownSignError
    from sympy_extras.functions.elementary.complexes import re
    from sympy_extras.functions.special.gamma_functions import gamma
    if not _argument_at_one(s, a, w, x, cdir):
        return None
    if a.is_positive is not True:
        raise NotImplementedError('no leading term at 1 for this parameter')
    excess = sub(re(s), ONE)
    if excess.is_positive is True:
        return _hurwitz(s, a)
    singular: Optional[Expr] = None
    if s == ONE:
        singular = mul(Integer(-1), log(sub(ONE, w))) if a == ONE else lerch_expansion_at_one(s, a, w, 1)
    elif excess.is_negative is True:
        singular = mul(gamma(sub(ONE, s)), pow(mul(Integer(-1), log(w)), sub(s, ONE)))
    elif excess.is_zero is True:
        raise NotImplementedError('no leading term at 1 on the line re(s) = 1')
    if singular is None:
        raise UnknownSignError('Not sure of sign of %s' % (excess,))
    return singular.as_leading_term(x, logx=logx, cdir=cdir)


def _nseries_at_one(s: Expr, a: Expr, w: Expr, x: Symbol, n: int, logx: Optional[Expr],
                    cdir: Expr) -> Optional[Expr]:
    """The expansion of ``w**a*lerchphi(w, s, a)`` in ``x`` to ``O(x**n)``
    where ``w`` tends to 1, from :func:`lerch_expansion_at_one` (not
    expanded yet: the caller multiplies it); ``None`` when ``w`` does not
    tend to 1."""
    from sympy_extras.core.coreerrors import PoleError, UnknownSignError
    from sympy_extras.functions.elementary.complexes import re
    if not _argument_at_one(s, a, w, x, cdir):
        return None
    try:
        _, exponent = sub(w, ONE).leadterm(x, logx=logx, cdir=cdir)
    except (ValueError, NotImplementedError, PoleError):
        raise NotImplementedError('no series at 1 for this argument')
    if not isinstance(exponent, Rational) or exponent <= 0:
        raise NotImplementedError('no series at 1 for this argument')
    terms = -((-max(n, 1)*exponent.q)//exponent.p) + 1
    if s == ONE and a == ONE:
        # the function is -log(1 - w): whole, so that it cancels where it is subtracted
        return mul(Integer(-1), log(sub(ONE, w)))
    expansion = lerch_expansion_at_one(s, a, w, terms)
    from sympy_extras.functions.elementary.exponential import Exp
    if expansion is not None and isinstance(w, Exp):
        # (task AS1: mu = log(exp(e)) is e itself as e tends to 0; expanded as the logarithm of the series of
        # the exponential, polylog(2, exp(I*x)).series(x, 0, 3) took minutes)
        expansion = expansion.subs(log(w), w._args[0])
    if expansion is None:
        excess = sub(re(s), ONE)
        if a.is_positive is True and excess.is_positive is None and excess.is_negative is None \
                and excess.is_zero is None:
            # (Gruntz's algorithm asks for the series where the leading term was refused)
            raise UnknownSignError('Not sure of sign of %s' % (excess,))
        if a.is_positive is True and excess.is_positive is True and s.is_real is True:
            # an order above 1 which may be an integer: the powers before the singular term are known
            # once the order is compared with their number (the cases s > j, s = j, s < j of the limits
            # under assumptions; between two integers the order is no integer)
            for j in range(2, terms + 1):
                above = sub(s, Integer(j))
                if above.is_positive is True:
                    continue
                if above.is_negative is None and above.is_zero is None:
                    raise UnknownSignError('Not sure of sign of %s' % (above,))
                break
        raise NotImplementedError('no series at 1 for these parameters')
    return expansion



# PORTED FROM SYMPY: sympy/functions/special/zeta_functions.py:polylog
class PolyLog(DefinedFunction):
    """The polylogarithm ``polylog(s, z)``, unevaluated (``polylog``
    evaluates).

    At ``z = 1`` the value is ``zeta(s)`` where the series converges
    (``re(s) > 1``) and for a symbolic ``s``; for a number ``s`` with
    ``re(s) < 1`` (or ``s = 1``) it is ``zoo``, with ``re(s) = 1`` (and
    ``s != 1``) ``nan``: the function is unbounded, or bounded with no
    limit, next to 1, and SymPy's ``zeta(s)`` (``polylog(0, 1) =
    -1/2``) was the value of another function. Not SymPy's either: the
    rational values of ``polylog(-m, q)``, Landen's ``polylog(3, 1/2)``,
    ``polylog(2*k + 1, I)`` with Dirichlet's beta (docs/conventions.md,
    "Series at 1 where they diverge" and "Closed forms of the zeta
    functions at special points")."""

    function_name = 'polylog'
    nargs = frozenset({2})
    call_nargs = frozenset({2})

    def _eval_as_leading_term(self, x: Symbol, logx: Optional[Expr], cdir: Expr) -> Expr:
        """SymPy's rule of functions, but where the argument is infinite:
        the function is not bounded there (``polylog(s, -t)`` grows like
        ``-log(t)**s/gamma(s + 1)``) and was its own leading term, as if
        it were; the limit of ``polylog(2, -x)/log(x)**2`` at infinity was
        0 (SymPy 1.14 answers the same) and is ``-1/2``."""
        from sympy_extras.core.limits import limit
        z = self._args[1]
        if x in z.free_symbols:
            at = limit(z, x, Integer(0), '-' if cdir.is_negative is True else '+')
            if at.is_finite is not True:
                # (for a positive integer order, the polynomial in log(-z) of the inversion formula; task AS1)
                from sympy_extras.functions._asymptotic_rules import polylog_at_infinity
                s0 = self._args[0]
                expansion = None if s0.has(x) else polylog_at_infinity(s0, z, at, 1, x, logx)
                if expansion is not None:
                    return expansion.removeO().as_leading_term(x, logx=logx, cdir=cdir)
                raise NotImplementedError('polylog has no leading term where its argument is infinite')
        # not SymPy's: at the argument 1 the function is zeta(s) for re(s) > 1 only (polylog(1/2, x) had the
        # limit zeta(1/2) = -1.46 at 1 from below, where it grows like sqrt(pi)/sqrt(1 - x))
        s = self._args[0]
        if isinstance(s, Expr) and isinstance(z, Expr):
            leading = _leading_term_at_one(s, ONE, z, x, logx, cdir)
            if leading is not None:
                return leading
        return DefinedFunction._eval_as_leading_term(self, x, logx, cdir)

    def _eval_nseries(self, x: Symbol, n: int, logx: Optional[Expr], cdir: Expr) -> Expr:
        """SymPy's expansion, but where the argument tends to 1: the one
        of :func:`lerch_expansion_at_one` there (the expansion by the
        derivatives took ``zeta(s)`` for the value and ``zeta(s - 1)`` for
        the derivative, whatever ``s``)."""
        from sympy_extras.core.order import order
        s, z = self._args
        if isinstance(s, Expr) and isinstance(z, Expr):
            expansion = _nseries_at_one(s, ONE, z, x, n, logx, cdir)
            if expansion is not None:
                return add(expansion._eval_nseries(x, n, logx, cdir), order(pow(x, Integer(n)), x))
        return DefinedFunction._eval_nseries(self, x, n, logx, cdir)

    @classmethod
    def eval(cls, *args: Expr) -> Optional[Expr]:
        s, z = args
        if isinstance(z, NegativeInfinity) and s.is_positive is True:
            # not SymPy's, which keeps polylog(s, -oo), a node which counts as a finite number in the limit
            # of a product: polylog(s, -t) ~ -log(t)**s/gamma(s + 1)
            return NegativeInfinity()
        if z.is_number:
            if z == ONE:
                return _polylog_at_one(s, zeta(s))
            if z == Integer(-1):
                return mul(Integer(-1), dirichlet_eta(s))
            if z.is_zero:
                return ZERO
            if s == Integer(2):
                value = _dilogarithm_table().get(z)
                if value is not None:
                    return value
            special = _polylog_at_special_points(s, z)
            if special is not None:
                return special
        if z.is_zero:
            return ZERO
        one = z.equals(ONE)
        if one:
            return _polylog_at_one(s, zeta(s))
        if one is False:
            if s.is_zero:
                return div(z, sub(ONE, z))
            if s == Integer(-1):
                return div(z, pow(sub(ONE, z), Integer(2)))
        # polylog is branched, but not over the unit disk
        from sympy_extras.functions.elementary.complexes import PolarLift, abs_, unpolarify
        from sympy_extras.functions.elementary.exponential import ExpPolar
        from sympy_extras.core.logic import true
        if z.has(ExpPolar, PolarLift) and (one or (abs_(z) <= ONE) is true):
            return polylog(s, unpolarify(z))
        return None

    def fdiff(self, argindex: int) -> Expr:
        s, z = self.args
        if argindex == 2:
            return div(polylog(sub(s, ONE), z), z)
        return DefinedFunction.fdiff(self, argindex)

    def _eval_aseries(self, n: int, args0: Sequence[Expr], x: Symbol, logx: Optional[Expr]) -> Expr:
        """The inversion formula for a positive integer order as the
        argument goes to an infinity (not SymPy's, which has none;
        :func:`~sympy_extras.functions._asymptotic_rules.polylog_at_infinity`)."""
        from sympy_extras.functions._asymptotic_rules import polylog_at_infinity
        s, z = self._args
        found = None if s.has(x) else polylog_at_infinity(s, z, args0[1], n, x, logx)
        return DefinedFunction._eval_aseries(self, n, args0, x, logx) if found is None else found

    def numeric(self, values: Sequence[mpmath.mpc]) -> Optional[mpmath.mpc]:
        s, z = values
        if z == 1 and _diverges_at_one(s):
            return None
        if s == 1:
            # -log(1 - z) by log1p: mpmath's polylog(1, z) takes the logarithm of the rounded 1 - z
            # (polylog(1, 10**-20) was 9.99999322e-21, sympy/sympy#32168 EC15)
            return mpmath.mpc(-mpmath.log1p(-z))
        try:
            return mpmath.mpc(mpmath.polylog(s, z))
        except (ValueError, ZeroDivisionError, NotImplementedError):
            return None

    def _eval_facts(self) -> dict[str, bool]:
        facts: dict[str, bool] = {'commutative': True}
        if facts_of(self.args[1]).get('zero'):
            facts['zero'] = True
        return facts


def zeta(s: ExprLike, a: Optional[ExprLike] = None) -> Expr:
    """``zeta(s)`` or the Hurwitz ``zeta(s, a)``, evaluated."""
    if a is None:
        return Zeta.apply(to_expr(s))
    return Zeta.apply(to_expr(s), to_expr(a))


def dirichlet_eta(s: ExprLike, a: Optional[ExprLike] = None) -> Expr:
    """``dirichlet_eta(s)`` or ``dirichlet_eta(s, a)``, evaluated."""
    if a is None:
        return DirichletEta.apply(to_expr(s))
    return DirichletEta.apply(to_expr(s), to_expr(a))


def polylog(s: ExprLike, z: ExprLike) -> Expr:
    """``polylog(s, z)``, evaluated."""
    return PolyLog.apply(to_expr(s), to_expr(z))





def _lerchphi_value(z: mpmath.mpc, s: mpmath.mpc, a: mpmath.mpc) -> mpmath.mpc:
    """``lerchphi(z, s, a)``: mpmath's for a real ``a``. For a complex one
    the same formula, of Abel and Plana, with the incomplete gamma function
    on the right sheet: ``int_0^oo z**t/(a + t)**s dt`` is ``z**(-a)*
    (-L)**(s - 1)*uppergamma(1 - s, -a*L)`` with ``L = log(z)``, where the
    argument of ``-a*L`` is ``arg(a) + arg(-L)``, also out of ``(-pi, pi]``
    (mpmath 1.3.0 takes the principal one: ``lerchphi(-3, -41/4, -4*I)`` was
    ``1938261.04 + 683399.42*I``, the value is ``489824.11 + 599987.82*I``)."""
    if mpmath.im(a) == 0 or z == 0 or z == 1:
        return mpmath.mpc(mpmath.lerchphi(z, s, a))
    steps = max(0, int(mpmath.ceil(1 - mpmath.re(a))))
    growth = steps*max(0, int(mpmath.mag(z)))
    with working_precision(mpmath.mp.prec + 40 + growth):
        before, weight = mpmath.mpc(0), mpmath.mpc(1)
        for k in range(steps):
            before += weight*mpmath.power(a + k, -s)
            weight *= z
        shift = a + steps
        logarithm = mpmath.log(z)
        turn = mpmath.arg(shift) + mpmath.arg(-logarithm)
        sheet = -1 if turn <= -mpmath.pi else 1 if turn > mpmath.pi else 0
        order = 1 - s
        incomplete = mpmath.gammainc(order, -shift*logarithm)
        if sheet and mpmath.isint(order) and mpmath.re(order) <= 0:
            index = -int(mpmath.re(order))
            incomplete -= 2j*mpmath.pi*sheet*(-1)**index/mpmath.factorial(index)
        elif sheet:
            around = mpmath.exp(2j*mpmath.pi*sheet*order)
            incomplete = around*incomplete + (1 - around)*mpmath.gamma(order)
        value = mpmath.power(shift, -s)/2 + incomplete*mpmath.power(-logarithm, s - 1)*mpmath.exp(-shift*logarithm)

        def swing(t: mpmath.mpf) -> mpmath.mpc:
            angle = s*mpmath.atan(t/shift) - t*logarithm
            return mpmath.sin(angle)/(mpmath.power(shift**2 + t**2, s/2)*mpmath.expm1(2*mpmath.pi*t))
        value += 2*mpmath.quad(swing, [0, mpmath.inf])
        total = weight*value + before
    return mpmath.mpc(total)


def _stieltjes_value(n: int, a: mpmath.mpc) -> mpmath.mpc:
    """``stieltjes(n, a)``: mpmath's for a positive ``a``. For another one
    the terms ``log(a + k)**n/(a + k)`` before a shift with a real part of 1
    at least, and there ``g(a)/2 - log(a)**(n + 1)/(n + 1) + I*int_0^oo (g(a +
    I*x) - g(a - I*x))/(exp(2*pi*x) - 1) dx`` with ``g(t) = log(t)**n/t``.

    mpmath's integral is twice the real part of ``-I*g(a - I*x)``, the same
    for a positive ``a`` only: ``stieltjes(0, 1 + I)`` was not
    ``-digamma(1 + I)``, and the quadrature did not end for a negative
    ``a``."""
    if mpmath.im(a) == 0 and mpmath.re(a) > 0:
        return mpmath.mpc(mpmath.stieltjes(n, a))
    if mpmath.im(a) == 0 and mpmath.isint(mpmath.re(a)):
        raise ValueError("stieltjes(n, a) has a pole at the nonpositive integers a")
    steps = max(0, int(mpmath.ceil(1 - mpmath.re(a))))
    if steps > 100000:
        raise ValueError("too many terms")
    with working_precision(mpmath.mp.prec + 40 + mpmath.mag(n + 1)):
        def g(t: mpmath.mpc) -> mpmath.mpc:
            return mpmath.log(t)**n/t

        def difference(x: mpmath.mpf) -> mpmath.mpc:
            return 1j*(g(shift + 1j*x) - g(shift - 1j*x))/mpmath.expm1(2*mpmath.pi*x)
        shift = a + steps
        total = mpmath.fsum(g(a + k) for k in range(steps)) + g(shift)/2 - mpmath.log(shift)**(n + 1)/(n + 1)
        total += mpmath.quad(difference, [0, 1 + abs(mpmath.im(shift)), mpmath.inf])
    return mpmath.mpc(total)


# PORTED FROM SYMPY: sympy/functions/special/zeta_functions.py:lerchphi
class LerchPhi(DefinedFunction):
    """The Lerch transcendent ``lerchphi(z, s, a)`` (no values of its own,
    as in SymPy)."""

    function_name = 'lerchphi'
    generic_nseries = True
    nargs = frozenset({3})
    call_nargs = frozenset({3})

    @classmethod
    def eval(cls, *args: Expr) -> Optional[Expr]:
        # (not SymPy's: no value)
        z, s, a = args
        if z.is_zero is True and a.is_zero is False:
            # the first term of the series sum(z**n/(n + a)**s)
            return pow(a, mul(Integer(-1), s))
        # (at a = 0 the infinite term is the first one, z**0/0**s, whatever z: lerchphi(x, 1, 0) stayed, and
        # (n + 1)*lerchphi(x, 1, n + 1) was 0 at n = -1, so that the sum of x**k*rf(0, k)/factorial(k) from -2 to
        # n was 1 at n = -1, where its two terms are 0)
        return zoo if (z.is_zero is False or a.is_zero is True) and _infinite_term(s, a) else None

    def _regular_form(self, x: Symbol) -> Optional[Expr]:
        z, s, a = self.args
        m = _terms_at_a_pole(a, x)
        if m is None or s.has(x) or z.has(x):
            return None
        return _shifted_sum(z, s, a, m, lerchphi(z, s, add(a, Integer(m))))

    def fdiff(self, argindex: int) -> Expr:
        z, s, a = self.args
        if argindex == 3:
            return mul(Integer(-1), s, lerchphi(z, add(s, ONE), a))
        if argindex == 1:
            return div(sub(lerchphi(z, sub(s, ONE), a), mul(a, lerchphi(z, s, a))), z)
        return DefinedFunction.fdiff(self, argindex)

    def _eval_as_leading_term(self, x: Symbol, logx: Optional[Expr], cdir: Expr) -> Expr:
        """SymPy's rule of functions, but where the argument tends to 1:
        ``zeta(s, a)`` for ``re(s) > 1`` only, else the singular term
        (:func:`lerch_expansion_at_one`; ``lerchphi(x, 1/2, 2)`` had the
        limit ``lerchphi(1, 1/2, 2)`` at 1 and is unbounded there)."""
        z, s, a = self._args
        if isinstance(s, Expr) and isinstance(z, Expr) and isinstance(a, Expr):
            leading = _leading_term_at_one(s, a, z, x, logx, cdir)
            if leading is not None:
                return leading
        if self._vanishing_argument(x):
            return pow(a, mul(Integer(-1), s))
        if x in a.free_symbols and not z.has(x) and not s.has(x):
            # (as a goes to oo: a**(-s)/(1 - z), the first term of the binomial series; task AS1)
            from sympy_extras.core.coreerrors import PoleError
            from sympy_extras.core.limits import limit
            from sympy_extras.functions._asymptotic_rules import lerch_at_infinity
            try:
                point = limit(a, x, ZERO, '-' if cdir.is_negative is True else '+')
            except (NotImplementedError, PoleError, ValueError):
                point = ZERO
            if lerch_at_infinity(z, s, a, point, 1, x, logx) is not None:
                return mul(pow(a, mul(Integer(-1), s)), div(ONE, sub(ONE, z))).as_leading_term(x, logx=logx, cdir=cdir)
        return DefinedFunction._eval_as_leading_term(self, x, logx, cdir)

    def _vanishing_argument(self, x: Symbol) -> bool:
        """Whether the argument tends to 0 at ``x = 0`` with fixed
        parameters, ``a`` not 0."""
        z, s, a = self._args
        return z.has(x) and not s.has(x) and not a.has(x) and a.is_zero is not True \
            and z.subs(x, ZERO).is_zero is True

    def _eval_nseries(self, x: Symbol, n: int, logx: Optional[Expr], cdir: Expr) -> Expr:
        """The generic expansion, but where the argument tends to 1: the
        one of :func:`lerch_expansion_at_one` there; and where it tends to
        0 the defining series ``sum(z**k/(k + a)**s)`` (SymPy divides by
        the argument in the derivative: ``nan``)."""
        from sympy_extras.core.order import order
        z, s, a = self._args
        if self._vanishing_argument(x):
            _, exponent = z.leadterm(x, logx=logx, cdir=cdir)
            if isinstance(exponent, Rational) and exponent > 0:
                count = -((-max(n, 1)*exponent.q)//exponent.p)
                terms = _shifted_sum(z, s, a, count, ZERO)
                return add(terms._eval_nseries(x, n, logx, cdir), order(pow(x, Integer(n)), x))
        if isinstance(s, Expr) and isinstance(z, Expr) and isinstance(a, Expr):
            expansion = _nseries_at_one(s, a, z, x, n, logx, cdir)
            if expansion is not None:
                whole = mul(pow(z, mul(Integer(-1), a)), expansion)
                return add(whole._eval_nseries(x, n, logx, cdir), order(pow(x, Integer(n)), x))
        return DefinedFunction._eval_nseries(self, x, n, logx, cdir)

    def _eval_aseries(self, n: int, args0: Sequence[Expr], x: Symbol, logx: Optional[Expr]) -> Expr:
        """The binomial series in ``1/a`` as ``a`` goes to ``oo`` with
        ``|z| <= 1``, ``z != 1`` (not SymPy's, which has none;
        :func:`~sympy_extras.functions._asymptotic_rules.lerch_at_infinity`)."""
        from sympy_extras.functions._asymptotic_rules import lerch_at_infinity
        z, s, a = self._args
        found = lerch_at_infinity(z, s, a, args0[2], n, x, logx)
        return DefinedFunction._eval_aseries(self, n, args0, x, logx) if found is None else found

    def numeric(self, values: Sequence[mpmath.mpc]) -> Optional[mpmath.mpc]:
        try:
            z, s, a = values
            if z == 1 and _diverges_at_one(s):
                # (mpmath's value is zeta(s, a), which the function is not: :func:`_polylog_at_one`)
                return None
            if z == -1 and s.imag == 0 and s.real >= 1 and s.real == int(s.real):
                # (the alternating series by the Hurwitz zeta function, by the digamma function for s = 1:
                # the same values, a hundred times faster than mpmath's lerchphi, which made the checks of the
                # sums with (-1)**k take minutes)
                if s.real == 1:
                    return mpmath.mpc((mpmath.digamma((a + 1)/2) - mpmath.digamma(a/2))/2)
                return mpmath.mpc((mpmath.zeta(s, a/2) - mpmath.zeta(s, (a + 1)/2))/mpmath.mpf(2)**int(s.real))
            return _lerchphi_value(z, s, a)
        except (ValueError, ZeroDivisionError):
            return None

    def _eval_facts(self) -> dict[str, bool]:
        return {'commutative': True}


# PORTED FROM SYMPY: sympy/functions/special/zeta_functions.py:riemann_xi
class RiemannXi(DefinedFunction):
    """Riemann's xi function ``riemann_xi(s)``, unevaluated
    (``riemann_xi`` evaluates)."""

    function_name = 'riemann_xi'
    generic_nseries = True

    @classmethod
    def eval(cls, *args: Expr) -> Optional[Expr]:
        from .gamma_functions import gamma
        [s] = args
        z = zeta(s)
        if s == ZERO or s == ONE:
            return Rational(1, 2)
        if s.is_even is True and s.is_negative is True:
            # xi(s) = xi(1 - s) (DLMF 25.4.4): a pole of gamma(s/2) times a zero of zeta (nan in SymPy)
            return riemann_xi(sub(ONE, s))
        if not isinstance(z, Zeta):
            return div(mul(mul(s, sub(s, ONE)), gamma(div(s, Integer(2))), z), mul(Integer(2), pow(pi, div(s, Integer(2)))))
        return None

    def numeric(self, values: Sequence[mpmath.mpc]) -> Optional[mpmath.mpc]:
        s = values[0]
        if s in (0, 1):
            return mpmath.mpc(0.5)
        if mpmath.re(s) < 0:
            s = 1 - s
        return mpmath.mpc(s * (s - 1) * mpmath.gamma(s / 2) * mpmath.zeta(s) / (2 * mpmath.pi ** (s / 2)))

    def _eval_facts(self) -> dict[str, bool]:
        return {'commutative': True}


# PORTED FROM SYMPY: sympy/functions/special/zeta_functions.py:stieltjes
class Stieltjes(DefinedFunction):
    """The Stieltjes constants ``stieltjes(n)`` and ``stieltjes(n, a)``,
    unevaluated (``stieltjes`` evaluates)."""

    function_name = 'stieltjes'
    generic_nseries = True
    nargs = frozenset({1, 2})
    call_nargs = frozenset({1, 2})

    @classmethod
    def eval(cls, *args: Expr) -> Optional[Expr]:
        from sympy_extras.core.numbers import EulerGamma, Number
        n = args[0]
        a: Optional[Expr] = args[1] if len(args) > 1 else None
        if a is not None:
            if isinstance(a, NaN):
                return nan
            if isinstance(a, Rational) and a.q == 1 and a.p <= 0:
                return zoo
        default_a = a is None or a == ONE
        if isinstance(n, Number):
            if isinstance(n, NaN):
                return nan
            if n.is_negative:
                return zoo
            if not (isinstance(n, Rational) and n.q == 1):
                return zoo
            if n.is_zero and default_a:
                return EulerGamma
        if n.is_extended_negative:
            return zoo
        if n.is_zero and default_a:
            return EulerGamma
        if n.is_integer is False:
            return zoo
        return None

    def numeric(self, values: Sequence[mpmath.mpc]) -> Optional[mpmath.mpc]:
        n = values[0]
        if mpmath.im(n) != 0 or mpmath.re(n) != int(mpmath.re(n)):
            return None
        a = values[1] if len(values) > 1 else mpmath.mpc(1)
        try:
            return _stieltjes_value(int(mpmath.re(n)), a)
        except (ValueError, ZeroDivisionError):
            return None

    def _eval_facts(self) -> dict[str, bool]:
        return {'commutative': True}


def lerchphi(z: ExprLike, s: ExprLike, a: ExprLike) -> Expr:
    """``lerchphi(z, s, a)``."""
    return LerchPhi.apply(to_expr(z), to_expr(s), to_expr(a))


def riemann_xi(s: ExprLike) -> Expr:
    """``riemann_xi(s)``, evaluated."""
    return RiemannXi.apply(to_expr(s))


def stieltjes(n: ExprLike, a: Optional[ExprLike] = None) -> Expr:
    """``stieltjes(n)`` or ``stieltjes(n, a)``, evaluated."""
    if a is None:
        return Stieltjes.apply(to_expr(n))
    return Stieltjes.apply(to_expr(n), to_expr(a))
