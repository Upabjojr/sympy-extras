r"""Asymptotics of the coefficients of generating functions by singularity
analysis (Flajolet and Odlyzko): :func:`coefficient_asymptotic`.

The coefficient `[x^n] f(x)` of a function analytic at 0 grows like
`r^{-n}`, `r` the radius of convergence: the modulus of the singularities
of `f` nearest to 0, its *dominant singularities*. Near each of them,
`\sigma`, the local expansion of `f` in `s = 1 - x/\sigma` (a Puiseux
expansion for an algebraic function, a Laurent expansion at a pole)

.. math:: f(x) = \sum_j c_j\, s^{\alpha_j} \log^{m_j} s + O(s^K)

is transferred term by term [FO]_, [FS]_ VI.2–VI.3:
`[x^n](1 - x/\sigma)^\alpha = \sigma^{-n}\Gamma(n - \alpha)/(\Gamma(n + 1)
\Gamma(-\alpha))`, which is `\binom{n + j - 1}{j - 1}\sigma^{-n}` exactly
at a pole of order `j` (`\alpha = -j`), nothing for a nonnegative integer
`\alpha` (a polynomial), and otherwise has the expansion `\sigma^{-n}
n^{-\alpha-1}/\Gamma(-\alpha)\,(1 + \alpha(\alpha+1)/(2n) + \dots)` of the
quotient of gamma functions (:mod:`~sympy_extras.series.stirling`); a power
of `\log s` is the derivative in `\alpha`; the remainder `O(s^K)` becomes
`O(\sigma^{-n} n^{-K-1})`. The functions handled are analytic in a
domain larger than the disc of convergence except at finitely many
points (Delta-analytic), which the transfer theorems need: they are
built by `+`, `\times`, `\div` and rational powers from polynomials with
rational coefficients, logarithms of such polynomials, and entire
functions (``exp``, ``sin``, ``cos``, ``sinh``, ``cosh`` of such
arguments, polynomials).

**The dominant singularities** are found exactly: the candidates are the
zeros of the polynomials under a root or a logarithm and of the
denominators, exact algebraic numbers
(:mod:`~sympy_extras.polys.numberfields.qqbar`), grouped by their moduli,
which are compared exactly. A candidate is a singularity of the power
series when the local expansion of the formula along the segment from 0
has a term which is not a nonnegative integer power (the continuation of
the power series along the segment is the formula when no radicand and
no argument of a logarithm takes a value in `(-\infty, 0]` on the
segment: checked exactly for real candidates; a function with roots or
logarithms which has a candidate off the real axis at a modulus not
larger than the radius of convergence is not taken). A candidate which
is not a singularity along the segment is not one at all (the slits of
the star-shaped domain cut along the rays beyond the candidates can be
removed one after the other). The local expansions are computed with the
polynomials written exactly in powers of `s`: the coefficients which
vanish because `\sigma` is a root (of a known multiplicity, by division
by its minimal polynomial) are exact zeros, never numbers which only
look like zeros.

When the dominant singularities are poles, their contributions are exact
and the remainder is the contribution of the next singularities, of a
larger modulus `r_2`: ``O(n**c*r2**(-n))`` (none for a rational function
whose poles are all taken, ``O((2*r)**(-n))`` for an entire remainder).

Examples
========

>>> from sympy_extras.core import Symbol, sqrt
>>> from sympy_extras.series.singularityanalysis import coefficient_asymptotic
>>> x, n = Symbol('x'), Symbol('n', integer=True, positive=True)
>>> coefficient_asymptotic(1/(1 - x)**2/(1 - 2*x), x, n)
4*2**n + O(n, (n, oo))
>>> coefficient_asymptotic((1 - sqrt(1 - 4*x))/(2*x), x, n, 2)
4**n*(-9/(8*n) + 1 + O(n**(-2), (n, oo)))/(sqrt(pi)*n**(3/2))

References
==========

.. [FO] P. Flajolet, A. Odlyzko, Singularity analysis of generating
   functions, SIAM Journal on Discrete Mathematics 3 (1990), 216-240.
.. [FS] P. Flajolet, R. Sedgewick, Analytic Combinatorics, Cambridge
   University Press, 2009, chapters IV (the exponential growth, poles) and
   VI (singularity analysis), Theorems IV.10, VI.1, VI.2, VI.3, VI.4.
.. [DLMF] NIST Digital Library of Mathematical Functions, 5.11 (the
   asymptotic expansion of the gamma function).
"""
from __future__ import annotations

from fractions import Fraction
from math import ceil, comb, factorial as int_factorial
from typing import Final, Optional

from sympy_extras.core.add import Add, add
from sympy_extras.core.basic import Basic
from sympy_extras.core.expr import Expr, ExprLike, as_expr, to_expr
from sympy_extras.core.mul import Mul, mul
from sympy_extras.core.numbers import Integer, Rational, number_from_fraction, oo, pi
from sympy_extras.core.order import Order
from sympy_extras.core.power import Pow
from sympy_extras.core.symbol import Dummy, Symbol
from sympy_extras.functions.elementary.exponential import Exp, Log, log
from sympy_extras.functions.elementary.hyperbolic import Cosh, Sinh
from sympy_extras.functions.elementary.trigonometric import Cos, Sin, sin
from sympy_extras.functions.special.gamma_functions import gamma
from sympy_extras.polys.densearith import dup_rem
from sympy_extras.polys.domains import QQ
from sympy_extras.polys.numberfields.qqbar import Algebraic, algebraic_roots
from sympy_extras._timeout import attempt
from sympy_extras.settings import settings

__all__ = ['coefficient_asymptotic']

ZERO: Final[Expr] = Integer(0)
ONE: Final[Expr] = Integer(1)

#: the candidates of a modulus group are refused beyond this many
_MAX_GROUP: Final[int] = 12


def _series(e: Expr, x: Symbol, x0: Expr, count: int) -> Optional[Expr]:
    """``e.series(x, x0, count)`` within the time limit, ``None`` when it
    is not found (a time out, or an expansion the core refuses: ``sin(k)``
    at ``k = oo``)."""
    from sympy_extras.core.coreerrors import PoleError
    try:
        return attempt(lambda: e.series(x, x0, count), settings.timeout, native=True)
    except (PoleError, NotImplementedError, ValueError, ZeroDivisionError):
        return None


class _Structure:
    """The polynomials of a generating function: ``denominators`` (bases of
    negative integer powers), ``branched`` (radicands and arguments of
    logarithms), each a list of rational coefficients (highest degree
    first)."""

    def __init__(self) -> None:
        self.denominators: list[list[Fraction]] = []
        self.branched: list[list[Fraction]] = []


def _coefficients(e: Expr, x: Symbol) -> Optional[list[Fraction]]:
    """The rational coefficients of a polynomial in ``x`` (highest degree
    first), ``None`` for another expression."""
    from sympy_extras.polys.polytools import Poly
    if not e.is_polynomial(x) or e.free_symbols - {x}:
        return None
    try:
        coefficients = Poly(e, x).all_coeffs()
    except Exception:
        return None
    found: list[Fraction] = []
    for c in coefficients:
        if not isinstance(c, Rational):
            return None
        found.append(c.as_fraction())
    return found


def _entire(e: Expr, x: Symbol) -> bool:
    """Whether ``e`` is an entire function of ``x`` built from polynomials
    and ``exp``, ``sin``, ``cos``, ``sinh``, ``cosh``."""
    if not e.has(x):
        return True
    if _coefficients(e, x) is not None:
        return True
    if isinstance(e, (Add, Mul)):
        return all(isinstance(a, Expr) and _entire(a, x) for a in e.args)
    if isinstance(e, Pow):
        return isinstance(e.exp, Integer) and e.exp.p > 0 and _entire(e.base, x)
    if isinstance(e, (Exp, Sin, Cos, Sinh, Cosh)):
        return all(isinstance(a, Expr) and _entire(a, x) for a in e.args)
    return False


def _structure(e: Expr, x: Symbol, found: _Structure) -> bool:
    """Collect the polynomials of ``e``; ``False`` when ``e`` is not of the
    forms handled."""
    if not e.has(x) or _entire(e, x):
        return True
    if isinstance(e, (Add, Mul)):
        return all(isinstance(a, Expr) and _structure(a, x, found) for a in e.args)
    if isinstance(e, Pow):
        if e.exp.has(x) or not isinstance(e.exp, Rational):
            return False
        if isinstance(e.exp, Integer):
            if e.exp.p > 0:
                return _structure(e.base, x, found)
            p = _coefficients(e.base, x)
            if p is None:
                return False
            found.denominators.append(p)
            return True
        p = _coefficients(e.base, x)
        if p is None:
            return False
        found.branched.append(p)
        return True
    if isinstance(e, Log):
        numerator, denominator = as_expr(e.args[0]).as_numer_denom()
        p, q = _coefficients(numerator, x), _coefficients(denominator, x)
        if p is None or q is None:
            return False
        found.branched.append(p)
        if len(q) > 1:
            found.branched.append(q)
        return True
    return False


class _Candidate:
    """A candidate singularity: its algebraic number, its expression and
    its squared modulus."""

    def __init__(self, number: Algebraic, value: Expr) -> None:
        self.number: Final[Algebraic] = number
        self.value: Final[Expr] = value
        self.modulus2: Final[Algebraic] = number*number.conjugate()


def _primitive_integer(p: list[Fraction]) -> list[int]:
    from math import gcd, lcm
    denominator = 1
    for c in p:
        denominator = lcm(denominator, c.denominator)
    integers = [int(c*denominator) for c in p]
    content = 0
    for i in integers:
        content = gcd(content, i)
    integers = [i//content for i in integers] if content else integers
    return integers if integers[0] > 0 else [-i for i in integers]


def _roots(p: list[Fraction], x: Symbol) -> Optional[list[_Candidate]]:
    """The distinct roots of ``p`` other than 0, exactly."""
    from sympy_extras.polys.complexrootof import algebraic_number, all_roots
    from sympy_extras.polys.roots import radical_form
    expression = add(*[number_from_fraction(c)*x**(len(p) - 1 - i) for i, c in enumerate(p)])
    if len(p) <= 1:
        return []
    listed = attempt(lambda: all_roots(expression, x, radicals=False), settings.timeout, native=True)
    if listed is None:
        return None
    found: list[_Candidate] = []
    for root in listed:
        number = algebraic_number(root)
        if number is None:
            return None
        if number.is_zero or any(number == c.number for c in found):
            continue
        value = radical_form(root)
        found.append(_Candidate(number, value if value is not None else root))
    return found


def _multiplicity(p: list[Fraction], number: Algebraic) -> int:
    """The multiplicity of the algebraic ``number`` as a root of ``p``
    (exact: the powers of its minimal polynomial which divide ``p``)."""
    minimal = [Fraction(c) for c in number.minpoly]
    count = 0
    current = list(p)
    while len(current) >= len(minimal):
        remainder = dup_rem(current, minimal, QQ)
        if any(c != 0 for c in remainder):
            break
        from sympy_extras.polys.densearith import dup_quo
        current = dup_quo(current, minimal, QQ)
        count += 1
    return count


class _Field:
    """The arithmetic of the local expansions at ``sigma``: a symbol ``t``
    for an irrational ``sigma``, every rational function of ``t`` reduced
    modulo the minimal polynomial (an exact computation in the number
    field, where a number which vanishes is 0), ``sigma`` itself for a
    rational one."""

    def __init__(self, c: _Candidate) -> None:
        self.candidate: Final[_Candidate] = c
        self.symbol: Final[Optional[Dummy]] = None if c.number.is_rational else Dummy('t')
        self.minimal: Final[list[Fraction]] = [Fraction(a) for a in c.number.minpoly]

    @property
    def point(self) -> Expr:
        return self.candidate.value if self.symbol is None else self.symbol

    def _reduced_polynomial(self, p: list[Fraction]) -> list[Fraction]:
        if len(p) < len(self.minimal):
            return p
        return dup_rem(p, self.minimal, QQ)

    def _as_expr(self, p: list[Fraction]) -> Expr:
        t = self.symbol
        if t is None:
            return ZERO
        return add(*[number_from_fraction(a)*t**(len(p) - 1 - i) for i, a in enumerate(p)])

    def _rational(self, e: Expr) -> Optional[Expr]:
        """A rational function of ``t`` reduced to a polynomial of degree
        below that of the minimal polynomial, ``None`` for another
        expression."""
        from sympy_extras.polys.densearith import dup_mul
        from sympy_extras.polys.euclidtools import dup_invert
        t = self.symbol
        if t is None:
            return None
        numerator, denominator = e.as_numer_denom()
        p, q = _coefficients(numerator, t), _coefficients(denominator, t)
        if p is None or q is None:
            return None
        inverse = dup_invert(self._reduced_polynomial(q), self.minimal, QQ)
        return self._as_expr(self._reduced_polynomial(dup_mul(self._reduced_polynomial(p), inverse, QQ)))

    def reduced(self, e: Expr) -> Expr:
        """``e`` with its rational functions of ``t`` reduced modulo the
        minimal polynomial: in a sum each term, in a product the rational
        factors together, under a root its radicand (the integer part of
        the exponent taken out), so that equal radicands cancel."""
        t = self.symbol
        if t is None or not e.has(t):
            return e
        rational = self._rational(e)
        if rational is not None:
            return rational
        if isinstance(e, Add):
            return add(*[self.reduced(a) for a in e.args if isinstance(a, Expr)])
        if isinstance(e, Mul) or isinstance(e, Pow):
            rational_part: list[Expr] = []
            radicals: dict[Expr, Expr] = {}
            others: list[Expr] = []
            for factor in Mul.make_args(e):
                if not factor.has(t):
                    others.append(factor)
                    continue
                if self._rational(factor) is not None:
                    rational_part.append(factor)
                    continue
                if isinstance(factor, Pow) and isinstance(factor.exp, Rational) and not factor.exp.has(t):
                    base = self.reduced(factor.base)
                    exponent = factor.exp
                    whole = Integer(int(exponent.p//exponent.q)) if isinstance(exponent, Rational) else ZERO
                    rational_part.append(base**whole)
                    radicals[base] = radicals.get(base, ZERO) + (exponent - whole)
                    continue
                others.append(self._rebuilt(factor))
            reduced_rational = self._rational(mul(*rational_part)) if rational_part else ONE
            if reduced_rational is None:
                reduced_rational = mul(*rational_part)
            return mul(reduced_rational, *[base**exponent for base, exponent in radicals.items()], *others)
        return self._rebuilt(e)

    def _rebuilt(self, e: Expr) -> Expr:
        t = self.symbol
        rules: dict[Basic, Basic] = {}
        for a in e.args:
            if isinstance(a, Expr) and t is not None and a.has(t):
                rules[a] = self.reduced(a)
        return as_expr(e._xreplace_evaluated(rules)) if rules else e

    def value(self, e: Expr) -> Expr:
        """A reduced expression at ``t = sigma``."""
        t = self.symbol
        if t is None:
            return e
        return as_expr(self.reduced(e).subs(t, self.candidate.value))

    def is_zero(self, e: Expr) -> Optional[bool]:
        """Whether ``e`` is 0 at ``t = sigma``: exactly when it is one
        monomial or none (:meth:`split`) or a rational function of ``t``,
        else ``False`` when its value is reliably not 0, ``None`` when it
        is not decided."""
        monomials = self.split(e)
        if monomials is not None and len(monomials) <= 1:
            return not monomials
        reduced = self.reduced(e)
        if reduced == 0:
            return True
        return False if self.nonzero(reduced) else None

    def nonzero(self, e: Expr) -> bool:
        """Whether ``e`` is not 0 at ``t = sigma``: exactly for a rational
        function of ``t``, else by its value with a reliable precision."""
        from sympy_extras._numeric import reliable_value
        if self.symbol is not None:
            rational = self._rational(e)
            if rational is not None:
                return rational != 0
        if e.is_zero is False:
            return True
        found = reliable_value(self.value(e), 30)
        return found is not None and found.is_zero is False

    def _polynomial_value(self, p: list[Fraction]) -> Expr:
        from sympy_extras.core.function import expand
        sigma = self.candidate.value
        return expand(add(*[number_from_fraction(a)*sigma**(len(p) - 1 - i) for i, a in enumerate(p)]))

    def _power(self, p: list[Fraction], k: int) -> list[Fraction]:
        """``p**k`` reduced (``k`` negative: the inverse)."""
        from sympy_extras.polys.densearith import dup_mul
        from sympy_extras.polys.euclidtools import dup_invert
        base = self._reduced_polynomial(p) if k >= 0 else dup_invert(self._reduced_polynomial(p), self.minimal, QQ)
        found: list[Fraction] = [Fraction(1)]
        for _ in range(abs(k)):
            found = self._reduced_polynomial(dup_mul(found, base, QQ))
        return found

    def split(self, e: Expr) -> Optional[dict[tuple[Expr, tuple[tuple[tuple[Fraction, ...], Fraction], ...]],
                                              list[Fraction]]]:
        """``e`` as a sum of monomials ``u*R(t)*prod(b_i(t)**e_i)``, ``u``
        free of ``t``, ``R`` and ``b_i`` polynomials reduced modulo the
        minimal polynomial, ``0 < e_i < 1``: the polynomials ``R`` by the
        pairs (``u``, radicals). ``None`` when ``e`` is not of this form
        (sums, products, integer powers of these, rational powers of
        polynomials in ``t``)."""
        t = self.symbol
        if t is None:
            # a rational sigma: the coefficients are numbers
            from sympy_extras.core.function import expand as expand_number
            value = expand_number(e)
            return {} if value == 0 else ({(value, ()): [Fraction(1)]} if value.is_zero is False else None)
        found = self._monomials(e)
        if found is None:
            return None
        return {index: p for index, p in found.items() if any(a != 0 for a in p)}

    def _monomials(self, e: Expr) -> Optional[dict[tuple[Expr, tuple[tuple[tuple[Fraction, ...], Fraction], ...]],
                                                   list[Fraction]]]:
        from sympy_extras.polys.densearith import dup_add
        t = self.symbol
        if t is None or not e.has(t):
            rational, rest = e.as_coeff_Mul()
            if not isinstance(rational, Rational):
                return None
            return {(rest, ()): [rational.as_fraction()]} if rational != 0 else {}
        p = _coefficients(e, t)
        if p is not None:
            return {(ONE, ()): self._reduced_polynomial(p)}
        if isinstance(e, Add):
            total: dict[tuple[Expr, tuple[tuple[tuple[Fraction, ...], Fraction], ...]], list[Fraction]] = {}
            for a in e.args:
                if not isinstance(a, Expr):
                    return None
                part = self._monomials(a)
                if part is None:
                    return None
                for index, q in part.items():
                    total[index] = dup_add(total.get(index, []), q, QQ)
            return total
        if isinstance(e, Mul):
            product: Optional[dict[tuple[Expr, tuple[tuple[tuple[Fraction, ...], Fraction], ...]], list[Fraction]]] \
                = {(ONE, ()): [Fraction(1)]}
            for a in e.args:
                if not isinstance(a, Expr) or product is None:
                    return None
                part = self._monomials(a)
                if part is None:
                    return None
                product = self._product(product, part)
            return product
        if isinstance(e, Pow) and isinstance(e.exp, Rational):
            exponent = e.exp
            base = _coefficients(e.base, t)
            if base is not None:
                key = tuple(self._reduced_polynomial(base))
                if not any(a != 0 for a in key):
                    return None
                whole = exponent.p//exponent.q
                fraction = Fraction(exponent.p, exponent.q) - whole
                return {(ONE, ((key, fraction),) if fraction else ()): self._power(list(key), whole)}
            if not isinstance(exponent, Integer):
                return None
            part = self._monomials(e.base)
            if part is None:
                return None
            if exponent.p < 0:
                if len(part) != 1:
                    return None
                part = self._inverse(part)
            power: Optional[dict[tuple[Expr, tuple[tuple[tuple[Fraction, ...], Fraction], ...]], list[Fraction]]] \
                = {(ONE, ()): [Fraction(1)]}
            for _ in range(abs(exponent.p)):
                if power is None:
                    return None
                power = self._product(power, part)
            return power
        return None

    def _product(self, first: dict[tuple[Expr, tuple[tuple[tuple[Fraction, ...], Fraction], ...]], list[Fraction]],
                 second: dict[tuple[Expr, tuple[tuple[tuple[Fraction, ...], Fraction], ...]], list[Fraction]]) \
            -> Optional[dict[tuple[Expr, tuple[tuple[tuple[Fraction, ...], Fraction], ...]], list[Fraction]]]:
        from sympy_extras.polys.densearith import dup_add, dup_mul
        found: dict[tuple[Expr, tuple[tuple[tuple[Fraction, ...], Fraction], ...]], list[Fraction]] = {}
        for (u, above), p in first.items():
            for (v, below), q in second.items():
                polynomial = self._reduced_polynomial(dup_mul(p, q, QQ))
                radicals: dict[tuple[Fraction, ...], Fraction] = dict(above)
                for b, f in below:
                    total = radicals.get(b, Fraction(0)) + f
                    if total >= 1:
                        polynomial = self._reduced_polynomial(dup_mul(polynomial, list(b), QQ))
                        total -= 1
                    radicals[b] = total
                rational, rest = (u*v).as_coeff_Mul()
                if not isinstance(rational, Rational):
                    return None
                polynomial = [a*rational.as_fraction() for a in polynomial]
                index = (rest, tuple(sorted(((b, f) for b, f in radicals.items() if f), key=str)))
                found[index] = dup_add(found.get(index, []), polynomial, QQ)
        return found

    def _inverse(self, single: dict[tuple[Expr, tuple[tuple[tuple[Fraction, ...], Fraction], ...]], list[Fraction]]) \
            -> dict[tuple[Expr, tuple[tuple[tuple[Fraction, ...], Fraction], ...]], list[Fraction]]:
        from sympy_extras.polys.densearith import dup_mul
        ((u, radicals), p), = single.items()
        polynomial = self._power(p, -1)
        inverted: list[tuple[tuple[Fraction, ...], Fraction]] = []
        for b, f in radicals:
            # b**(-f) = b**(-1)*b**(1 - f)
            polynomial = self._reduced_polynomial(dup_mul(polynomial, self._power(list(b), -1), QQ))
            inverted.append((b, 1 - f))
        rational, rest = (1/u).as_coeff_Mul()
        if isinstance(rational, Rational):
            polynomial = [a*rational.as_fraction() for a in polynomial]
        else:
            rest = 1/u
        return {(rest, tuple(sorted(inverted, key=str))): polynomial}

    def ratio(self, e: Expr, d: Expr) -> Optional[Expr]:
        """``e/d`` at ``sigma``, computed monomial by monomial in the
        number field when ``d`` is one monomial (:meth:`split`)."""
        from sympy_extras.core.function import expand
        from sympy_extras.polys.densearith import dup_mul
        numerator, denominator = self.split(e), self.split(d)
        if numerator is None or denominator is None or len(denominator) != 1:
            return None
        ((rest, radicals), polynomial), = denominator.items()
        inverse = self._power(polynomial, -1)
        below = dict(radicals)
        terms: list[Expr] = []
        for (u, above), p in numerator.items():
            q = self._reduced_polynomial(dup_mul(p, inverse, QQ))
            exponents: dict[tuple[Fraction, ...], Fraction] = dict(above)
            for b, f in below.items():
                exponents[b] = exponents.get(b, Fraction(0)) - f
            factors: list[Expr] = []
            for b, f in exponents.items():
                if f < 0:
                    q = self._reduced_polynomial(dup_mul(q, self._power(list(b), -1), QQ))
                    f += 1
                if f:
                    factors.append(self._polynomial_value(list(b))**number_from_fraction(f))
            terms.append(u/rest*self._polynomial_value(q)*mul(*factors))
        return expand(add(*terms))

    def monomial_value(self, d: Expr) -> Optional[Expr]:
        """``d`` at ``sigma`` when it is one monomial (:meth:`split`)."""
        from sympy_extras.core.function import expand
        found = self.split(d)
        if found is None or len(found) != 1:
            return None
        ((rest, radicals), polynomial), = found.items()
        factors = [self._polynomial_value(list(b))**number_from_fraction(f) for b, f in radicals]
        return rest*expand(self._polynomial_value(polynomial))*mul(*factors)


def _local_polynomial(p: list[Fraction], field: _Field, s: Symbol) -> Expr:
    """``p(sigma*(1 - s))`` as a polynomial in ``s`` with coefficients
    reduced in the number field: those which vanish because ``sigma`` is a
    root of ``p`` are exact zeros (checked against the multiplicity, found
    by division by the minimal polynomial)."""
    from sympy_extras.core.function import expand
    from sympy_extras.polys.polytools import Poly
    degree = len(p) - 1
    point = field.point*(1 - s)
    value = expand(add(*[number_from_fraction(a)*point**(degree - i) for i, a in enumerate(p)]))
    if not value.has(s):
        return field.reduced(value)
    coefficients = [field.reduced(a) for a in reversed(Poly(value, s).all_coeffs())]
    zeros = _multiplicity(p, field.candidate.number)
    if any(coefficients[i] != 0 for i in range(min(zeros, len(coefficients)))):
        raise ArithmeticError('a coefficient which vanishes at a root was not reduced to 0')
    terms = [coefficients[i]*s**i for i in range(zeros, len(coefficients))]
    return add(*terms)


def _localized(e: Expr, x: Symbol, field: _Field, s: Symbol, generic: Optional[dict[Basic, Basic]] = None) -> Expr:
    """``e`` at ``x = sigma*(1 - s)`` with every polynomial in ``x``
    written exactly in powers of ``s`` (:func:`_local_polynomial`); with
    ``generic``, its coefficients which are not rational numbers are
    replaced by symbols, recorded there (the series of the core is much
    faster on symbols than on polynomials in ``t``)."""
    if not e.has(x):
        return e
    p = _coefficients(e, x)
    if p is not None:
        local = _local_polynomial(p, field, s)
        if generic is None:
            return local
        from sympy_extras.polys.polytools import Poly
        if not local.has(s):
            coefficients = [local]
        else:
            coefficients = list(reversed(Poly(local, s).all_coeffs()))
        terms: list[Expr] = []
        for i, c in enumerate(coefficients):
            if c == 0:
                continue
            if not isinstance(c, Rational):
                known = [symbol for symbol, value in generic.items() if value == c]
                if known:
                    c = as_expr(known[0])
                else:
                    symbol = Dummy('c')
                    generic[symbol] = c
                    c = symbol
            terms.append(c*s**i)
        return add(*terms)
    rules: dict[Basic, Basic] = {}
    for a in e.args:
        if isinstance(a, Expr) and a.has(x):
            rules[a] = _localized(a, x, field, s, generic)
    return as_expr(e._xreplace_evaluated(rules))


def _defined(e: Expr, field: _Field) -> bool:
    """Whether the bases of the powers of ``e`` with exponents which are
    not nonnegative integers and the arguments of its logarithms are not
    0 at ``t = sigma``: the series computed with symbols for the
    coefficients (whose leading coefficients the core takes nonzero) is
    then the series of the function."""
    for node in e.atoms(Pow):
        if isinstance(node, Pow) and not (isinstance(node.exp, Integer) and node.exp.p >= 0) \
                and not field.nonzero(node.base):
            return False
    for node in e.atoms(Log):
        if isinstance(node, Log) and not field.nonzero(as_expr(node.args[0])):
            return False
    return True


class _Term:
    """``coefficient*s**exponent*log(s)**logs``; ``raw`` is the coefficient
    in the symbol of the number field (:class:`_Field`), its value at
    ``sigma`` is :meth:`_Local.value`."""

    def __init__(self, raw: Expr, exponent: Fraction, logs: int) -> None:
        self.raw: Final[Expr] = raw
        self.exponent: Final[Fraction] = exponent
        self.logs: Final[int] = logs


class _Local:
    """A local expansion: its terms and the exponent ``K`` (and log power)
    of its remainder ``O(s**K)``, ``None`` when it is exact."""

    def __init__(self, terms: list[_Term], remainder: Optional[Fraction], remainder_logs: int,
                 field: Optional[_Field] = None) -> None:
        self.terms: Final[list[_Term]] = terms
        self.remainder: Final[Optional[Fraction]] = remainder
        self.remainder_logs: Final[int] = remainder_logs
        self.field: Final[Optional[_Field]] = field

    @property
    def analytic(self) -> bool:
        """Whether the expansion is a power series (no singularity)."""
        return all(t.exponent.denominator == 1 and t.exponent >= 0 and t.logs == 0 for t in self.terms) \
            and (self.remainder is None or self.remainder >= 0)

    @property
    def singular_terms(self) -> list[_Term]:
        return [t for t in self.terms if not (t.exponent.denominator == 1 and t.exponent >= 0 and t.logs == 0)]

    @property
    def poles_only(self) -> bool:
        """Whether the singular part is a finite sum of negative integer
        powers (a pole) and the rest a power series."""
        return all(t.exponent.denominator == 1 and t.logs == 0 for t in self.terms) \
            and (self.remainder is None or self.remainder >= 0)

    def value(self, t: _Term) -> Expr:
        """The coefficient of ``t`` at ``sigma``."""
        if self.field is None:
            return t.raw
        monomial = self.field.monomial_value(t.raw)
        return _simplified(self.field.value(t.raw) if monomial is None else monomial)

    def leading(self) -> Optional[_Term]:
        """The singular term of least exponent (most logs)."""
        singular = self.singular_terms
        if not singular:
            return None
        best = singular[0]
        for t in singular[1:]:
            if t.exponent < best.exponent or (t.exponent == best.exponent and t.logs > best.logs):
                best = t
        return best


def _term_parts(term: Expr, s: Symbol) -> Optional[tuple[Expr, Fraction, int]]:
    coefficient: list[Expr] = []
    exponent = Fraction(0)
    logs = 0
    for factor in Mul.make_args(term):
        if not factor.has(s):
            coefficient.append(factor)
        elif factor == s:
            exponent += 1
        elif isinstance(factor, Pow) and factor.base == s and isinstance(factor.exp, Rational):
            exponent += factor.exp.as_fraction()
        elif isinstance(factor, Log) and factor.args[0] == s:
            logs += 1
        elif isinstance(factor, Pow) and isinstance(factor.base, Log) and factor.base.args[0] == s \
                and isinstance(factor.exp, Integer) and factor.exp.p > 0:
            logs += factor.exp.p
        else:
            return None
    return (mul(*coefficient), exponent, logs)


def _local_expansion(f: Expr, x: Symbol, c: _Candidate, count: int) -> Optional[_Local]:
    """The expansion of ``f`` at ``x = sigma*(1 - s)``, ``s -> 0+``, to
    ``O(s**count)``."""
    s = Dummy('s', positive=True)
    field = _Field(c)
    generic: dict[Basic, Basic] = {}
    try:
        local = _localized(f, x, field, s, generic if field.symbol is not None else None)
    except ArithmeticError:
        return None
    found = _series(local, s, ZERO, count)
    if generic and found is not None:
        found = as_expr(found._xreplace_evaluated(generic))
        if not _defined(found, field):
            found = None
    if found is None and generic:
        # the polynomials of t themselves
        local = _localized(f, x, field, s)
        found = _series(local, s, ZERO, count)
    if found is None:
        return None
    # log(1/s) is -log(s)
    rules: dict[Basic, Basic] = {}
    for node in found.atoms(Log):
        if isinstance(node, Log) and node.args[0] == 1/s:
            rules[node] = -log(s)
    if rules:
        found = as_expr(found.subs(rules))
    terms: dict[tuple[Fraction, int], Expr] = {}
    remainder: Optional[Fraction] = None
    remainder_logs = 0
    for term in Add.make_args(found):
        if isinstance(term, Order):
            parts = _term_parts(term.expr, s)
            if parts is None:
                return None
            remainder, remainder_logs = parts[1], parts[2]
            continue
        parts = _term_parts(term, s)
        pieces = [parts] if parts is not None else [_term_parts(piece, s) for piece in Add.make_args(term.expand())]
        for found_parts in pieces:
            if found_parts is None:
                return None
            key = (found_parts[1], found_parts[2])
            terms[key] = terms.get(key, ZERO) + found_parts[0]
    listed: list[_Term] = []
    for key, coefficient in terms.items():
        # exact for no monomial or one (a nonzero polynomial reduced modulo the minimal polynomial times radicals
        # of such polynomials is not 0)
        vanishes = field.is_zero(coefficient)
        if vanishes is None:
            # a coefficient whose vanishing is not decided: the exponent of the term is not known
            return None
        if not vanishes:
            listed.append(_Term(coefficient, key[0], key[1]))
    return _Local(listed, remainder, remainder_logs, field)


def _simplified(e: Expr) -> Expr:
    """``e`` with its radicals simplified (``radsimp``) when that is
    shorter."""
    from sympy_extras.simplify.radsimp import radsimp
    if e.is_number is not True or not e.has(Pow):
        return e
    simpler = attempt(lambda: radsimp(e), settings.timeout, native=True)
    if simpler is None:
        return e
    return simpler if len(str(simpler)) <= len(str(e)) else e


def _cut_free(branched: list[list[Fraction]], c: _Candidate) -> bool:
    """Whether every radicand and argument of a logarithm is positive on
    the segment from 0 to the real candidate (``sigma`` excluded): the
    formula with the principal branches is then the continuation of the
    power series along it."""
    sigma = c.number
    for p in branched:
        if p[-1] <= 0:
            return False
        for root in algebraic_roots(_primitive_integer(p)):
            if not root.is_real:
                continue
            if root == sigma:
                continue
            between = (root >= 0 and root < sigma) if sigma > 0 else (root <= 0 and root > sigma)
            if between:
                return False
    return True


def _analytic_at_zero(f: Expr, x: Symbol) -> bool:
    found = _series(f, x, ZERO, 2)
    if found is None:
        return False
    for term in Add.make_args(found):
        if isinstance(term, Order):
            continue
        parts = _term_parts(term, x)
        if parts is None or parts[1].denominator != 1 or parts[1] < 0 or parts[2]:
            return False
    return True


def _groups(candidates: list[_Candidate]) -> list[list[_Candidate]]:
    """The candidates grouped by equal moduli, by increasing modulus."""
    groups: list[list[_Candidate]] = []
    for c in candidates:
        placed = False
        for position, group in enumerate(groups):
            if c.modulus2 == group[0].modulus2:
                group.append(c)
                placed = True
                break
            if c.modulus2 < group[0].modulus2:
                groups.insert(position, [c])
                placed = True
                break
        if not placed:
            groups.append([c])
    return groups


def _reciprocal(c: _Candidate) -> Expr:
    """``1/sigma`` in a simple form."""
    from sympy_extras.simplify.radsimp import radsimp
    value = 1/c.value
    simpler = attempt(lambda: radsimp(value), settings.timeout, native=True)
    return simpler if simpler is not None else value


def _modulus(c: _Candidate) -> Expr:
    from sympy_extras.functions.elementary.complexes import abs_
    from sympy_extras.simplify.radsimp import radsimp
    value = abs_(c.value)
    simpler = attempt(lambda: radsimp(value), settings.timeout, native=True)
    return simpler if simpler is not None else value


def _gamma_quotient(alpha: Fraction, count: int) -> list[Fraction]:
    """The coefficients ``e_k`` of ``gamma(n - alpha)/gamma(n + 1) =
    n**(-alpha - 1)*(e_0 + e_1/n + ...)``, from the expansion of the
    logarithm of the gamma function [DLMF]_ 5.11.8: ``log gamma(n + a) -
    log gamma(n + 1) = (a - 1)*log(n) + sum((-1)**(k + 1)*(B_{k+1}(a) -
    B_{k+1}(1))/(k*(k + 1)*n**k))``, ``B`` the Bernoulli polynomials."""
    from sympy_extras.functions.special.zeta_functions import bernoulli_number

    def bernoulli(m: int, a: Fraction) -> Fraction:
        total = Fraction(0)
        for j in range(m + 1):
            b = -Fraction(1, 2) if j == 1 else bernoulli_number(j)
            total += comb(m, j)*b*a**(m - j)
        return total

    a = -alpha
    logarithm = [Fraction(0)] + [Fraction((-1)**(k + 1))*(bernoulli(k + 1, a) - bernoulli(k + 1, Fraction(1)))
                                 / (k*(k + 1)) for k in range(1, count)]
    found = [Fraction(1)]
    for m in range(1, count):
        found.append(sum((k*logarithm[k]*found[m - k] for k in range(1, m + 1)), Fraction(0))/m)
    return found


def _transfer(t: _Term, n: Symbol, cutoff: Fraction) -> Optional[tuple[Expr, Optional[Fraction]]]:
    """``[x^n] (1 - x/sigma)**alpha*log(1 - x/sigma)**m`` without the factor
    ``sigma**(-n)``, to the terms in ``n`` above ``n**cutoff``, and the
    exponent of its remainder (``None`` when the coefficient is exact)."""
    from sympy_extras.series.stirling import stirling_expansion
    alpha = t.exponent
    exponent = number_from_fraction(alpha)
    if t.logs == 0:
        if alpha.denominator == 1:
            if alpha >= 0:
                return (ZERO, None)
            j = -int(alpha)
            # binomial(n + j - 1, j - 1) = (n + 1)*...*(n + j - 1)/(j - 1)!
            return (mul(*[(n + i) for i in range(1, j)]).expand()/int_factorial(j - 1), None)
    # the expansion of gamma(n - a)/(gamma(n + 1)*gamma(-a)) in n, with 1/gamma(-a) = -sin(pi*a)*gamma(1 + a)/pi,
    # differentiated m times in a at a = alpha
    count = max(1, ceil(-alpha - 1 - cutoff))
    if t.logs == 0:
        coefficients = _gamma_quotient(alpha, count)
        series = add(*[number_from_fraction(e)/n**k for k, e in enumerate(coefficients)])
        value = (n**(-exponent - 1)*series/gamma(-exponent)).expand()
    else:
        a = Dummy('a')
        found = stirling_expansion(gamma(n - a)/gamma(n + 1), n, count)
        if found is None or found.alpha != 0 or found.beta != 0:
            return None
        series = add(*[found.coefficients[k]/n**k for k in range(count)])
        # 1/gamma(-a), written so that it is defined at a = alpha: -sin(pi*a)*gamma(1 + a)/pi at the
        # nonnegative integers
        reciprocal = -sin(pi*a)*gamma(1 + a)/pi if alpha.denominator == 1 and alpha >= 0 else 1/gamma(-a)
        whole = n**(-a - 1)*series*reciprocal*found.constant*found.rest
        value = as_expr(whole.diff(a, t.logs).subs(a, exponent)).expand()
    kept: list[Expr] = []
    for term in Add.make_args(value):
        parts = _term_parts(term, n)
        if parts is None:
            return None
        if parts[1] > cutoff:
            kept.append(term)
    return (add(*kept), -alpha - 1 - count)


def coefficient_asymptotic(f: ExprLike, x: Symbol, n: Symbol, order: int = 3) -> Optional[Expr]:
    """The asymptotic expansion of the coefficient of ``x**n`` in the power
    series of ``f`` at 0, as ``n`` tends to infinity, with a relative
    error ``O(n**(-order))`` at a branch point and exact contributions of
    poles; ``None`` when ``f`` is not of the forms handled (see the
    module) or its dominant singularities are not decided.

    Examples
    ========

    >>> from sympy_extras.core import Symbol, sqrt
    >>> from sympy_extras.functions import exp
    >>> from sympy_extras.series.singularityanalysis import coefficient_asymptotic
    >>> x, n = Symbol('x'), Symbol('n', integer=True, positive=True)
    >>> coefficient_asymptotic(1/(1 - x - x**2), x, n)
    ((1 + sqrt(5))/2)**n*(sqrt(5)/10 + 1/2) + O((1/2 + sqrt(5)/2)**(-n), (n, oo))
    >>> coefficient_asymptotic(exp(-x)/(1 - x), x, n)
    exp(-1) + O(2**(-n), (n, oo))
    >>> coefficient_asymptotic(1/sqrt(1 - 4*x), x, n, 2)
    4**n*(-1/(8*n) + 1 + O(n**(-2), (n, oo)))/(sqrt(pi)*sqrt(n))
    """
    function = to_expr(f)
    structure = _Structure()
    if not _structure(function, x, structure):
        return None
    if not _analytic_at_zero(function, x):
        return None
    polynomials = structure.denominators + structure.branched
    if not polynomials:
        # a polynomial has no coefficients beyond its degree; another entire function is not taken
        return ZERO if _coefficients(function, x) is not None else None
    candidates: list[_Candidate] = []
    for p in polynomials:
        roots = _roots(p, x)
        if roots is None:
            return None
        for c in roots:
            if not any(c.number == d.number for d in candidates):
                candidates.append(c)
    if not candidates:
        return None
    groups = _groups(candidates)
    branched = bool(structure.branched)
    dominant: list[tuple[_Candidate, _Local]] = []
    position = 0
    for position, group in enumerate(groups):
        if len(group) > _MAX_GROUP:
            return None
        singular: list[tuple[_Candidate, _Local]] = []
        for c in group:
            if branched and (not c.number.is_real or not _cut_free(structure.branched, c)):
                return None
            local = _local_expansion(function, x, c, 1)
            if local is None:
                return None
            if not local.analytic:
                singular.append((c, local))
        if singular:
            dominant = singular
            break
    if not dominant:
        return None
    r = dominant[0][0]
    poles = all(local.poles_only for _, local in dominant)
    if poles:
        return _pole_contributions(function, x, n, dominant, groups[position + 1:], structure, r)
    return _branch_contributions(function, x, n, dominant, order)


def _leading_exponent(local: _Local) -> Optional[Fraction]:
    lead = local.leading()
    return None if lead is None else lead.exponent


def _pole_contributions(f: Expr, x: Symbol, n: Symbol, dominant: list[tuple[_Candidate, _Local]],
                        rest: list[list[_Candidate]], structure: _Structure, r: _Candidate) -> Optional[Expr]:
    """The exact contributions of dominant poles and the order of the next
    singularities."""
    total: list[Expr] = []
    for c, first in dominant:
        lead = _leading_exponent(first)
        if lead is None or lead.denominator != 1:
            return None
        local = _local_expansion(f, x, c, 0)
        if local is None or not local.poles_only:
            return None
        contribution: list[Expr] = []
        for t in local.singular_terms:
            found = _transfer(t, n, Fraction(0))
            if found is None:
                return None
            contribution.append(local.value(t)*found[0])
        total.append(_reciprocal(c)**n*add(*contribution))
    main = add(*total)
    # the next singular group
    for group in rest:
        singular: list[tuple[_Candidate, _Local]] = []
        for c in group:
            if structure.branched and (not c.number.is_real or not _cut_free(structure.branched, c)):
                return add(main, Order(_midpoint_bound(r, group[0], n), (n, oo)))
            local = _local_expansion(f, x, c, 1)
            if local is None:
                return add(main, Order(_midpoint_bound(r, group[0], n), (n, oo)))
            if not local.analytic:
                singular.append((c, local))
        if not singular:
            continue
        worst: Optional[_Term] = None
        for _, next_local in singular:
            term = next_local.leading()
            if term is not None and (worst is None or term.exponent < worst.exponent
                                     or (term.exponent == worst.exponent and term.logs > worst.logs)):
                worst = term
        if worst is None:
            return None
        bound = _geometric(1/_modulus(singular[0][0]), n)*n**(-number_from_fraction(worst.exponent) - 1)*log(n)**worst.logs
        return add(main, Order(bound, (n, oo)))
    if not structure.branched and _rational(f, x):
        return main
    return add(main, Order(_geometric(1/(2*_modulus(r)), n), (n, oo)))


def _geometric(base: Expr, n: Symbol) -> Expr:
    """``base**n``, written ``q**(-n)`` for ``base = 1/q`` (an order term
    keeps that form)."""
    if isinstance(base, Rational) and base.p == 1:
        return Integer(base.q)**(-n)
    return base**n


def _midpoint_bound(r: _Candidate, next_one: _Candidate, n: Symbol) -> Expr:
    """``((|r| + |r2|)/2)**(-n)``: the remainder is analytic in the disc of
    radius ``|r2|``."""
    return _geometric(2/(_modulus(r) + _modulus(next_one)), n)


def _rational(f: Expr, x: Symbol) -> bool:
    numerator, denominator = f.as_numer_denom()
    return _coefficients(numerator, x) is not None and _coefficients(denominator, x) is not None


def _branch_contributions(f: Expr, x: Symbol, n: Symbol, dominant: list[tuple[_Candidate, _Local]],
                          order: int) -> Optional[Expr]:
    """The expansion of the coefficients at dominant singularities which
    are not all poles, with a relative error ``O(n**(-order))``: for each
    singularity ``C*rho**n*n**beta*(1 + c_1/n + ...)``, the quotients
    ``c_k`` computed in the number field of ``sigma``."""
    leads: list[Fraction] = []
    for _, local in dominant:
        lead = _leading_exponent(local)
        if lead is None:
            return None
        leads.append(lead)
    alpha = min(leads)
    beta = -alpha - 1
    cutoff = beta - order
    count = ceil(alpha + order) + 1
    total: list[Expr] = []
    logs = 0
    for c, _ in dominant:
        expansion = _local_expansion(f, x, c, count)
        if expansion is None or expansion.field is None:
            return None
        field = expansion.field
        if expansion.remainder is not None and (-expansion.remainder - 1 - cutoff) > 0:
            return None
        logs = max(logs, expansion.remainder_logs)
        by_scale: dict[tuple[Fraction, int], Expr] = {}
        for t in expansion.singular_terms:
            found = _transfer(t, n, cutoff)
            if found is None:
                return None
            for term in Add.make_args(found[0]):
                if term == 0:
                    continue
                parts = _term_parts(term, n)
                if parts is None:
                    return None
                key = (parts[1], parts[2])
                by_scale[key] = by_scale.get(key, ZERO) + t.raw*parts[0]
        kept: dict[tuple[Fraction, int], Expr] = {}
        for key, value in by_scale.items():
            vanishes = field.is_zero(value)
            if vanishes is None:
                return None
            if not vanishes:
                kept[key] = value
        if not kept:
            continue
        lead_key = max(kept, key=lambda key: (key[0], key[1]))
        leading = kept[lead_key]
        monomial = field.monomial_value(leading)
        value = _simplified(field.value(leading)) if monomial is None else _simplified(monomial)
        scale = _reciprocal(c)**n*n**number_from_fraction(lead_key[0])*log(n)**lead_key[1]
        if lead_key[1] or any(key[1] for key in kept):
            # with logarithms: the terms as they are, not divided by the first
            terms = [_simplified(field.value(coefficient))*n**number_from_fraction(key[0])*log(n)**key[1]
                     for key, coefficient in kept.items()]
            bound = _reciprocal(c)**n*n**number_from_fraction(cutoff)*log(n)**max(key[1] for key in kept)
            total.append(add(*[_reciprocal(c)**n*term for term in terms], Order(bound, (n, oo))))
            continue
        rest: list[Expr] = [ONE]
        for key, coefficient in kept.items():
            if key == lead_key:
                continue
            exact = field.ratio(coefficient, leading)
            ratio = _simplified(field.value(coefficient/leading) if exact is None else exact)
            if ratio != 0:
                rest.append(ratio*n**number_from_fraction(key[0] - lead_key[0]))
        relative = Order(n**number_from_fraction(cutoff - lead_key[0]), (n, oo))
        total.append(value*scale*add(*rest, relative))
    if not total:
        return None
    if len(total) == 1:
        return total[0]
    r = dominant[0][0]
    bound = _geometric(1/_modulus(r), n)*n**number_from_fraction(cutoff)*log(n)**logs
    return add(*[t.removeO() for t in total], Order(bound, (n, oo)))
