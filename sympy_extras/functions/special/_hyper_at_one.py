"""The expansion of ``hyper(ap, bq, 1 - w)`` at its regular singular point
``w = 0`` for ``p = q + 1 > 2`` and rational parameters, from the
differential equation (Frobenius's method) and the connection constants
which have a proof.

With ``theta = z*d/dz = (w - 1)*d/dw`` the function ``F`` satisfies

``theta*prod(theta + b - 1)*F = (1 - w)*prod(theta + a)*F``,

whose exponents at ``w = 0`` are ``0, 1, ..., p - 2`` and the excess ``s =
sum(bq) - sum(ap)``, and whose monodromy there is a pseudo-reflection
([BeukersHeckman]_, 2.8-2.9: there are ``p - 1`` independent analytic
solutions), so that

- ``F = R(w) + w**s*S(w)`` when ``s`` is no integer,
- ``F = R(w) + log(w)*T(w)`` when it is one, ``T`` of the order ``max(s,
  0)`` and ``R`` with a pole of the order ``-s`` for a negative ``s``,

``R``, ``S`` and ``T`` being power series. What the equation does not
give is known when the excess is large:

- for ``k < s`` the coefficient of ``w**k`` of ``R`` is that of Taylor,
  ``(-1)**k*F^(k)(1)/k!``, the series of the derivative converging at 1
  (Abel's theorem);
- ``S(0) = C*gamma(-s)`` and the coefficient of ``w**s`` of ``T`` is
  ``(-1)**(s + 1)*C/s!``, ``C = prod(gamma(b))/prod(gamma(a))`` ([Norlund]_,
  [Buehring]_: the coefficients of the series at 0 behave as
  ``C*k**(-s - 1)``); for an integer ``s >= p - 1`` this is also what the
  equation asks of the coefficients before it;
- for an integer ``s >= p - 1`` one constant is left, the coefficient
  ``kappa`` of ``w**s`` of ``R``.

So the expansion is first written for the function ``G`` with a lower
parameter ``b`` raised by an integer ``N`` such that its excess ``s + N``
is above ``p - 2`` (at least ``p - 1`` for an integer one), where the
recurrences of the equation give every coefficient from these, and ``F``
is ``prod((theta + b + i)/(b + i), i = 0..N-1)`` of it (the contiguous
relation ``(theta + b)*hyper(ap, (..., b + 1), z) = b*hyper(ap, (..., b),
z)``), term by term. For an integer excess ``kappa`` follows from the
constant of the function ``B`` of the excess 0 in the same family (an
upper parameter raised for a positive ``s``, by ``(theta + a)*hyper((a,
...), bq, z) = a*hyper((a + 1, ...), bq, z)``): for ``p = 3`` Bühring's
([Buehring]_, (4.6)), for ``p > 3`` the series below. (Should that
constant fail, the terms which do not depend on ``kappa`` are given:
those of the exponents below ``max(s, 0)``, with every logarithmic one.)

Bühring's method does not give the constant for ``p > 3`` as a value of
a hypergeometric function at 1: it writes the function as a series of
Gauss functions (Gauss's sum turns ``gamma(a + n)/(gamma(b + n)*gamma(c +
n))`` into ``sum((b - a)_k*(c - a)_k/(k!*gamma(b + c - a + n + k)))``,
once for each upper parameter beyond the second), and the constant of
the function of the excess 0 is

``2*psi(1) - psi(a1) - psi(a2) + sum(A(k)*(k - 1)!/((a1)_k*(a2)_k), (k, 1, oo))``

with ``A(k) = (b1 - a3)_k*(b2 - a3)_k/k!`` for ``p = 3``, which makes
the series a 4F3 at 1 (the formula above), but for ``p = 4``

``A(k) = sum((b3 - a4)_j*(b2 - a4)_j*(b2 + b3 - a4 - a3 + j)_(k - j)*(b1 - a3)_(k - j)/(j!*(k - j)!), (j, 0, k))``,

a sum of ``k + 1`` terms (``p - 3`` nested sums in general): a double
hypergeometric series at ``(1, 1)``, whose terms decrease like ``k**(-1
- a)`` only.

The constant for every ``p`` is a single series: with ``t(n)`` the
coefficients of the series at 0 of a function of the excess 0, ``t(n) -
C/n`` is of the order ``n**(-2)`` and, by Abel's theorem,

``hyper(ap, bq, 1 - w) + C*log(w) -> 1 + sum(t(n) - C/n, (n, 1, oo))``,

written ``1 + C*Sum(g(n) - 1/n, (n, 1, oo))`` with the gamma quotients
``g(n) = prod(gamma(n + a))/(prod(gamma(n + b))*gamma(n + 1))``
(:func:`_excess_zero_value`). Its numerical value is not that of
``mpmath.nsum`` (0.9380057 at 40 digits for ``hyper((1/2, 1/3, 3/4,
5/4), (7/6, 1, 2/3), 1 - w)``, whose constant is 0.938004308181564178...:
the function is 0.93800430818 at ``w = 1e-12``) but that of
:func:`sympy_extras.concrete._evalf.gamma_quotient_sum`, which
``Sum.evalf`` calls: the first terms and the expansion of ``g`` in
powers of ``1/n`` (Stirling's series) summed with Hurwitz zeta
functions.

References
==========

.. [BeukersHeckman] F. Beukers, G. Heckman, Monodromy for the
   hypergeometric function nFn-1, Invent. Math. 95 (1989).
.. [Norlund] N. E. Nørlund, Hypergeometric functions, Acta Math. 94 (1955).
.. [Buehring] W. Bühring, Generalized hypergeometric functions at unit
   argument, Proc. Amer. Math. Soc. 114 (1992).
"""

from __future__ import annotations

from fractions import Fraction
from math import factorial, floor
from typing import Final, Optional, Sequence

from sympy_extras.core.add import add
from sympy_extras.core.expr import Expr
from sympy_extras.core.mul import mul
from sympy_extras.core.numbers import Integer, Rational

__all__ = ['Expansion', 'frobenius_at_one']

#: ``(k, family)``: the monomial ``w**k`` (family 0), ``w**k*log(w)`` or ``w**(k + s)`` (family 1)
_Key = tuple[int, int]
#: a combination of monomials
_Row = dict[_Key, Fraction]
#: a combination of the connection constants, by their indices
_Form = dict[int, Fraction]
#: a combination of monomials with such coefficients
_Series = dict[_Key, _Form]

#: the expansions are not computed beyond this many terms of a family
_MAX_TERMS: Final[int] = 48


class Expansion:
    """The terms of an expansion at the singular point 1 below an order
    ``w**n``; ``logarithmic`` when the rest is of the order ``w**n*log(w)``
    and not known to be of the order ``w**n``."""

    def __init__(self, terms: Expr, logarithmic: bool) -> None:
        self.terms: Final[Expr] = terms
        self.logarithmic: Final[bool] = logarithmic


def _fraction(r: Rational) -> Fraction:
    return Fraction(r.p, r.q)


def _rational(f: Fraction) -> Rational:
    return Integer(f.numerator) if f.denominator == 1 else Rational(f.numerator, f.denominator)


def _theta(key: _Key, shift: Optional[Fraction]) -> _Row:
    """``theta = (w - 1)*d/dw`` of a monomial."""
    k, family = key
    if family == 0:
        return {(k, 0): Fraction(k), (k - 1, 0): Fraction(-k)}
    if shift is None:
        return {(k, 1): Fraction(k), (k - 1, 1): Fraction(-k), (k, 0): Fraction(1), (k - 1, 0): Fraction(-1)}
    return {(k, 1): k + shift, (k - 1, 1): -(k + shift)}


def _theta_plus(row: _Row, c: Fraction, shift: Optional[Fraction]) -> _Row:
    """``(theta + c)`` of a combination of monomials."""
    out: _Row = {}
    for key, value in row.items():
        out[key] = out.get(key, Fraction(0)) + c*value
        for image, r in _theta(key, shift).items():
            out[image] = out.get(image, Fraction(0)) + r*value
    return {key: value for key, value in out.items() if value != 0}


class _Equation:
    """The hypergeometric operator ``theta*prod(theta + b - 1) - (1 -
    w)*prod(theta + a)`` on the monomials."""

    def __init__(self, ap: Sequence[Fraction], bq: Sequence[Fraction], shift: Optional[Fraction]) -> None:
        self.ap: Final[tuple[Fraction, ...]] = tuple(ap)
        self.bq: Final[tuple[Fraction, ...]] = tuple(bq)
        self.shift: Final[Optional[Fraction]] = shift
        self._images: Final[dict[_Key, _Row]] = {}

    def image(self, key: _Key) -> _Row:
        known = self._images.get(key)
        if known is not None:
            return known
        first: _Row = _theta_plus({key: Fraction(1)}, Fraction(0), self.shift)
        for b in self.bq:
            first = _theta_plus(first, b - 1, self.shift)
        second: _Row = {key: Fraction(1)}
        for a in self.ap:
            second = _theta_plus(second, a, self.shift)
        out = dict(first)
        for (k, family), value in second.items():
            out[(k, family)] = out.get((k, family), Fraction(0)) - value
            out[(k + 1, family)] = out.get((k + 1, family), Fraction(0)) + value
        out = {image: value for image, value in out.items() if value != 0}
        self._images[key] = out
        return out


def _accumulate(total: _Form, form: _Form, factor: Fraction) -> None:
    for index, value in form.items():
        updated = total.get(index, Fraction(0)) + factor*value
        if updated == 0:
            total.pop(index, None)
        else:
            total[index] = updated


def _residual(equation: _Equation, series: _Series, target: _Key, width: int) -> _Form:
    """The coefficient of the monomial ``target`` in the operator applied
    to ``series``."""
    total: _Form = {}
    for k in range(target[0] - 1, target[0] + width):
        for family in (0, 1):
            form = series.get((k, family))
            if form is None:
                continue
            factor = equation.image((k, family)).get(target)
            if factor is not None:
                _accumulate(total, form, factor)
    return total


def _solve_for(equation: _Equation, series: _Series, key: _Key, p: int) -> bool:
    """Sets the coefficient of the monomial ``key`` from the equation of
    the lowest monomial it reaches; ``False`` at a root of the indicial
    polynomial."""
    target = (key[0] - (p - 1), key[1])
    indicial = equation.image(key).get(target)
    if indicial is None:
        return False
    series.pop(key, None)
    rest = _residual(equation, series, target, p)
    form: _Form = {}
    _accumulate(form, rest, -1/indicial)
    series[key] = form
    return True


def _exponent(key: _Key, shift: Optional[Fraction]) -> Fraction:
    return Fraction(key[0]) + (shift if key[1] == 1 and shift is not None else Fraction(0))


def _contiguous(series: _Series, c: Fraction, shift: Optional[Fraction], bound: Fraction) -> _Series:
    """``(theta + c)/c`` of a series known below the exponent ``bound +
    1``: its terms below ``bound``."""
    out: _Series = {}
    for key, form in series.items():
        for image, r in _theta_plus({key: Fraction(1)}, c, shift).items():
            if _exponent(image, shift) < bound:
                _accumulate(out.setdefault(image, {}), form, r/c)
    return {key: form for key, form in out.items() if form}


def _excess_zero_constant(ap: Sequence[Rational], bq: Sequence[Rational]) -> Optional[Expr]:
    """The constant ``c`` of ``hyper(ap, bq, 1 - w) = -C*log(w) + C*c +
    o(1)`` for a function of the excess 0.

    For a 3F2 ([Buehring]_, (4.6)), with ``a3`` the largest upper
    parameter, which must be positive for the series to converge:

    ``c = 2*psi(1) - psi(a1) - psi(a2) + sum((b1 - a3)_k*(b2 - a3)_k/(k*(a1)_k*(a2)_k), (k, 1, oo))``.

    For ``p > 3`` (and a 3F2 without a positive upper parameter) the
    series of the module docstring: with ``g(n) = prod(gamma(n +
    a))/(prod(gamma(n + b))*gamma(n + 1))``, the coefficients of the
    function over ``C``,

    ``c = 1/C + sum(g(n) - 1/n, (n, 1, oo))``,

    a ``Sum`` whose numerical value is that of
    :func:`sympy_extras.concrete._evalf.gamma_quotient_sum` (the
    expansion of ``g`` in powers of ``1/n``; for ``p = 2`` it is ``2*psi(1)
    - psi(a) - psi(b)``, and it agrees with Bühring's constant for ``p =
    3`` to 40 digits).
    """
    from sympy_extras.functions.special.gamma_functions import digamma
    from sympy_extras.functions.special.hyper import _unit_value
    one = Integer(1)
    if len(ap) == 3 and len(bq) == 2:
        last = max(ap, key=_fraction)
        if last.p > 0:
            others: list[Expr] = list(ap)
            others.remove(last)
            u, v = bq[0] - last, bq[1] - last
            series: Expr = Integer(0)
            if u != 0 and v != 0:
                series = mul(u, v, _unit_value([u + one, v + one, one, one], [others[0] + one, others[1] + one, Integer(2)]),
                             one/mul(others[0], others[1]))
            return add(mul(Integer(2), digamma(one)), -digamma(others[0]), -digamma(others[1]), series)
    if len(ap) < 3 or len(bq) != len(ap) - 1:
        return None
    from sympy_extras.concrete.expr_with_limits import Sum
    from sympy_extras.core.numbers import oo
    from sympy_extras.core.symbol import Symbol
    from sympy_extras.functions.special.gamma_functions import gamma
    index = Symbol('n', integer=True, positive=True)
    quotient = mul(*[gamma(index + a) for a in ap], *[one/gamma(index + b) for b in bq], one/gamma(index + one))
    inverse = mul(*[gamma(a) for a in ap], *[one/gamma(b) for b in bq])
    return add(inverse, Sum(add(quotient, -one/index), (index, one, oo)))


def _excess_zero_value(ap: Sequence[Rational], bq: Sequence[Rational], quotient: Expr) -> Optional[Expr]:
    """``C*c`` with the constant ``c`` of :func:`_excess_zero_constant`
    and ``C = quotient``, the limit of ``hyper(ap, bq, 1 - w) +
    C*log(w)`` at ``w = 0``; with the series of the gamma quotients it
    is written ``1 + C*Sum(...)``."""
    from sympy_extras.concrete.expr_with_limits import Sum
    constant = _excess_zero_constant(ap, bq)
    if constant is None:
        return None
    sums = [term for term in constant.args if isinstance(term, Sum)]
    if len(sums) == 1 and len(constant.args) == 2:
        return add(Integer(1), mul(quotient, sums[0]))
    return mul(quotient, constant)


def _taylor(ap: Sequence[Rational], bq: Sequence[Rational], k: int) -> Expr:
    """The coefficient of ``w**k`` of ``hyper(ap, bq, 1 - w)`` for ``k``
    below the excess."""
    from sympy_extras.functions.combinatorial.factorials import rf
    from sympy_extras.functions.special.hyper import _unit_value
    index = Integer(k)
    value = _unit_value([a + index for a in ap], [b + index for b in bq])
    return mul(value, Integer((-1)**k), *[rf(a, index) for a in ap],
               Integer(1)/mul(Integer(factorial(k)), *[rf(b, index) for b in bq]))


def frobenius_at_one(ap: Sequence[Rational], bq: Sequence[Rational], w: Expr, n: Rational) -> Optional[Expansion]:
    """The terms of the exponents below ``n`` of ``hyper(ap, bq, 1 - w)``
    at ``w = 0`` for ``p = q + 1 > 2`` and rational parameters, none of
    them a nonpositive integer; ``None`` when they are not all known (too
    many terms). For an integer excess the constant which the equation
    leaves is that of the function of the excess 0
    (:func:`_excess_zero_value`)."""
    from sympy_extras.functions.elementary.exponential import log
    from sympy_extras.functions.special.gamma_functions import gamma
    from sympy_extras.functions.special.hyper import _unit_value
    p = len(ap)
    if p < 3 or len(bq) != p - 1:
        return None
    upper = [_fraction(a) for a in ap]
    lower = [_fraction(b) for b in bq]
    if any(c.denominator == 1 and c <= 0 for c in upper + lower):
        return None
    s = sum(lower, Fraction(0)) - sum(upper, Fraction(0))
    integer = s.denominator == 1
    bound = _fraction(n)
    raised = max(range(p - 1), key=lambda j: lower[j])
    b = lower[raised]
    if integer:
        steps = max(0, p - 1 - int(s))
        excess = int(s) + steps
        # (one more term: the logarithmic one at the exponent where the terms end for p > 3)
        known = max(bound + steps + 1, Fraction(excess + 1))
    else:
        steps = max(0, floor(p - 2 - s) + 1)
        excess = 0
        known = bound + steps
    if known - min(Fraction(0), s) > _MAX_TERMS:
        return None
    high = lower[:raised] + [b + steps] + lower[raised + 1:]
    shift: Optional[Fraction] = None if integer else s
    equation = _Equation(upper, high, shift)
    quotient = mul(*[gamma(c) for c in bq])/mul(*[gamma(a) for a in ap])
    high_quotient = quotient
    for i in range(steps):
        high_quotient = mul(_rational(b + i), high_quotient)
    # the connection constants of G (hyper(ap, high, .)) and its series
    values: list[Expr] = []
    series: _Series = {}
    taylor = excess if integer else p - 1
    for k in range(taylor):
        index = Integer(k)
        value = _unit_value([a + index for a in ap], [_rational(c) + index for c in high])
        factor = Fraction((-1)**k, factorial(k))
        for a in upper:
            for i in range(k):
                factor *= a + i
        for c in high:
            for i in range(k):
                factor /= c + i
        values.append(value)
        if Fraction(k) < known:
            series[(k, 0)] = {k: factor}
    kappa = -1
    if integer:
        values.append(high_quotient)
        series[(excess, 1)] = {taylor: Fraction((-1)**(excess + 1), factorial(excess))}
        kappa = taylor + 1
        values.append(Integer(0))
        series[(excess, 0)] = {kappa: Fraction(1)}
        k = excess + 1
        while Fraction(k) < known:
            if not _solve_for(equation, series, (k, 1), p) or not _solve_for(equation, series, (k, 0), p):
                return None
            k += 1
    else:
        values.append(mul(high_quotient, gamma(-_rational(s + steps))))
        series[(steps, 1)] = {taylor: Fraction(1)}
        k = taylor
        while Fraction(k) < known:
            if not _solve_for(equation, series, (k, 0), p):
                return None
            k += 1
        k = steps + 1
        while k + s < known:
            if not _solve_for(equation, series, (k, 1), p):
                return None
            k += 1
    # down to F, keeping the function of the excess 0 on the way
    zero_excess: Optional[_Series] = None
    zero_upper = list(ap)
    zero_lower = list(bq)
    zero_quotient = quotient
    for i in range(steps - 1, -1, -1):
        if integer and int(s) + i + 1 == 0:
            zero_excess = series
            zero_lower[raised] = _rational(b + i + 1)
            for j in range(i + 1):
                zero_quotient = mul(_rational(b + j), zero_quotient)
        known -= 1
        series = _contiguous(series, b + i, shift, known)
    logarithmic = integer
    resolved = False
    if integer:
        if int(s) == 0:
            zero_excess = series
        elif int(s) > 0:
            lifted = max(range(p), key=lambda j: upper[j])
            a = upper[lifted]
            zero_excess = series
            reach = known
            for i in range(int(s)):
                reach -= 1
                zero_excess = _contiguous(zero_excess, a + i, shift, reach)
                zero_quotient = zero_quotient/_rational(a + i)
            zero_upper[lifted] = _rational(a + int(s))
        constant = _excess_zero_value(zero_upper, zero_lower, zero_quotient) if zero_excess is not None else None
        at_zero = zero_excess.get((0, 0), {}) if zero_excess is not None else {}
        weight = at_zero.get(kappa, Fraction(0))
        if constant is not None and weight != 0:
            # kappa from the constant of the function of the excess 0
            solved: _Form = {len(values): 1/weight}
            for position, share_at_zero in at_zero.items():
                if position != kappa:
                    solved[position] = -share_at_zero/weight
            values.append(constant)
            for key in list(series):
                form = series[key]
                share = form.pop(kappa, None)
                if share is not None:
                    _accumulate(form, solved, share)
            resolved = True
        elif p == 3:
            return None
    if integer and not resolved:
        dependent = [key[0] for key, form in series.items() if key[1] == 0 and kappa in form]
        if dependent:
            first = min(dependent)
            if bound > first:
                return None
            if bound == first:
                # the logarithmic term of the exponent of the first coefficient which is not known
                top = series.get((first, 1))
                series = {key: form for key, form in series.items() if key[0] < first}
                if top is not None:
                    series[(first, 1)] = top
                logarithmic = False
                bound = Fraction(first + 1)
    terms: list[Expr] = []
    for key in sorted(series):
        form = series[key]
        if not form or _exponent(key, shift) >= bound:
            continue
        coefficient = add(*[mul(_rational(value), values[index]) for index, value in sorted(form.items())])
        if key[1] == 0 and 0 <= key[0] < s:
            # Taylor's coefficient, with the value of the derivative of the function itself at 1 (the
            # constant is then the value at 1 as Hyper.value_at_one writes it, which it cancels)
            coefficient = _taylor(ap, bq, key[0])
        monomial: Expr
        if key[1] == 0:
            monomial = w**key[0]
        elif shift is None:
            monomial = mul(w**key[0], log(w))
        else:
            monomial = w**_rational(key[0] + shift)
        terms.append(mul(coefficient, monomial))
    return Expansion(add(*terms), logarithmic)
