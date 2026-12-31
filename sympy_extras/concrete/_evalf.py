"""The numerical value of a ``Sum``: SymPy's ``evalf_sum``.

Ported from SymPy's ``sympy.core.evalf`` (``evalf_sum``, ``hypsum``,
``check_convergence``): an infinite sum of a hypergeometric term with
rational ratio is summed directly when it converges geometrically or
faster, by Richardson extrapolation when it converges like a power of
``n``, and SymPy's ``ValueError`` is raised when it diverges
(``Sum(1, (i, 1, oo))`` diverges like ``n^0``). A finite sum of a few
terms is the sum of their values. The other sums are summed by SymPy's
Euler–Maclaurin summation (:func:`euler_maclaurin`, SymPy's
``Sum.euler_maclaurin``): the first terms added one by one, the rest
the integral of the summand (an unevaluated
:class:`~sympy_extras.integrals.integral.Integral`, evaluated by its
quadrature) with the endpoint corrections by the Bernoulli numbers, the
numbers of terms doubled until the first omitted correction is below
``2**-prec``, within the time limit of the settings.

Not in SymPy: the series of quotients of gamma functions less their
equivalents (the coefficients of a hypergeometric series at 1 less
``C/n``), by their expansions in powers of ``1/n``
(:func:`gamma_quotient_sum`); the other infinite series whose terms
decrease geometrically or faster, by their terms at the integers only
(:func:`direct_sum`: Euler–Maclaurin's summation evaluates the summand
between the integers, where ``(-1)**n`` is not real and mpmath's
``hermite(2*n, 1)`` does not converge).

References
==========

.. [1] F. Johansson, mpmath: a Python library for arbitrary-precision
       floating-point arithmetic, http://mpmath.org (``nsum``).
.. [DLMF] NIST Digital Library of Mathematical Functions, 5.11.8
       (Stirling's series of ``log(gamma(z + h))`` with Bernoulli's
       polynomials), 25.11 (the Hurwitz zeta function).
"""
# ---------------------------------------------------------------------
# PORTED FROM SYMPY: sympy/core/evalf.py (evalf_sum, hypsum, check_convergence),
# sympy/concrete/summations.py (Sum.euler_maclaurin) (SymPy 1.14)
# Copyright (c) 2006-2023 SymPy Development Team. BSD 3-clause license,
# see sympy_extras/LICENSE-SymPy.
# Changes: strict typing; mpmath numbers instead of SymPy's mpf tuples;
# None for what SymPy leaves unevaluated (NotImplementedError, NaN).
# ---------------------------------------------------------------------
from __future__ import annotations

from fractions import Fraction
from math import comb
from typing import Callable, Optional

import mpmath

from sympy_extras.core._precision import working_precision

from sympy_extras.core.basic import Basic
from sympy_extras.core.expr import Expr, ExprLike, to_expr
from sympy_extras.core.numbers import Infinity, Integer, NaN, NegativeInfinity, Rational
from sympy_extras.core.symbol import Symbol
from sympy_extras._timeout import Deadline, TimeLimitExceeded, time_limit
from sympy_extras.settings import settings

__all__ = ['evalf_sum', 'hypsum', 'check_convergence', 'Convergence', 'euler_maclaurin', 'direct_sum']

#: SymPy's ``(h, g, p)`` of ``check_convergence``: the factorial rate, the
#: geometric ratio, the polynomial exponent (``None`` when not reached)
Convergence = tuple[int, Optional[Fraction], Optional[Fraction]]

#: the most times the precision of Richardson's extrapolation in
#: :func:`hypsum` is doubled for two values which agree
_RICHARDSON_DOUBLINGS = 6

#: the most terms of a finite sum which are added one by one (SymPy's
#: Euler–Maclaurin summation takes ``2*prec`` terms first)
_DIRECT_TERMS = 2
#: the most terms of a finite sum added one by one in any case (SymPy's
#: Euler-Maclaurin summation of a finite sum of terms which grow again,
#: exp(-i**2) over (-500, 500), integrates over the peak)
_MOST_DIRECT = 4000


#: the most times a hypergeometric sum is summed again with more bits
#: because its terms cancel (one repetition is enough unless the sum is 0)
_CANCELLATIONS = 6
#: the bits by which the error counted for such a sum may exceed the last
#: one asked for (:func:`evalf_sum` asks for ten more than it needs)
_GUARD = 8


def _integer_coefficients(e: Expr, n: Symbol) -> Optional[list[int]]:
    """The coefficients of the polynomial ``e`` in ``n``, highest degree
    first, when they are integers."""
    from sympy_extras.polys.polyerrors import CoercionFailed, PolynomialError
    from sympy_extras.polys.polytools import Poly
    try:
        coeffs = Poly(e, n).all_coeffs()
    except (CoercionFailed, PolynomialError, NotImplementedError, ValueError, TypeError):
        return None
    out: list[int] = []
    for c in coeffs:
        if not isinstance(c, Integer):
            return None
        out.append(c.p)
    return out


def _degree(e: Expr, n: Symbol) -> Optional[int]:
    """The degree in ``n`` of a polynomial with numerical coefficients,
    ``None`` for anything else."""
    from sympy_extras.core.add import Add
    degree = -1
    for t in (e.expand().args if isinstance(e.expand(), Add) else (e.expand(),)):
        if not isinstance(t, Expr):
            return None
        c, k = t.as_coeff_exponent(n)
        if c.has(n) or not c.is_number or not isinstance(k, Integer) or k.p < 0:
            return None
        if c.is_zero is not True:
            degree = max(degree, k.p)
    return degree if degree >= 0 else None


def _factorial_rate_sum(expr: Expr, num: Expr, den: Expr, n: Symbol, prec: int) -> Optional[mpmath.mpf]:
    """The sum over ``n >= 0`` of the term ``expr`` whose ratio ``num/den``
    has numerical coefficients and a denominator of higher degree (a
    convergence like a power of ``1/n!``), term by term at ``prec`` bits;
    ``None`` otherwise."""
    p, q = _degree(num, n), _degree(den, n)
    if p is None or q is None or q <= p:
        return None
    first = expr.subs(n, Integer(0))
    if not isinstance(first, Expr):
        return None
    work = prec + 20
    total: Optional[mpmath.mpf] = None
    for _ in range(_CANCELLATIONS):
        total, lost = _factorial_rate_value(first, num, den, n, work)
        if total is None or lost <= work - prec - 10:
            break
        # the terms cancel: summed again with the bits they lose
        work = prec + 20 + lost
    return total


def _factorial_rate_value(first: Expr, num: Expr, den: Expr, n: Symbol, prec: int
                          ) -> tuple[Optional[mpmath.mpf], int]:
    """The sum of :func:`_factorial_rate_sum` at ``prec`` bits and the
    number of leading bits lost by the cancellation of its terms."""
    from sympy_extras.core.evalf import numeric_value
    with working_precision(prec):
        term = numeric_value(first, prec)
        if term is None or mpmath.im(term) != 0 or term == 0:
            return None, 0
        total = mpmath.mpf(mpmath.re(term))
        current = total
        largest = abs(total)
        bound = mpmath.mpf(5) * mpmath.mpf(2) ** (-prec)
        k = 1
        while abs(current) > bound*max(abs(total), mpmath.ldexp(largest, -prec)):
            a, b = num.subs(n, Integer(k - 1)), den.subs(n, Integer(k - 1))
            if not (isinstance(a, Expr) and isinstance(b, Expr)):
                return None, 0
            va, vb = numeric_value(a, prec), numeric_value(b, prec)
            if va is None or vb is None or vb == 0 or mpmath.im(va) != 0 or mpmath.im(vb) != 0:
                return None, 0
            current = current * mpmath.re(va) / mpmath.re(vb)
            total += current
            largest = max(largest, abs(current))
            k += 1
        lost = max(int(mpmath.mag(largest)) - int(mpmath.mag(total)), 0) if total != 0 else prec
        return +total, lost


def _horner(coeffs: list[int], k: int) -> int:
    value = 0
    for c in coeffs:
        value = value * k + c
    return value


def _has_natural_root(coeffs: list[int]) -> bool:
    """Whether the integer polynomial (highest degree first) vanishes at a
    natural number ``k >= 0`` (they are below Cauchy's bound)."""
    lead = abs(coeffs[0])
    bound = 1 + max((abs(c) for c in coeffs[1:]), default=0) // lead + 1
    return any(_horner(coeffs, k) == 0 for k in range(min(bound, 10**5) + 1))


# PORTED FROM SYMPY: sympy/core/evalf.py:check_convergence
def check_convergence(numer: list[int], denom: list[int]) -> Convergence:
    """``(h, g, p)`` of the ratio ``numer/denom`` of consecutive terms:
    ``h > 0`` convergence like ``1/n!**h``, ``h < 0`` divergence; for
    ``h = 0``, ``|g| > 1`` geometric convergence, ``|g| < 1`` divergence
    (``g < 0`` alternating) and for ``|g| = 1``, ``p > 1`` convergence like
    ``1/n**p``, divergence otherwise."""
    p, q = len(numer) - 1, len(denom) - 1
    rate = q - p
    if rate:
        return rate, None, None
    constant = Fraction(denom[0], numer[0])
    if abs(constant) != 1:
        return rate, constant, None
    if p == q == 0:
        return rate, constant, Fraction(0)
    # the terms decay like n**(-p) with p = d1/d0 - n1/n0, for the ratio
    # (n0*k**q + n1*k**(q - 1) + ...)/(d0*k**q + d1*k**(q - 1) + ...); SymPy's
    # (d1 - n1)/d0 takes n0 = d0, and got the sign of n1 wrong for an
    # alternating series (n0 = -d0): the divergent sum of
    # (-1)**k*(k + 3)/(k + 2) was 1.30685281944005, and the convergent one
    # of (-1)**k/(k - 1/2) raised "Sum diverges" (sympy/sympy#32058 SC2)
    return rate, constant, Fraction(denom[1], denom[0]) - Fraction(numer[1], numer[0])


# PORTED FROM SYMPY: sympy/core/evalf.py:hypsum
def hypsum(expr: Expr, n: Symbol, start: int, prec: int) -> Optional[mpmath.mpf]:
    """The sum over ``n >= start`` of the hypergeometric term ``expr`` at
    ``prec`` bits; ``None`` when the ratio of its terms is not a quotient
    of integer polynomials or its first term not rational (SymPy's
    ``NotImplementedError``), and for terms decaying like a fractional
    power of ``1/n`` (Richardson's extrapolation, which assumes integer
    powers, gives wrong digits there: see docs/conventions.md, "Numerical
    values of slowly converging alternating series"). Raises SymPy's
    ``ValueError`` when the sum diverges: an alternating series converges
    when its terms tend to 0."""
    from sympy_extras.concrete.gosper import hypersimp
    if start:
        shifted = expr.subs(n, n + start)
        assert isinstance(shifted, Expr)
        expr = shifted
    hs = hypersimp(expr, n)
    if hs is None:
        return None
    num, den = hs.as_numer_denom()
    numer, denom = _integer_coefficients(num, n), _integer_coefficients(den, n)
    if numer is None or denom is None:
        # SymPy truncates the values of irrational coefficients to
        # integers (its sum of pi**n/n! is exp(3)): a ratio of numerical
        # polynomials converging like a factorial is summed numerically
        return _factorial_rate_sum(expr, num, den, n, prec)
    if not numer or not denom or numer[0] == 0 or denom[0] == 0:
        return None
    h, g, p = check_convergence(numer, denom)
    if h < 0:
        raise ValueError("Sum diverges like (n!)^%i" % (-h))
    if _has_natural_root(denom):
        # the ratio of the terms has a pole at a natural number (a zero
        # first term: SymPy's hypsum divides by zero on i**2/(i**4 + 1)
        # from 0, sympy-extras#25): summed by Euler-Maclaurin instead
        return None
    eterm = expr.subs(n, Integer(0))
    if not isinstance(eterm, Rational):
        return None
    tp, tq = eterm.p, eterm.q
    if h > 0 or (g is not None and abs(g) > 1):
        # direct summation if geometric or faster (fixed point, as SymPy);
        # the error of the sum is counted, and the summation repeated with
        # the bits which the terms have lost by cancelling: the sum of
        # (-100)**n/n! was -9.9e-44, exp(-100) is 3.7e-44
        tail = 5 if g is None else int(5 / (1 - 1/abs(g))) + 5
        work = prec
        for _ in range(_CANCELLATIONS):
            term = (tp << work) // tq
            s = term
            error = 1
            total_error = error + tail
            k = 1
            while abs(term) > 5:
                a, b = _horner(numer, k - 1), _horner(denom, k - 1)
                term *= a
                term //= b
                s += term
                error = error*abs(a)//abs(b) + 2
                total_error += error
                k += 1
            missing = total_error.bit_length() + prec - abs(s).bit_length()
            if missing <= _GUARD:
                break
            work += missing
        return mpmath.mpf(s) * mpmath.mpf(2) ** (-work)
    assert g is not None
    alt = g < 0
    if abs(g) < 1:
        raise ValueError("Sum diverges like (%i)^n" % int(abs(1 / g)))
    assert p is not None
    # (an alternating series converges when its terms tend to 0, p > 0; SymPy
    # takes p < 1 for divergence in both cases)
    if p <= 0 or (p <= 1 and not alt):
        raise ValueError("Sum diverges like n^%i" % int(-p))
    if p.denominator != 1:
        # Richardson's extrapolation takes the partial sums for a series in
        # integer powers of 1/n: with terms like n**(-3/2) (binomial(2*n,
        # n)/(4**n*(n + 1))) the values never agreed and the loop below did
        # not end; left to the gamma quotients (gamma_quotient_sum)
        return None
    # polynomial convergence: Richardson extrapolation, at quadruple
    # precision and doubling it until two answers agree to the digits
    vold: Optional[str] = None
    v = mpmath.mpf(0)
    ndig = max(1, int(mpmath.libmp.prec_to_dps(prec)))
    for _ in range(_RICHARDSON_DOUBLINGS):
        prec2 = 4 * prec
        terms = [(tp << prec2) // tq]

        def summand(kk: mpmath.mpf) -> mpmath.mpf:
            k = int(kk)
            if k:
                terms[0] *= _horner(numer, k - 1)
                terms[0] //= _horner(denom, k - 1)
            return mpmath.mpf(terms[0]) * mpmath.mpf(2) ** (-prec2)

        with working_precision(prec):
            v = mpmath.nsum(summand, [0, mpmath.inf], method='richardson')
        vf = mpmath.nstr(v, ndig)
        if vold is not None and vold == vf:
            return v
        prec += prec
        vold = vf
    return None


def _bernoulli_numbers(count: int) -> list[Fraction]:
    """``B_0, ..., B_count`` (``B_1 = -1/2``), by their recurrence."""
    numbers = [Fraction(1)]
    for m in range(1, count + 1):
        numbers.append(-sum((comb(m + 1, j)*numbers[j] for j in range(m)), Fraction(0))/(m + 1))
    return numbers


def _bernoulli_polynomial(k: int, x: Fraction, numbers: list[Fraction]) -> Fraction:
    total = Fraction(0)
    power = Fraction(1)
    for j in range(k, -1, -1):
        total += comb(k, j)*numbers[j]*power
        power *= x
    return total


def _series_product(a: list[Fraction], b: list[Fraction]) -> list[Fraction]:
    size = min(len(a), len(b))
    return [sum((a[j]*b[k - j] for j in range(k + 1)), Fraction(0)) for k in range(size)]


class _PowerTail:
    """A term of a summand in its asymptotic form ``coefficient*n**exponent*
    sum(series[k]/n**k)`` at infinity, with ``reach`` the largest shift of
    a gamma function or root of the denominator in it (the expansion is
    used beyond it)."""

    def __init__(self, coefficient: Expr, exponent: Fraction, series: list[Fraction], reach: int) -> None:
        self.coefficient = coefficient
        self.exponent = exponent
        self.series = series
        self.reach = reach


def _fraction_of(e: Expr) -> Optional[Fraction]:
    return Fraction(e.p, e.q) if isinstance(e, Rational) else None


def _rational_coefficients(e: Expr, n: Symbol) -> Optional[list[Fraction]]:
    """The coefficients of the polynomial ``e`` in ``n``, highest degree
    first, when they are rational numbers."""
    from sympy_extras.polys.polyerrors import BasePolynomialError
    from sympy_extras.polys.polytools import Poly
    try:
        coeffs = Poly(e, n).all_coeffs()
    except (BasePolynomialError, NotImplementedError, ValueError, TypeError):
        return None
    out: list[Fraction] = []
    for c in coeffs:
        value = _fraction_of(c)
        if value is None:
            return None
        out.append(value)
    return out


class _GammaTerm:
    """A term ``coefficient*numerator/denominator*prod(gamma(n + a)**m)``
    of a summand with polynomials in ``n``, ``shifts`` the pairs ``(a,
    m)``, the sum of the ``m`` being 0."""

    def __init__(self, coefficient: Expr, shifts: list[tuple[Expr, int]], numerator: Expr, denominator: Expr) -> None:
        self.coefficient = coefficient
        self.shifts = shifts
        self.numerator = numerator
        self.denominator = denominator

    @property
    def rational(self) -> bool:
        """Whether the shifts are rational numbers."""
        return all(isinstance(shift, Rational) for shift, _ in self.shifts)


def _constant_shift(argument: Basic, n: Symbol) -> Optional[Expr]:
    """``argument - n`` when it is a real number."""
    if not isinstance(argument, Expr):
        return None
    shift = (argument - n).expand()
    return shift if shift.is_number and shift.is_real is True else None


def _gamma_term(term: Expr, n: Symbol) -> Optional[_GammaTerm]:
    """The parts of a term, ``None`` for another one. Factorials and
    rising factorials ``rf(a, n)`` are gamma functions."""
    from sympy_extras.core.mul import Mul, mul
    from sympy_extras.core.power import Pow
    from sympy_extras.functions.combinatorial.factorials import Factorial, RisingFactorial
    from sympy_extras.functions.special.gamma_functions import Gamma, gamma
    coefficient, dependent = term.as_independent(n, as_Add=False)
    shifts: list[tuple[Expr, int]] = []
    rational: list[Expr] = []
    for factor in Mul.make_args(dependent):
        base, exponent = factor, 1
        if isinstance(factor, Pow) and isinstance(factor.exp, Integer):
            base, exponent = factor.base, factor.exp.p
        shift: Optional[Expr] = None
        if isinstance(base, Gamma) and len(base.args) == 1:
            shift = _constant_shift(base.args[0], n)
        elif isinstance(base, Factorial):
            shift = _constant_shift(base.args[0] + 1, n)
        elif isinstance(base, RisingFactorial) and base.args[1] == n:
            shift = _constant_shift(base.args[0] + n, n)
            if shift is not None:
                if isinstance(shift, Integer) and shift.p <= 0:
                    return None
                coefficient = coefficient/gamma(base.args[0])**exponent
        if shift is None:
            if base.atoms(Gamma, Factorial, RisingFactorial):
                return None
            rational.append(factor)
        else:
            shifts.append((shift, exponent))
    if sum(exponent for _, exponent in shifts) != 0:
        return None
    rest = mul(*rational)
    if not rest.is_rational_function(n):
        return None
    numerator, denominator = rest.as_numer_denom()
    return _GammaTerm(coefficient, shifts, numerator, denominator)


def _power_tail(term: Expr, n: Symbol, order: int, numbers: list[Fraction]) -> Optional[_PowerTail]:
    """The asymptotic form of a term ``c*R(n)*prod(gamma(n + a))/prod(
    gamma(n + b))`` with as many gamma functions above as below, rational
    shifts and a rational function ``R`` with rational coefficients, to
    ``order`` terms, from Stirling's series ([DLMF]_ 5.11.8)

    ``log(gamma(n + a)) ~ (n + a - 1/2)*log(n) - n + log(2*pi)/2 + sum((-1)**(k + 1)*B_(k+1)(a)/(k*(k + 1)*n**k))``

    with Bernoulli's polynomials; ``None`` for another term. Factorials
    and rising factorials ``rf(a, n)`` are gamma functions."""
    parts = _gamma_term(term, n)
    if parts is None:
        return None
    coefficient = parts.coefficient
    shifts: list[tuple[Fraction, int]] = []
    for a, exponent in parts.shifts:
        shift = _fraction_of(a)
        if shift is None:
            return None
        shifts.append((shift, exponent))
    numerator, denominator = parts.numerator, parts.denominator
    above = _rational_coefficients(numerator, n)
    below = _rational_coefficients(denominator, n)
    if above is None or below is None or not above or not below or above[0] == 0 or below[0] == 0:
        return None
    # the rational function: n**(deg above - deg below) times a series in 1/n
    quotient: list[Fraction] = []
    remainder = above + [Fraction(0)]*order
    for k in range(order):
        q = remainder[k]/below[0]
        quotient.append(q)
        for j, c in enumerate(below):
            if k + j < len(remainder):
                remainder[k + j] -= q*c
    power = Fraction(len(above) - len(below)) + sum((shift*exponent for shift, exponent in shifts), Fraction(0))
    # the gamma functions: n**(sum of the shifts) times the exponential of a series in 1/n
    logarithm = [Fraction(0)]*order
    for k in range(1, order):
        total = sum((exponent*_bernoulli_polynomial(k + 1, shift, numbers) for shift, exponent in shifts), Fraction(0))
        logarithm[k] = Fraction((-1)**(k + 1), k*(k + 1))*total
    exponential = [Fraction(1)] + [Fraction(0)]*(order - 1)
    for k in range(1, order):
        exponential[k] = sum((m*logarithm[m]*exponential[k - m] for m in range(1, k + 1)), Fraction(0))/k
    reach = max([abs(int(shift)) + 1 for shift, _ in shifts] + [0])
    # (the roots of the denominator are below the sum of the moduli of its coefficients over the leading one)
    reach = max(reach, int(sum((abs(c) for c in below), Fraction(0))/abs(below[0])) + 1)
    # (the rational number of the coefficient goes to the series: the terms of one group cancel exactly)
    number, symbolic = coefficient.as_coeff_Mul()
    scale = _fraction_of(number)
    series = _series_product(quotient, exponential)
    if scale is None:
        if number.is_negative is True:
            # (a float: its sign, so that C*g(n) and -C/n are terms of one group)
            return _PowerTail(-coefficient, power, [-c for c in series], reach)
        return _PowerTail(coefficient, power, series, reach)
    return _PowerTail(symbolic, power, [scale*c for c in series], reach)


class _RealTail:
    """A term as :class:`_PowerTail` with real shifts: the exponent and
    the first coefficients exact, ``exact[k]`` that of ``1/n**k``, all the
    coefficients to a precision."""

    def __init__(self, coefficient: Expr, exponent: Expr, exact: list[Expr], series: list[mpmath.mpf],
                 reach: int) -> None:
        self.coefficient = coefficient
        self.exponent = exponent
        self.exact = exact
        self.series = series
        self.reach = reach


def _real_tail(part: _GammaTerm, n: Symbol, order: int, numbers: list[Fraction], wp: int) -> Optional[_RealTail]:
    """:func:`_power_tail` for real shifts, the coefficients of the series
    at ``wp`` bits and exactly for the exponents which do not converge."""
    from sympy_extras.core.evalf import numeric_value
    above = _rational_coefficients(part.numerator, n)
    below = _rational_coefficients(part.denominator, n)
    if above is None or below is None or not above or not below or above[0] == 0 or below[0] == 0:
        return None
    quotient: list[Fraction] = []
    remainder = above + [Fraction(0)]*order
    for k in range(order):
        q = remainder[k]/below[0]
        quotient.append(q)
        for j, c in enumerate(below):
            if k + j < len(remainder):
                remainder[k + j] -= q*c
    exponent: Expr = Integer(len(above) - len(below))
    values: list[tuple[mpmath.mpf, int]] = []
    for shift, m in part.shifts:
        exponent = exponent + m*shift
        value = numeric_value(shift, wp)
        if value is None:
            return None
        values.append((mpmath.re(value), m))
    exponent = exponent.expand()
    size = numeric_value(exponent, wp)
    if size is None:
        return None
    # the number of the exponents k - exponent which are at most 1
    divergent = int(mpmath.floor(mpmath.re(size) + 1 + mpmath.mpf(2)**(-wp//2))) + 1
    if divergent > 8:
        return None
    rational, symbolic = part.coefficient.as_coeff_Mul()
    scale = _fraction_of(rational)
    if scale is None:
        scale, symbolic = Fraction(1), part.coefficient
    # exact: log(n**-exponent*term) = sum(l_k/n**k), then its exponential
    logarithm: list[Expr] = [Integer(0)]
    exponential: list[Expr] = [Integer(1)]
    for k in range(1, max(divergent, 0)):
        total: Expr = Integer(0)
        for shift, m in part.shifts:
            for j in range(k + 2):
                total = total + m*Integer(comb(k + 1, j))*_rational(numbers[j])*shift**(k + 1 - j)
        logarithm.append((Rational((-1)**(k + 1), k*(k + 1))*total).expand())
        exponential.append((sum((m*logarithm[m]*exponential[k - m] for m in range(1, k + 1)), Integer(0))/k).expand())
    exact = [sum((_rational(scale*quotient[j])*exponential[k - j] for j in range(k + 1)), Integer(0)).expand()
             for k in range(max(divergent, 0))]
    # numerically, Bernoulli's polynomials by Horner's rule
    approximate = [mpmath.mpf(0)]
    grown = [mpmath.mpf(1)]
    exact_numbers = [mpmath.mpf(b.numerator)/b.denominator for b in numbers]
    for k in range(1, order):
        added = mpmath.mpf(0)
        for x, m in values:
            power = mpmath.mpf(0)
            for j in range(k + 2):
                power = power*x + comb(k + 1, j)*exact_numbers[j]
            added += m*power
        approximate.append(added*(-1)**(k + 1)/(k*(k + 1)))
        grown.append(mpmath.fsum(m*approximate[m]*grown[k - m] for m in range(1, k + 1))/k)
    scaled = [mpmath.mpf((scale*q).numerator)/(scale*q).denominator for q in quotient]
    series = [mpmath.fsum(scaled[j]*grown[k - j] for j in range(k + 1)) for k in range(order)]
    reach = max([int(abs(x)) + 1 for x, _ in values] + [0])
    reach = max(reach, int(sum((abs(c) for c in below), Fraction(0))/abs(below[0])) + 1)
    return _RealTail(symbolic, exponent, exact, series, reach)


def _rational(q: Fraction) -> Rational:
    return Rational(q.numerator, q.denominator)


def _real_gamma_quotient_sum(function: Expr, parts: list[_GammaTerm], n: Symbol, start: int,
                             prec: int) -> Optional[mpmath.mpc]:
    """:func:`gamma_quotient_sum` with irrational shifts (``gamma(n +
    sqrt(2))``): the coefficients of the expansions are real numbers,
    which are computed at a higher precision; those of the exponents which
    do not converge are exact, and their sum must be proved to be 0."""
    from sympy_extras._numeric import proved_zero
    from sympy_extras.core.evalf import numeric_value
    order = prec//3 + 24
    numbers = _bernoulli_numbers(order + 1)
    wp = prec + 30
    # (the sums of Bernoulli's polynomials lose a few bits by order)
    with working_precision(2*wp + 4*order):
        tails: list[_RealTail] = []
        for part in parts:
            tail = _real_tail(part, n, order, numbers, 2*wp + 4*order)
            if tail is None:
                return None
            tails.append(tail)
        exact: dict[Expr, dict[Expr, Expr]] = {}
        powers: dict[Expr, dict[Expr, mpmath.mpf]] = {}
        for tail in tails:
            for k, c in enumerate(tail.series):
                s = (k - tail.exponent).expand()
                group = powers.setdefault(tail.coefficient, {})
                group[s] = group.get(s, mpmath.mpf(0)) + c
                if k < len(tail.exact):
                    leading = exact.setdefault(tail.coefficient, {})
                    leading[s] = leading.get(s, Integer(0)) + tail.exact[k]
        # the exponents which do not converge, over all the coefficients: (3*sqrt(2) + 1)/(2*n) may cancel
        # the term of 1/n of a quotient of the coefficient 1
        for s in dict.fromkeys(s for leading in exact.values() for s in leading):
            total: Expr = Integer(0)
            for coefficient, leading in exact.items():
                total = total + coefficient*leading.get(s, Integer(0))
            total = total.expand()
            size = numeric_value(total, wp)
            if size is None or abs(size) > mpmath.mpf(2)**(-prec//2):
                return None
            if total.is_zero is not True and proved_zero(total) is not True:
                return None
            for group in powers.values():
                group.pop(s, None)
        sizes: dict[Expr, mpmath.mpf] = {}
        for group in powers.values():
            for s in group:
                at = numeric_value(s, 2*wp)
                if at is None or mpmath.re(at) <= 1:
                    return None
                sizes[s] = mpmath.re(at)
    first = max(start, 1) + max(tail.reach for tail in tails) + prec//3 + 8
    for _ in range(3):
        with working_precision(wp):
            rest = mpmath.mpc(0)
            settled = True
            for coefficient, group in powers.items():
                weight = numeric_value(coefficient, wp)
                if weight is None or not (mpmath.isfinite(mpmath.re(weight)) and mpmath.isfinite(mpmath.im(weight))):
                    return None
                part_sum = _asymptotic_sum(sorted((sizes[s], c) for s, c in group.items()), first, prec)
                if part_sum is None:
                    settled = False
                    break
                rest += weight*part_sum
            if settled:
                for k in range(start, first):
                    term = function.subs(n, Integer(k))
                    number = numeric_value(term, wp) if isinstance(term, Expr) else None
                    if number is None or not (mpmath.isfinite(mpmath.re(number)) and mpmath.isfinite(mpmath.im(number))):
                        return None
                    rest += number
                return rest
        first *= 2
    return None


def _asymptotic_sum(terms: list[tuple[mpmath.mpf, mpmath.mpf]], first: int, prec: int) -> Optional[mpmath.mpf]:
    """``sum(c*zeta(s, first))`` over the pairs ``(s, c)`` in the order of
    ``s``, an asymptotic series, until its terms are below ``2**-prec``;
    ``None`` when they grow before."""
    eps = mpmath.mpf(2)**(-prec - 8)
    total = mpmath.mpf(0)
    small = 0
    smallest: Optional[mpmath.mpf] = None
    # (the coefficients which have cancelled, but for the rounding, are left out)
    kept = [k for k, (_, c) in enumerate(terms) if abs(c) >= eps*eps]
    # an expansion which ends (1/n**3, a quotient of gamma functions which is a polynomial) is its sum
    ends = not kept or len(terms) - 1 - kept[-1] >= max(8, len(terms)//4)
    for k in kept:
        s, c = terms[k]
        piece = c*mpmath.zeta(s, first)
        size = abs(piece)
        if smallest is not None and size > 4*smallest and smallest <= eps:
            return total
        total += piece
        smallest = size if smallest is None else min(smallest, size)
        # (two in a row: one coefficient may be small)
        small = small + 1 if size <= eps*mpmath.mpf(2)**-20 else 0
        if small == 2:
            return total
    return total if ends or (smallest is not None and smallest <= eps) else None


def gamma_quotient_sum(function: Expr, n: Symbol, start: int, prec: int) -> Optional[mpmath.mpc]:
    """The sum over ``n >= start`` of a combination of terms
    ``c*R(n)*prod(gamma(n + a))/prod(gamma(n + b))`` (as many gamma
    functions above as below, real shifts, ``R`` a rational function
    with rational coefficients, ``c`` without ``n``) which is of the
    order ``n**-s`` with ``s > 1`` once the leading terms have cancelled,
    as the coefficients of a hypergeometric series at 1 less their
    equivalent ``C/n`` are; ``None`` for another summand, or when the
    cancellation is not exact.

    The first terms are added one by one, the rest is the sum of the
    asymptotic expansion in powers of ``1/n``, exact in the rational
    numbers (:func:`_power_tail`), term by term: ``sum(n**-s, n >= N) =
    zeta(s, N)`` (Hurwitz), ``N`` growing with the precision so that the
    terms of the expansion, which is asymptotic, fall below ``2**-prec``
    before they grow. Richardson's extrapolation (``mpmath.nsum``) is
    wrong in the sixth digit on such a series.

    Examples
    ========

    >>> from sympy_extras.core import Rational, Symbol
    >>> from sympy_extras.functions import gamma
    >>> from sympy_extras.concrete._evalf import gamma_quotient_sum
    >>> n = Symbol('n', integer=True)
    >>> half = Rational(1, 2)
    >>> print(gamma_quotient_sum(gamma(n + half)**2/gamma(n + 1)**2 - 1/n, n, 1, 53).real)  # 4*log(2) - pi
    -0.369003931350012
    """
    from sympy_extras.core.add import Add
    from sympy_extras.core.evalf import numeric_value
    if prec > 20000:
        return None
    order = prec//3 + 24
    numbers = _bernoulli_numbers(order + 1)
    # (a product as it is when it is one term: expand() multiplies the denominator out, gamma functions and all)
    terms = Add.make_args(function)
    parts = [_gamma_term(term, n) for term in terms]
    if len(terms) == 1 and parts[0] is None:
        terms = Add.make_args(function.expand())
        parts = [_gamma_term(term, n) for term in terms]
    if any(part is not None and not part.rational for part in parts):
        known = [part for part in parts if part is not None]
        return _real_gamma_quotient_sum(function, known, n, start, prec) if len(known) == len(parts) else None
    groups: dict[Expr, dict[Fraction, Fraction]] = {}
    reach = 0
    for term in terms:
        tail = _power_tail(term, n, order, numbers)
        if tail is None:
            return None
        reach = max(reach, tail.reach)
        powers = groups.setdefault(tail.coefficient, {})
        for k, c in enumerate(tail.series):
            s = Fraction(k) - tail.exponent
            powers[s] = powers.get(s, Fraction(0)) + c
    for powers in groups.values():
        if any(c != 0 and s <= 1 for s, c in powers.items()):
            # divergent, or convergent by a cancellation between different coefficients
            return _real_gamma_quotient_sum(function, [part for part in parts if part is not None], n, start, prec)
    wp = prec + 30
    first = max(start, 1) + reach + prec//3 + 8
    for _ in range(3):
        with working_precision(wp):
            eps = mpmath.mpf(2)**(-prec - 8)
            total = mpmath.mpc(0)
            settled = True
            for coefficient, powers in groups.items():
                weight = numeric_value(coefficient, wp)
                if weight is None or not (mpmath.isfinite(mpmath.re(weight)) and mpmath.isfinite(mpmath.im(weight))):
                    return None
                smallest: Optional[mpmath.mpf] = None
                part = mpmath.mpf(0)
                ordered = sorted(powers)
                # an expansion which ends (the gamma functions cancel next to a polynomial in 1/n): its
                # last coefficients are 0, and the sum of its terms is the tail itself
                trailing = 0
                while trailing < len(ordered) and powers[ordered[len(ordered) - 1 - trailing]] == 0:
                    trailing += 1
                ends = trailing >= max(8, len(ordered)//4)
                for s in ordered:
                    c = powers[s]
                    if c == 0:
                        continue
                    piece = mpmath.mpf(c.numerator)/c.denominator*mpmath.zeta(mpmath.mpf(s.numerator)/s.denominator, first)
                    size = abs(piece)
                    if smallest is not None and size > 4*smallest and smallest <= eps:
                        break
                    part += piece
                    smallest = size if smallest is None else min(smallest, size)
                    if size <= eps*mpmath.mpf(2)**-20:
                        break
                if smallest is not None and smallest > eps and not ends:
                    settled = False
                total += weight*part
            if settled:
                for k in range(start, first):
                    value = function.subs(n, Integer(k))
                    number = numeric_value(value, wp) if isinstance(value, Expr) else None
                    if number is None or not (mpmath.isfinite(mpmath.re(number)) and mpmath.isfinite(mpmath.im(number))):
                        return None
                    total += number
                return total
        first *= 2
    return None


def _fastlog(x: mpmath.mpf) -> int:
    """SymPy's ``fastlog``: the exponent plus the bit count, an estimate
    of ``log2(|x|)``."""
    if x == 0:
        return -(10**9)
    sign, man, exp, bc = x._mpf_
    return int(exp) + int(bc)


# PORTED FROM SYMPY: sympy/core/evalf.py:evalf_sum
def evalf_sum(function: Expr, i: Symbol, a: Expr, b: Expr, prec: int) -> Optional[mpmath.mpc]:
    """The value of ``Sum(function, (i, a, b))`` at ``prec`` bits, ``None``
    when not decided here. Raises SymPy's ``ValueError`` for a divergent
    infinite hypergeometric sum.

    Examples
    ========

    >>> from sympy_extras.core import Symbol, Integer, oo
    >>> from sympy_extras.functions import factorial
    >>> i = Symbol('i', integer=True)
    >>> print(evalf_sum(1/factorial(i), i, Integer(0), oo, 53).real)
    2.71828182845905
    >>> print(evalf_sum(1/i**2, i, Integer(1), oo, 53).real)
    1.64493406684823
    >>> evalf_sum(Integer(1), i, Integer(1), oo, 53)
    Traceback (most recent call last):
    ...
    ValueError: Sum diverges like n^0
    """
    from sympy_extras.core.evalf import numeric_value, record_cancellation
    if function.is_zero:
        return mpmath.mpc(0)
    if isinstance(b, Infinity) and isinstance(a, Integer):
        prec2 = prec + 10
        v = hypsum(function, i, a.p, prec2)
        if v is not None:
            if v == 0:
                return None
            if _fastlog(v) < -10:
                delta = prec - _fastlog(v)
                again = hypsum(function, i, a.p, delta)
                if again is None:
                    return None
                v = again
            return mpmath.mpc(v)
        # not SymPy's: the gamma quotients less their equivalents, by their expansions at infinity
        quotients = gamma_quotient_sum(function, i, a.p, prec)
        if quotients is not None:
            return quotients
        # not SymPy's: the terms at the integers, for a summand which
        # Euler-Maclaurin's summation would evaluate between them
        start = a.p
        direct = _within_time_limit(lambda: direct_sum(function, i, start, prec))
        if direct is not None:
            return direct
    elif isinstance(a, Integer) and isinstance(b, Integer) and b.p - a.p == -1:
        return mpmath.mpc(0)  # the empty sum (Karr's convention)
    elif isinstance(a, Integer) and isinstance(b, Integer) and 0 <= b.p - a.p < max(_DIRECT_TERMS * prec, _MOST_DIRECT):
        # the terms which the Euler-Maclaurin summation adds one by one
        total = mpmath.mpc(0)
        values: list[mpmath.mpc] = []
        for k in range(a.p, b.p + 1):
            term = function.subs(i, Integer(k))
            if not isinstance(term, Expr):
                return None
            value = numeric_value(term, prec + 10)
            if value is None:
                return None
            total += value
            values.append(value)
        # (the terms (-40)**n/n! cancel: the precision is raised by evalf)
        record_cancellation(values, total, prec)
        return total
    if a.is_extended_real is False or b.is_extended_real is False:
        # (no summation runs to a complex bound: Sum(x, (x, 0, y)).equals(0)
        # tried 17/16 + I/2 for y and did not return)
        return None
    # not SymPy's: within the time limit of the settings (the derivatives of a quotient of gamma functions
    # grow at every order: Sum(gamma(i + 1/2)/(gamma(i + 1)*i**2), (i, 1, oo)).evalf() did not return)
    return _within_time_limit(lambda: _euler_maclaurin_value(function, i, a, b, prec))


def _within_time_limit(summation: Callable[[], Optional[mpmath.mpc]]) -> Optional[mpmath.mpc]:
    """``summation()`` within the time limit of the settings, ``None`` when
    it runs out or mpmath does not converge on a value of the summand
    (``hermite(2*n, 1)`` at ``n = 1/2``: ``NoConvergence``)."""
    deadline: Optional[Deadline] = None
    try:
        with time_limit(settings.timeout, native=True) as deadline:
            return summation()
    except TimeLimitExceeded as expiry:
        if not expiry.expired(deadline):
            raise
        return None
    except mpmath.libmp.NoConvergence:
        return None


#: the terms of a block of :func:`direct_sum`
_BLOCK = 8
#: the consecutive blocks whose largest terms decrease by the ratio
#: :data:`_BLOCK_RATIO` at least before the tail is bounded
_DECREASING_BLOCKS = 4
#: the largest ratio of the largest terms of consecutive blocks
_BLOCK_RATIO = mpmath.mpf(3) / 4
#: the most terms added by :func:`direct_sum`
_MOST_DIRECT_TERMS = 2048
#: the blocks after which :func:`direct_sum` gives up a series whose block
#: ratios stay between 3/4 and 1 (``1/n**2``: Euler and Maclaurin sum it)
_GIVE_UP_BLOCKS = 16
#: the bits of the working precision of :func:`direct_sum` above the
#: precision asked for (the rounding of up to 2048 terms)
_DIRECT_GUARD = 24


def _term_at(function: Expr, i: Symbol, k: int) -> Expr:
    """The term of index ``k`` (unevaluated: ``hermite(160, 1)`` is not
    expanded to an integer before its numerical value is taken; a
    summand with a bound variable of its own by substitution)."""
    from .expr_with_limits import ExprWithLimits
    if function.atoms(ExprWithLimits):
        return _at(function, i, Integer(k))
    rule: dict[Basic, Basic] = {i: Integer(k)}
    return to_expr(function.xreplace(rule))


def direct_sum(function: Expr, i: Symbol, start: int, prec: int) -> Optional[mpmath.mpc]:
    """The value of ``Sum(function, (i, start, oo))`` at ``prec`` bits,
    its terms added one by one, evaluated at the integers only; ``None``
    unless they decrease geometrically or faster.

    The terms are taken in blocks of :data:`_BLOCK`. When the largest
    terms ``m_j`` of the last :data:`_DECREASING_BLOCKS` blocks decrease by
    a ratio ``m_(j+1)/m_j <= rho <= 3/4`` which does not grow, the tail is
    taken as bounded by ``_BLOCK*m_J*rho/(1 - rho)``, the geometric series
    of the blocks after the last one ``J`` (the largest terms of the
    blocks, and not the terms, are compared: a term near a zero of an
    oscillating factor, ``hermite(2*n, 1)``, would stop the ratios of
    consecutive terms), and the sum ends when that bound is below
    ``2**-(prec + 10)`` times the sum. The bound is an extrapolation of the
    ratios seen, which do not grow, and not a proof: a series whose block
    ratios stay between ``3/4`` and ``1`` for :data:`_GIVE_UP_BLOCKS`
    blocks (``Sum(1/n**2, (n, 1, oo))``) is not summed here.
    The terms are evaluated with :data:`_DIRECT_GUARD` more bits; a sum
    which cancels more bits than those is ``None`` (and the cancellation
    is recorded for ``evalf`` to raise the precision).

    Examples
    ========

    >>> from sympy_extras.core import Symbol, oo
    >>> from sympy_extras.concrete.expr_with_limits import Sum
    >>> n = Symbol('n', integer=True, positive=True)
    >>> print(Sum((-1)**(n + 1)/n**n, (n, 1, oo)).evalf())
    0.783430510712134
    """
    from sympy_extras.core.evalf import numeric_value, record_cancellation
    wp = prec + _DIRECT_GUARD
    total = mpmath.mpc(0)
    values: list[mpmath.mpc] = []
    maxima: list[mpmath.mpf] = []
    with working_precision(wp):
        block = mpmath.mpf(0)
        for k in range(start, start + _MOST_DIRECT_TERMS):
            value = numeric_value(_term_at(function, i, k), wp)
            if value is None or not (mpmath.isfinite(mpmath.re(value)) and mpmath.isfinite(mpmath.im(value))):
                return None
            value = mpmath.mpc(value)
            total += value
            values.append(value)
            block = max(block, abs(value))
            if (k - start + 1) % _BLOCK:
                continue
            maxima.append(block)
            block = mpmath.mpf(0)
            if len(maxima) <= _DECREASING_BLOCKS:
                continue
            last = maxima[-_DECREASING_BLOCKS - 1:]
            if any(m == 0 for m in last):
                continue
            ratios = [later / earlier for earlier, later in zip(last, last[1:])]
            rho = max(ratios)
            if len(maxima) >= _GIVE_UP_BLOCKS and all(_BLOCK_RATIO < r <= 1 for r in ratios):
                # slower than geometrically with the ratio 3/4 per block (a
                # power of n, for Euler-Maclaurin; not after the peak of
                # terms which grow first, n**20/2**n)
                return None
            if rho > _BLOCK_RATIO or ratios[-1] > ratios[0] * (1 + mpmath.mpf(1) / 16):
                continue
            tail = _BLOCK * last[-1] * rho / (1 - rho)
            if total == 0 or tail > abs(total) * mpmath.mpf(2)**(-(prec + 10)):
                continue
            record_cancellation(values, total, prec)
            top = max(abs(v) for v in values)
            if _fastlog(top) - _fastlog(abs(total)) > _DIRECT_GUARD - 4:
                return None
            return total
    return None


def _euler_maclaurin_value(function: Expr, i: Symbol, a: Expr, b: Expr, prec: int) -> Optional[mpmath.mpc]:
    """SymPy's Euler-Maclaurin branch of ``evalf_sum``: ``2**k*prec``
    terms directly and as many corrections, ``k = 1, ..., 4``, until the
    estimated error is below ``2**-prec``; ``None`` for a ``NaN`` error
    (SymPy's ``NotImplementedError``) or a value not evaluable.

    Not SymPy's: the value has no digit below its error. The error is
    absolute, so that a small value has fewer good bits than asked: when
    the error reached ``2**-prec``, it is summed again with as many more
    bits as are missing, at most :data:`_RESUMMATIONS` times, and a value
    which stays below its error at every precision is ``0`` to within the
    last error: it is ``0`` (the sum of ``(k - 1)/2**k`` from 0, which is
    ``0``, was ``-6.70016296167952e-23``, a rounding of the method printed
    with digits it has not). When the error did not reach ``2**-prec`` (the
    corrections do not converge fast enough), a value below its error is
    ``None`` and another is returned as SymPy does."""
    if isinstance(a, NegativeInfinity):
        return None
    if not _monotone_tail(function, i, a + Integer(2 * prec), b):
        # Euler-Maclaurin's remainder is small only for a summand which
        # does not oscillate nor peak inside the range (SymPy sums
        # exp(-(i - 3)**2) over (-5000, 5000) as its integral, sqrt(pi))
        return None
    work = prec
    for _ in range(_RESUMMATIONS + 1):
        found = _euler_maclaurin_at(function, i, a, b, work)
        if found is None:
            return None
        value, error, converged = found
        size = abs(value)
        below = size <= error
        if error == 0 or (not below and _good_bits(size, error) >= prec - _SLACK_BITS):
            return value
        if not converged:
            # (summed again with more bits, the error would not reach its bound either)
            return None if below else value
        work += (prec if below else prec - _good_bits(size, error)) + 10
    return mpmath.mpc(0) if below else value


#: the most times a sum of Euler and Maclaurin is summed again with more
#: bits for a value which has fewer good bits than asked
_RESUMMATIONS = 2
#: the good bits which a value of Euler and Maclaurin may lack and still be
#: returned (the last digit or two of the ``n`` asked)
_SLACK_BITS = 8


def _good_bits(size: mpmath.mpf, error: mpmath.mpf) -> int:
    """The bits of a value of size ``size`` above its absolute error
    ``error`` (both positive)."""
    return _fastlog(size) - _fastlog(error)


def _euler_maclaurin_at(function: Expr, i: Symbol, a: Expr, b: Expr,
                        prec: int) -> Optional[tuple[mpmath.mpc, mpmath.mpf, bool]]:
    """The value of the sum of Euler and Maclaurin at ``prec`` bits, the
    size of its estimated error (the first correction left out) and
    whether that error is below ``2**-prec``; ``None`` as
    :func:`_euler_maclaurin_value`."""
    from sympy_extras.core.evalf import numeric_value
    eps = Rational(1, 2**prec)
    with working_precision(prec + 10):
        bound = mpmath.mpf(2) ** (-prec)
    s: Expr = Integer(0)
    err_value: Optional[mpmath.mpc] = None
    for k in range(1, 5):
        m = n = 2**k * prec
        found = euler_maclaurin(function, i, a, b, m, n, eps, eval_integral=False)
        if found is None:
            return None
        s, err = found
        if isinstance(err, NaN):
            return None
        err_value = _value3(err)
        if err_value is None:
            return None
        if abs(err_value) <= bound:
            break
    value = numeric_value(s, prec + 10)
    if value is None or err_value is None or not (mpmath.isfinite(mpmath.re(value)) and mpmath.isfinite(mpmath.im(value))):
        return None
    with working_precision(prec + 10):
        error = mpmath.mpf(abs(err_value))
        return value, error, bool(error <= bound)


def _monotone_tail(f: Expr, i: Symbol, lo: Expr, hi: Expr) -> bool:
    """Whether ``|f|`` decreases at sample points of ``(lo, hi)`` (or, for
    a range which ends below ``lo``, of the whole range), real and
    without a change of sign: linearly spaced points for a finite range,
    points at the powers of two from ``lo`` for an infinite one."""
    from sympy_extras.core.symbol import Dummy
    from sympy_extras.integrals.definite import _numeric_function
    t = Dummy('t', real=True)
    g_ = f.subs(i, t)
    if not isinstance(g_, Expr):
        return False
    with working_precision(60):
        try:
            g = _numeric_function(g_, t)
        except (ValueError, TypeError, ZeroDivisionError, OverflowError):
            return False
        from sympy_extras.core.evalf import numeric_value
        start, end = numeric_value(lo, 60), None if isinstance(hi, Infinity) else numeric_value(hi, 60)
        if start is None or (end is None and not isinstance(hi, Infinity)):
            return False
        a0 = mpmath.re(start)
        if end is not None and mpmath.re(end) <= a0:
            return True  # summed directly
        if end is None:
            points = [a0 + 2**j - 1 for j in range(48)]
        else:
            b0 = mpmath.re(end)
            points = [a0 + (b0 - a0) * k / 200 for k in range(201)]
        values: list[mpmath.mpf] = []
        for p in points:
            try:
                v = g(mpmath.mpc(p))
            except (ValueError, TypeError, ZeroDivisionError, OverflowError, mpmath.libmp.NoConvergence):
                return False
            if not mpmath.isfinite(v) or abs(mpmath.im(v)) > abs(mpmath.re(v)) * mpmath.mpf('1e-10'):
                return False
            values.append(mpmath.re(v))
        nonzero = [v for v in values if v != 0]
        if nonzero and not (all(v > 0 for v in nonzero) or all(v < 0 for v in nonzero)):
            return False
        return all(abs(later) <= abs(earlier) * (1 + mpmath.mpf('1e-12')) for earlier, later in zip(values, values[1:]))


def _value3(e: Expr) -> Optional[mpmath.mpc]:
    """SymPy's ``e.evalf(3)``: the value to three digits, the working
    precision doubled until two values agree to them (as SymPy's evalf
    raises it; a correction ``zeta(6) - harmonic(175, 6)`` cancels its
    leading digits); ``None`` for a symbolic or not evaluable ``e``."""
    from sympy_extras.core.evalf import numeric_value
    prec = 40
    try:
        low = numeric_value(e, prec)
        while low is not None and prec < 4000:
            high = numeric_value(e, 2 * prec)
            if high is None:
                return None
            with working_precision(2 * prec):
                if abs(high - low) <= mpmath.mpf('1e-4') * abs(high):
                    return high
            low, prec = high, 2 * prec
        return low
    except (ZeroDivisionError, ValueError, OverflowError, TypeError):
        return None


#: the blocks of the condensed sum of the tail, at most and at least
_CONDENSED = 20
_CONDENSED_LEAST = 5


def _is_less(e: Expr, eps: mpmath.mpf) -> Optional[bool]:
    """``abs(e.evalf(3)) < eps``: ``None`` when ``e`` has no value (SymPy's
    symbolic relational)."""
    value = _value3(e)
    if value is None:
        return None
    if not (mpmath.isfinite(mpmath.re(value)) and mpmath.isfinite(mpmath.im(value))):
        return False
    return bool(abs(value) < eps)


def _negligible_tail(f: Expr, i: Symbol, k: Expr, b: Expr, eps: mpmath.mpf) -> Optional[mpmath.mpf]:
    """A bound below ``eps`` of the sum of the terms from ``f(k)`` on, or
    ``None``. SymPy stops the direct summation at the first term below
    ``eps``, whatever the terms after it: its ``Sum(exp(-i**2), (i, -50,
    50)).evalf()`` is ``0`` (sympy-extras#25), and ``Sum(1/k**2, (k, 1,
    oo))`` with ``eps = 0.1`` was ``49/36``, 0.28 less than the sum, with
    the error 1/16 (sympy/sympy#31288, S3).

    For terms which decrease the sum is at most ``2**j*|f(k + 2**j - 1)|``
    summed over ``j`` (Cauchy's condensation), whose tail is taken as a
    geometric series; a term which is larger than one before it, at these
    points, gives ``None``."""
    total = mpmath.mpf(0)
    before: Optional[mpmath.mpf] = None
    block = mpmath.mpf(0)
    for j in range(_CONDENSED):
        at = k + Integer(2**j - 1)
        if j and (b - at).is_extended_negative is True:
            return total
        value = _value3(_at(f, i, at))
        if value is None or not (mpmath.isfinite(mpmath.re(value)) and mpmath.isfinite(mpmath.im(value))):
            return None
        size = abs(value)
        if before is not None and size > before:
            return None
        last, block = block, 2**j * size
        total += block
        if total >= eps:
            return None
        if j >= _CONDENSED_LEAST and block <= last / 2:
            total += block
            return total if total < eps else None
        before = size
    return None


# PORTED FROM SYMPY: sympy/concrete/summations.py:Sum.euler_maclaurin
def euler_maclaurin(function: Expr, i: Symbol, a: Expr, b: Expr, m: int = 0, n: int = 0, eps: ExprLike = 0,
                    eval_integral: bool = True) -> Optional[tuple[Expr, Expr]]:
    """SymPy's ``Sum(function, (i, a, b)).euler_maclaurin(m, n, eps,
    eval_integral)``: ``(s, e)``, the Euler-Maclaurin approximation with
    ``m`` leading terms summed directly and ``n`` correction terms of the
    tail, and the estimated error (the magnitude of the first omitted
    term). With a nonzero ``eps`` the summation ends when the terms left
    add up to less than ``eps``, their bound being the error, and the
    corrections end as soon as one is below it; a symbolic term, which is
    not compared with ``eps``, ends nothing.

    Examples
    ========

    >>> from sympy_extras.core import Symbol, Integer
    >>> k, a, b = Symbol('k', integer=True), Symbol('a', positive=True), Symbol('b', positive=True)
    >>> s, e = euler_maclaurin(1/k, k, Integer(2), Integer(5))
    >>> s, e
    (7/20 + log(5/2), 7/400)
    >>> print(s.evalf())
    1.26629073187415
    >>> euler_maclaurin(1/k, k, a, b)
    (log(b/a) + 1/(2*b) + 1/(2*a), Abs(1/(12*b**2) - 1/(12*a**2)))
    >>> euler_maclaurin(k, k, Integer(2), b)
    (b**2/2 + b/2 - 1, 0)
    """
    from sympy_extras.core.add import add
    from sympy_extras.core.symbol import Dummy
    from sympy_extras.functions import abs_, bernoulli, factorial
    from sympy_extras.integrals.integral import Integral
    eps_e = to_expr(eps)
    eps_value = _value3(eps_e)
    eps_zero = eps_value is None or eps_value == 0
    eps_mpf = mpmath.mpf(0) if eps_value is None else mpmath.mpf(abs(eps_value))
    f = function
    if (a - b).is_extended_positive is True:
        if (a - b) == Integer(1):
            return Integer(0), Integer(0)
        a, b = b + 1, a - 1
        f = -f
    s: Expr = Integer(0)
    if m:
        if isinstance(a, Integer) and isinstance(b, Integer):
            m = min(m, b.p - a.p + 1)
        if eps_zero or f.is_polynomial(i) is True:
            s = add(*[_at(f, i, a + Integer(k)) for k in range(m)])
        else:
            for k in range(m):
                term = _at(f, i, a + Integer(k))
                if term != 0 and _is_less(term, eps_mpf) is True:
                    left = _negligible_tail(f, i, a + Integer(k), b, eps_mpf)
                    if left is not None:
                        return s, to_expr(float(left)) if left > mpmath.mpf(10)**(-300) else eps_e
                s = s + term
        if (b - a + 1) == Integer(m):
            return s, Integer(0)
        a = a + Integer(m)
    x = Dummy('x')
    integrand = _at(f, i, x)
    integral: Expr = Integral(integrand, x, a, b)
    if eval_integral:
        integral = integral.doit()
    s = s + integral

    def fpoint(e: Expr) -> tuple[Expr, Expr]:
        if isinstance(b, Infinity):
            return _at(e, i, a), Integer(0)
        return _at(e, i, a), _at(e, i, b)
    fa, fb = fpoint(f)
    iterm = (fa + fb) / 2
    g = f.diff(i)
    term = Integer(0)
    for k in range(1, n + 2):
        ga, gb = fpoint(g)
        term = bernoulli(2 * k) / factorial(2 * k) * (gb - ga)
        if k > n:
            break
        if not eps_zero and term != 0:
            value = _value3(term)
            if value is not None and (mpmath.isnan(mpmath.re(value)) or mpmath.isnan(mpmath.im(value))):
                from sympy_extras.core.numbers import nan
                return nan, nan
            if value is not None and abs(value) < eps_mpf:
                break
        s = s + term
        g = g.diff(i, i)
    return s + iterm, abs_(term)


def _at(e: Expr, i: Symbol, value: Expr) -> Expr:
    out = e.subs(i, value)
    if not isinstance(out, Expr):
        raise TypeError("the substitution made %s a non-expression" % (e,))
    return out
