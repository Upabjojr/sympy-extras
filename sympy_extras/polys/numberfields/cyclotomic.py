r"""Minimal polynomials of numbers of a cyclotomic field.

An expression built by sums, products and integer powers from the
rationals, $i$, the square roots of rationals, the golden ratio and the
trigonometric functions ($\cos$, $\sin$, $\tan$, $\sec$, $\csc$, $\cot$)
and $\exp(i \pi \cdot)$ at rational multiples of $\pi$ lies in a
cyclotomic field $\mathbb{Q}(\zeta_N)$: $e^{i \pi p/q} = \zeta_N^{p N/(2
q)}$ when $2 q \mid N$, $\cos$ and $\sin$ are $(z \pm z^{-1})/2$ and $(z -
z^{-1})/(2 i)$, $i = \zeta_N^{N/4}$, and the square root of a prime $p$ is
a Gauss sum [1]_: $\sum_{a=1}^{p-1} \left(\frac{a}{p}\right) \zeta_p^a$ is
$\sqrt{p}$ for $p \equiv 1 \pmod 4$ and $i \sqrt{p}$ for $p \equiv 3
\pmod 4$, and $\sqrt{2} = \zeta_8 + \zeta_8^{-1}$.

The number is computed exactly as a polynomial in $\zeta_N$ of degree
below $\varphi(N)$, reduced modulo the cyclotomic polynomial $\Phi_N$
(an exact zero test: sympy/sympy#31643, where composing the minimal
polynomials of the terms by resultants took minutes on sums of five
terms). Its conjugates are the images under $\zeta_N \mapsto \zeta_N^k$,
$\gcd(k, N) = 1$; their product $\prod_k (x - \sigma_k(\alpha))$, the
characteristic polynomial of $\alpha$, is a power of the minimal
polynomial [2]_. It is computed numerically for the algebraic integer
$D \alpha$ ($D$ the common denominator of the coefficients) and its
integer coefficients are rounded, at a precision above the bound
$(1 + B)^{\varphi(N)}$ of the coefficients ($B$ the sum of the absolute
values of the coefficients of $D \alpha$); the minimal polynomial is its
square-free part. The result is checked numerically against the value of
the expression.

References
==========

.. [1] K. Ireland, M. Rosen, *A Classical Introduction to Modern Number
       Theory*, 2nd ed., Springer, 1990, Chapter 6 (Gauss sums).
.. [2] H. Cohen, *A Course in Computational Algebraic Number Theory*,
       Springer, 1993, Section 4.3 (the characteristic polynomial of an
       element of a number field).
"""
from __future__ import annotations

from fractions import Fraction
from math import gcd, lcm
from typing import Final, Optional

import mpmath

from sympy_extras.core._precision import working_precision
from sympy_extras.core.add import Add
from sympy_extras.core.evalf import numeric_value
from sympy_extras.core.expr import Expr
from sympy_extras.core.mul import Mul, mul
from sympy_extras.core.numbers import GoldenRatioType, ImaginaryUnit, Integer, Pi, Rational
from sympy_extras.core.power import Pow

from ..densearith import dup_mul, dup_quo
from ..densetools import dup_primitive
from ..domains import QQ, ZZ
from ..euclidtools import dup_invert
from ..sqfreetools import dup_sqf_part

__all__ = ['cyclotomic_minimal_polynomial']

#: the largest degree phi(N) of the fields used
MAX_DEGREE: Final = 400


def _rational_multiple_of_pi(argument: Expr, imaginary: bool) -> Optional[Fraction]:
    c, rest = argument.as_coeff_Mul()
    want: Expr = mul(ImaginaryUnit(), Pi()) if imaginary else Pi()
    if isinstance(c, Rational) and rest == want:
        return Fraction(c.p, c.q)
    return None


def _factor(n: int) -> Optional[dict[int, int]]:
    """The prime factors of ``n > 0`` by trial division up to 10**6,
    ``None`` when a larger prime factor is left."""
    factors: dict[int, int] = {}
    d = 2
    while d * d <= n:
        while n % d == 0:
            factors[d] = factors.get(d, 0) + 1
            n //= d
        d += 1 if d == 2 else 2
        if d > 10**6:
            return None
    if n > 1:
        factors[n] = factors.get(n, 0) + 1
    return factors


def _squarefree_primes(r: Fraction) -> Optional[tuple[list[int], Fraction]]:
    """``(primes, s)`` with ``sqrt(|r|) = s*sqrt(prod(primes))``, ``s``
    rational."""
    n = abs(r.numerator) * r.denominator
    factors = _factor(n)
    if factors is None:
        return None
    primes = [p for p, k in factors.items() if k % 2]
    square = 1
    for p, k in factors.items():
        square *= p ** (k // 2)
    return primes, Fraction(square, r.denominator)


def _level(e: Expr) -> Optional[int]:
    """The ``N`` of a cyclotomic field containing ``e``; ``None`` for an
    expression of another shape."""
    from sympy_extras.functions.elementary.exponential import Exp
    from sympy_extras.functions.elementary.trigonometric import Cos, Cot, Csc, Sec, Sin, Tan
    if isinstance(e, Rational):
        return 1
    if isinstance(e, ImaginaryUnit):
        return 4
    if isinstance(e, GoldenRatioType):
        return 5
    if isinstance(e, (Add, Mul)):
        N = 1
        for a in e.args:
            if not isinstance(a, Expr):
                return None
            n = _level(a)
            if n is None:
                return None
            N = lcm(N, n)
        return N
    if isinstance(e, Pow):
        exponent = e.exp
        if isinstance(exponent, Integer):
            return _level(e.base)
        if isinstance(exponent, Rational) and exponent.q == 2 and isinstance(e.base, Rational):
            found = _squarefree_primes(Fraction(e.base.p, e.base.q))
            if found is None:
                return None
            N = 4 if e.base.p < 0 else 1
            for p in found[0]:
                N = lcm(N, 8 if p == 2 else (p if p % 4 == 1 else 4 * p))
            return N
        return None
    if isinstance(e, (Cos, Sin, Tan, Sec, Csc, Cot)):
        c = _rational_multiple_of_pi(e.args[0], False)
        if c is None:
            return None
        N = 2 * c.denominator
        return N if isinstance(e, (Cos, Sec)) else lcm(N, 4)
    if isinstance(e, Exp):
        c = _rational_multiple_of_pi(e.args[0], True)
        return None if c is None else 2 * c.denominator
    return None


def _has_angle(e: Expr) -> bool:
    from sympy_extras.functions.elementary.exponential import Exp
    from sympy_extras.functions.elementary.trigonometric import Cos, Cot, Csc, Sec, Sin, Tan
    if isinstance(e, (Cos, Sin, Tan, Sec, Csc, Cot, Exp)):
        return True
    return any(isinstance(a, Expr) and _has_angle(a) for a in e.args)


def _cyclotomic_polynomial(N: int) -> list[int]:
    """``Phi_N``, highest degree first: the product of ``(x**d - 1)**mu(N/d)``
    over the divisors ``d`` of ``N``."""
    numerator: list[int] = [1]
    denominator: list[int] = [1]
    for d in range(1, N + 1):
        if N % d:
            continue
        m = N // d
        factors = _factor(m)
        assert factors is not None
        if any(k > 1 for k in factors.values()):
            continue
        binomial = [1] + [0] * (d - 1) + [-1]
        if len(factors) % 2 == 0:
            numerator = dup_mul(numerator, binomial, ZZ)
        else:
            denominator = dup_mul(denominator, binomial, ZZ)
    return dup_quo(numerator, denominator, ZZ)


class _Field:
    """``Q(zeta_N)``: elements are the coefficients of a polynomial in
    ``zeta_N`` of degree below ``phi(N)``, lowest degree first."""

    def __init__(self, N: int) -> None:
        self.N: Final = N
        self.modulus: Final = _cyclotomic_polynomial(N)
        phi = self.modulus[::-1]
        self.degree: Final = len(phi) - 1
        n = self.degree
        # zeta**j reduced, for 0 <= j < N
        powers: list[list[int]] = []
        current = [1] + [0] * (n - 1)
        for _ in range(N):
            powers.append(current)
            # times zeta: shift, and reduce zeta**n = -sum(phi_k zeta**k)
            top = current[-1]
            shifted = [0] + current[:-1]
            if top:
                shifted = [s - top * phi[k] for k, s in enumerate(shifted)]
            current = shifted
        self.powers: Final = powers

    def zero(self) -> list[Fraction]:
        return [Fraction(0)] * self.degree

    def constant(self, c: Fraction) -> list[Fraction]:
        return [c] + [Fraction(0)] * (self.degree - 1)

    def zeta(self, k: int) -> list[Fraction]:
        return [Fraction(c) for c in self.powers[k % self.N]]

    def add(self, a: list[Fraction], b: list[Fraction]) -> list[Fraction]:
        return [u + v for u, v in zip(a, b)]

    def scale(self, a: list[Fraction], c: Fraction) -> list[Fraction]:
        return [u * c for u in a]

    def mul(self, a: list[Fraction], b: list[Fraction]) -> list[Fraction]:
        product: dict[int, Fraction] = {}
        for i, u in enumerate(a):
            if not u:
                continue
            for j, v in enumerate(b):
                if v:
                    product[i + j] = product.get(i + j, Fraction(0)) + u * v
        result = self.zero()
        for j, c in product.items():
            if c:
                for k, w in enumerate(self.powers[j % self.N]):
                    if w:
                        result[k] += c * w
        return result

    def inverse(self, a: list[Fraction]) -> Optional[list[Fraction]]:
        """The inverse, by the extended Euclidean algorithm with
        ``Phi_N``; ``None`` for zero."""
        f = a[::-1]
        while f and not f[0]:
            f = f[1:]
        if not f:
            return None
        inverse = dup_invert(f, [Fraction(c) for c in self.modulus], QQ)[::-1]
        return inverse + [Fraction(0)] * (self.degree - len(inverse))

    def power(self, a: list[Fraction], k: int) -> Optional[list[Fraction]]:
        if k < 0:
            inverse = self.inverse(a)
            if inverse is None:
                return None
            a, k = inverse, -k
        result = self.constant(Fraction(1))
        base = a
        while k:
            if k & 1:
                result = self.mul(result, base)
            k >>= 1
            if k:
                base = self.mul(base, base)
        return result

    def sqrt_prime(self, p: int) -> list[Fraction]:
        """The positive square root of the prime ``p``."""
        N = self.N
        if p == 2:
            return self.add(self.zeta(N // 8), self.zeta(-(N // 8)))
        g = self.zero()
        for a in range(1, p):
            legendre = 1 if pow(a, (p - 1) // 2, p) == 1 else -1
            g = self.add(g, self.scale(self.zeta(a * (N // p)), Fraction(legendre)))
        if p % 4 == 1:
            return g
        # g = i sqrt(p)
        return self.mul(g, self.zeta(-(N // 4)))

    def element(self, e: Expr) -> Optional[list[Fraction]]:
        from sympy_extras.functions.elementary.exponential import Exp
        from sympy_extras.functions.elementary.trigonometric import Cos, Cot, Csc, Sec, Sin, Tan
        N = self.N
        if isinstance(e, Rational):
            return self.constant(Fraction(e.p, e.q))
        if isinstance(e, ImaginaryUnit):
            return self.zeta(N // 4)
        if isinstance(e, GoldenRatioType):
            # (1 + sqrt(5))/2
            return self.scale(self.add(self.constant(Fraction(1)), self.sqrt_prime(5)), Fraction(1, 2))
        if isinstance(e, (Add, Mul)):
            values: list[list[Fraction]] = []
            for a in e.args:
                if not isinstance(a, Expr):
                    return None
                v = self.element(a)
                if v is None:
                    return None
                values.append(v)
            result = values[0]
            for v in values[1:]:
                result = self.add(result, v) if isinstance(e, Add) else self.mul(result, v)
            return result
        if isinstance(e, Pow):
            exponent = e.exp
            if isinstance(exponent, Integer):
                base = self.element(e.base)
                return None if base is None else self.power(base, exponent.p)
            if isinstance(exponent, Rational) and exponent.q == 2 and isinstance(e.base, Rational):
                found = _squarefree_primes(Fraction(e.base.p, e.base.q))
                if found is None:
                    return None
                primes, s = found
                root = self.constant(s)
                for p in primes:
                    root = self.mul(root, self.sqrt_prime(p))
                if e.base.p < 0:
                    root = self.mul(root, self.zeta(N // 4))
                return self.power(root, exponent.p)
            return None
        if isinstance(e, (Cos, Sin, Tan, Sec, Csc, Cot)):
            c = _rational_multiple_of_pi(e.args[0], False)
            if c is None:
                return None
            k = c.numerator * (N // (2 * c.denominator))
            z, w = self.zeta(k), self.zeta(-k)
            cos = self.scale(self.add(z, w), Fraction(1, 2))
            sin = self.mul(self.scale(self.add(z, self.scale(w, Fraction(-1))), Fraction(1, 2)), self.zeta(-(N // 4)))
            if isinstance(e, Cos):
                return cos
            if isinstance(e, Sin):
                return sin
            if isinstance(e, Sec):
                return self.inverse(cos)
            if isinstance(e, Csc):
                return self.inverse(sin)
            if isinstance(e, Tan):
                inverse = self.inverse(cos)
                return None if inverse is None else self.mul(sin, inverse)
            inverse = self.inverse(sin)
            return None if inverse is None else self.mul(cos, inverse)
        if isinstance(e, Exp):
            c = _rational_multiple_of_pi(e.args[0], True)
            if c is None:
                return None
            return self.zeta(c.numerator * (N // (2 * c.denominator)))
        return None


def _characteristic_polynomial(field: _Field, a: list[int]) -> Optional[list[int]]:
    """``prod_k (x - a(zeta**k))`` over the units ``k`` modulo ``N``, for
    integer coefficients ``a``: numerically, at a precision above the
    bound of its coefficients, then rounded; ``None`` when a rounding is
    not clean."""
    N, n = field.N, field.degree
    bound = sum(abs(c) for c in a)
    bits = n * (bound + 1).bit_length() + 4 * n.bit_length() + 64
    for prec in (bits, 2 * bits):
        with working_precision(prec):
            omega = [mpmath.expjpi(mpmath.mpf(2 * j) / N) for j in range(N)]
            coefficients = [mpmath.mpc(1)]
            for k in range(1, N):
                if gcd(k, N) != 1:
                    continue
                value = mpmath.mpc(0)
                for j, c in enumerate(a):
                    if c:
                        value += c * omega[(j * k) % N]
                # times (x - value), highest degree first
                shifted = coefficients + [mpmath.mpc(0)]
                for i in range(1, len(shifted)):
                    shifted[i] -= value * coefficients[i - 1]
                coefficients = shifted
            rounded: list[int] = []
            clean = True
            for c in coefficients:
                r = int(mpmath.nint(c.real))
                if abs(c.real - r) > mpmath.mpf(2) ** -20 or abs(c.imag) > mpmath.mpf(2) ** -20:
                    clean = False
                    break
                rounded.append(r)
            if clean:
                return rounded
    return None


def cyclotomic_minimal_polynomial(e: Expr) -> Optional[list[int]]:
    """The minimal polynomial (primitive, positive leading coefficient,
    highest degree first) of a number of a cyclotomic field built from
    angles (see the module); ``None`` when ``e`` has no trigonometric or
    exponential atom, another shape, a field of degree above
    ``MAX_DEGREE``, or when a step fails (the composition by resultants is
    then used).

    >>> from sympy_extras.core import pi, sqrt
    >>> from sympy_extras.functions import cos, sin, tan
    >>> from sympy_extras.polys.numberfields.cyclotomic import cyclotomic_minimal_polynomial
    >>> cyclotomic_minimal_polynomial(tan(9*pi/70) - 4*sin(16*pi/70) + 4*sin(24*pi/70) - 4*sin(32*pi/70) + sqrt(7))
    [1, 0]
    >>> cyclotomic_minimal_polynomial(cos(pi/7) + sqrt(3))
    [64, -64, -624, 432, 1640, -536, -1079]

    ``None`` without an angle (``cos(pi/5)`` is already a radical):

    >>> cyclotomic_minimal_polynomial(cos(pi/5) + sqrt(3)) is None
    True
    """
    if not _has_angle(e):
        return None
    N = _level(e)
    if N is None:
        return None
    if N % 2:
        N *= 2
    factors = _factor(N)
    assert factors is not None
    totient = N
    for p in factors:
        totient = totient // p * (p - 1)
    if totient > MAX_DEGREE:
        return None
    field = _Field(N)
    try:
        value = field.element(e)
    except ZeroDivisionError:
        return None
    if value is None:
        return None
    if not any(value):
        return [1, 0]
    if not any(value[1:]):
        c = value[0]
        return _sign([c.denominator, -c.numerator])
    D = 1
    for c in value:
        D = lcm(D, c.denominator)
    integral = [int(c * D) for c in value]
    charpoly = _characteristic_polynomial(field, integral)
    if charpoly is None:
        return None
    m = dup_sqf_part(charpoly, ZZ)
    # the minimal polynomial of alpha = (D alpha)/D: m(D x)
    d = len(m) - 1
    scaled = [c * D ** (d - i) for i, c in enumerate(m)]
    _, primitive = dup_primitive(scaled, ZZ)
    result = _sign(primitive)
    return result if _vanishes(result, e) else None


def _sign(f: list[int]) -> list[int]:
    return [-c for c in f] if f[0] < 0 else f


def _vanishes(f: list[int], e: Expr) -> bool:
    """Whether ``f`` is numerically zero at ``e`` next to the sizes of its
    terms (a check of the exact computation)."""
    value = numeric_value(e, 256)
    if value is None:
        return False
    with working_precision(256):
        s = mpmath.mpc(0)
        scale = mpmath.mpf(0)
        for c in f:
            s = s * value + c
            scale = scale * abs(value) + abs(c)
        return bool(abs(s) <= scale * mpmath.mpf(2) ** -200)
