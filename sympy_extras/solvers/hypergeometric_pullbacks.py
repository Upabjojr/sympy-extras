"""Second order linear equations solved by Gauss's hypergeometric function
of a rational function: ``y = W(x) 2F1(a, b; c; f(x))`` with ``f`` a
rational function of degree up to six (or ``max_degree``), ``W`` a product
of powers of polynomials and an exponential.

The method
==========

The normal form `z'' = r z` of `a y'' + b y' + c y = 0` (`y = z
e^{-\\int b/(2a)}`) does not change under the products `y \\to e^{\\int u}
y`, so that an equation whose solutions are `W(x)\\,{}_2F_1(f(x))` (`W'/W`
rational) has the normal form of the pullback of Gauss's equation by `f`:
with `R(t)` the invariant of Riemann's equation of exponent differences
`e_0, e_1, e_\\infty` at `0, 1, \\infty`,

.. math::

    r = f'^2 R(f) - \\tfrac12 \\{f, x\\}, \\qquad
    R(t) = \\frac{e_0^2 - 1}{4 t^2} + \\frac{e_1^2 - 1}{4 (t - 1)^2}
         + \\frac{1 + e_\\infty^2 - e_0^2 - e_1^2}{4 t (t - 1)}

(`\\{f, x\\}` the Schwarzian derivative). A point `p` where `f` takes the
value `j \\in \\{0, 1, \\infty\\}` with ramification index `k` has the
exponent difference `k e_j`, a logarithmic one when `e_j` is an integer
(the logarithm of Gauss's equation is pulled back); a critical point of
`f` of index `k` elsewhere has the exponent difference `k` without a
logarithm (an apparent singularity). The only points of the fibres of
`0, 1, \\infty` which are not singular are those with `k e_j = 1`. So:

1. the places of `r` (its irreducible denominators over ``QQ`` and
   infinity) are found with their exponent differences `\\Delta` (their
   squares `1 + 4 A` are rational) and, at the integer ones, whether a
   logarithm occurs (Frobenius' recurrence over `\\mathbb{Q}[x]/(P)`);
2. for each degree `d` the places are distributed over the three fibres
   and the outside (the apparent ones only), with ramification indices,
   so that the exponent differences agree (`\\Delta_p = k_p e_j` in a
   fibre), every fibre has degree `d` with the invisible points (index
   `k_j` where `e_j = 1/k_j`), and the Riemann–Hurwitz formula `2 d - 2 =
   \\sum (k_p - 1)` holds; Gauss equations with reducible monodromy (`e_0
   \\pm e_1 \\pm e_\\infty` an odd integer) are left to Kovacic's
   algorithm;
3. ``f`` is found for such a distribution in one of two ways:

   * when two fibres have no invisible point, ``f = c V_0/V_\\infty`` with
     the products `V_j` of the places of the fibres (to the powers of their
     indices) and only the constant ``c`` unknown, which the identity
     above, written as a polynomial identity in `x`, gives as a common
     root of quadratics;
   * otherwise by the quotient of formal solutions (Imamoglu and van
     Hoeij): at a rational place `p` of the fibre of `0` with a
     non-integer exponent difference (or a logarithmic one, `\\Delta =
     0`), the quotient of the two formal solutions is `q = (x -
     p)^\\Delta U(x)` (or `\\log(x - p) + h(x)`), that of Gauss's equation
     at `0` is `Q = t^{e_0} U_R(t)` (or `\\log t + H(t)`), and `q = \\lambda
     Q(f)`; with `\\Phi(t) = t U_R(t)^{1/e_0}` (`t e^{H(t)}`) and `s(x) =
     (x - p)^k U(x)^{1/e_0}` (`(x - p)^k e^{k h(x)}`) this is `f =
     \\Phi^{-1}(C s(x))` for one unknown constant `C`. The series of `f`
     has coefficients polynomial in `C`; `f = A/B` with `A, B` multiples
     of `V_0, V_\\infty` of bounded degrees (and `B - A` of `V_1`) is a
     linear system whose matrix has entries polynomial in `C`; it has a
     solution only at the common roots of its maximal minors, whose
     rational roots give the candidates;

4. every candidate ``f`` is checked by the identity above, exactly, in
   rational functions over ``QQ``; the solutions are then `y = W(x) u(f)`
   with `u` Kummer's solutions of Gauss's equation and `W = e^{-\\int
   b/(2a)} f'^{-1/2} f^{c/2} (1 - f)^{(a + b + 1 - c)/2}` (times the power
   of `t` or `1 - t` of `u`), computed from its logarithmic derivative as
   powers of irreducible polynomials (`Hermite`'s reduction of the part
   coming from ``b/a``) and the exponential of the rest.

Choices (see ``docs/conventions.md``, *Hypergeometric solutions by
rational pullbacks*): ``f`` has rational coefficients (a pullback defined
over a number field only is not searched); the exponent differences of
Gauss's equation are rational or square roots of rationals; the equation
is the pullback up to products `e^{\\int u}` (projective equivalence):
the transformations `y \\to r_0 y + r_1 y'` which change the exponent
differences by integers are not searched (an equation obtained so is left
to the other methods). Among the six forms of the answer (the Möbius
transformations permuting `0, 1, \\infty` act on ``f`` and on the
parameters) the one taken has a non-integer exponent difference at `0`
when there is one (both solutions are then at `0`: `2F1(a, b; c; f)` and
`f^{1 - c} 2F1(a - c + 1, b - c + 1; 2 - c; f)`), and the simplest ``f``
(a polynomial if one is); when the three exponent differences are integers
the second solution is the one at `1`, `2F1(a, b; a + b + 1 - c; 1 - f)`.
``None`` means that no pullback of degree up to ``max_degree`` was found
(or the time was up), not that there is none.

The module works on the objects of the core and imports no SymPy.

References
==========

.. [IvH] E. Imamoglu, M. van Hoeij, Computing hypergeometric solutions of
   second order linear differential equations using quotients of formal
   solutions and integral bases, J. Symbolic Comput. 83 (2017) 254-271.
.. [KvH] V. J. Kunwar, M. van Hoeij, Second order differential equations
   with hypergeometric solutions of degree three, ISSAC 2013, 235-242.
.. [Vid] R. Vidunas, Algebraic transformations of Gauss hypergeometric
   functions, Funkcialaj Ekvacioj 52 (2009) 139-180.
.. [DLMF] NIST Digital Library of Mathematical Functions, 15.10 (Kummer's
   solutions), 15.8 (transformations).

Examples
========

The equation of ``2F1(1/3, 2/3; 1; x**2 (3 - 2 x))``, a pullback of
degree three (Kunwar and van Hoeij), whose four singular points are
logarithmic, so that no Möbius transformation makes it Gauss's equation:

>>> from sympy_extras.core import Symbol
>>> from sympy_extras.solvers.hypergeometric_pullbacks import hypergeometric_pullback_solutions
>>> x = Symbol('x')
>>> hypergeometric_pullback_solutions(x*(x - 1)*(2*x - 3)*(2*x + 1), (2*x - 1)*(8*x**2 - 8*x - 3),
...                                   8*x*(x - 1), x)
[hyper((1/3, 2/3), (1,), x**2*(3 - 2*x)), hyper((1/3, 2/3), (1,), (1 - x)**2*(2*x + 1))]

The periods of Hesse's family of cubics ``x**3 + y**3 + z**3 = 3 t x y z``:

>>> hypergeometric_pullback_solutions(1 - x**3, -3*x**2, -x, x)
[hyper((1/3, 1/3), (2/3,), x**3), x*hyper((2/3, 2/3), (4/3,), x**3)]
"""
from __future__ import annotations

from fractions import Fraction
from typing import Final, Optional, Sequence

from sympy_extras.core.add import add
from sympy_extras.core.expr import Expr
from sympy_extras.core.mul import mul
from sympy_extras.core.numbers import Integer, Rational, number_from_fraction
from sympy_extras.core.power import sqrt
from sympy_extras.core.symbol import Symbol
from sympy_extras.functions.elementary.exponential import exp
from sympy_extras.functions.special.hyper import hyper
from sympy_extras.polys.densearith import (dup_add, dup_div, dup_exquo, dup_mul, dup_mul_ground, dup_neg, dup_pow,
                                           dup_rem, dup_sub)
from sympy_extras.polys.densebasic import dup_strip
from sympy_extras.polys.densetools import dup_diff, dup_eval, dup_monic, dup_shift
from sympy_extras.polys.domains import QQ
from sympy_extras.polys.euclidtools import dup_gcdex, dup_invert, dup_qq_gcd
from sympy_extras.polys.factortools import dup_qq_factor

__all__ = ['hypergeometric_pullback_solutions', 'hypergeometric_pullback', 'HypergeometricPullback',
           'pullback_invariant']

#: dense polynomials over QQ, the leading coefficient first
QPoly = list[Fraction]

_ZERO_F: Final[Fraction] = Fraction(0)
_ONE_F: Final[Fraction] = Fraction(1)


# ---------------------------------------------------------------------------
# dense polynomials over QQ

def _strip(f: QPoly) -> QPoly:
    return dup_strip(list(f), QQ)


def _padd(f: QPoly, g: QPoly) -> QPoly:
    return dup_add(f, g, QQ)


def _psub(f: QPoly, g: QPoly) -> QPoly:
    return dup_sub(f, g, QQ)


def _pmul(f: QPoly, g: QPoly) -> QPoly:
    return dup_mul(f, g, QQ)


def _pscale(f: QPoly, c: Fraction) -> QPoly:
    return dup_mul_ground(f, c, QQ)


def _ppow(f: QPoly, n: int) -> QPoly:
    return dup_pow(f, n, QQ)


def _pdiff(f: QPoly) -> QPoly:
    return dup_diff(f, 1, QQ)


def _prem(f: QPoly, g: QPoly) -> QPoly:
    return dup_rem(f, g, QQ)


def _pquo(f: QPoly, g: QPoly) -> QPoly:
    return dup_exquo(f, g, QQ)


def _pgcd(f: QPoly, g: QPoly) -> QPoly:
    if not f:
        return dup_monic(g, QQ) if g else []
    if not g:
        return dup_monic(f, QQ)
    return dup_monic(dup_qq_gcd(f, g), QQ)


def _deg(f: QPoly) -> int:
    return len(f) - 1


def _const(c: Fraction) -> QPoly:
    return [c] if c else []


def _x() -> QPoly:
    return [_ONE_F, _ZERO_F]


def _coefficient(f: QPoly, i: int) -> Fraction:
    """The coefficient of ``x**i``."""
    n = len(f) - 1 - i
    return f[n] if 0 <= n < len(f) else _ZERO_F


def _from_low(coefficients: Sequence[Fraction]) -> QPoly:
    """The polynomial of the coefficients given from the constant term up."""
    return _strip(list(reversed(coefficients)))


def _reversed(f: QPoly, n: int) -> QPoly:
    """``x**n f(1/x)`` (``n >= deg f``)."""
    return _strip([_coefficient(f, i) for i in range(n + 1)])


# ---------------------------------------------------------------------------
# rational functions over QQ

class _RF:
    """A rational function ``num/den`` over ``QQ``, reduced, with a monic
    denominator."""

    def __init__(self, num: QPoly, den: QPoly) -> None:
        num, den = _strip(num), _strip(den)
        if not den:
            raise ZeroDivisionError("zero denominator")
        if not num:
            den = [_ONE_F]
        else:
            g = _pgcd(num, den)
            if _deg(g) > 0:
                num, den = _pquo(num, g), _pquo(den, g)
            lc = den[0]
            num, den = _pscale(num, 1/lc), _pscale(den, 1/lc)
        self.num: Final[QPoly] = num
        self.den: Final[QPoly] = den

    @staticmethod
    def of(p: QPoly) -> _RF:
        return _RF(p, [_ONE_F])

    @staticmethod
    def constant(c: Fraction) -> _RF:
        return _RF(_const(c), [_ONE_F])

    def is_zero(self) -> bool:
        return not self.num

    def equals(self, other: _RF) -> bool:
        return self.num == other.num and self.den == other.den

    def __add__(self, other: _RF) -> _RF:
        return _RF(_padd(_pmul(self.num, other.den), _pmul(other.num, self.den)), _pmul(self.den, other.den))

    def __sub__(self, other: _RF) -> _RF:
        return _RF(_psub(_pmul(self.num, other.den), _pmul(other.num, self.den)), _pmul(self.den, other.den))

    def __mul__(self, other: _RF) -> _RF:
        return _RF(_pmul(self.num, other.num), _pmul(self.den, other.den))

    def __truediv__(self, other: _RF) -> _RF:
        if other.is_zero():
            raise ZeroDivisionError("division by zero")
        return _RF(_pmul(self.num, other.den), _pmul(self.den, other.num))

    def __neg__(self) -> _RF:
        return _RF(_pscale(self.num, Fraction(-1)), self.den)

    def scaled(self, c: Fraction) -> _RF:
        return _RF(_pscale(self.num, c), self.den)

    def diff(self) -> _RF:
        return _RF(_psub(_pmul(_pdiff(self.num), self.den), _pmul(self.num, _pdiff(self.den))),
                   _pmul(self.den, self.den))

    def degree(self) -> int:
        """The degree as a rational function (the largest of the degrees of
        the numerator and the denominator)."""
        return max(_deg(self.num), _deg(self.den))

    def composed(self, f: _RF) -> _RF:
        """``self(f)``."""
        n, m = _deg(self.num), _deg(self.den)
        top = max(n, m, 0)

        def homogenised(p: QPoly, degree: int) -> QPoly:
            # sum p_i A**i B**(top - i)
            total: QPoly = []
            for i in range(degree + 1):
                c = _coefficient(p, i)
                if c:
                    total = _padd(total, _pscale(_pmul(_ppow(f.num, i), _ppow(f.den, top - i)), c))
            return total
        return _RF(homogenised(self.num, n), homogenised(self.den, m))


def _schwarzian(f: _RF) -> _RF:
    """``{f, x} = f'''/f' - 3/2 (f''/f')**2``."""
    d1 = f.diff()
    d2 = d1.diff()
    d3 = d2.diff()
    ratio = d2/d1
    return d3/d1 - (ratio*ratio).scaled(Fraction(3, 2))


def _riemann_invariant(e2: tuple[Fraction, Fraction, Fraction]) -> _RF:
    """``R(t)`` of ``z'' = R z``, Riemann's equation with the exponent
    differences of squares ``e2`` at ``0, 1, oo``."""
    e0, e1, ei = e2
    t, t1 = _x(), [_ONE_F, Fraction(-1)]
    num = _padd(_padd(_pscale(_pmul(t1, t1), e0 - 1), _pscale(_pmul(t, t), e1 - 1)),
                _pscale(_pmul(t, t1), 1 + ei - e0 - e1))
    return _RF(num, _pscale(_pmul(_pmul(t, t), _pmul(t1, t1)), Fraction(4)))


def _pullback(f: _RF, e2: tuple[Fraction, Fraction, Fraction]) -> _RF:
    """The invariant ``f'**2 R(f) - {f, x}/2`` of the pullback by ``f``."""
    d1 = f.diff()
    return d1*d1*_riemann_invariant(e2).composed(f) - _schwarzian(f).scaled(Fraction(1, 2))


# ---------------------------------------------------------------------------
# conversions to and from expressions

def _fraction(e: Expr) -> Optional[Fraction]:
    if isinstance(e, Rational):
        return Fraction(int(e.p), int(e.q))
    return None


def _dup_of(e: Expr, x: Symbol) -> Optional[QPoly]:
    from sympy_extras.polys.polytools import Poly
    try:
        p = Poly(e, x)
    except (ValueError, TypeError, NotImplementedError):
        return None
    coefficients: QPoly = []
    for c in p.all_coeffs():
        value = _fraction(c)
        if value is None:
            return None
        coefficients.append(value)
    return _strip(coefficients)


def _rf_of(e: Expr, x: Symbol) -> Optional[_RF]:
    from sympy_extras.polys.polyerrors import BasePolynomialError
    from sympy_extras.polys.polytools import cancel
    try:
        num, den = cancel(e).as_numer_denom()
    except (BasePolynomialError, ValueError, TypeError, NotImplementedError, ZeroDivisionError):
        return None
    n, d = _dup_of(num, x), _dup_of(den, x)
    if n is None or d is None or not d:
        return None
    return _RF(n, d)


def _number(q: Fraction) -> Expr:
    return number_from_fraction(q)


def _expr_of(f: QPoly, x: Symbol) -> Expr:
    n = len(f) - 1
    return add(*[_number(c)*x**(n - i) for i, c in enumerate(f) if c])


def _rf_expr(f: _RF, x: Symbol) -> Expr:
    return _expr_of(f.num, x)/_expr_of(f.den, x)


# ---------------------------------------------------------------------------
# arithmetic in Q[x]/(P), for the expansions at the irrational places

class _Residues:
    """The field ``QQ[x]/(P)`` of a monic irreducible ``P``: elements are
    the remainders modulo ``P``."""

    def __init__(self, P: QPoly) -> None:
        self.P: Final[QPoly] = P

    def reduce(self, f: QPoly) -> QPoly:
        return _prem(f, self.P)

    def mul(self, f: QPoly, g: QPoly) -> QPoly:
        return _prem(_pmul(f, g), self.P)

    def inverse(self, f: QPoly) -> QPoly:
        return dup_invert(f, self.P, QQ)

    def taylor(self, f: QPoly, count: int) -> list[QPoly]:
        """The coefficients of ``f(theta + t)`` (``P(theta) = 0``) of
        ``t**0`` to ``t**(count - 1)``."""
        result: list[QPoly] = []
        g = f
        factorial = _ONE_F
        for i in range(count):
            if i:
                g = _pdiff(g)
                factorial = factorial*i
            result.append(self.reduce(_pscale(g, 1/factorial)) if g else [])
        return result

    def series_quotient(self, num: list[QPoly], den: list[QPoly], count: int) -> list[QPoly]:
        """The coefficients of the power series ``num/den`` (``den[0]``
        invertible)."""
        inverse = self.inverse(den[0])
        result: list[QPoly] = []
        for n in range(count):
            value = num[n] if n < len(num) else []
            for j in range(1, n + 1):
                if j < len(den) and den[j] and result[n - j]:
                    value = _psub(value, self.mul(den[j], result[n - j]))
            result.append(self.mul(value, inverse))
        return result


# ---------------------------------------------------------------------------
# the places of the normal form

class _Place:
    """A place of ``z'' = r z``: an irreducible polynomial (``None`` for
    infinity), the square of its exponent difference, the exponent
    difference when it is rational, and whether a logarithm occurs."""

    def __init__(self, poly: Optional[QPoly], delta2: Fraction, log: bool) -> None:
        self.poly: Final[Optional[QPoly]] = poly
        self.degree: Final[int] = 1 if poly is None else _deg(poly)
        self.delta2: Final[Fraction] = delta2
        self.delta: Final[Optional[Fraction]] = _rational_sqrt(delta2)
        self.log: Final[bool] = log

    def integral(self) -> bool:
        """Whether the exponent difference is a (known) integer."""
        return self.delta is not None and self.delta.denominator == 1

    def apparent(self) -> bool:
        return self.integral() and not self.log

    def __repr__(self) -> str:
        return '_Place(%r, %s, %s)' % (self.poly, self.delta2, self.log)


def _rational_sqrt(q: Fraction) -> Optional[Fraction]:
    if q < 0:
        return None
    from math import isqrt
    n, d = q.numerator, q.denominator
    rn, rd = isqrt(n), isqrt(d)
    if rn*rn == n and rd*rd == d:
        return Fraction(rn, rd)
    return None


def _at_infinity(r: _RF) -> _RF:
    """``r(1/x)/x**4``: the invariant in the coordinate ``1/x``."""
    n, m = _deg(r.num), _deg(r.den)
    top = max(n, m)
    num = _reversed(r.num, top)
    den = _pmul(_reversed(r.den, top), [_ONE_F, _ZERO_F, _ZERO_F, _ZERO_F, _ZERO_F])
    # the powers of x left by the reversal of the shorter of the two
    return _RF(num, den)


def _logarithmic(r: _RF, P: QPoly, delta: int) -> bool:
    """Whether the formal solutions of ``z'' = r z`` at the roots of ``P``
    (a double factor of the denominator) with the integer exponent
    difference ``delta >= 1`` have a logarithm: the recurrence of the
    smaller exponent fails at ``n = delta``."""
    K = _Residues(P)
    count = delta + 1
    D = r.den
    num = K.taylor(r.num, count)
    den = K.taylor(D, count + 2)
    # den(theta + t) = t**2 (...): its coefficients 0 and 1 vanish
    rho = K.series_quotient(num, den[2:], count)
    c: list[QPoly] = [[_ONE_F]]
    for n in range(1, delta + 1):
        value: QPoly = []
        for j in range(n):
            if rho[n - j] and c[j]:
                value = _padd(value, K.mul(rho[n - j], c[j]))
        if n == delta:
            return bool(value)
        c.append(_pscale(value, Fraction(1, n*(n - delta))))
    return True


def _places(r: _RF) -> Optional[list[_Place]]:
    """The places of a Fuchsian ``z'' = r z`` (poles of order two at most,
    ``r = O(1/x**2)`` at infinity), ordinary points left out; ``None``
    when ``r`` is not Fuchsian or an exponent difference is not the same
    at the conjugate points."""
    if r.is_zero():
        return None
    if _deg(r.den) - _deg(r.num) < 2:
        return None
    _, factors = dup_qq_factor(r.den, QQ)
    places: list[_Place] = []
    for P, m in factors:
        P = dup_monic(P, QQ)
        if m > 2:
            return None
        if m == 1:
            places.append(_Place(P, _ONE_F, True))
            continue
        # A = r (x - theta)**2 at theta: num/(den/P**2 * P'**2) modulo P
        rest = _pquo(r.den, _pmul(P, P))
        dP = _pdiff(P)
        A = _prem(_pmul(r.num, dup_invert(_prem(_pmul(rest, _pmul(dP, dP)), P), P, QQ)), P)
        if _deg(A) > 0:
            return None
        delta2 = 1 + 4*(A[0] if A else _ZERO_F)
        delta = _rational_sqrt(delta2)
        log = delta is not None and delta.denominator == 1 and (
            delta == 0 or _logarithmic(r, P, int(delta)))
        places.append(_Place(P, delta2, log))
    order = _deg(r.den) - _deg(r.num)
    if order == 3:
        places.append(_Place(None, _ONE_F, True))
    elif order == 2:
        delta2 = 1 + 4*(r.num[0]/r.den[0])
        delta = _rational_sqrt(delta2)
        log = delta is not None and delta.denominator == 1 and (
            delta == 0 or _logarithmic(_at_infinity(r), _x(), int(delta)))
        if delta2 != 1:
            places.append(_Place(None, delta2, log))
    return places


# ---------------------------------------------------------------------------
# truncated power series over QQ (coefficients from the constant term up)

Series = list[Fraction]


def _smul(a: Series, b: Series, n: int) -> Series:
    result = [_ZERO_F]*n
    for i, ai in enumerate(a[:n]):
        if ai:
            for j, bj in enumerate(b[:n - i]):
                if bj:
                    result[i + j] += ai*bj
    return result


def _sinv(a: Series, n: int) -> Series:
    result: Series = []
    inverse = 1/a[0]
    for k in range(n):
        value = _ONE_F if k == 0 else _ZERO_F
        for j in range(1, min(k, len(a) - 1) + 1):
            value -= a[j]*result[k - j]
        result.append(value*inverse)
    return result


def _spow(a: Series, alpha: Fraction, n: int) -> Series:
    """``a**alpha`` for ``a[0] = 1``."""
    g = [_ONE_F]
    for k in range(1, n):
        value = _ZERO_F
        for j in range(1, min(k, len(a) - 1) + 1):
            if a[j]:
                value += (alpha*j - (k - j))*a[j]*g[k - j]
        g.append(value/k)
    return g


def _sexp(h: Series, n: int) -> Series:
    """``exp(h)`` for ``h[0] = 0``."""
    E = [_ONE_F]
    for k in range(1, n):
        value = _ZERO_F
        for j in range(1, min(k, len(h) - 1) + 1):
            if h[j]:
                value += j*h[j]*E[k - j]
        E.append(value/k)
    return E


def _sreverse(phi: Series, n: int) -> Series:
    """The compositional inverse of ``t*phi(t)`` (``phi[0] = 1``), as the
    coefficients of ``w**1 .. w**(n - 1)`` (index ``i`` for ``w**i``,
    index 0 zero), by Lagrange's inversion ``[w**i] = [t**(i - 1)]
    (1/phi)**i / i``."""
    g = _sinv(phi, n)
    result = [_ZERO_F]*n
    power = [_ONE_F] + [_ZERO_F]*(n - 1)
    for i in range(1, n):
        power = _smul(power, g, n)
        result[i] = power[i - 1]/i
    return result


def _laurent_at_zero(r: _RF, n: int) -> Series:
    """The coefficients of ``x**2 r`` at ``0`` (a double pole there)."""
    den = r.den
    # den = x**2 * rest
    rest = den[:-2]
    num_low = list(reversed(r.num))
    rest_low = list(reversed(rest))
    return _smul(num_low + [_ZERO_F]*n, _sinv(rest_low, n), n)


def _local_quotient(r: _RF, delta: Fraction, n: int) -> Series:
    """At the double pole ``0`` of ``r`` with the exponent difference
    ``delta``: ``U`` with ``z_+/z_- = x**delta U(x)`` (``U(0) = 1``) when
    ``delta`` is not an integer, ``h`` with ``z_2/z_1 = log(x) + h(x)``
    (``h(0) = 0``) when ``delta = 0``."""
    rho = _laurent_at_zero(r, n)
    if delta == 0:
        c = [_ONE_F]
        d = [_ZERO_F]
        for k in range(1, n):
            value = sum((rho[k - j]*c[j] for j in range(k)), _ZERO_F)
            c.append(value/(k*k))
            value = sum((rho[k - j]*d[j] for j in range(k)), _ZERO_F) - 2*k*c[k]
            d.append(value/(k*k))
        return _smul(d, _sinv(c, n), n)
    plus = [_ONE_F]
    minus = [_ONE_F]
    for k in range(1, n):
        value = sum((rho[k - j]*plus[j] for j in range(k)), _ZERO_F)
        plus.append(value/(k*(k + delta)))
        value = sum((rho[k - j]*minus[j] for j in range(k)), _ZERO_F)
        minus.append(value/(k*(k - delta)))
    return _smul(plus, _sinv(minus, n), n)


def _normalised_quotient(r: _RF, delta: Fraction, e0: Fraction, k: int, n: int) -> Series:
    """``sigma`` with ``s(x) = x**k sigma(x)``: ``U**(1/e0)`` (``delta = k
    e0``), or ``exp(k h)`` (logarithmic)."""
    q = _local_quotient(r, delta, n)
    if delta == 0:
        return _sexp([k*c for c in q], n)
    return _spow(q, 1/e0, n)


# ---------------------------------------------------------------------------
# polynomials in the unknown constant C: dense, the leading coefficient first

def _cpoly_det(matrix: list[list[QPoly]]) -> QPoly:
    """The determinant of a square matrix of polynomials over ``QQ``
    (Bareiss's fraction-free elimination)."""
    n = len(matrix)
    M = [list(row) for row in matrix]
    sign = 1
    previous: QPoly = [_ONE_F]
    for k in range(n - 1):
        if not M[k][k]:
            for i in range(k + 1, n):
                if M[i][k]:
                    M[k], M[i] = M[i], M[k]
                    sign = -sign
                    break
            else:
                return []
        for i in range(k + 1, n):
            for j in range(k + 1, n):
                M[i][j] = _pquo(_psub(_pmul(M[i][j], M[k][k]), _pmul(M[i][k], M[k][j])), previous)
        previous = M[k][k]
    det = M[n - 1][n - 1]
    return _pscale(det, Fraction(sign)) if det else []


def _nullspace(rows: Sequence[Sequence[Fraction]], columns: int) -> list[list[Fraction]]:
    """A basis of the solutions of ``rows * v = 0`` over ``QQ``."""
    M = [list(row) for row in rows if any(row)]
    pivots: list[int] = []
    rank = 0
    for col in range(columns):
        pivot = next((i for i in range(rank, len(M)) if M[i][col]), None)
        if pivot is None:
            continue
        M[rank], M[pivot] = M[pivot], M[rank]
        inverse = 1/M[rank][col]
        M[rank] = [v*inverse for v in M[rank]]
        for i in range(len(M)):
            if i != rank and M[i][col]:
                factor = M[i][col]
                M[i] = [a - factor*b for a, b in zip(M[i], M[rank])]
        pivots.append(col)
        rank += 1
        if rank == len(M):
            break
    basis: list[list[Fraction]] = []
    for free in range(columns):
        if free in pivots:
            continue
        v = [_ZERO_F]*columns
        v[free] = _ONE_F
        for i, col in enumerate(pivots):
            v[col] = -M[i][free]
        basis.append(v)
    return basis


def _rational_roots(p: QPoly) -> list[Fraction]:
    """The nonzero rational roots of ``p``."""
    p = _strip(p)
    if _deg(p) < 1:
        return []
    while p and p[-1] == 0:
        p = p[:-1]
    if _deg(p) < 1:
        return []
    _, factors = dup_qq_factor(p, QQ)
    return [-g[1]/g[0] for g, _ in factors if _deg(g) == 1]


# ---------------------------------------------------------------------------
# fibres: the distributions of the places over 0, 1 and infinity

class _Fibre:
    """The places over one of ``0, 1, oo``: ``members`` (index of the place,
    ramification index), the square of the exponent difference of Gauss's
    equation there, and the number of invisible points (each of index
    ``hidden_index``, ``hidden_index * e = 1``)."""

    def __init__(self, members: tuple[tuple[int, int], ...], e2: Fraction, log: bool, hidden: int,
                 hidden_index: int) -> None:
        self.members: Final[tuple[tuple[int, int], ...]] = members
        self.e2: Final[Fraction] = e2
        self.log: Final[bool] = log
        self.hidden: Final[int] = hidden
        self.hidden_index: Final[int] = hidden_index

    def key(self) -> tuple[tuple[tuple[int, int], ...], Fraction, int]:
        return (tuple(sorted(self.members)), self.e2, self.hidden)


class _Leaf:
    """A distribution of the places of degree ``degree``."""

    def __init__(self, degree: int, fibres: tuple[_Fibre, _Fibre, _Fibre]) -> None:
        self.degree: Final[int] = degree
        self.fibres: Final[tuple[_Fibre, _Fibre, _Fibre]] = fibres


class _Open:
    """A fibre being filled."""

    def __init__(self) -> None:
        self.members: list[tuple[int, int]] = []
        self.weight = 0
        self.e2: Optional[Fraction] = None
        self.log: Optional[bool] = None


def _degenerate(e: Optional[Fraction], log: bool) -> bool:
    """An integer exponent difference without a logarithm (an apparent or
    ordinary point of Gauss's equation)."""
    return e is not None and e.denominator == 1 and not log


def _reducible(e2: tuple[Fraction, Fraction, Fraction]) -> bool:
    """Whether Gauss's equation of these exponent differences has
    reducible monodromy: ``e0 +- e1 +- einf`` an odd integer (one of ``a,
    b, c - a, c - b`` an integer); decided numerically (with a margin) when
    one of them is irrational, which only errs towards ``True``."""
    roots = [_rational_sqrt(e) for e in e2]
    if all(r is not None for r in roots):
        values = [r for r in roots if r is not None]
        for s1 in (1, -1):
            for s2 in (1, -1):
                total = values[0] + s1*values[1] + s2*values[2]
                if total.denominator == 1 and total.numerator % 2:
                    return True
        return False
    from cmath import sqrt as csqrt
    # a negative square is an imaginary exponent difference
    floats = [csqrt(complex(float(e))) for e in e2]
    for t1 in (1, -1):
        for t2 in (1, -1):
            approximate = floats[0] + t1*floats[1] + t2*floats[2]
            nearest = round(approximate.real)
            if abs(approximate - nearest) < 1e-9 and nearest % 2:
                return True
    return False


def _leaves(places: list[_Place], first: int, degree: int) -> list[_Leaf]:
    """The distributions of the places for a pullback of degree ``degree``,
    the place ``first`` over ``0``."""
    order = [first] + [i for i in range(len(places)) if i != first]
    fibres = [_Open(), _Open(), _Open()]
    found: list[_Leaf] = []
    keys: set[tuple[object, ...]] = set()
    target = 2*degree - 2

    def options(place: _Place, fibre: _Open) -> list[tuple[int, Fraction, bool]]:
        result: list[tuple[int, Fraction, bool]] = []
        for k in range(1, (degree - fibre.weight)//place.degree + 1):
            e2 = place.delta2/(k*k)
            if fibre.e2 is not None and fibre.e2 != e2:
                continue
            e = _rational_sqrt(e2)
            if place.log:
                if e is None or e.denominator != 1:
                    continue
                if fibre.log is False:
                    continue
            else:
                if fibre.log is True or _degenerate(e, False):
                    continue
            result.append((k, e2, place.log))
        return result

    def close(ramification: int) -> None:
        choices: list[list[_Fibre]] = []
        for fibre in fibres:
            these: list[_Fibre] = []
            members = tuple(fibre.members)
            if not members:
                for k in range(2, degree + 1):
                    if degree % k == 0:
                        these.append(_Fibre(members, Fraction(1, k*k), False, degree//k, k))
            elif fibre.log:
                if fibre.weight == degree:
                    these.append(_Fibre(members, fibre.e2 or _ZERO_F, True, 0, 1))
            else:
                e2 = fibre.e2 if fibre.e2 is not None else _ZERO_F
                e = _rational_sqrt(e2)
                if e is not None and e.numerator == 1 and e.denominator > 1:
                    k = e.denominator
                    if (degree - fibre.weight) % k == 0:
                        these.append(_Fibre(members, e2, False, (degree - fibre.weight)//k, k))
                elif fibre.weight == degree:
                    these.append(_Fibre(members, e2, False, 0, 1))
            if not these:
                return
            choices.append(these)
        for f0 in choices[0]:
            for f1 in choices[1]:
                for f2 in choices[2]:
                    total = ramification + sum(f.hidden*(f.hidden_index - 1) for f in (f0, f1, f2))
                    if total != target:
                        continue
                    if _reducible((f0.e2, f1.e2, f2.e2)):
                        continue
                    key = (f0.key(), frozenset([f1.key(), f2.key()]))
                    if key in keys:
                        continue
                    keys.add(key)
                    found.append(_Leaf(degree, (f0, f1, f2)))

    def assign(position: int, ramification: int) -> None:
        if ramification > target:
            return
        if position == len(order):
            close(ramification)
            return
        index = order[position]
        place = places[index]
        targets = [0] if position == 0 else [0, 1, 2]
        for j in targets:
            fibre = fibres[j]
            for k, e2, log in options(place, fibre):
                saved = (fibre.e2, fibre.log, fibre.weight)
                fibre.members.append((index, k))
                fibre.weight += place.degree*k
                fibre.e2 = e2
                fibre.log = log
                assign(position + 1, ramification + place.degree*(k - 1))
                fibre.members.pop()
                fibre.e2, fibre.log, fibre.weight = saved
        if place.apparent() and position > 0 and place.delta is not None:
            # a critical point of f outside the three fibres
            assign(position + 1, ramification + place.degree*(int(place.delta) - 1))

    assign(0, 0)
    return found


# ---------------------------------------------------------------------------
# the pullback for a distribution

_LABELS: Final[tuple[tuple[int, int, int], ...]] = ((0, 1, 2), (0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0))


def _product(places: list[_Place], members: Sequence[tuple[int, int]]) -> QPoly:
    """The product of the finite places of ``members`` to their indices."""
    result: QPoly = [_ONE_F]
    for index, k in members:
        P = places[index].poly
        if P is not None:
            result = _pmul(result, _ppow(P, k))
    return result


def _at_infinity_index(places: list[_Place], members: Sequence[tuple[int, int]]) -> int:
    for index, k in members:
        if places[index].poly is None:
            return k
    return 0


def _visible(r: _RF, places: list[_Place], leaf: _Leaf) -> list[tuple[_RF, tuple[Fraction, Fraction, Fraction]]]:
    """The candidates ``f = c V0/Voo`` of a distribution with two fibres
    without invisible points (in either labelling), with their exponent
    differences in the order ``0, 1, oo``."""
    found: list[tuple[_RF, tuple[Fraction, Fraction, Fraction]]] = []
    for labels in _LABELS:
        zero, one, infinity = (leaf.fibres[i] for i in labels)
        if zero.hidden or infinity.hidden:
            continue
        V0, Voo = _product(places, zero.members), _product(places, infinity.members)
        k0, koo = _at_infinity_index(places, zero.members), _at_infinity_index(places, infinity.members)
        # the order of f at infinity: deg Voo - deg V0
        if _deg(Voo) - _deg(V0) != k0 - koo:
            continue
        e2 = (zero.e2, one.e2, infinity.e2)
        g = _RF(V0, Voo)
        for c in _constants(r, g, e2):
            found.append((g.scaled(c), e2))
        break
    return found


#: the points at which identities in x are tested
_POINTS: Final[tuple[Fraction, ...]] = tuple(Fraction(n, d) for n, d in (
    (2, 1), (3, 1), (-2, 1), (5, 1), (1, 3), (-3, 1), (7, 1), (-1, 3), (11, 1), (2, 5), (-7, 2), (13, 3)))


def _jet(f: _RF, x0: Fraction, n: int) -> Optional[list[Fraction]]:
    """The Taylor coefficients of ``f`` at ``x0`` of ``t**0 .. t**(n - 1)``,
    ``None`` at a pole."""
    den = dup_shift(f.den, x0, QQ)
    if not den or den[-1] == 0:
        return None
    num = dup_shift(f.num, x0, QQ) if f.num else []
    num_low = [_coefficient(num, i) for i in range(n)]
    den_low = [_coefficient(den, i) for i in range(n)]
    return _smul(num_low, _sinv(den_low, n), n)


def _value(f: _RF, x0: Fraction) -> Optional[Fraction]:
    den = dup_eval(f.den, x0, QQ)
    if den == 0:
        return None
    return (dup_eval(f.num, x0, QQ) if f.num else _ZERO_F)/den


def _schwarzian_at(jet: list[Fraction]) -> Optional[Fraction]:
    """``{g, x}`` at a point from the Taylor coefficients ``g0 .. g3``."""
    d1, d2, d3 = jet[1], 2*jet[2], 6*jet[3]
    if d1 == 0:
        return None
    return d3/d1 - Fraction(3, 2)*(d2/d1)**2


def _riemann_at(t: Fraction, e2: tuple[Fraction, Fraction, Fraction]) -> Optional[Fraction]:
    e0, e1, ei = e2
    if t == 0 or t == 1:
        return None
    return ((e0 - 1)*(t - 1)**2 + (e1 - 1)*t*t + (1 + ei - e0 - e1)*t*(t - 1))/(4*t*t*(t - 1)**2)


def _agrees_at_points(r: _RF, f: _RF, e2: tuple[Fraction, Fraction, Fraction], count: int = 3) -> bool:
    """Whether ``r = f'**2 R(f) - {f, x}/2`` at ``count`` rational points
    (a necessary condition, checked before the identity itself)."""
    checked = 0
    for x0 in _POINTS:
        value = _value(r, x0)
        jet = _jet(f, x0, 4)
        if value is None or jet is None:
            continue
        schwarzian = _schwarzian_at(jet)
        invariant = _riemann_at(jet[0], e2)
        if schwarzian is None or invariant is None:
            continue
        if jet[1]**2*invariant - schwarzian/2 != value:
            return False
        checked += 1
        if checked == count:
            return True
    return True


def _constants(r: _RF, g: _RF, e2: tuple[Fraction, Fraction, Fraction]) -> list[Fraction]:
    """The constants ``c`` with ``r = (c g)'**2 R(c g) - {g, x}/2``: the
    rational roots common to the quadratics in ``c`` of ``4 K g**2 (c g -
    1)**2 = g'**2 Rn(c g)`` at rational points, ``K = r + {g, x}/2`` and
    ``Rn(t) = 4 t**2 (t - 1)**2 R(t)``."""
    e0, e1, ei = e2
    gcd: Optional[QPoly] = None
    used = 0
    for x0 in _POINTS:
        value = _value(r, x0)
        jet = _jet(g, x0, 4)
        if value is None or jet is None or jet[0] == 0:
            continue
        schwarzian = _schwarzian_at(jet)
        if schwarzian is None:
            continue
        K = value + schwarzian/2
        G, G1 = jet[0], jet[1]
        q = _strip([4*K*G**4 - G1**2*G**2*(ei - 1), -8*K*G**3 - G1**2*G*(1 - e0 + e1 - ei),
                    4*K*G**2 - G1**2*(e0 - 1)])
        if not q:
            continue
        gcd = q if gcd is None else _pgcd(gcd, q)
        if _deg(gcd) < 1:
            return []
        used += 1
        if used == 4:
            break
    if gcd is None or used < 2:
        return []
    return _rational_roots(gcd)


class _SeriesCache:
    """The series ``f(C) = Psi(C s(x))`` of the quotient method at the base
    place ``0`` of ``r`` (exponent difference ``delta``), by ramification
    index, exponent differences and length."""

    def __init__(self, r: _RF, delta: Fraction) -> None:
        self.r: Final[_RF] = r
        self.delta: Final[Fraction] = delta
        self.found: dict[tuple[int, Fraction, tuple[Fraction, Fraction, Fraction], int], list[QPoly]] = {}

    def series(self, k: int, e0: Fraction, e2: tuple[Fraction, Fraction, Fraction], length: int) -> list[QPoly]:
        """The coefficients ``f_n(C)`` of ``x**n``, ``n < length``,
        polynomials in ``C``: ``f = sum_i psi_i C**i s(x)**i``."""
        key = (k, e0, e2, length)
        known = self.found.get(key)
        if known is not None:
            return known
        sigma = _normalised_quotient(self.r, self.delta, e0, k, length)
        gauss = _local_quotient(_riemann_invariant(e2), e0, length)
        phi = _sexp(gauss, length) if e0 == 0 else _spow(gauss, 1/e0, length)
        psi = _sreverse(phi, length)
        result: list[QPoly] = [[] for _ in range(length)]
        power = [_ONE_F] + [_ZERO_F]*(length - 1)
        i = 1
        while i*k < length:
            power = _smul(power, sigma, length)
            if psi[i]:
                for n in range(i*k, length):
                    c = psi[i]*power[n - i*k]
                    if c:
                        result[n] = _padd(result[n], [c] + [_ZERO_F]*i)
            i += 1
        self.found[key] = result
        return result


def _quotient(places: list[_Place], leaf: _Leaf, base: int, cache: _SeriesCache, deadline: float
              ) -> list[tuple[_RF, tuple[Fraction, Fraction, Fraction]]]:
    """The candidates of the quotient method at the place ``base`` (at
    ``0``, in the fibre of ``0``)."""
    from sympy_extras._timeout import clock
    zero = leaf.fibres[0]
    one, infinity = leaf.fibres[1], leaf.fibres[2]
    # the fibre with more visible points over infinity: fewer unknowns
    weight1 = sum(places[i].degree*k for i, k in one.members)
    weight2 = sum(places[i].degree*k for i, k in infinity.members)
    if weight1 > weight2:
        one, infinity = infinity, one
    e2 = (zero.e2, one.e2, infinity.e2)
    k = next(k for i, k in zero.members if i == base)
    place = places[base]
    delta = place.delta
    if delta is None:
        return []
    e0 = _rational_sqrt(zero.e2)
    if e0 is None:
        return []
    d = leaf.degree
    V0, Voo = _product(places, zero.members), _product(places, infinity.members)
    S0 = sum(places[i].degree*kk for i, kk in zero.members)
    Soo = sum(places[i].degree*kk for i, kk in infinity.members)
    da, db = d - S0, d - Soo
    if da < 0 or db < 0:
        return []
    columns = da + 1 + db + 1
    # the rows which do not involve C: B - A divisible by the places over 1
    free_rows: list[list[Fraction]] = []
    for index, kk in one.members:
        P = places[index].poly
        if P is None:
            # deg(B - A) <= d - kk
            for power in range(d - kk + 1, d + 1):
                row = [-_coefficient(_pmul(V0, [_ONE_F] + [_ZERO_F]*i), power) for i in range(da + 1)]
                row += [_coefficient(_pmul(Voo, [_ONE_F] + [_ZERO_F]*i), power) for i in range(db + 1)]
                free_rows.append(row)
            continue
        Pk = _ppow(P, kk)
        n = _deg(Pk)
        remainders_a = [_prem(_pmul(V0, [_ONE_F] + [_ZERO_F]*i), Pk) for i in range(da + 1)]
        remainders_b = [_prem(_pmul(Voo, [_ONE_F] + [_ZERO_F]*i), Pk) for i in range(db + 1)]
        for power in range(n):
            free_rows.append([-_coefficient(p, power) for p in remainders_a]
                             + [_coefficient(p, power) for p in remainders_b])
    basis = _nullspace(free_rows, columns) if free_rows else [
        [_ONE_F if i == j else _ZERO_F for i in range(columns)] for j in range(columns)]
    width = len(basis)
    if width == 0:
        return []
    # the series of f(C) = Psi(C s(x))
    length = 3*d + 8
    series = cache.series(k, e0, e2, length)
    if clock() > deadline:
        return []
    # the rows: [f Voo beta - V0 alpha]_n = 0
    voo_low = [_coefficient(Voo, i) for i in range(_deg(Voo) + 1)]
    v0_low = [_coefficient(V0, i) for i in range(_deg(V0) + 1)]
    ftilde: list[QPoly] = []
    for n in range(length):
        value: QPoly = []
        for m in range(max(0, n - len(voo_low) + 1), n + 1):
            if series[m] and voo_low[n - m]:
                value = _padd(value, _pscale(series[m], voo_low[n - m]))
        ftilde.append(value)
    rows: list[list[QPoly]] = []
    for n in range(k, length):
        full: list[QPoly] = []
        for i in range(da + 1):
            c = -v0_low[n - i] if 0 <= n - i < len(v0_low) else _ZERO_F
            full.append(_const(c))
        for i in range(db + 1):
            full.append(ftilde[n - i] if n - i >= 0 else [])
        reduced: list[QPoly] = []
        for v in basis:
            total: QPoly = []
            for u in range(columns):
                if v[u] and full[u]:
                    total = _padd(total, _pscale(full[u], v[u]))
            reduced.append(total)
        if any(reduced):
            rows.append(reduced)
    if len(rows) < width + 1:
        return []
    gcd: Optional[QPoly] = None
    start = 0
    tried = 0
    while start + width <= len(rows) and tried < 6:
        if clock() > deadline:
            return []
        det = _cpoly_det([row for row in rows[start:start + width]])
        start += 1
        if not det:
            continue
        tried += 1
        gcd = det if gcd is None else _pgcd(gcd, det)
        if _deg(gcd) < 1 or tried >= 3:
            break
    if gcd is None:
        return []
    found: list[tuple[_RF, tuple[Fraction, Fraction, Fraction]]] = []
    for C in _rational_roots(gcd):
        numeric_rows = [list(row) for row in free_rows]
        for n in range(k, length):
            row = [-v0_low[n - i] if 0 <= n - i < len(v0_low) else _ZERO_F for i in range(da + 1)]
            row += [dup_eval(ftilde[n - i], C, QQ) if n - i >= 0 and ftilde[n - i] else _ZERO_F
                    for i in range(db + 1)]
            numeric_rows.append(row)
        for v in _nullspace(numeric_rows, columns)[:2]:
            alpha = _from_low(v[:da + 1])
            beta = _from_low(v[da + 1:])
            A, B = _pmul(V0, alpha), _pmul(Voo, beta)
            if not A or not B:
                continue
            f = _RF(A, B)
            if f.degree() < 1:
                continue
            found.append((f, e2))
    return found


class HypergeometricPullback:
    """``z'' = r z`` is the pullback of Riemann's equation with the
    exponent differences ``exponents = (e0, e1, einf)`` at ``0, 1, oo`` by
    the rational function ``f``: ``r = f'**2 R(f) - {f, x}/2``."""

    def __init__(self, f: Expr, exponents: tuple[Expr, Expr, Expr]) -> None:
        self.f: Final[Expr] = f
        self.exponents: Final[tuple[Expr, Expr, Expr]] = exponents

    def __repr__(self) -> str:
        return 'HypergeometricPullback(%s, %s)' % (self.f, self.exponents)


class _Found:
    def __init__(self, f: _RF, e2: tuple[Fraction, Fraction, Fraction]) -> None:
        self.f: Final[_RF] = f
        self.e2: Final[tuple[Fraction, Fraction, Fraction]] = e2


def _search(r: _RF, max_degree: int, seconds: Optional[float]) -> list[_Found]:
    """The pullbacks ``f`` of the smallest degree ``<= max_degree`` with
    ``r`` their invariant (those found by the cheapest distributions which
    give one), each checked exactly; empty when none is found."""
    from sympy_extras._timeout import clock
    from sympy_extras.settings import settings
    if seconds is None:
        limit = settings.timeout
        seconds = 30.0 if limit is None else limit
        seconds = seconds*settings.time_scale
    deadline = clock() + seconds
    places = _places(r)
    if places is None or sum(p.degree for p in places) < 3:
        return []
    # the base: a rational place with a non-integer rational exponent
    # difference, or a logarithmic one with difference 0 (moved to x = 0)
    base: Optional[int] = None
    for i, place in enumerate(places):
        if place.degree != 1 or place.delta is None:
            continue
        if place.delta.denominator != 1 or place.delta == 0:
            if base is None or (places[base].delta == 0 and place.delta != 0):
                base = i
    moved = r
    shift: Optional[Fraction] = None
    inverted = False
    moved_places = places
    if base is not None:
        P = places[base].poly
        if P is None:
            inverted = True
            moved = _at_infinity(r)
        else:
            shift = -P[1]
            moved = _RF(dup_shift(r.num, shift, QQ), dup_shift(r.den, shift, QQ))
        found_places = _places(moved)
        if found_places is None:
            return []
        moved_places = found_places
        base = next((i for i, p in enumerate(moved_places) if p.poly == _x()), None)
        if base is None:
            return []
    first = base if base is not None else next(
        (i for i, p in enumerate(moved_places) if not p.apparent()), 0)
    found: list[_Found] = []
    delta = moved_places[base].delta if base is not None else None
    cache = _SeriesCache(moved, delta if delta is not None else _ZERO_F)
    for degree in range(1, max_degree + 1):
        leaves = _leaves(moved_places, first, degree)
        leaves.sort(key=_cost)
        success: Optional[int] = None
        for leaf in leaves:
            if clock() > deadline or (success is not None and _cost(leaf) > success):
                break
            candidates = _visible(moved, moved_places, leaf)
            if not candidates and base is not None:
                candidates = _quotient(moved_places, leaf, base, cache, deadline)
            for f, e2 in candidates:
                if not _agrees_at_points(moved, f, e2) or not _pullback(f, e2).equals(moved):
                    continue
                g = _moved_back(f, shift, inverted)
                if not any(h.f.equals(g) and h.e2 == e2 for h in found):
                    found.append(_Found(g, e2))
                    success = _cost(leaf)
        if found or clock() > deadline:
            break
    return found


def _cost(leaf: _Leaf) -> int:
    """The order in which the distributions are tried: those with two
    fibres without invisible points first (``f = c V0/Voo``), then by the
    number of invisible points (the unknowns of the quotient method)."""
    hidden = sorted(f.hidden for f in leaf.fibres)
    return 0 if hidden[1] == 0 else 1 + hidden[0] + hidden[1]


def _moved_back(f: _RF, shift: Optional[Fraction], inverted: bool) -> _RF:
    """``f`` of the coordinate before the base was moved to ``0``."""
    if inverted:
        top = f.degree()
        return _RF(_reversed(f.num, top), _reversed(f.den, top))
    if shift is not None:
        return _RF(dup_shift(f.num, -shift, QQ), dup_shift(f.den, -shift, QQ))
    return f


def pullback_invariant(f: Expr, exponents: tuple[Expr, Expr, Expr], x: Symbol) -> Optional[Expr]:
    """The invariant ``f'**2 R(f) - {f, x}/2`` of the pullback by the
    rational function ``f`` of Riemann's equation with the exponent
    differences ``exponents = (e0, e1, einf)`` at ``0, 1, oo`` (in the
    normal form ``z'' = r z``), or ``None`` when ``f`` or the squares of the
    exponent differences are not rational over ``QQ``.

    >>> from sympy_extras.core import Symbol, Rational
    >>> from sympy_extras.solvers.hypergeometric_pullbacks import pullback_invariant
    >>> x = Symbol('x')

    At ``x = 0``, where ``f = x**2`` has the ramification index 2 over the
    exponent difference ``1/2``, the pullback is regular:

    >>> pullback_invariant(x**2, (Rational(1, 2), Rational(1, 3), Rational(1, 3)), x)
    (-5*x**2/36 - 3/4)/(x**4 - 2*x**2 + 1)
    """
    g = _rf_of(f, x)
    squares: list[Fraction] = []
    for e in exponents:
        q = _fraction(e*e)
        if q is None:
            return None
        squares.append(q)
    if g is None:
        return None
    return _rf_expr(_pullback(g, (squares[0], squares[1], squares[2])), x)


def hypergeometric_pullback(r: Expr, x: Symbol, max_degree: int = 6,
                            seconds: Optional[float] = None) -> Optional[HypergeometricPullback]:
    """A rational function ``f`` of degree ``<= max_degree`` and exponent
    differences ``e0, e1, einf`` with ``r = f'**2 R(f) - {f, x}/2``, the
    invariant of the pullback of Riemann's equation (``z'' = r z`` the
    normal form), or ``None`` (none found within ``seconds``, by default
    the time limit of the settings).

    >>> from sympy_extras.core import Symbol, Rational, Integer
    >>> from sympy_extras.solvers.hypergeometric_pullbacks import hypergeometric_pullback, pullback_invariant
    >>> x = Symbol('x')
    >>> r = pullback_invariant(x**2*(3 - 2*x), (Integer(0), Integer(0), Rational(1, 3)), x)
    >>> hypergeometric_pullback(r, x)
    HypergeometricPullback(x**2*(3 - 2*x), (0, 0, 1/3))
    """
    R = _rf_of(r, x)
    if R is None:
        return None
    found = _search(R, max_degree, seconds)
    if not found:
        return None
    best = min((_presentation(h) for h in found), key=_presentation_score)
    e0, e1, ei = (_exponent(e) for e in best.e2)
    return HypergeometricPullback(_argument(best.f, x), (e0, e1, ei))


def _exponent(e2: Fraction) -> Expr:
    """The nonnegative exponent difference of square ``e2``."""
    root = _rational_sqrt(e2)
    return _number(root) if root is not None else sqrt(_number(e2))


# ---------------------------------------------------------------------------
# the solutions: W(x) 2F1(A, B; C; f) with W a product of powers of polynomials

def _hermite(num: QPoly, den: QPoly) -> tuple[_RF, QPoly, QPoly]:
    """Hermite's reduction of the proper fraction ``num/den`` (``den``
    monic): ``(g, a, b)`` with ``num/den = g' + a/b``, ``b`` squarefree
    (Bronstein, *Symbolic Integration I*, 2.2, HermiteReduce)."""
    g = _RF.constant(_ZERO_F)
    D_minus = _pgcd(den, _pdiff(den))
    D_star = _pquo(den, D_minus)
    A = num
    while _deg(D_minus) > 0:
        D_minus2 = _pgcd(D_minus, _pdiff(D_minus))
        D_minus_star = _pquo(D_minus, D_minus2)
        a = dup_neg(_pquo(_pmul(D_star, _pdiff(D_minus)), D_minus), QQ)
        s, _, h = dup_gcdex(a, D_minus_star, QQ)
        # B a + C D_minus_star = A with deg B < deg D_minus_star
        B = _prem(_pmul(_pscale(s, 1/h[0]), A), D_minus_star)
        C = _pquo(_psub(A, _pmul(B, a)), D_minus_star)
        A = _psub(C, _pquo(_pmul(_pdiff(B), D_star), D_minus_star))
        g = g + _RF(B, D_minus)
        D_minus = D_minus2
    return g, A, D_star


def _display(P: QPoly, x: Symbol) -> Expr:
    """A monic irreducible polynomial as an expression with coprime integer
    coefficients, positive at ``0`` (or of positive leading coefficient
    when it vanishes there)."""
    from math import lcm
    denominator = lcm(*[c.denominator for c in P])
    coefficients = [c*denominator for c in P]
    from math import gcd
    content = 0
    for c in coefficients:
        content = gcd(content, int(c))
    coefficients = [c/content for c in coefficients]
    if coefficients[-1] < 0:
        coefficients = [-c for c in coefficients]
    return _expr_of(coefficients, x)


class _Product:
    """``prod P**e`` over monic irreducible polynomials ``P`` with
    expression exponents, and an exponential."""

    def __init__(self) -> None:
        self.powers: dict[tuple[Fraction, ...], Expr] = {}
        self.exponent: Expr = Integer(0)

    def add(self, p: QPoly, e: Expr) -> None:
        """Multiply by ``p**e`` (up to a constant)."""
        if _deg(p) < 1:
            return
        _, factors = dup_qq_factor(p, QQ)
        for g, m in factors:
            key = tuple(dup_monic(g, QQ))
            self.powers[key] = self.powers.get(key, Integer(0)) + m*e

    def expression(self, x: Symbol) -> Expr:
        factors: list[Expr] = []
        for key in sorted(self.powers, key=lambda k: (len(k), [abs(c) for c in k], list(k))):
            e = self.powers[key]
            if e != 0:
                factors.append(_display(list(key), x)**e)
        if self.exponent != 0:
            factors.append(exp(self.exponent))
        return mul(*factors) if factors else Integer(1)


def _exponential_factor(p: _RF, x: Symbol) -> Optional[_Product]:
    """``exp(-Integral(p)/2)`` as powers of irreducible polynomials (the
    logarithmic part of constant residues) and an exponential."""
    from sympy_extras.integrals.indefinite import closed_antiderivative
    product = _Product()
    if p.is_zero():
        return product
    quotient, remainder = dup_div(p.num, p.den, QQ)
    exponent: Expr = Integer(0)
    if quotient:
        from sympy_extras.polys.densetools import dup_integrate
        exponent = exponent - _expr_of(dup_integrate(quotient, 1, QQ), x)/2
    if remainder:
        g, a, b = _hermite(remainder, p.den)
        if not g.is_zero():
            exponent = exponent - _rf_expr(g, x)/2
        rest = _RF(a, b)
        if a:
            _, factors = dup_qq_factor(b, QQ)
            for P, _m in factors:
                P = dup_monic(P, QQ)
                residue = _prem(_pmul(a, dup_invert(_prem(_pdiff(b), P), P, QQ)), P)
                if _deg(residue) <= 0:
                    c = residue[0] if residue else _ZERO_F
                    if c:
                        product.add(P, _number(-c/2))
                        rest = rest - _RF(_pscale(_pdiff(P), c), P)
        if not rest.is_zero():
            integral = closed_antiderivative(_rf_expr(rest, x), x)
            if integral is None:
                return None
            exponent = exponent - integral/2
    product.exponent = exponent
    return product


def _composed_moebius(f: _RF, labels: tuple[int, int, int]) -> _RF:
    """``mu(f)`` for the Möbius transformation sending the points ``labels``
    (``0, 1, 2`` for ``0, 1, oo``) to ``0, 1, oo``."""
    one = _RF.constant(_ONE_F)
    if labels == (0, 1, 2):
        return f
    if labels == (0, 2, 1):
        return f/(f - one)
    if labels == (1, 0, 2):
        return one - f
    if labels == (1, 2, 0):
        return (f - one)/f
    if labels == (2, 0, 1):
        return one/(one - f)
    return one/f


def _integer(e2: Fraction) -> bool:
    root = _rational_sqrt(e2)
    return root is not None and root.denominator == 1


def _relabelled(found: _Found) -> list[_Found]:
    """The six forms of a pullback: ``mu(f)`` with the exponent
    differences permuted, ``mu`` the Möbius transformations permuting ``0,
    1, oo``."""
    return [_Found(_composed_moebius(found.f, labels), (found.e2[labels[0]], found.e2[labels[1]], found.e2[labels[2]]))
            for labels in _LABELS]


def _rf_size(f: _RF) -> int:
    """The number of terms and of the characters of the coefficients."""
    return sum(1 + len(str(c)) for c in f.num + f.den if c)


def _presentation_score(found: _Found) -> tuple[int, int, int, int]:
    """``f`` a polynomial first, then a non-integer exponent difference at
    ``0`` if there is one, then the smallest ``f``."""
    f = found.f
    any_fractional = not all(_integer(e) for e in found.e2)
    return (0 if _deg(f.den) == 0 else 1, 0 if not any_fractional or not _integer(found.e2[0]) else 1,
            _deg(f.num) + _deg(f.den), _rf_size(f))


def _presentation(found: _Found) -> _Found:
    """The form of :func:`_presentation_score` among the six."""
    return min(_relabelled(found), key=_presentation_score)


def _factored(p: QPoly, x: Symbol) -> tuple[Fraction, Expr]:
    """``p`` as ``kappa * prod display(P)**m`` (``kappa`` returned apart)."""
    lc, factors = dup_qq_factor(p, QQ)
    parts: list[Expr] = []
    kappa = p[0]
    for g, m in factors:
        shown = _display(dup_monic(g, QQ), x)
        coefficients = _dup_of(shown, x)
        if coefficients is not None:
            kappa = kappa/coefficients[0]**m
        parts.append(shown**m)
    return kappa, mul(*parts) if parts else Integer(1)


def _argument(f: _RF, x: Symbol) -> Expr:
    """The rational function ``f`` as a product of factors."""
    k1, top = _factored(f.num, x)
    if _deg(f.den) == 0:
        return _number(k1/f.den[0])*top
    k2, bottom = _factored(f.den, x)
    # the constant last: ``(x + 1)/(2*x)``, not ``(x/2 + 1/2)/x``
    return (top/bottom)*_number(k1/k2)


def _sorted_parameters(A: Expr, B: Expr) -> list[Expr]:
    from sympy_extras.core.sorting import default_sort_key
    if A.is_number and B.is_number:
        try:
            if bool(A > B):
                return [B, A]
            return [A, B]
        except TypeError:
            pass
    return sorted([A, B], key=default_sort_key)


class _Form:
    """A solution ``W 2F1(A, B; C; argument)``, not yet an expression."""

    def __init__(self, product: _Product, parameters: list[Expr], lower: Expr, argument: _RF) -> None:
        self.product: Final[_Product] = product
        self.parameters: Final[list[Expr]] = parameters
        self.lower: Final[Expr] = lower
        self.argument: Final[_RF] = argument

    def score(self) -> tuple[int, int]:
        """The number of factors of ``W``, then the size of the argument and
        of the parameters."""
        factors = sum(1 for e in self.product.powers.values() if e != 0) + (self.product.exponent != 0)
        return (factors, _rf_size(self.argument) + len(str(self.parameters)) + len(str(self.lower)))

    def expression(self, x: Symbol) -> Expr:
        return self.product.expression(x)*hyper(self.parameters, [self.lower], _argument(self.argument, x))


def _solution(f: _RF, e: tuple[Expr, Expr, Expr], s0: Expr, s1: Expr, at_one: bool, outer: _Product) -> _Form:
    """``W u(f)`` for the solution ``t**((1 + s0)/2) (1 - t)**((1 + s1)/2)
    2F1((1 + s0 + s1 + einf)/2, (1 + s0 + s1 - einf)/2; 1 + s0; t)`` of
    Riemann's normal form (``1 + s1`` and ``1 - t`` at ``1``), ``W =
    exp(-Integral(b/a)/2) f'**(-1/2)`` times the powers of ``f`` and ``1 -
    f``."""
    ei = e[2]
    A = (1 + s0 + s1 + ei)/2
    B = (1 + s0 + s1 - ei)/2
    product = _Product()
    product.powers = dict(outer.powers)
    product.exponent = outer.exponent
    num, den = f.num, f.den
    derivative = _psub(_pmul(_pdiff(num), den), _pmul(num, _pdiff(den)))
    e_f = (1 + s0)/2
    e_1f = (1 + s1)/2
    product.add(derivative, Rational(-1, 2))
    product.add(num, e_f)
    product.add(_psub(den, num), e_1f)
    product.add(den, 1 - e_f - e_1f)
    if at_one:
        return _Form(product, _sorted_parameters(A, B), 1 + s1, _RF(_psub(den, num), den))
    return _Form(product, _sorted_parameters(A, B), 1 + s0, f)


def _simplest(candidates: list[_Form]) -> _Form:
    """The candidate with the fewest factors, then the shortest."""
    return min(candidates, key=lambda form: form.score())


def _named_solution(e: Expr, x: Symbol) -> Expr:
    """``e`` with its ``2F1`` named (complete elliptic integrals) when that
    is shorter: only tried for half-integer parameters, the only ones
    which ``hyperexpand`` writes with ``K`` and ``E``."""
    from sympy_extras.functions.special.hyper import Hyper
    from sympy_extras.core.basic import preorder_traversal
    for node in preorder_traversal(e):
        if isinstance(node, Hyper):
            for p in list(node.ap) + list(node.bq):
                if not (isinstance(p, Rational) and int(p.q) <= 2):
                    return e
    from .special import _named
    named = _named(e, x)
    return named if len(str(named)) < len(str(e)) else e


def hypergeometric_pullback_solutions(a: Expr, b: Expr, c: Expr, x: Symbol, max_degree: int = 6,
                                      seconds: Optional[float] = None) -> Optional[list[Expr]]:
    """Two independent solutions of ``a y'' + b y' + c y = 0`` (rational
    coefficients over ``QQ``) of the form ``W(x) 2F1(A, B; C; f(x))``, ``f``
    a rational function of degree at most ``max_degree`` and ``W`` a
    product of powers of polynomials and an exponential, or ``None`` when
    no such pullback was found (within ``seconds``, the time limit of the
    settings by default). See the module documentation for the method and
    the form of the answer.

    Parameters
    ==========

    a, b, c : the coefficients, rational functions of ``x`` with rational
        coefficients (``None`` is returned for parameters)
    x : the variable
    max_degree : the largest degree of ``f`` searched
    seconds : the time limit of the search

    Returns
    =======

    ``[y1, y2]`` or ``None``.

    Examples
    ========

    >>> from sympy_extras.core import Symbol
    >>> from sympy_extras.solvers.hypergeometric_pullbacks import hypergeometric_pullback_solutions
    >>> x = Symbol('x')

    The equation of ``2F1(1/2, 1/2; 1; 4 x (1 - x))`` (a quadratic
    transformation; the complete elliptic integral ``K(k**2) = pi/2
    2F1(1/2, 1/2; 1; k**2)``):

    >>> hypergeometric_pullback_solutions(x*(x - 1)*(2*x - 1), 6*x**2 - 6*x + 1, 2*x - 1, x)
    [elliptic_k(4*x*(1 - x)), elliptic_k((1 - 2*x)**2)]

    The periods of the elliptic curves of Franel's numbers (Zagier's
    sporadic case A), a pullback of degree three:

    >>> hypergeometric_pullback_solutions(x*(1 - 7*x - 8*x**2), 1 - 14*x - 24*x**2, -2 - 8*x, x)
    [hyper((1/3, 2/3), (1,), 27*x/(4*x + 1)**3)/(4*x + 1), hyper((1/3, 2/3), (1,), (1 - 8*x)**2*(x + 1)/(4*x + 1)**3)/(4*x + 1)]

    References
    ==========

    See the module documentation.
    """
    from sympy_extras.core.function import expand
    try:
        A_ = _rf_of(expand(a), x)
        B_ = _rf_of(expand(b), x)
        C_ = _rf_of(expand(c), x)
    except (ValueError, TypeError, NotImplementedError):
        return None
    if A_ is None or B_ is None or C_ is None or A_.is_zero():
        return None
    p = B_/A_
    q = C_/A_
    r = p*p.scaled(Fraction(1, 4)) + p.diff().scaled(Fraction(1, 2)) - q
    found = _search(r, max_degree, seconds)
    if not found:
        return None
    outer = _exponential_factor(p, x)
    if outer is None:
        return None
    pairs = [(_pair(h, outer), _presentation_score(h)) for g in found for h in _relabelled(g)]
    best = min(pairs, key=lambda pair: (pair[0][0].score()[0] + pair[0][1].score()[0], pair[1],
                                        pair[0][0].score()[1] + pair[0][1].score()[1]))
    return [_named_solution(form.expression(x), x) for form in best[0]]


def _pair(found: _Found, outer: _Product) -> list[_Form]:
    """Two independent solutions for the pullback ``found`` (its labels as
    they are), the simpler first: Kummer's two solutions at ``0`` when the
    exponent difference there is not an integer, the solution of exponent
    0 at ``0`` and that at ``1`` otherwise; of the two forms of each
    (Euler's transformation), the simpler."""
    e = (_exponent(found.e2[0]), _exponent(found.e2[1]), _exponent(found.e2[2]))
    e0, e1 = e[0], e[1]
    first = _simplest([_solution(found.f, e, e0, s1, False, outer) for s1 in (e1, -e1)])
    if not _integer(found.e2[0]):
        second = _simplest([_solution(found.f, e, -e0, s1, False, outer) for s1 in (e1, -e1)])
    else:
        second = _simplest([_solution(found.f, e, s0, e1, True, outer) for s0 in (e0, -e0)])
    return sorted([first, second], key=lambda form: form.score())
