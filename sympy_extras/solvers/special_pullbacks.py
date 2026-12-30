"""Second order linear equations solved by Bessel functions of the square
root of a rational function and by Whittaker functions of a rational
function: pullbacks of Bessel's and Whittaker's equations.

The normal form `z'' = r(x) z` of `a y'' + b y' + c y = 0` (`p = b/a`,
`q = c/a`, `r = p^2/4 + p'/2 - q`, `y = z e^{-\\int p/2}`) is the same for
all the equations related by an exponential product `y \\mapsto e^{\\int
u} y`, `u` rational. A change of the independent variable `t = \\phi(x)`
turns `Z'' = R(t) Z` into `w'' = [\\phi'^2 R(\\phi) - \\tfrac12 \\{\\phi,
x\\}] w`, `w = Z(\\phi) \\phi'^{-1/2}` (`\\{\\phi, x\\}` the Schwarzian
derivative). With `\\phi = \\sqrt f` in the invariant `R(t) = (\\nu^2 -
1/4)/t^2 - 1` of **Bessel's** equation (even in `t`, so that the
coefficients stay rational), and with `\\phi = f` in the invariant `R(t)
= 1/4 - \\kappa/t + (\\mu^2 - 1/4)/t^2` of **Whittaker's** equation:

.. math::

    r_B = (\\nu^2 - 1)\\frac{f'^2}{4 f^2} - \\frac{f'^2}{4 f} - \\frac12\\{f, x\\},
    \\qquad
    r_W = \\frac{f'^2}{4} - \\kappa \\frac{f'^2}{f} + \\Big(\\mu^2 - \\frac14\\Big)\\frac{f'^2}{f^2}
          - \\frac12\\{f, x\\}.

The equation is solved by `e^{\\int h} J_\\nu(\\sqrt f)`, `h = -p/2 +
(f'/f - f''/f')/2` (and by ``bessely``, or ``besselj`` of `-\\nu`; by
``besseli`` and ``besselk`` of `\\sqrt{-f}` for the modified functions,
`f` "negative"), or by `e^{\\int h} M_{\\kappa, \\pm\\mu}(f)`, `h = -p/2 -
f''/(2 f')` (``1F1`` with the factors `e^{-f/2} f^{\\mu + 1/2}` taken in,
and `W_{\\kappa, \\mu}` as a Meijer G-function where `2\\mu` is an integer,
as :mod:`sympy_extras.solvers.special` writes them).

**Finding** `f` (Debeerst, van Hoeij and Koepf for Bessel; van Hoeij and
Yuan for Whittaker). Every term of `r_B` but `-f'^2/(4f) = -((\\sqrt
f)')^2` is `O(t^{-2})` at a pole of order `m` of `f` (`t` the local
parameter), so the poles of `f` are the poles of order `m + 2 \\ge 3` of
`r` (its irregular singular points, infinity included), and `(\\sqrt f)'
\\equiv \\sqrt{-r} \\bmod O(t^{m/2 - 1})`: the Puiseux expansion of
`\\sqrt{-r}` integrated gives `\\sqrt f` modulo `O(t^{m/2})`, up to its
constant term `g_0` when `m` is even (the expansion has no `t^{-1}` term
then, or there is no `f`), so its square gives the whole polar part of
`f`, exactly for an odd `m`, linear in one unknown for an even `m`; the
square root of the leading coefficient cancels in the square, and the
polar parts at the roots of an irreducible factor of the denominator are
computed once over its residue field and summed over the conjugates. For
`r_W`, `\\sqrt r = f'/2 - \\kappa f'/f + O(t^{m - 1})` at a pole of order
`m` of `f` (a pole of order `2m + 2` of `r`): the terms below `t^{-1}`
give the polar part of `f`, the coefficient of `t^{-1}` gives `\\kappa m`
(one sign per pole, the same `\\kappa` at all of them). So `f` is the sum
of these polar parts plus a constant, linear in at most one unknown per
pole and that constant.

The other singular points of `r` are regular: a zero of order `k` of `f`
has the exponent difference `k\\nu` (Bessel) or `2k\\mu` (Whittaker), a
simple pole of `r` when `k = 1` and `\\nu^2 = 1` (`\\mu^2 = 1/4`), with the
residue `-f'/4` (`-\\kappa f'`); a critical point of `f` of order `e`
(`f - f(s)` vanishing to the order `e \\ge 2`) has the exponent difference
`e`. Every other point is ordinary, and a zero of order `k` of `f` is
invisible only when `k\\nu = 1` (`2k\\mu = 1`). As the number of zeros of
`f` is that of its poles, the candidate values of `\\nu^2` (`4\\mu^2`) are
finitely many; for each of them and each choice of the kind of every
regular singular point the conditions on `f` (a factor `q^k` of its
numerator, `q^{e - 1}` of that of `f'`, the residues) are linear in the
unknowns; the unknowns left (where zeros are invisible: Airy's equation,
`\\nu = 1/3`) are solved from the polynomial equations of `r = r_B` (`r_W`)
by the native ``solve_system``. Every candidate is checked by the exact
identity `r = r_B` (`r_W`): no answer is returned without it.

**Gauge transformations** (Bessel). An equation whose normal form is not
that of a pullback can still be solved by `z = \\sqrt{R} (A w + B w')`,
`R, A, B` rational, `w` a solution of the normal form `w'' = s w` of a
pullback (the derivative of a Bessel function, `w + x w'`, apparent
singular points). A gauge transformation keeps the exponential parts at
the irregular points (the terms of `\\sqrt{-r}` below `t^{-1}`: the
coefficients of `f` below `t^{-m/2}`, the others unknown) and the
exponent differences modulo the integers at the regular points (those
with a non-integer difference, or with a logarithm by Frobenius'
recurrence, are the zeros of `f`; the others are apparent): the
candidates `(f, \\nu)` come from these, and the map, when there is one,
from the rational solutions of an operator of order four
(:func:`projective_gauge`), with an exact check. Only for rational
numbers as coefficients: with parameters or algebraic numbers this step
is not tried (``None``). The zeros of `f` must all be seen: a zero
where the exponent difference is an integer without a logarithm (as
Airy's `x = 0`, `\\nu = 1/3` at a triple zero) looks like an apparent
singular point, and is not found on this path.

Scope: an equation related to a pullback by an exponential product (the
normal forms coincide), and, for Bessel's equation with rational
coefficients, by a gauge transformation. The Whittaker pullbacks are
sought when the poles of `f` are rational points and infinity (the polar
parts need the square root of the leading coefficient of `r` in the
residue field), without gauge transformations; `\\kappa = 0` is Bessel's
case (`M_{0, \\mu}(f)` is `\\sqrt f I_\\mu(f/2)`). The module works on the
objects of the core and imports no SymPy.

References
==========

.. [DvHK] R. Debeerst, M. van Hoeij, W. Koepf, Solving differential
   equations in terms of Bessel functions, ISSAC 2008.
.. [vHY] M. van Hoeij, Q. Yuan, Finding all Bessel type solutions for
   linear differential equations with rational function coefficients,
   ISSAC 2010; Q. Yuan, Finding all Bessel type solutions for linear
   differential equations with rational function coefficients, thesis,
   Florida State University, 2012 (Whittaker and Kummer functions).
.. [DLMF] NIST Digital Library of Mathematical Functions, 10.2 (Bessel's
   equation), 13.14 (Whittaker's equation).

Examples
========

>>> from sympy_extras.core import Integer, Symbol, symbols
>>> from sympy_extras.solvers.special_pullbacks import pullback_solutions
>>> x, n = symbols('x n')
>>> f = x**3 + x
>>> fp, fpp = f.diff(x), f.diff(x, 2)
>>> pullback_solutions(Integer(1), fp/f - fpp/fp, fp**2*(f - n**2)/(4*f**2), x)
[besselj(n, sqrt(x**3 + x)), bessely(n, sqrt(x**3 + x))]
"""
from __future__ import annotations

import math
from fractions import Fraction
from itertools import product as cartesian
from typing import Callable, Final, Optional, Sequence

from sympy_extras.core.add import Add, add
from sympy_extras.core.basic import Basic
from sympy_extras.core.expr import Expr
from sympy_extras.core.exprtools import factor_terms
from sympy_extras.core.function import expand
from sympy_extras.core.mul import Mul, mul
from sympy_extras.core.numbers import Integer, Rational
from sympy_extras.core.power import sqrt
from sympy_extras.core.symbol import Dummy, Symbol
from sympy_extras.functions.elementary.exponential import Log, exp
from sympy_extras.functions.special.bessel import besseli, besselj, besselk, bessely
from sympy_extras.functions.special.hyper import hyper
from sympy_extras.polys.euclidtools import dup_qq_gcd
from sympy_extras.polys.polytools import sqf_list

from .kovacic import normal_form
from .linear_ode import _FAILURES, UPoly, _factor_list, _logarithmic_part, _normal, _replaced
from .special import _sqrt_parameter, _tidy, _whittaker_second, _without_constant

__all__ = ['pullback_solutions', 'bessel_pullback', 'whittaker_pullback', 'BesselPullback', 'WhittakerPullback',
           'bessel_invariant', 'whittaker_invariant', 'projective_gauge', 'Gauge']

_ZERO: Final[Expr] = Integer(0)
_ONE: Final[Expr] = Integer(1)
_HALF: Final[Expr] = Rational(1, 2)
_QUARTER: Final[Expr] = Rational(1, 4)

#: the most choices of the kinds of the regular singular points tried
_MAX_ASSIGNMENTS: Final[int] = 400


# ---------------------------------------------------------------------------
# polynomials with normalised coefficients

def _upoly(e: Expr, x: Symbol) -> UPoly:
    """The polynomial of ``e`` in ``x`` with its coefficients normalised;
    ``ValueError`` when it is no polynomial."""
    found = UPoly.of(e, x)
    return UPoly({k: _normal(c) for k, c in found.terms_.items()}, x)


def _times(a: UPoly, b: UPoly) -> UPoly:
    product: dict[int, Expr] = {}
    for i, u in a.terms_.items():
        for j, v in b.terms_.items():
            product[i + j] = product.get(i + j, _ZERO) + u*v
    return UPoly({k: _normal(c) for k, c in product.items()}, a.x)


def _power(a: UPoly, k: int) -> UPoly:
    result = UPoly({0: _ONE}, a.x)
    for _ in range(k):
        result = _times(result, a)
    return result


# ---------------------------------------------------------------------------
# places of the projective line over the field of the coefficients

class _Place:
    """The roots of a monic irreducible polynomial ``q`` of ``K[x]`` (``K``
    the field of the coefficients), or infinity (``q`` is ``None``). The
    elements of the residue field ``K[theta]/(q)`` are expressions
    polynomial in ``theta`` of degree below that of ``q``, those of ``K``
    themselves at infinity and when ``q`` is linear (``theta`` its root)."""

    def __init__(self, q: Optional[UPoly], x: Symbol) -> None:
        self.q: Final[Optional[UPoly]] = q
        self.x: Final[Symbol] = x
        self.theta: Final[Symbol] = Dummy('theta')
        self.degree: Final[int] = 1 if q is None else q.degree()
        self.root: Final[Optional[Expr]] = _normal(-q.coeff(0)/q.coeff(1)) if q is not None and q.degree() == 1 else None
        self.modulus: Final[Optional[UPoly]] = (UPoly(dict(q.terms_), self.theta)
                                                if q is not None and q.degree() > 1 else None)

    @property
    def at_infinity(self) -> bool:
        return self.q is None

    def reduce(self, e: Expr) -> Expr:
        if self.modulus is None:
            return _normal(e)
        return _upoly(expand(e), self.theta).rem(self.modulus).as_expr()

    def mul(self, a: Expr, b: Expr) -> Expr:
        return self.reduce(a*b)

    def is_zero(self, a: Expr) -> bool:
        return self.reduce(a) == _ZERO

    def inverse(self, a: Expr) -> Optional[Expr]:
        """``1/a`` in the residue field, ``None`` for ``0``."""
        a = self.reduce(a)
        if a == _ZERO:
            return None
        if self.modulus is None:
            return _normal(_ONE/a)
        # the extended Euclidean algorithm: s*a = g modulo q
        r0, r1 = self.modulus, _upoly(a, self.theta)
        s0, s1 = UPoly({}, self.theta), UPoly({0: _ONE}, self.theta)
        while not r1.is_zero:
            quotient, remainder = r0.div(r1)
            r0, r1 = r1, remainder
            s0, s1 = s1, s0 - _times(quotient, s1)
        if r0.degree() != 0:
            return None
        return self.reduce(s0.as_expr()/r0.LC())

    def value(self, p: UPoly) -> Expr:
        """``p(theta)``."""
        if self.root is not None:
            return _normal(_replaced(p.as_expr(), {self.x: self.root}))
        return self.reduce(_replaced(p.as_expr(), {self.x: self.theta}))

    def taylor(self, p: UPoly, count: int) -> list[Expr]:
        """The coefficients of ``p(theta + t)`` from ``t**0``."""
        found: list[Expr] = []
        derivative = p
        factorial = 1
        for k in range(count):
            if k:
                factorial *= k
                derivative = derivative.diff()
            found.append(self.reduce(self.value(derivative)/factorial))
        return found

    def as_function(self, e: Expr) -> Expr:
        """An element of the residue field as a polynomial in ``x``."""
        return _replaced(e, {self.theta: self.x}) if self.modulus is not None else e

    def polar_sum(self, coefficients: dict[int, Expr]) -> Expr:
        """``sum a_e t**e`` over the exponents ``e < 0``, ``t`` the local
        parameter (``x - theta``, or ``1/x`` at infinity), summed over the
        conjugate points: ``sum_theta a(theta)/(x - theta)**j`` is the
        ``(j - 1)``-th derivative of ``R/q`` times ``(-1)**(j - 1)/(j -
        1)!``, ``R = a q' mod q`` (Lagrange)."""
        x = self.x
        terms: list[Expr] = []
        for e, a in coefficients.items():
            if e >= 0 or a == _ZERO:
                continue
            j = -e
            if self.q is None:
                terms.append(a*x**j)
            elif self.root is not None:
                terms.append(a/(x - self.root)**j)
            else:
                q = self.q
                R = _upoly(expand(self.as_function(a)*q.diff().as_expr()), x).rem(q)
                partial: Expr = R.as_expr()/q.as_expr()
                if j > 1:
                    partial = partial.diff(x, j - 1)*Integer(-1)**(j - 1)/_factorial(j - 1)
                terms.append(partial)
        return add(*terms) if terms else _ZERO


def _factorial(n: int) -> Expr:
    value = 1
    for k in range(2, n + 1):
        value *= k
    return Integer(value)


def _laurent(num: UPoly, den: UPoly, place: _Place, shift: int, count: int) -> Optional[tuple[int, list[Expr]]]:
    """The valuation and the first ``count`` coefficients of ``num/den``
    times ``t**shift`` at the place, ``t`` its local parameter."""
    if num.is_zero:
        return None
    if place.at_infinity:
        a = [num.coeff(num.degree() - k) for k in range(num.degree() + 1)]
        b = [den.coeff(den.degree() - k) for k in range(den.degree() + 1)]
        valuation = den.degree() - num.degree()
    else:
        a = place.taylor(num, num.degree() + 1)
        b = place.taylor(den, den.degree() + 1)
        va = next((k for k, v in enumerate(a) if v != _ZERO), None)
        vb = next((k for k, v in enumerate(b) if v != _ZERO), None)
        if va is None or vb is None:
            return None
        a, b = a[va:], b[vb:]
        valuation = va - vb
    inverse = place.inverse(b[0])
    if inverse is None:
        return None
    found: list[Expr] = []
    for k in range(count):
        value = a[k] if k < len(a) else _ZERO
        for i in range(1, min(k, len(b) - 1) + 1):
            value = value - place.mul(b[i], found[k - i])
        found.append(place.mul(value, inverse))
    return valuation + shift, found


def _sqrt_series(u: Sequence[Expr], place: _Place) -> list[Expr]:
    """The coefficients of ``(1 + u)**(1/2)``, ``u = sum u_j t**j`` with
    ``u_0 = 0``."""
    sigma: list[Expr] = [_ONE]
    for j in range(1, len(u)):
        value = u[j]
        for i in range(1, j):
            value = value - place.mul(sigma[i], sigma[j - i])
        sigma.append(place.reduce(value/2))
    return sigma


# ---------------------------------------------------------------------------
# the singular points of the normal form

class _Singular:
    """A singular point of ``r``: its place, the order of the pole of
    ``r`` there (in the local parameter, the normal form transformed at
    infinity), and for a regular one the coefficient ``A`` of ``t**-2``
    (in ``K``, ``None`` when it is not the same at the conjugate points)
    and the residue of a simple pole (in the residue field)."""

    def __init__(self, place: _Place, order: int, A: Optional[Expr], residue: Optional[Expr]) -> None:
        self.place: Final[_Place] = place
        self.order: Final[int] = order
        self.A: Final[Optional[Expr]] = A
        self.residue: Final[Optional[Expr]] = residue


class _Invariant:
    """The normal form ``r = num/den`` and its singular points."""

    def __init__(self, r: Expr, x: Symbol) -> None:
        self.r: Final[Expr] = _normal(r)
        self.x: Final[Symbol] = x
        num, den = self.r.as_numer_denom()
        self.num: Final[UPoly] = _upoly(num, x)
        self.den: Final[UPoly] = _upoly(den, x)
        self.irregular: Final[list[_Singular]] = []
        self.regular: Final[list[_Singular]] = []
        self.valid: bool = True
        if self.num.is_zero:
            self.valid = False
            return
        for factor, multiplicity in _factor_list(self.den.as_expr(), x):
            try:
                q = _upoly(factor, x)
            except ValueError:
                self.valid = False
                return
            if q.degree() < 1:
                continue
            self._finite(q.monic(), multiplicity)
        order = self.den.degree() - self.num.degree()      # r ~ x**-order
        place = _Place(None, x)
        ratio = _normal(self.num.LC()/self.den.LC())
        if order <= 1:
            self.irregular.append(_Singular(place, 4 - order, None, None))
        elif order == 2:
            self.regular.append(_Singular(place, 2, ratio, None))
        elif order == 3:
            self.regular.append(_Singular(place, 1, _ZERO, ratio))

    def _finite(self, q: UPoly, multiplicity: int) -> None:
        place = _Place(q, self.x)
        if multiplicity >= 3:
            self.irregular.append(_Singular(place, multiplicity, None, None))
            return
        cofactor, remainder = self.den.div(_power(q, multiplicity))
        if not remainder.is_zero:
            self.valid = False
            return
        derivative = place.value(q.diff())
        scale = place.mul(place.value(cofactor), derivative if multiplicity == 1 else place.mul(derivative, derivative))
        inverse = place.inverse(scale)
        if inverse is None:
            self.valid = False
            return
        value = place.mul(place.value(self.num), inverse)
        if multiplicity == 2:
            A: Optional[Expr] = value if not value.has(place.theta) else None
            self.regular.append(_Singular(place, 2, A, None))
        else:
            self.regular.append(_Singular(place, 1, _ZERO, value))

    def expansion(self, singular: _Singular, count: int) -> Optional[list[Expr]]:
        """The first ``count`` coefficients of ``r`` at an irregular point,
        from ``t**-order`` (``r(1/t)/t**4`` at infinity)."""
        place = singular.place
        found = _laurent(self.num, self.den, place, -4 if place.at_infinity else 0, count)
        if found is None or found[0] != -singular.order:
            return None
        return found[1]


# ---------------------------------------------------------------------------
# the function f: polar parts, unknowns and conditions

class _Ansatz:
    """``f = num/den``, ``num`` linear in the unknowns."""

    def __init__(self, f: Expr, den: UPoly, unknowns: list[Symbol], x: Symbol) -> None:
        self.f: Final[Expr] = f
        self.den: Final[UPoly] = den
        self.num: Final[UPoly] = _upoly(_normal(f*den.as_expr()), x)
        self.unknowns: Final[list[Symbol]] = unknowns
        self.x: Final[Symbol] = x

    @property
    def total(self) -> int:
        """The number of the poles (and so of the zeros) of ``f``."""
        return max(self.den.degree(), self.num.degree()) if self.num.degree() >= 0 else 0


def _bessel_polar(invariant: _Invariant, singular: _Singular) -> Optional[tuple[dict[int, Expr], dict[int, Expr]]]:
    """The polar part of ``f`` at an irregular point of ``r_B``: the
    coefficients of ``t**e``, and for an even order ``m`` those of the
    unknown constant term of ``sqrt(f)/sqrt(c)`` (``c`` the leading
    coefficient of ``-r``); ``None`` when ``sqrt(-r)`` has a ``t**-1``
    term."""
    place = singular.place
    m = singular.order - 2
    found = invariant.expansion(singular, m)
    if found is None:
        return None
    rho = [place.reduce(-v) for v in found]
    c = rho[0]
    inverse = place.inverse(c)
    if inverse is None:
        return None
    sigma = _sqrt_series([_ZERO] + [place.mul(rho[j], inverse) for j in range(1, m)], place)
    if m % 2 == 0 and not place.is_zero(sigma[m//2]):
        return None
    # sqrt(f)/sqrt(c) = sum a_j t**(j - m/2) + (unknown) + O(t**(m/2))
    a = {j: place.reduce(2*sigma[j]/(2*j - m)) for j in range(m) if 2*j != m}
    polar: dict[int, Expr] = {}
    for s in range(m):
        total = [place.mul(a[i], a[s - i]) for i in range(s + 1) if i in a and s - i in a]
        polar[s - m] = place.mul(c, add(*total)) if total else _ZERO
    unknown: dict[int, Expr] = {}
    if m % 2 == 0:
        for j in range(m//2):
            unknown[j - m//2] = place.mul(2*c, a[j])
    return polar, unknown


def _bessel_ansatz(invariant: _Invariant) -> Optional[_Ansatz]:
    """``f`` with the polar parts of ``r_B`` at the irregular points."""
    x = invariant.x
    if not invariant.irregular:
        return None
    parts: list[Expr] = []
    unknowns: list[Symbol] = []
    den = UPoly({0: _ONE}, x)
    for singular in invariant.irregular:
        place = singular.place
        found = _bessel_polar(invariant, singular)
        if found is None:
            return None
        polar, unknown = found
        parts.append(place.polar_sum(polar))
        if unknown:
            hs = [Dummy('h') for _ in range(place.degree)]
            unknowns.extend(hs)
            h: Expr = add(*[hs[i]*place.theta**i for i in range(place.degree)]) if place.modulus is not None else hs[0]
            parts.append(place.polar_sum({e: place.mul(h, v) for e, v in unknown.items()}))
        if place.q is not None:
            den = _times(den, _power(place.q, singular.order - 2))
    c0 = Dummy('c0')
    unknowns.append(c0)
    return _Ansatz(add(*parts) + c0, den, unknowns, x)


def _whittaker_polar(invariant: _Invariant, singular: _Singular) -> Optional[tuple[dict[int, Expr], Expr]]:
    """The polar part of ``f`` at an irregular point of ``r_W`` (one sign
    of the square root) and ``kappa``."""
    place = singular.place
    n = singular.order
    if n % 2 or n < 4 or place.modulus is not None:
        return None
    m = (n - 2)//2
    found = invariant.expansion(singular, m + 1)
    if found is None:
        return None
    rho0 = found[0]
    w = _sqrt_parameter(rho0)
    inverse = place.inverse(rho0)
    if inverse is None:
        return None
    sigma = _sqrt_series([_ZERO] + [place.mul(found[j], inverse) for j in range(1, m + 1)], place)
    polar = {j - m: _normal(2*w*sigma[j]/(j - m)) for j in range(m)}
    return polar, _normal(w*sigma[m]/m)


# ---------------------------------------------------------------------------
# linear conditions

def _coefficient_equations(p: UPoly) -> list[Expr]:
    return [c for c in p.terms_.values() if c != _ZERO]


def _zero_conditions(ansatz: _Ansatz, singular: _Singular, k: int) -> list[Expr]:
    """``f`` vanishes to the order ``k`` at the point."""
    q = singular.place.q
    if q is None:
        bound = ansatz.den.degree() - k
        return [c for e, c in ansatz.num.terms_.items() if e > bound]
    return _coefficient_equations(ansatz.num.rem(_power(q, k)))


def _derivative_numerator(ansatz: _Ansatz) -> UPoly:
    """The numerator ``N' D - N D'`` of ``f'``."""
    N, D = ansatz.num, ansatz.den
    return _upoly(expand(N.diff().as_expr()*D.as_expr() - N.as_expr()*D.diff().as_expr()), ansatz.x)


def _critical_conditions(ansatz: _Ansatz, singular: _Singular, e: int) -> list[Expr]:
    """``f - f(s)`` vanishes to the order ``e`` at the point."""
    q = singular.place.q
    D = ansatz.den
    if q is None:
        top = D.degree()
        shifted = D.scaled(ansatz.num.coeff(top))
        difference = ansatz.num.scaled(D.LC()) - shifted
        return [c for j, c in difference.terms_.items() if j > top - e]
    return _coefficient_equations(_derivative_numerator(ansatz).rem(_power(q, e - 1)))


def _slope_conditions(ansatz: _Ansatz, singular: _Singular, slope: Expr) -> list[Expr]:
    """``f'`` is ``slope`` at a simple zero of ``f`` (``slope`` in the
    residue field; at infinity the derivative in ``t = 1/x``)."""
    place = singular.place
    D = ansatz.den
    if place.q is None:
        return [_normal(ansatz.num.coeff(D.degree() - 1) - slope*D.LC())]
    # f' = N'/D modulo q where q divides N
    target = _upoly(expand(ansatz.num.diff().as_expr() - place.as_function(slope)*D.as_expr()), ansatz.x)
    return _coefficient_equations(target.rem(place.q))


def _linear_solution(equations: Sequence[Expr], unknowns: Sequence[Symbol]) -> Optional[dict[Symbol, Expr]]:
    """A solution of linear equations in the unknowns, the pivots written
    with the free unknowns; ``None`` when there is none."""
    rows: list[list[Expr]] = []
    zero: dict[Basic, Basic] = {u: _ZERO for u in unknowns}
    for equation in equations:
        e = expand(equation)
        if e == _ZERO:
            continue
        constant = _normal(_replaced(e, zero))
        row = [_normal(e.diff(u)) for u in unknowns] + [constant]
        if any(v.free_symbols & set(unknowns) for v in row):
            return None
        rows.append(row)
    pivots: list[int] = []
    rank = 0
    for column in range(len(unknowns)):
        found = next((i for i in range(rank, len(rows)) if rows[i][column] != _ZERO), None)
        if found is None:
            continue
        rows[rank], rows[found] = rows[found], rows[rank]
        lead = rows[rank][column]
        rows[rank] = [_normal(v/lead) for v in rows[rank]]
        for i in range(len(rows)):
            if i != rank and rows[i][column] != _ZERO:
                factor = rows[i][column]
                rows[i] = [_normal(a - factor*b) for a, b in zip(rows[i], rows[rank])]
        pivots.append(column)
        rank += 1
    if any(row[-1] != _ZERO for row in rows[rank:]):
        return None
    solution: dict[Symbol, Expr] = {}
    for i, column in enumerate(pivots):
        row = rows[i]
        value: Expr = -row[-1]
        for j, u in enumerate(unknowns):
            if j != column and j not in pivots and row[j] != _ZERO:
                value = value - row[j]*u
        solution[unknowns[column]] = _normal(value)
    return solution


# ---------------------------------------------------------------------------
# the search

class _Kind:
    """The kind of a regular singular point: a zero of ``f`` of order
    ``k`` or a critical point of order ``e``."""

    def __init__(self, singular: _Singular, zero: bool, order: int) -> None:
        self.singular: Final[_Singular] = singular
        self.zero: Final[bool] = zero
        self.order: Final[int] = order


def _positive_integer_root(value: Expr) -> Optional[int]:
    """``k > 0`` with ``k**2 = value``."""
    if not isinstance(value, Rational) or not value.is_positive:
        return None
    if not isinstance(value, Integer):
        return None
    n = int(value)
    k = int(round(n**0.5))
    for candidate in (k - 1, k, k + 1):
        if candidate > 0 and candidate*candidate == n:
            return candidate
    return None


def _assignments(regular: list[_Singular], total: int) -> list[tuple[Expr, list[_Kind]]]:
    """The candidate values of ``lambda**2`` (``nu**2``, ``4 mu**2``) with
    the kinds of the regular singular points: a zero of order ``k`` has
    the exponent difference ``k lambda``, a critical point of order ``e``
    the difference ``e``; the zeros not seen are of the order ``k`` with
    ``k lambda = 1``."""
    deltas: list[Optional[Expr]] = []
    for s in regular:
        deltas.append(None if s.A is None else _normal(1 + 4*s.A))
    if any(d is None for d in deltas):
        return []
    candidates: list[Expr] = []

    def add(value: Expr) -> None:
        value = _normal(value)
        if all(_normal(value - v) != _ZERO for v in candidates):
            candidates.append(value)
    for s, d in zip(regular, deltas):
        if d is None:
            continue
        if s.order == 1:
            add(_ONE)
            continue
        for k in range(1, total//s.place.degree + 1):
            add(d/(k*k))
    for k in range(2, total + 1):
        add(Rational(1, k*k))
    found: list[tuple[Expr, list[_Kind]]] = []
    for lam2 in candidates:
        options: list[list[_Kind]] = []
        for s, d in zip(regular, deltas):
            if d is None:
                break
            kinds: list[_Kind] = []
            degree = s.place.degree
            if s.order == 1:
                if _normal(lam2 - 1) == _ZERO:
                    kinds.append(_Kind(s, True, 1))
            else:
                if lam2 == _ZERO:
                    if d == _ZERO:
                        kinds.extend(_Kind(s, True, k) for k in range(1, total//degree + 1))
                else:
                    k_ = _positive_integer_root(_normal(d/lam2))
                    if k_ is not None and k_*degree <= total:
                        kinds.append(_Kind(s, True, k_))
                e = _positive_integer_root(d)
                if e is not None and e >= 2:
                    kinds.append(_Kind(s, False, e))
            if not kinds:
                break
            options.append(kinds)
        else:
            inverse_order: Optional[int] = None
            if lam2 != _ZERO:
                root = _positive_integer_root(_normal(1/lam2))
                inverse_order = root if root is not None and root >= 2 else None
            for choice in cartesian(*options):
                visible = sum(kind.order*kind.singular.place.degree for kind in choice if kind.zero)
                if visible > total:
                    continue
                left = total - visible
                if left and (inverse_order is None or left % inverse_order):
                    continue
                found.append((lam2, list(choice)))
                if len(found) >= _MAX_ASSIGNMENTS:
                    return found
    return found


def _conditions(ansatz: _Ansatz, kinds: list[_Kind], slope: Optional[Expr]) -> Optional[list[Expr]]:
    """The linear conditions of the kinds; ``slope`` is the factor of the
    residue giving ``f'`` at a simple pole of ``r`` (``-4`` for Bessel,
    ``-1/kappa`` for Whittaker), ``None`` when there is none."""
    equations: list[Expr] = []
    for kind in kinds:
        s = kind.singular
        if kind.zero:
            equations.extend(_zero_conditions(ansatz, s, kind.order))
            if s.order == 1:
                if slope is None or s.residue is None:
                    return None
                equations.extend(_slope_conditions(ansatz, s, s.place.reduce(slope*s.residue)))
        else:
            equations.extend(_critical_conditions(ansatz, s, kind.order))
    return equations


def _schwarzian_terms(f: Expr, x: Symbol) -> tuple[Expr, Expr, Expr]:
    f1 = f.diff(x)
    f2 = f1.diff(x)
    f3 = f2.diff(x)
    return f1, f2, f3


def bessel_invariant(f: Expr, nu2: Expr, x: Symbol) -> Expr:
    """The normal form of the equation of ``J_nu(sqrt(f))``:
    ``(nu**2 - 1) f'**2/(4 f**2) - f'**2/(4 f) - {f, x}/2``.

    >>> from sympy_extras.core import Symbol, symbols
    >>> from sympy_extras.solvers.special_pullbacks import bessel_invariant
    >>> x, n = symbols('x n')
    >>> bessel_invariant(x**2, n**2, x)
    (4*n**2 - 4*x**2 - 1)/(4*x**2)
    """
    f1, f2, f3 = _schwarzian_terms(f, x)
    return _normal((nu2 - 1)*f1**2/(4*f**2) - f1**2/(4*f) - (2*f1*f3 - 3*f2**2)/(4*f1**2))


def whittaker_invariant(f: Expr, kappa: Expr, mu2: Expr, x: Symbol) -> Expr:
    """The normal form of the equation of ``M_{kappa, mu}(f)``:
    ``f'**2/4 - kappa f'**2/f + (mu**2 - 1/4) f'**2/f**2 - {f, x}/2``.

    >>> from sympy_extras.core import Symbol, symbols
    >>> from sympy_extras.solvers.special_pullbacks import whittaker_invariant
    >>> x, k, m = symbols('x k m')
    >>> whittaker_invariant(x, k, m**2, x)
    (-4*k*x + 4*m**2 + x**2 - 1)/(4*x**2)
    """
    f1, f2, f3 = _schwarzian_terms(f, x)
    return _normal(f1**2/4 - kappa*f1**2/f + (mu2 - _QUARTER)*f1**2/f**2 - (2*f1*f3 - 3*f2**2)/(4*f1**2))


#: ``f`` to the difference between its invariant and ``r``
_Residual = Callable[[Expr], Expr]


def _completed(ansatz: _Ansatz, equations: list[Expr], residual: _Residual, x: Symbol) -> list[Expr]:
    """The functions ``f`` of the ansatz meeting the linear equations and
    whose invariant is ``r`` (the unknowns left solved from the
    coefficients of the numerator of ``residual(f)``)."""
    solution = _linear_solution(equations, ansatz.unknowns)
    if solution is None:
        return []
    f = _normal(_replaced(ansatz.f, {u: v for u, v in solution.items()})) if solution else ansatz.f
    free = sorted((u for u in ansatz.unknowns if u in f.free_symbols), key=lambda u: u.name)
    if not free:
        return [f]
    try:
        numerator = _normal(residual(f)).as_numer_denom()[0]
        system = _coefficient_equations(_upoly(numerator, x))
    except (*_FAILURES, ArithmeticError):
        return []
    if not system:
        return [f]
    from sympy_extras._timeout import attempt
    from sympy_extras.settings import settings
    from .solvers import solve_system
    solved = attempt(lambda: solve_system(system, free), settings.timeout, native=True)
    candidates: list[Expr] = []
    for values in solved or []:
        # a family (the zeros of f unseen and free): one member, the
        # unknowns left free taken 0
        unset: dict[Basic, Basic] = {u: _ZERO for u in free if u not in values}
        rule: dict[Basic, Basic] = dict(unset)
        for u, v in values.items():
            rule[u] = _replaced(v, unset) if unset else v
        candidates.append(_normal(_replaced(f, rule)))
    return candidates


def _checked(f: Expr, residual: _Residual) -> bool:
    """Whether the invariant of ``f`` is exactly ``r``."""
    try:
        return _normal(residual(f)) == _ZERO
    except (*_FAILURES, ArithmeticError):
        return False


class BesselPullback:
    """A rational ``f`` and ``nu**2`` such that the normal form of the
    equation is that of ``J_nu(sqrt(f))``."""

    def __init__(self, f: Expr, nu2: Expr) -> None:
        self.f: Final[Expr] = f
        self.nu2: Final[Expr] = nu2

    def __repr__(self) -> str:
        return "BesselPullback(%s, %s)" % (self.f, self.nu2)


class WhittakerPullback:
    """A rational ``f``, ``kappa`` and ``mu**2`` such that the normal form
    of the equation is that of ``M_{kappa, mu}(f)``."""

    def __init__(self, f: Expr, kappa: Expr, mu2: Expr) -> None:
        self.f: Final[Expr] = f
        self.kappa: Final[Expr] = kappa
        self.mu2: Final[Expr] = mu2

    def __repr__(self) -> str:
        return "WhittakerPullback(%s, %s, %s)" % (self.f, self.kappa, self.mu2)


def _is_constant(f: Expr, x: Symbol) -> bool:
    return not f.has(x)


def bessel_pullback(r: Expr, x: Symbol) -> Optional[BesselPullback]:
    """A rational ``f`` and ``nu**2`` with ``r`` the normal form of the
    equation of ``J_nu(sqrt(f))`` (see the module), or ``None``.

    >>> from sympy_extras.core import Symbol
    >>> from sympy_extras.solvers.special_pullbacks import bessel_pullback
    >>> x = Symbol('x')
    >>> bessel_pullback(x, x)          # Airy: f = -4 x**3/9, nu = 1/3
    BesselPullback(-4*x**3/9, 1/9)
    """
    invariant = _Invariant(r, x)
    if not invariant.valid:
        return None
    ansatz = _bessel_ansatz(invariant)
    if ansatz is None:
        return None
    total = sum((s.order - 2)*s.place.degree for s in invariant.irregular)
    for nu2, kinds in _assignments(invariant.regular, total):
        equations = _conditions(ansatz, kinds, Integer(-4))
        if equations is None:
            continue

        def residual(f: Expr, nu2: Expr = nu2) -> Expr:
            return bessel_invariant(f, nu2, x) - invariant.r
        for f in _completed(ansatz, equations, residual, x):
            if _is_constant(f, x):
                continue
            if _checked(f, residual):
                return BesselPullback(f, nu2)
    return None


def whittaker_pullback(r: Expr, x: Symbol) -> Optional[WhittakerPullback]:
    """A rational ``f``, ``kappa`` and ``mu**2`` with ``r`` the normal
    form of the equation of ``M_{kappa, mu}(f)`` (see the module), or
    ``None``; ``kappa = 0`` is left to :func:`bessel_pullback`.

    >>> from sympy_extras.core import Integer, Rational, Symbol
    >>> from sympy_extras.solvers.special_pullbacks import whittaker_pullback, whittaker_invariant
    >>> x = Symbol('x')
    >>> whittaker_pullback(whittaker_invariant(x + 1/x, Integer(2), Rational(1, 9), x), x)
    WhittakerPullback((x**2 + 1)/x, 2, 1/9)
    """
    invariant = _Invariant(r, x)
    if not invariant.valid or not invariant.irregular:
        return None
    polars: list[tuple[dict[int, Expr], Expr, _Place]] = []
    for singular in invariant.irregular:
        found = _whittaker_polar(invariant, singular)
        if found is None:
            return None
        polars.append((found[0], found[1], singular.place))
    total = sum(((s.order - 2)//2)*s.place.degree for s in invariant.irregular)
    den = UPoly({0: _ONE}, x)
    for singular in invariant.irregular:
        if singular.place.q is not None:
            den = _times(den, _power(singular.place.q, (singular.order - 2)//2))
    c0 = Dummy('c0')
    for signs in cartesian(*([[1]] + [[1, -1]]*(len(polars) - 1))):
        kappa = _normal(signs[0]*polars[0][1])
        if any(_normal(sign*k - kappa) != _ZERO for sign, (_, k, _) in zip(signs, polars)):
            continue
        if kappa == _ZERO:
            continue
        parts = [place.polar_sum({e: sign*v for e, v in polar.items()}) for sign, (polar, _, place) in zip(signs, polars)]
        ansatz = _Ansatz(add(*parts) + c0, den, [c0], x)
        for lam2, kinds in _assignments(invariant.regular, total):
            equations = _conditions(ansatz, kinds, _normal(-1/kappa))
            if equations is None:
                continue
            mu2 = _normal(lam2/4)

            def residual(f: Expr, mu2: Expr = mu2, kappa: Expr = kappa) -> Expr:
                return whittaker_invariant(f, kappa, mu2, x) - invariant.r
            for f in _completed(ansatz, equations, residual, x):
                if _is_constant(f, x):
                    continue
                if _checked(f, residual):
                    if _negative(f, x):
                        # M_{kappa, mu}(f) and M_{-kappa, mu}(-f) are proportional (DLMF 13.14.10)
                        return WhittakerPullback(_normal(-f), -kappa, mu2)
                    return WhittakerPullback(f, kappa, mu2)
    return None


# ---------------------------------------------------------------------------
# gauge transformations

def _logarithmic(invariant: _Invariant, singular: _Singular, delta: int) -> Optional[bool]:
    """Whether the solutions of ``z'' = r z`` have a logarithm at a
    regular singular point with the integer exponent difference ``delta >=
    0`` (Frobenius: the recurrence of the smaller exponent `(1 -
    \\delta)/2` is obstructed at the step ``delta``); ``None`` when the
    expansion fails."""
    if singular.order == 1 or delta == 0:
        return True
    place = singular.place
    found = _laurent(invariant.num, invariant.den, place, -4 if place.at_infinity else 0, delta + 1)
    if found is None or found[0] != -2:
        return None
    r = found[1]
    rho = Rational(1 - delta, 2)
    c: list[Expr] = [_ONE]
    for k in range(1, delta + 1):
        rhs = _normal(add(*[place.mul(r[i], c[k - i]) for i in range(1, k + 1)]))
        if k == delta:
            return not place.is_zero(rhs)
        inverse = place.inverse((rho + k)*(rho + k - 1) - r[0])
        if inverse is None:
            return None
        c.append(place.mul(rhs, inverse))
    return None


def _integer(e: Expr) -> bool:
    return isinstance(_normal(e), Integer)


def _exponent_difference(singular: _Singular) -> Optional[Expr]:
    if singular.A is None:
        return None
    return _sqrt_parameter(_normal(1 + 4*singular.A))


def _bessel_gauge_candidates(invariant: _Invariant) -> list[tuple[Expr, Expr]]:
    """Candidates ``(f, nu)`` for an equation gauge equivalent to the
    pullback of Bessel's equation by ``sqrt(f)``, from what a gauge
    transformation keeps: the exponential parts at the irregular points
    (the terms of ``sqrt(-r)`` below ``t**-1``: the coefficients of ``f``
    below ``t**(-m/2)``, the others unknown) and the exponent differences
    modulo the integers at the zeros of ``f`` (the regular singular points
    of a non-integer exponent difference, or of a logarithm: then ``nu``
    is an integer); the unknowns from the zeros, which must account for
    all the poles of ``f``."""
    x = invariant.x
    parts: list[Expr] = []
    unknowns: list[Symbol] = []
    den = UPoly({0: _ONE}, x)
    total = 0
    for singular in invariant.irregular:
        place = singular.place
        m = singular.order - 2
        total += m*place.degree
        top = (m + 1)//2
        found = invariant.expansion(singular, top)
        if found is None:
            return []
        rho = [place.reduce(-v) for v in found]
        c = rho[0]
        inverse = place.inverse(c)
        if inverse is None:
            return []
        sigma = _sqrt_series([_ZERO] + [place.mul(rho[j], inverse) for j in range(1, top)], place)
        a = {j: place.reduce(2*sigma[j]/(2*j - m)) for j in range(top)}
        known: dict[int, Expr] = {}
        for s in range(top):
            known[s - m] = place.mul(c, add(*[place.mul(a[i], a[s - i]) for i in range(s + 1)]))
        parts.append(place.polar_sum(known))
        for e in range(-(m//2), 0):
            us = [Dummy('u') for _ in range(place.degree)]
            unknowns.extend(us)
            coefficient: Expr = add(*[us[i]*place.theta**i for i in range(place.degree)]) \
                if place.modulus is not None else us[0]
            parts.append(place.polar_sum({e: coefficient}))
        if place.q is not None:
            den = _times(den, _power(place.q, m))
    if not parts:
        return []
    c0 = Dummy('c0')
    unknowns.append(c0)
    ansatz = _Ansatz(add(*parts) + c0, den, unknowns, x)
    zeros: list[tuple[_Singular, Expr]] = []
    for singular in invariant.regular:
        delta = _exponent_difference(singular)
        if delta is None:
            return []
        if singular.order == 1:
            zeros.append((singular, _ONE))
            continue
        d = _normal(delta)
        if isinstance(d, Integer):
            logarithm = _logarithmic(invariant, singular, abs(int(d)))
            if logarithm is None:
                return []
            if not logarithm:
                continue      # an apparent singularity
        zeros.append((singular, d))
    if not zeros:
        return []
    candidates: list[tuple[Expr, Expr]] = []
    ranges = [range(1, total//s.place.degree + 1) for s, _ in zeros]
    for orders in cartesian(*ranges):
        if sum(k*s.place.degree for k, (s, _) in zip(orders, zeros)) != total:
            continue
        integral = [d for (s, d) in zeros if isinstance(d, Integer)]
        nus: list[Expr]
        if integral:
            nus = [_ZERO]
        else:
            k0, d0 = orders[0], zeros[0][1]
            nus = [_normal((d0 + j)/k0) for j in range(k0)]
        for nu in nus:
            if not all(_integer(k*nu - d) or _integer(k*nu + d) for k, (_, d) in zip(orders, zeros)):
                continue
            equations: list[Expr] = []
            for k, (point, _) in zip(orders, zeros):
                equations.extend(_zero_conditions(ansatz, point, k))
            solution = _linear_solution(equations, ansatz.unknowns)
            if solution is None:
                continue
            f = _normal(_replaced(ansatz.f, {u: v for u, v in solution.items()}))
            if any(u in f.free_symbols for u in ansatz.unknowns) or _is_constant(f, x):
                continue
            candidates.append((f, nu))
    return candidates


def _local_square_residue(invariant: _Invariant, singular: _Singular) -> Optional[Expr]:
    """The square of the coefficient of ``t**-1`` in ``sqrt(r)`` at an
    irregular point of even order (the exponents of the formal solutions
    are it plus ``order/4``)."""
    place = singular.place
    n = singular.order
    found = invariant.expansion(singular, n//2)
    if found is None:
        return None
    inverse = place.inverse(found[0])
    if inverse is None:
        return None
    sigma = _sqrt_series([_ZERO] + [place.mul(found[j], inverse) for j in range(1, n//2)], place)
    value = place.mul(found[0], place.mul(sigma[-1], sigma[-1]))
    return None if value.has(place.theta) else value


class _LocalPair:
    """The local exponents at a place of ``z'' = r z`` and ``w'' = s w``:
    the exponent differences at a regular (or ordinary) point, or the
    order ``n`` and the absolute values of the coefficients of ``t**-1`` in
    ``sqrt(r)`` and ``sqrt(s)`` at an irregular point (the formal
    solutions are ``exp(+-Q) t**(+-c + n/4)``)."""

    def __init__(self, irregular: bool, order: int, first: Expr, second: Expr) -> None:
        self.irregular: Final[bool] = irregular
        self.order: Final[int] = order
        self.first: Final[Expr] = first
        self.second: Final[Expr] = second

    def sums(self) -> list[Expr]:
        """The exponents of the products ``z_i w_j`` (those whose
        exponential parts cancel at an irregular point; a lower bound of
        them at a point of odd order, where they are in ``t**(1/2)``)."""
        if self.irregular:
            half = Rational(self.order, 2)
            if self.order % 2:
                return [half]
            return [_normal(half + a*self.first + b*self.second) for a in (1, -1) for b in (1, -1)]
        return [_normal(1 + (a*self.first + b*self.second)/2) for a in (1, -1) for b in (1, -1)]

    def shifts(self) -> list[Expr]:
        """The shifts ``e`` in ``{0, 1/2}`` with an integer exponent of
        ``B = (z_i w_j)/sqrt(R)``, ``R`` of order ``2 e`` here."""
        if self.irregular and self.order % 2:
            return [_ZERO, _HALF]
        return [e for e in (_ZERO, _HALF) if any(_integer(v - e) for v in self.sums())]

    def bound(self, shift: Expr) -> Optional[int]:
        """A lower bound of the order of ``B`` for the order ``shift`` of
        ``1/sqrt(R)`` (the integer exponents; at an irregular point of
        odd order, the floor of the exponent of the products); ``None``
        when no exponent of ``B`` can be an integer. An exponent with a
        parameter is not an integer (parameters are generic)."""
        values: list[int] = []
        for v in self.sums():
            w = _normal(v + shift)
            if not isinstance(w, Rational):
                continue
            if self.irregular and self.order % 2:
                values.append(int(math.floor(w)))
            elif isinstance(w, Integer):
                values.append(int(w))
        return min(values) if values else None


def _local_pair(r_invariant: _Invariant, at_r: Optional[_Singular], s_invariant: _Invariant,
                at_s: Optional[_Singular]) -> Optional[_LocalPair]:
    irregular_r = at_r is not None and at_r in r_invariant.irregular
    irregular_s = at_s is not None and at_s in s_invariant.irregular
    if irregular_r or irregular_s:
        if not (irregular_r and irregular_s) or at_r is None or at_s is None or at_r.order != at_s.order:
            return None
        if at_r.order % 2:
            return _LocalPair(True, at_r.order, _ZERO, _ZERO)
        square_r = _local_square_residue(r_invariant, at_r)
        square_s = _local_square_residue(s_invariant, at_s)
        if square_r is None or square_s is None:
            return None
        return _LocalPair(True, at_r.order, _sqrt_parameter(square_r), _sqrt_parameter(square_s))
    deltas: list[Expr] = []
    for point in (at_r, at_s):
        if point is None:
            deltas.append(_ONE)
            continue
        delta = _exponent_difference(point)
        if delta is None:
            return None
        deltas.append(delta)
    return _LocalPair(False, 2, deltas[0], deltas[1])


def _local_pairs(r_invariant: _Invariant, s_invariant: _Invariant
                 ) -> Optional[tuple[list[tuple[UPoly, _LocalPair]], _LocalPair]]:
    """The local exponents at the finite singular places of ``r`` or ``s``
    and at infinity; ``None`` when they cannot be equivalent (an
    irregular point of one only, or of different orders)."""
    places: dict[Expr, tuple[UPoly, Optional[_Singular], Optional[_Singular]]] = {}
    at_infinity: list[Optional[_Singular]] = [None, None]
    for which, invariant in ((0, r_invariant), (1, s_invariant)):
        for singular in invariant.irregular + invariant.regular:
            q = singular.place.q
            if q is None:
                at_infinity[which] = singular
                continue
            entry = places.get(q.as_expr(), (q, None, None))
            places[q.as_expr()] = (q, singular, entry[2]) if which == 0 else (q, entry[1], singular)
    found: list[tuple[UPoly, _LocalPair]] = []
    for q, at_r, at_s in places.values():
        pair = _local_pair(r_invariant, at_r, s_invariant, at_s)
        if pair is None or not pair.shifts():
            return None
        found.append((q, pair))
    infinity = _local_pair(r_invariant, at_infinity[0], s_invariant, at_infinity[1])
    if infinity is None:
        return None
    return found, infinity


class Gauge:
    """``z = sqrt(R) (A w + B w')`` with ``R, A, B`` rational: a solution of
    ``z'' = r z`` for each solution ``w`` of ``w'' = s w``."""

    def __init__(self, R: Expr, A: Expr, B: Expr) -> None:
        self.R: Final[Expr] = R
        self.A: Final[Expr] = A
        self.B: Final[Expr] = B

    def __repr__(self) -> str:
        return "Gauge(%s, %s, %s)" % (self.R, self.A, self.B)


def _binomial(n: int, k: int) -> int:
    value = 1
    for i in range(k):
        value = value*(n - i)//(i + 1)
    return value


# exact rational arithmetic at sample points (the coefficients rational numbers)

_Series = list[Fraction]


def _fractions(p: UPoly) -> Optional[list[Fraction]]:
    """The coefficients of ``p`` from the constant term, as fractions."""
    found: list[Fraction] = []
    for k in range(p.degree() + 1):
        c = p.coeff(k)
        if not isinstance(c, Rational):
            return None
        numerator, denominator = c.as_numer_denom()
        if not isinstance(numerator, Integer) or not isinstance(denominator, Integer):
            return None
        found.append(Fraction(int(numerator), int(denominator)))
    return found


def _shifted(p: Sequence[Fraction], x0: Fraction, length: int) -> _Series:
    """The first coefficients of ``p(x0 + t)``."""
    coefficients = list(p)
    found: _Series = []
    for _ in range(length):
        # one synthetic division by (x - x0): the remainder is the next coefficient
        remainder = Fraction(0)
        quotient: list[Fraction] = []
        for c in reversed(coefficients):
            remainder = remainder*x0 + c
            quotient.append(remainder)
        found.append(quotient[-1] if quotient else Fraction(0))
        coefficients = list(reversed(quotient[:-1]))
    return found


def _series_product(a: _Series, b: _Series, length: int) -> _Series:
    return [sum((a[i]*b[k - i] for i in range(k + 1) if i < len(a) and k - i < len(b)), Fraction(0))
            for k in range(length)]


def _series_quotient(a: _Series, b: _Series, length: int) -> Optional[_Series]:
    if not b or b[0] == 0:
        return None
    found: _Series = []
    for k in range(length):
        value = a[k] if k < len(a) else Fraction(0)
        for i in range(1, min(k, len(b) - 1) + 1):
            value -= b[i]*found[k - i]
        found.append(value/b[0])
    return found


def _series_derivative(a: _Series) -> _Series:
    return [k*a[k] for k in range(1, len(a))]


_Poly = list[Fraction]


def _trim(p: _Poly) -> _Poly:
    while p and p[-1] == 0:
        p = p[:-1]
    return p


def _poly_add(a: _Poly, b: _Poly) -> _Poly:
    n = max(len(a), len(b))
    return _trim([(a[i] if i < len(a) else Fraction(0)) + (b[i] if i < len(b) else Fraction(0)) for i in range(n)])


def _poly_scale(a: _Poly, c: Fraction) -> _Poly:
    return _trim([c*v for v in a])


def _poly_mul(a: _Poly, b: _Poly) -> _Poly:
    if not a or not b:
        return []
    found = [Fraction(0)]*(len(a) + len(b) - 1)
    for i, u in enumerate(a):
        if u:
            for j, v in enumerate(b):
                found[i + j] += u*v
    return _trim(found)


def _poly_diff(a: _Poly) -> _Poly:
    return _trim([k*a[k] for k in range(1, len(a))])


def _poly_divmod(a: _Poly, b: _Poly) -> tuple[_Poly, _Poly]:
    remainder = list(a)
    if len(remainder) < len(b):
        return [], _trim(remainder)
    quotient = [Fraction(0)]*(len(remainder) - len(b) + 1)
    lead = b[-1]
    for k in range(len(quotient) - 1, -1, -1):
        c = remainder[k + len(b) - 1]/lead
        quotient[k] = c
        if c:
            for i, v in enumerate(b):
                remainder[k + i] -= c*v
    return _trim(quotient), _trim(remainder[:len(b) - 1])


def _poly_gcd(a: _Poly, b: _Poly) -> _Poly:
    """The monic gcd (modular, through the integers)."""
    if len(a) <= 1 or len(b) <= 1:
        return [Fraction(1)] if a or b else []
    return list(reversed(dup_qq_gcd(list(reversed(a)), list(reversed(b)))))


class _RationalFunction:
    """A rational function with rational coefficients (lists of fractions
    from the constant term, the denominator monic and prime to the
    numerator): exact arithmetic and Taylor expansions at rational
    points."""

    def __init__(self, num: _Poly, den: _Poly) -> None:
        num, den = _trim(num), _trim(den)
        if not num:
            den = [Fraction(1)]
        else:
            g = _poly_gcd(num, den)
            if len(g) > 1:
                num, den = _poly_divmod(num, g)[0], _poly_divmod(den, g)[0]
        lead = den[-1]
        self.num: Final[_Poly] = _poly_scale(num, 1/lead)
        self.den: Final[_Poly] = _poly_scale(den, 1/lead)

    @staticmethod
    def of(e: Expr, x: Symbol) -> Optional[_RationalFunction]:
        num, den = _normal(e).as_numer_denom()
        try:
            a, b = _fractions(_upoly(num, x)), _fractions(_upoly(den, x))
        except ValueError:
            return None
        return None if a is None or b is None or not _trim(b) else _RationalFunction(a, b)

    @staticmethod
    def constant(c: Fraction) -> _RationalFunction:
        return _RationalFunction([c], [Fraction(1)])

    def __add__(self, other: _RationalFunction) -> _RationalFunction:
        if self.den == other.den:
            return _RationalFunction(_poly_add(self.num, other.num), self.den)
        return _RationalFunction(_poly_add(_poly_mul(self.num, other.den), _poly_mul(other.num, self.den)),
                                 _poly_mul(self.den, other.den))

    def __neg__(self) -> _RationalFunction:
        return _RationalFunction(_poly_scale(self.num, Fraction(-1)), self.den)

    def __sub__(self, other: _RationalFunction) -> _RationalFunction:
        return self + (-other)

    def __mul__(self, other: _RationalFunction) -> _RationalFunction:
        return _RationalFunction(_poly_mul(self.num, other.num), _poly_mul(self.den, other.den))

    def scaled(self, c: Fraction) -> _RationalFunction:
        return _RationalFunction(_poly_scale(self.num, c), self.den)

    def inverse(self) -> _RationalFunction:
        return _RationalFunction(self.den, self.num)

    def diff(self) -> _RationalFunction:
        return _RationalFunction(_poly_add(_poly_mul(_poly_diff(self.num), self.den),
                                           _poly_scale(_poly_mul(self.num, _poly_diff(self.den)), Fraction(-1))),
                                 _poly_mul(self.den, self.den))

    @property
    def is_zero(self) -> bool:
        return not self.num

    def as_expr(self, x: Symbol) -> Expr:
        def expression(p: _Poly) -> Expr:
            return add(*[Rational(c.numerator, c.denominator)*x**k for k, c in enumerate(p)])
        return _normal(expression(self.num)/expression(self.den))

    def taylor(self, x0: Fraction, length: int) -> Optional[_Series]:
        return _series_quotient(_shifted(self.num, x0, length), _shifted(self.den, x0, length), length)


def _rational_gauge(r: _RationalFunction, s: _RationalFunction, R: _RationalFunction,
                    B: _RationalFunction) -> Optional[tuple[_RationalFunction, _RationalFunction]]:
    """``(A, B)`` of the map with ``B`` (with ``A`` from it), when it is one,
    in exact rational arithmetic: the two equations of
    :func:`_checked_gauge` hold and the determinant is nonzero."""
    d = s - r
    if d.is_zero:
        return None
    sigma = r + s
    rho = R.diff()*R.inverse().scaled(Fraction(1, 2))
    Y = [_RationalFunction.constant(Fraction(1))]
    for _ in range(3):
        Y.append(Y[-1].diff() + rho*Y[-1])
    B1 = B.diff()
    B2 = B1.diff()
    B3 = B2.diff()
    three = Fraction(3)
    T = B3 + Y[1]*B2.scaled(three) + Y[2]*B1.scaled(three) + Y[3]*B \
        - sigma*(B1 + Y[1]*B).scaled(Fraction(2)) - sigma.diff()*B
    A = (B1 + Y[1]*B).scaled(Fraction(-1, 2)) + T*d.inverse().scaled(Fraction(1, 2))
    A1 = A.diff()
    first = (A1 + rho*A).scaled(Fraction(2)) + B*s + B2 + rho*B1.scaled(Fraction(2)) + Y[2]*B - r*B
    if not first.is_zero:
        return None
    second = A1.diff() + rho*A1.scaled(Fraction(2)) + Y[2]*A + B1*s + B*s.diff() + rho*B*s \
        + (A + B1 + rho*B)*s - r*A
    if not second.is_zero:
        return None
    if (A*(A + B1 + rho*B) - B*(A1 + rho*A + B*s)).is_zero:
        return None
    return A, B


def _sample_points(count: int, avoid: Sequence[_RationalFunction]) -> list[Fraction]:
    points: list[Fraction] = []
    k = 0
    while len(points) < count:
        k += 1
        x0 = Fraction(k, 7) - Fraction(3, 2) if k % 2 else Fraction(-k, 11) + Fraction(2, 3)
        if all(_shifted(f.den, x0, 1)[0] != 0 for f in avoid):
            points.append(x0)
    return points


def _rational_gauge_numerators(rf: _RationalFunction, sf: _RationalFunction, R: Expr, Q: Expr, degree: int,
                               x: Symbol) -> Optional[list[list[Fraction]]]:
    """The polynomials ``P`` of degree at most ``degree`` (coefficient
    lists) with ``B = P/Q`` a solution of the operator of order four
    divided by ``sqrt(R)``, on rational coefficients, from its values at
    enough rational points computed exactly (the candidates are checked
    exactly afterwards); ``None`` when a coefficient is not rational."""
    rhof, qf = _RationalFunction.of(R.diff(x)/(2*R), x), _RationalFunction.of(_ONE/Q, x)
    if rhof is None or qf is None:
        return None
    unknowns = degree + 1
    rows: list[list[Fraction]] = []
    for x0 in _sample_points(2*unknowns + 12, [rf, sf, rhof, qf]):
        tr, ts, trho, tq = rf.taylor(x0, 4), sf.taylor(x0, 4), rhof.taylor(x0, 5), qf.taylor(x0, 6)
        if tr is None or ts is None or trho is None or tq is None:
            return None
        sigma = [tr[k] + ts[k] for k in range(3)]
        sigma = [sigma[0], sigma[1], 2*sigma[2]]          # values of sigma, sigma', sigma''
        d = [ts[0] - tr[0], ts[1] - tr[1]]                 # values of d, d'
        # Y_k = g^(k)/g as series: Y_0 = 1, Y_(k+1) = Y_k' + rho Y_k
        Y: list[_Series] = [[Fraction(1)] + [Fraction(0)]*5]
        for _ in range(4):
            Y.append([a + b for a, b in zip(_series_derivative(Y[-1]) + [Fraction(0)],
                                            _series_product(trho, Y[-1], 6))])
        y = [series[0] for series in Y]
        row: list[Fraction] = []
        power: _Series = [Fraction(1)] + [Fraction(0)]*5            # x**j at x0 + t
        for j in range(unknowns):
            series = _series_product(power, tq, 6)
            b = [series[k]*math.factorial(k) for k in range(5)]
            beta = [sum((_binomial(k, l)*y[l]*b[k - l] for l in range(k + 1)), Fraction(0)) for k in range(5)]
            value = d[0]*(beta[4] - 2*sigma[0]*beta[2] - 3*sigma[1]*beta[1] - sigma[2]*beta[0]) \
                - d[1]*(beta[3] - 2*sigma[0]*beta[1] - sigma[1]*beta[0]) + d[0]**3*beta[0]
            row.append(value)
            power = _series_product(power, [x0, Fraction(1)], 6)
        rows.append(row)
    return _fraction_nullspace(rows, unknowns)


def _fraction_nullspace(rows: list[list[Fraction]], columns: int) -> list[list[Fraction]]:
    rows = [list(row) for row in rows]
    pivots: list[int] = []
    rank = 0
    for column in range(columns):
        found = next((i for i in range(rank, len(rows)) if rows[i][column] != 0), None)
        if found is None:
            continue
        rows[rank], rows[found] = rows[found], rows[rank]
        lead = rows[rank][column]
        rows[rank] = [v/lead for v in rows[rank]]
        for i in range(len(rows)):
            if i != rank and rows[i][column] != 0:
                factor = rows[i][column]
                rows[i] = [a - factor*b for a, b in zip(rows[i], rows[rank])]
        pivots.append(column)
        rank += 1
    basis: list[list[Fraction]] = []
    for free in range(columns):
        if free in pivots:
            continue
        vector = [Fraction(0)]*columns
        vector[free] = Fraction(1)
        for i, column in enumerate(pivots):
            vector[column] = -rows[i][free]
        basis.append(vector)
    return basis


def projective_gauge(r: Expr, s: Expr, x: Symbol) -> Optional[Gauge]:
    """A map ``w -> sqrt(R) (A w + B w')`` from the solutions of ``w'' = s
    w`` onto those of ``z'' = r z`` (``R, A, B`` rational), or ``None``.

    ``B_1 = sqrt(R) B`` is a combination of the products ``z_i w_j`` of
    the solutions: it solves the operator of order four `d (T B_1)' - d'
    T B_1 + d^3 B_1 = 0`, `T B = B''' - 2 \\sigma B' - \\sigma' B`, `d = s - r`,
    `\\sigma = r + s` (from `2 A' + B s + B'' = r B` and `A'' + (B s)' + (A
    + B') s = r A` for `z = A w + B w'`), and `A_1 = -B_1'/2 + T B_1/(2 d)`.
    The exponents of ``B_1`` at a point are the sums of those of the two
    equations (of the formal solutions with opposite exponential parts at
    an irregular point): they decide where ``R`` has a factor (where they
    are integers plus a half; both are tried where both are possible) and
    bound the orders of ``B``, its denominator ``Q`` and the degree of its
    numerator ``P``, which comes from the exact values of the operator at
    enough rational points (a linear system over the rationals; every
    solution is then checked exactly, in rational arithmetic, with its
    determinant `A (A + B') - B (A' + B s)` (times `R`) nonzero).

    Only for ``r`` and ``s`` with rational numbers for coefficients:
    ``None`` with parameters or algebraic numbers (the general algorithm,
    :func:`~sympy_extras.solvers.linear_ode.rational_solutions` of the
    operator, takes minutes there).

    >>> from sympy_extras.core import Symbol
    >>> from sympy_extras.solvers.special_pullbacks import projective_gauge
    >>> x = Symbol('x')
    >>> projective_gauge(-1 + 3/(4*x**2), -1 - 1/(4*x**2), x)    # J_1 and J_0
    Gauge(1, -1/(2*x), 1)
    """
    if _normal(s - r) == _ZERO:
        return Gauge(_ONE, _ONE, _ZERO)
    r_invariant, s_invariant = _Invariant(r, x), _Invariant(s, x)
    if not r_invariant.valid or not s_invariant.valid:
        return None
    local = _local_pairs(r_invariant, s_invariant)
    if local is None:
        return None
    finite, infinity = local
    rf, sf = _RationalFunction.of(r, x), _RationalFunction.of(s, x)
    if rf is None or sf is None:
        return None
    for combination in cartesian(*[pair.shifts() for _, pair in finite]):
        R: Expr = mul(*[q.as_expr() for (q, _), e in zip(finite, combination) if e != _ZERO])
        degree_R = sum(q.degree() for (q, _), e in zip(finite, combination) if e != _ZERO)
        Q: Expr = _ONE
        lower_bounds = [pair.bound(-e) for (_, pair), e in zip(finite, combination)]
        at_infinity = infinity.bound(Rational(degree_R, 2))
        if at_infinity is None or any(lower is None for lower in lower_bounds):
            continue
        for (q, _), lower in zip(finite, lower_bounds):
            if lower is not None and lower < 0:
                Q = Q*q.as_expr()**(-lower)
        Q = expand(Q)
        degree = _upoly(Q, x).degree() - (at_infinity - 2)
        if degree < 0:
            continue
        numerators = _rational_gauge_numerators(rf, sf, R, Q, degree, x)
        Rf, Qf = _RationalFunction.of(R, x), _RationalFunction.of(Q, x)
        if numerators is None or Rf is None or Qf is None:
            continue
        for vector in numerators:
            mapped = _rational_gauge(rf, sf, Rf, _RationalFunction(vector, Qf.num))
            if mapped is not None:
                return Gauge(R, mapped[0].as_expr(x), mapped[1].as_expr(x))
    return None


# ---------------------------------------------------------------------------
# the solutions

def _exp_integral(h: Expr, x: Symbol) -> Optional[Expr]:
    """``exp(Integral(h))`` up to a constant for a rational ``h``: the
    logarithms of the antiderivative as powers (those of the irreducible
    factors of the denominator with a numeric residue first, without
    their ``RootSum``)."""
    from sympy_extras.integrals.indefinite import closed_antiderivative
    first, h = _logarithmic_part(_normal(h), x)
    if h == _ZERO:
        return first
    integral = closed_antiderivative(h, x)
    if integral is None:
        return None
    powers: list[Expr] = [first]
    rest: list[Expr] = []
    for term in Add.make_args(expand(integral)):
        coefficient, factor = term.as_independent(x, as_Add=False)
        if isinstance(factor, Log) and isinstance(factor.args[0], Expr):
            powers.append(factor.args[0]**coefficient)
        elif term.has(x):
            rest.append(term)
    value: Expr = mul(*powers) if powers else _ONE
    if rest:
        value = value*exp(add(*rest))
    return value


def _square_root(g: Expr, x: Symbol) -> Expr:
    """A square root of the rational ``g``: of its numerator and
    denominator, ``E*sqrt(S)`` with ``E**2*S`` the part, ``E`` the product
    of the squarefree factors to half their multiplicities (``x**(3/2)``
    rather than ``sqrt(x**3)``, a rational function when ``g`` is a
    square, ``2*sqrt(a*x)`` for ``4*a*x``)."""
    g = _normal(g)
    roots: list[Expr] = []
    for part in g.as_numer_denom():
        try:
            constant, factors = sqf_list(part, x)
        except _FAILURES:
            return sqrt(g)
        outside: Expr = _ONE
        inside: Expr = constant
        for factor, multiplicity in factors:
            if not isinstance(multiplicity, Integer):
                return sqrt(g)
            outside = outside*factor**(int(multiplicity)//2)
            if int(multiplicity) % 2:
                inside = inside*factor
        roots.append(outside*(_sqrt_parameter(inside) if not inside.has(x) else sqrt(inside)))
    return roots[0]/roots[1]


def _negative(f: Expr, x: Symbol) -> bool:
    """Whether the leading coefficient of ``f`` at infinity is negative
    (or has a minus sign to extract)."""
    num, den = _normal(f).as_numer_denom()
    try:
        lc = _normal(_upoly(num, x).LC()/_upoly(den, x).LC())
    except ValueError:
        return f.could_extract_minus_sign()
    if lc.is_negative is True:
        return True
    return lc.is_positive is not True and lc.could_extract_minus_sign()


def _hyper(ap: list[Expr], bq: list[Expr], z: Expr) -> Expr:
    if any(a == _ZERO for a in ap):
        return _ONE
    return hyper(ap, bq, z)


def _finished(e: Expr, x: Symbol) -> Expr:
    return _without_constant(_tidy(e), x)


def bessel_solutions_of(found: BesselPullback, p: Expr, x: Symbol) -> Optional[list[Expr]]:
    """The two solutions ``exp(Integral(h)) J_nu(sqrt(f))`` (see the
    module) of ``y'' + p y' + q y = 0`` whose normal form is that of the
    pullback."""
    f = found.f
    f1 = f.diff(x)
    prefactor = _exp_integral(-p/2 + (f1/f - f1.diff(x)/f1)/2, x)
    if prefactor is None:
        return None
    nu = _sqrt_parameter(found.nu2)
    if _negative(f, x):
        t = _square_root(-f, x)
        pair = [besseli(nu, t), besselk(nu, t)]
    else:
        t = _square_root(f, x)
        pair = [besselj(nu, t), besselj(-nu, t) if nu.is_integer is False else bessely(nu, t)]
    return [_finished(prefactor*s, x) for s in pair]



def _rational_part(e: Expr, x: Symbol) -> tuple[Expr, Expr]:
    """``(R, E)`` with ``e = R*E``, ``R`` the product of the factors of
    ``e`` rational in ``x`` (normalised together with other rational
    functions, which ``cancel`` does not do across powers of ``x``
    with fractional exponents)."""
    rational: list[Expr] = []
    rest: list[Expr] = []
    for factor in Mul.make_args(e):
        (rational if factor.is_rational_function(x) else rest).append(factor)
    return mul(*rational), mul(*rest)


def _bessel_gauge_solutions(f: Expr, nu: Expr, gauge: Gauge, p: Expr, x: Symbol) -> Optional[list[Expr]]:
    """``exp(-Integral(p)/2) sqrt(R) (A w + B w')`` for the normal form
    solutions ``w = sqrt(f/f') Z_nu(sqrt(f))``: ``Z_nu' = Z_(nu - 1) -
    nu/t Z_nu`` (``J``, ``Y``, ``I``; ``-K_(nu - 1) - nu/t K_nu``) gives
    ``E (P Z_nu(t) +- Q t Z_(nu - 1)(t))``, ``P = A + B (lambda - nu
    f'/(2 f))``, ``Q = B f'/(2 f)``, ``lambda = (f'/f - f''/f')/2``."""
    f1 = f.diff(x)
    lam = (f1/f - f1.diff(x)/f1)/2
    slope = f1/(2*f)
    R = gauge.R
    prefactor = _exp_integral(-p/2 + R.diff(x)/(2*R) + lam, x)
    if prefactor is None:
        return None
    P = _normal(gauge.A + gauge.B*(lam - nu*slope))
    Q = _normal(gauge.B*slope)
    if _negative(f, x):
        t = _square_root(-f, x)
        pairs = [(besseli(nu, t), besseli(nu - 1, t)), (besselk(nu, t), -besselk(nu - 1, t))]
    else:
        t = _square_root(f, x)
        pairs = [(besselj(nu, t), besselj(nu - 1, t)), (bessely(nu, t), bessely(nu - 1, t))]
    rational, rest = _rational_part(prefactor, x)
    rational_t, rest_t = _rational_part(t, x)
    found: list[Expr] = []
    for first, second in pairs:
        terms = rest*add(_normal(rational*P)*first, _normal(rational*Q*rational_t)*rest_t*second)
        try:
            terms = factor_terms(terms)
        except (*_FAILURES, ArithmeticError):
            pass
        found.append(_without_constant(terms, x))
    return found


def whittaker_solutions_of(found: WhittakerPullback, p: Expr, x: Symbol) -> Optional[list[Expr]]:
    """The two solutions ``exp(Integral(h)) M_{kappa, +-mu}(f)`` (``W``
    for the second where ``2 mu`` is an integer; see the module) of ``y''
    + p y' + q y = 0`` whose normal form is that of the pullback."""
    f, kappa = found.f, found.kappa
    if _negative(f, x):
        # M_{kappa, mu}(f) and M_{-kappa, mu}(-f) are proportional (DLMF 13.14.10)
        f, kappa = _normal(-f), -kappa
    f1 = f.diff(x)
    base = -p/2 - f1.diff(x)/(2*f1)
    mu = _sqrt_parameter(found.mu2)

    def kummer(mu: Expr) -> Optional[Expr]:
        prefactor = _exp_integral(base - f1/2 + (mu + _HALF)*f1/f, x)
        if prefactor is None:
            return None
        return _finished(prefactor*_hyper([mu - kappa + _HALF], [1 + 2*mu], f), x)
    first = kummer(mu)
    if first is None:
        return None
    if (2*mu).is_integer is not True:
        second = kummer(-mu)
    else:
        prefactor = _exp_integral(base, x)
        second = None if prefactor is None else _finished(prefactor*_whittaker_second(kappa, mu, f), x)
    if second is None:
        return None
    return [first, second]


def pullback_solutions(a: Expr, b: Expr, c: Expr, x: Symbol) -> Optional[list[Expr]]:
    """Two independent solutions of ``a y'' + b y' + c y = 0`` (``a, b,
    c`` rational in ``x``) in Bessel functions of the square root of a
    rational function or in Whittaker functions of a rational function,
    or ``None`` when the normal form of the equation is that of no such
    pullback (see the module for the method and its scope).

    Choices (``docs/conventions.md``, *Bessel and Whittaker functions of a
    rational argument*): the modified functions ``besseli``, ``besselk``
    of ``sqrt(-f)`` where ``f`` has a negative leading sign; ``besselj``
    of ``-nu`` as the second solution where ``nu`` is known not to be an
    integer, ``bessely`` otherwise; ``M_{kappa, -mu}`` as the second
    Whittaker solution unless ``2 mu`` is a known integer (generic in a
    symbolic ``mu``, as :mod:`sympy_extras.solvers.special`); after a
    gauge transformation, the two solutions with ``Z_nu`` and ``Z_(nu -
    1)``, ``Z`` either ``besselj`` and ``bessely`` or ``besseli`` and
    ``besselk`` (an integer order may come out as ``0`` and ``1``, ``J_2'``
    written with ``J_0`` and ``J_1``).

    Examples
    ========

    >>> from sympy_extras.core import Integer, Rational, Symbol, symbols
    >>> from sympy_extras.solvers.special_pullbacks import pullback_solutions
    >>> x, n = symbols('x n')

    ``J_n(x**2 + 1)``:

    >>> pullback_solutions(x*(x**2 + 1)**2, (x**2 - 1)*(x**2 + 1), 4*x**3*((x**2 + 1)**2 - n**2), x)
    [besselj(n, x**2 + 1), bessely(n, x**2 + 1)]

    ``K_1(2 sqrt(x))/sqrt(x)``, an integral with a parameter, ``int_0^oo
    exp(-x t - 1/t) dt``:

    >>> pullback_solutions(x, Integer(2), Integer(-1), x)
    [besseli(1, 2*sqrt(x))/sqrt(x), besselk(1, 2*sqrt(x))/sqrt(x)]

    The derivative ``3 J_(1/3)'(x) = 3 J_(-2/3)(x) - J_(1/3)(x)/x``, by a
    gauge transformation (the apparent singular points ``x = +-1/3``):

    >>> nu = Rational(1, 3)
    >>> pullback_solutions(x**2*(x**2 - nu**2), x*(x**2 - 3*nu**2), (x**2 - nu**2)**2 - x**2 - nu**2, x)
    [3*besselj(-2/3, x) - besselj(1/3, x)/x, 3*bessely(-2/3, x) - bessely(1/3, x)/x]
    """
    try:
        p = _normal(b/a)
        q = _normal(c/a)
        r = normal_form(p, q, x)
    except (*_FAILURES, ArithmeticError):
        return None
    bessel = bessel_pullback(r, x)
    if bessel is not None:
        return bessel_solutions_of(bessel, p, x)
    whittaker = whittaker_pullback(r, x)
    if whittaker is not None:
        return whittaker_solutions_of(whittaker, p, x)
    from sympy_extras._timeout import attempt
    from sympy_extras.settings import settings
    return attempt(lambda: _gauge_solutions(r, p, x), settings.timeout, native=True)


def _gauge_solutions(r: Expr, p: Expr, x: Symbol) -> Optional[list[Expr]]:
    """The solutions through a gauge transformation of a pullback of
    Bessel's equation."""
    if _RationalFunction.of(r, x) is None:
        return None
    invariant = _Invariant(r, x)
    if not invariant.valid:
        return None
    for f, nu in _bessel_gauge_candidates(invariant):
        s = bessel_invariant(f, _normal(nu**2), x)
        gauge = projective_gauge(r, s, x)
        if gauge is not None:
            return _bessel_gauge_solutions(f, nu, gauge, p, x)
    return None
