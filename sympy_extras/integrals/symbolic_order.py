r"""Laplace transforms of families of symbolic order: integrals over
`(0, \infty)` of `C x^{\beta} e^{-p x} f(x)` where `f` is an orthogonal
polynomial of symbolic degree, a Bessel function or a product of two of
them, `Y` and `K` of half-odd-integer order `\pm(n + 1/2)`, or a power of
symbolic exponent of a sine, a cosine or a hyperbolic function.

**Termwise integration of a hypergeometric series.** Each family is a
hypergeometric series in a power of `x`,

.. math::

    f(x) = \ell\, x^{\lambda} \sum_{j \ge 0}
        \frac{(a_1)_j \cdots (a_A)_j}{(b_1)_j \cdots (b_B)_j\, j!}
        \bigl(z\, x^{r}\bigr)^{j}, \qquad r \in \{1, 2\},

and the moments of the kernel are `\int_0^\infty x^{\mu - 1 + r j} e^{-p x}\,
dx = \Gamma(\mu + r j)/p^{\mu + r j}` (`\operatorname{Re} \mu > 0`,
`\operatorname{Re} p > 0`), with `\mu = \beta + \lambda + 1` and Gauss's
multiplication formula `\Gamma(\mu + r j) = \Gamma(\mu)\, r^{r j}
\prod_{i < r} ((\mu + i)/r)_j`, so that

.. math::

    \int_0^\infty x^{\beta} e^{-p x} f(x)\, dx
        = \ell\, \frac{\Gamma(\mu)}{p^{\mu}}\;
        {}_{A + r}F_{B}\Bigl(a_1, \dots, a_A, \tfrac{\mu}{r}, \dots,
        \tfrac{\mu + r - 1}{r};\; b_1, \dots, b_B;\; \frac{r^r z}{p^r}\Bigr),

closed by :func:`~sympy_extras.simplify.hyperexpand.hyperexpand` where it
can be (a terminating series with a symbolic number of terms is left as
it is otherwise: it is the exact value). The series of the families:

* Hermite of even and odd degree ([AS]_ 22.5.56, 22.5.57): `H_{2n}(u) = (-1)^n \frac{(2n)!}{n!}\, {}_1F_1(-n; \tfrac12; u^2)`,
  `H_{2n+1}(u) = (-1)^n \frac{(2n+1)!}{n!}\, 2u\, {}_1F_1(-n; \tfrac32; u^2)`,
  for `u = c x^{1/2}` or `u = c x`;
* Laguerre (DLMF 18.5.12): `L_m^{(\alpha)}(u) = \frac{(\alpha + 1)_m}{m!}\,
  {}_1F_1(-m; \alpha + 1; u)`, `u = c x`;
* Bessel (DLMF 10.2.2, 10.25.2): `J_\nu(u) = \frac{(u/2)^\nu}{\Gamma(\nu +
  1)}\, {}_0F_1(; \nu + 1; -u^2/4)`, and `I_\nu` with `+u^2/4`, for `u = c
  x` or `u = c x^{1/2}` (the principal branch: `(c x/2)^\nu = (c/2)^\nu
  x^\nu` for `x > 0`);
* products of two Bessel functions of one argument (DLMF 10.8.3):
  `J_\mu(u) J_\nu(u) = \frac{(u/2)^{\mu + \nu}}{\Gamma(\mu + 1)\Gamma(\nu +
  1)}\, {}_2F_3(\tfrac{\mu + \nu + 1}{2}, \tfrac{\mu + \nu + 2}{2}; \mu + 1,
  \nu + 1, \mu + \nu + 1; -u^2)`, and `I_\mu I_\nu` with `+u^2` (the
  series of the product of the two series, whose inner sums are the same);
* `Y_{\pm(n + 1/2)}` for an integer `n \ge 0`, symbolic: `Y_{n + 1/2} =
  (-1)^{n + 1} J_{-n - 1/2}` and `Y_{-n - 1/2} = (-1)^n J_{n + 1/2}`
  (DLMF 10.2.3, the cosine of the order being zero);
* `K_{\pm(n + 1/2)}(c x)`, `\operatorname{Re} c > 0`, a terminating series
  in `1/x` (DLMF 10.49.12 with the coefficients 10.49.1):
  `K_{n + 1/2}(z) = \sqrt{\pi/(2z)}\, e^{-z} \sum_{j=0}^{n} \frac{(-n)_j
  (n + 1)_j}{j!} \bigl(-\tfrac{1}{2z}\bigr)^j`, whose moments
  `\Gamma(\mu - j)/(p + c)^{\mu - j} = \Gamma(\mu) (-1)^j (p +
  c)^{j - \mu}/(1 - \mu)_j` give `\Gamma(\mu) (p + c)^{-\mu}\, {}_2F_1(-n, n
  + 1; 1 - \mu; -(p + c)/(2c))`, `\mu = \beta + 1/2`, for `\operatorname{Re}
  (\mu - n) > 0` (the finite sum itself for a numeric `n`, also when `1 -
  \mu` is a nonpositive integer; a symbolic `n` with such a `\mu` is
  refused).

A terminating series (the Hermite and Laguerre polynomials, `a_1 = -n`
with `n` a nonnegative integer, proved from the assumptions) is a finite
sum: the termwise integration is exact. An infinite one (Bessel) is
integrated termwise where the double series converges absolutely (`|c|
< \operatorname{Re} p` for `J_\nu(c x)`, `I_\nu(c x)`: Fubini), and the
identity extends to the whole half plane of convergence `\operatorname{Re}
p > |\operatorname{Re} c|` (`|\operatorname{Im} c|` for `J`; `2|\ldots|`
for a product) by analytic continuation in `p` and `c`: both sides are
analytic there, the half plane is convex, and the argument `c^2/p^2` of the
hypergeometric function never meets its cut `[1, \infty)` in it (`c = \pm
\lambda p` with a real `\lambda \ge 1` gives `|\operatorname{Re} c| \ge
\operatorname{Re} p`), so that the principal branch is the continuation.

**Binomial sums of exponentials.** For an integer `m \ge 0` (symbolic,
proved from the assumptions), `\sin^m(c x) = (2i)^{-m} e^{imcx}(1 -
e^{-2icx})^m`, `\sinh^m(c x) = 2^{-m} e^{mcx} (1 - e^{-2cx})^m` (and
`\cos^m`, `\cosh^m` with `1 +`): with `e^{\alpha x}(1 + \zeta e^{\gamma
x})^m = \sum_k \binom{m}{k} \zeta^k e^{(\alpha + \gamma k) x}`,

.. math::

    \int_0^\infty e^{-p x} e^{\alpha x} (1 + \zeta e^{\gamma x})^m\, dx
        = \sum_{k=0}^m \frac{\binom{m}{k} \zeta^k}{p - \alpha - \gamma k}
        = \frac{{}_2F_1(-m, w; w + 1; -\zeta)}{p - \alpha},
        \qquad w = -\frac{p - \alpha}{\gamma},

which for `\zeta = -1` is `m!/((p - \alpha)(w + 1)_m)` by the
Chu–Vandermonde identity (DLMF 15.4.24). For `m = 2n` and `m = 2n + 1`
the factors pair up into real products, `y = p/(2c)`:

.. math::

    \mathcal{L}[\sin^{2n}(c x)] = \frac{(2n)!}{4^n p\, (1 + iy)_n (1 - iy)_n},
    \qquad
    \mathcal{L}[\sin^{2n+1}(c x)] = \frac{(2n+1)!}{4^{n+1} c\,
        (\tfrac12 + iy)_{n+1} (\tfrac12 - iy)_{n+1}},

    \mathcal{L}[\sinh^{2n}(c x)] = \frac{(2n)!}{4^n p\, (1 + y)_n (y - n)_n},
    \qquad
    \mathcal{L}[\sinh^{2n+1}(c x)] = \frac{(2n+1)!}{4^{n+1} c\,
        (y + \tfrac12)_{n+1} (y - n - \tfrac12)_{n+1}}

(`(2n)!\, c^{2n}/(p \prod_{k=1}^n (p^2 + 4 k^2 c^2))` for the first, the
closed form of [AS]_ 29.3 and of Maxima's ``specint``). The integrand is
a sum of exponentials with distinct exponents and nonzero coefficients, so
the condition `\operatorname{Re}(p - \alpha) > 0`, `\operatorname{Re}(p -
\alpha - \gamma m) > 0` is exactly where it converges.

**Conditions.** The value holds where `\operatorname{Re} \mu > 0` (the end
`0`, the first term of the series being nonzero) and `\operatorname{Re}(p
- \rho) > 0` for the exponential rates `\rho` of the family (`0` for a
polynomial or a function of `x^{1/2}`, `\pm c` for `I_\nu(c x)`, `\pm i c`
for `J_\nu(c x)` and `Y_\nu(c x)`, `-c` for `K_\nu(c x)`, twice these for
a product; `\operatorname{Re}(\mu - n) > 0` for `K_{n + 1/2}`); the boundary of that half
plane, where some of these integrals converge conditionally, is left out
(the integral stays unevaluated there). A sum of such terms is integrated
term by term, under the conjunction of their conditions.

**Half-integer orders.** :func:`elementary_bessel` writes the Bessel
functions of half-odd-integer order as elementary functions (DLMF 10.16.1,
10.39.1, 10.49: `J_{1/2}(z) = \sqrt{2/\pi}\, \sin z/\sqrt z`, `J_{-1/2}(z)
= \sqrt{2/\pi}\, \cos z/\sqrt z`, `I_{\pm 1/2}` with `\sinh`, `\cosh`,
`Y_{1/2} = -J_{-1/2}`, `Y_{-1/2} = J_{1/2}`, `K_{\pm 1/2}(z) = \sqrt{\pi/2}\,
e^{-z}/\sqrt z`, the other orders by the recurrences), with the principal
branches (`\sqrt{2/\pi} \sin z/\sqrt z`, not `\sqrt{2/(\pi z)} \sin z`,
which has the other sign on the negative axis);
:func:`half_integer_bessel_integral` integrates the rewritten integrand
with :func:`~sympy_extras.integrals.definite.conditional_integral`, the
hyperbolic functions written as exponentials.

The module is native: SymPy is not imported.

Examples
========

>>> from sympy_extras.core import Symbol, oo, sqrt
>>> from sympy_extras.functions import exp, sin
>>> from sympy_extras.functions.special.polynomials import hermite
>>> from sympy_extras.functions.special.bessel import besselj
>>> from sympy_extras.integrals.symbolic_order import symbolic_order_integral
>>> t = Symbol('t')
>>> s, a = Symbol('s', positive=True), Symbol('a', positive=True)
>>> n = Symbol('n', integer=True, nonnegative=True)
>>> symbolic_order_integral(exp(-s*t)*hermite(2*n, sqrt(t))/sqrt(t), t, 0, oo)
ConditionalValue((-1)**n*sqrt(pi)*(1 - 1/s)**n*factorial(2*n)/(sqrt(s)*factorial(n)))
>>> symbolic_order_integral(exp(-s*t)*sin(a*t)**(2*n), t, 0, oo)
ConditionalValue(factorial(2*n)/(4**n*s*RisingFactorial(1 - I*s/(2*a), n)*RisingFactorial(1 + I*s/(2*a), n)))
>>> symbolic_order_integral(exp(-s*t)*besselj(0, a*t)**2, t, 0, oo)
ConditionalValue(2*elliptic_k(-4*a**2/s**2)/(pi*s))
>>> from sympy_extras.core import Rational
>>> from sympy_extras.functions.special.bessel import besselk
>>> symbolic_order_integral(t**2*exp(-t)*besselk(Rational(3, 2), t), t, 0, oo)
ConditionalValue(7*pi/32)

References
==========

.. [AS] M. Abramowitz, I. A. Stegun, *Handbook of Mathematical
   Functions*, Dover, 1965, sections 22.5 and 29.3.
.. [DLMF] *NIST Digital Library of Mathematical Functions*, sections
   10.2, 10.8, 10.16, 10.25, 10.39, 10.47, 10.49, 15.4, 18.5.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Final, Optional

from sympy_extras._timeout import attempt
from sympy_extras.assumptions.ask import Assumptions, ask
from sympy_extras.assumptions.facts import element
from sympy_extras.assumptions.refine import refine
from sympy_extras.core.add import Add, add, sub
from sympy_extras.core.basic import Basic
from sympy_extras.core.expr import Expr, ExprLike, as_expr, to_expr
from sympy_extras.core.function import expand, expand_func, expand_mul
from sympy_extras.core.logic import Boolean, and_
from sympy_extras.core.mul import Mul, div, mul, neg
from sympy_extras.core.numbers import I, Integer, Rational, oo, pi
from sympy_extras.core.power import Pow, pow, sqrt
from sympy_extras.core.relational import ge, gt, ne
from sympy_extras.core.singleton import S
from sympy_extras.core.symbol import Symbol
from sympy_extras.core.traversal import preorder_traversal
from sympy_extras.functions.combinatorial.factorials import factorial, rf
from sympy_extras.functions.elementary.complexes import re
from sympy_extras.functions.elementary.exponential import Exp, ExpPolar, exp
from sympy_extras.functions.elementary.hyperbolic import Cosh, Sinh, Tanh, cosh, sinh
from sympy_extras.functions.elementary.trigonometric import Cos, Sin, cos, sin
from sympy_extras.functions.special.bessel import BesselI, BesselJ, BesselK, BesselY
from sympy_extras.functions.special.gamma_functions import gamma
from sympy_extras.functions.special.hyper import hyper
from sympy_extras.functions.special.polynomials import AssocLaguerre, Hermite, Laguerre
from sympy_extras.sets import Integers
from sympy_extras.settings import settings
from sympy_extras.simplify.hyperexpand import hyperexpand

from .conditions import ConditionalValue
from .marichev import polar_elliptic
from .mellin import monomial

__all__ = ['symbolic_order_integral', 'elementary_bessel', 'half_integer_bessel_integral']

HALF: Final = Rational(1, 2)
ONE: Final = Integer(1)
TWO: Final = Integer(2)


@dataclass(frozen=True)
class _Kernel:
    """A product ``constant*x**power*exp(-rate*x)*prod(factors)``: the
    kernel of the Laplace transform and the factors of the family."""
    constant: Expr
    power: Expr
    rate: Expr
    factors: tuple[Expr, ...]


@dataclass(frozen=True)
class _Series:
    """``lead*x**power*exp(-shift*x)*sum_j prod((upper)_j)/(prod((lower)_j)*j!)*(argument*x**step)**j``,
    with the exponential rates of the function at infinity: it is
    ``O(exp(max Re(rate)*x))`` there, and no smaller bound holds. A negative
    ``step`` (``-1``, a series in ``1/x``) comes with the index ``last`` of
    its last term (a terminating series)."""
    lead: Expr
    power: Expr
    upper: tuple[Expr, ...]
    lower: tuple[Expr, ...]
    argument: Expr
    step: int
    rates: tuple[Expr, ...]
    shift: Expr = S.Zero
    last: Optional[Expr] = None


def _linear(e: Expr, x: Symbol) -> Optional[tuple[Expr, Expr]]:
    """``(c0, c1)`` with ``e == c0 + c1*x``, ``None`` when ``e`` is not
    linear in ``x``."""
    slope = e.diff(x)
    if slope.has(x):
        return None
    constant = expand_mul(sub(e, mul(slope, x)))
    if constant.has(x):
        return None
    return constant, slope


def _kernel(term: Expr, x: Symbol) -> Optional[_Kernel]:
    """The kernel of ``term``: its factors free of ``x``, the powers of
    monomials in ``x`` (``(c*x**r)**e`` is ``c**e*x**(r*e)`` for ``x > 0``
    and a rational ``r``, ``x**r`` being positive) and the exponentials of
    linear functions of ``x``; the other factors are those of the
    family."""
    constant: Expr = S.One
    power: Expr = S.Zero
    rate: Expr = S.Zero
    factors: list[Expr] = []
    for factor in Mul.make_args(term):
        if not factor.has(x):
            constant = mul(constant, factor)
            continue
        if factor == x:
            power = add(power, ONE)
            continue
        if isinstance(factor, Exp):
            linear = _linear(factor.exp, x)
            if linear is None:
                return None
            constant = mul(constant, exp(linear[0]))
            rate = sub(rate, linear[1])
            continue
        if isinstance(factor, Pow) and not factor.exp.has(x):
            base = factor.base
            if base == x:
                power = add(power, factor.exp)
                continue
            found = monomial(base, x)
            if found is not None:
                constant = mul(constant, pow(found[0], factor.exp))
                power = add(power, mul(found[1], factor.exp))
                continue
        factors.append(factor)
    return _Kernel(constant, power, rate, tuple(factors))


def _true(statement: Boolean, assumptions: Assumptions) -> bool:
    return ask(statement, assumptions) is True


def _nonnegative_integer(m: Expr, assumptions: Assumptions) -> bool:
    """Whether ``m`` is proved a nonnegative integer."""
    if isinstance(m, Integer):
        return m.is_nonnegative is True
    return _true(element(m, Integers), assumptions) and _true(ge(m, 0), assumptions)


def _not_a_pole(b: Expr, assumptions: Assumptions) -> bool:
    """Whether ``b`` is proved not to be a nonpositive integer (a lower
    parameter of a hypergeometric series, or the argument of a gamma
    function in a denominator)."""
    if b.is_number:
        return not (b.is_integer is True and b.is_nonpositive is True) and b.is_finite is True
    return (_true(gt(b, 0), assumptions) or _true(gt(re(b), 0), assumptions)
            or ask(element(b, Integers), assumptions) is False)


def _hermite(m: Expr, u: Expr, x: Symbol, assumptions: Assumptions) -> Optional[_Series]:
    """``hermite(m, c*x**r)`` for an integer ``m >= 0`` of known parity
    and ``2*r`` a positive integer ([AS]_ 22.5.56, 22.5.57)."""
    found = monomial(u, x)
    if found is None or not _nonnegative_integer(m, assumptions):
        return None
    c, r = found
    step = mul(TWO, r)
    if not (isinstance(step, Integer) and int(step) in (1, 2)):
        return None
    for parity in (0, 1):
        n = div(sub(m, parity), TWO)
        if not _nonnegative_integer(n, assumptions):
            continue
        lead = mul(pow(Integer(-1), n), factorial(m), pow(factorial(n), -1))
        if parity == 0:
            return _Series(lead, S.Zero, (neg(n),), (HALF,), pow(c, 2), int(step), (S.Zero,))
        return _Series(mul(lead, TWO, c), r, (neg(n),), (Rational(3, 2),), pow(c, 2), int(step), (S.Zero,))
    return None


def _laguerre(m: Expr, alpha: Expr, u: Expr, x: Symbol, assumptions: Assumptions) -> Optional[_Series]:
    """``assoc_laguerre(m, alpha, c*x)`` for an integer ``m >= 0`` (DLMF
    18.5.12)."""
    found = monomial(u, x)
    if found is None or found[1] != 1 or not _nonnegative_integer(m, assumptions):
        return None
    lower = add(alpha, ONE)
    if not _not_a_pole(lower, assumptions):
        return None
    lead = div(rf(lower, m), factorial(m))
    return _Series(lead, S.Zero, (neg(m),), (lower,), found[0], 1, (S.Zero,))


def _bessel_argument(u: Expr, x: Symbol) -> Optional[tuple[Expr, Expr, int]]:
    """``(c, r, 2*r)`` for ``u = c*x**r`` with ``r`` 1/2 or 1."""
    found = monomial(u, x)
    if found is None:
        return None
    c, r = found
    if r == 1:
        return c, r, 2
    if r == HALF:
        return c, r, 1
    return None


def _bessel(kind: type[Basic], nu: Expr, u: Expr, x: Symbol, assumptions: Assumptions) -> Optional[_Series]:
    """``besselj(nu, c*x**r)`` or ``besseli`` (DLMF 10.2.2, 10.25.2)."""
    found = _bessel_argument(u, x)
    if found is None:
        return None
    c, r, step = found
    lower = add(nu, ONE)
    if not _not_a_pole(lower, assumptions):
        return None
    lead = div(pow(div(c, TWO), nu), gamma(lower))
    sign = -1 if kind is BesselJ else 1
    argument = mul(Integer(sign), pow(c, 2), Rational(1, 4))
    rates: tuple[Expr, ...] = (S.Zero,)
    if step == 2:
        rate = mul(I, c) if kind is BesselJ else c
        rates = (rate, neg(rate))
    return _Series(lead, mul(r, nu), (), (lower,), argument, step, rates)


def _half_odd_order(nu: Expr, assumptions: Assumptions) -> Optional[Expr]:
    """``n >= 0`` with ``nu = n + 1/2`` or ``nu = -n - 1/2``, proved."""
    for n in (sub(nu, HALF), sub(neg(nu), HALF)):
        if _nonnegative_integer(n, assumptions):
            return n
    return None


def _bessel_k(nu: Expr, u: Expr, x: Symbol, assumptions: Assumptions) -> Optional[_Series]:
    """``besselk(n + 1/2, c*x)`` for an integer ``n >= 0`` (``K`` is even in
    the order) and ``re(c) > 0``: ``sqrt(pi/(2*z))*exp(-z)*2F0(-n, n + 1;;
    -1/(2*z))``, a terminating series in ``1/x`` (DLMF 10.49.12, 10.47.9,
    the coefficients 10.49.1)."""
    found = monomial(u, x)
    n = _half_odd_order(nu, assumptions)
    if found is None or found[1] != 1 or n is None:
        return None
    c = found[0]
    if not (_true(gt(c, 0), assumptions) or _true(gt(re(c), 0), assumptions)):
        return None
    return _Series(sqrt(div(pi, mul(TWO, c))), neg(HALF), (neg(n), add(n, ONE)), (),
                   neg(div(ONE, mul(TWO, c))), -1, (neg(c),), c, n)


def _bessel_y(nu: Expr, u: Expr, x: Symbol, assumptions: Assumptions) -> Optional[_Series]:
    """``bessely(n + 1/2, z) = (-1)**(n + 1)*besselj(-n - 1/2, z)`` and
    ``bessely(-n - 1/2, z) = (-1)**n*besselj(n + 1/2, z)`` (DLMF 10.2.3, the
    cosine of the order zero) for an integer ``n >= 0``."""
    for n, sign in ((sub(nu, HALF), ONE), (sub(neg(nu), HALF), Integer(-1))):
        if _nonnegative_integer(n, assumptions):
            series = _bessel(BesselJ, neg(nu), u, x, assumptions)
            if series is None:
                return None
            factor = mul(pow(Integer(-1), n), neg(sign))
            return _Series(mul(factor, series.lead), series.power, series.upper, series.lower, series.argument,
                           series.step, series.rates)
    return None


def _bessel_product(kind: type[Basic], mu: Expr, nu: Expr, u: Expr, x: Symbol,
                    assumptions: Assumptions) -> Optional[_Series]:
    """``besselj(mu, u)*besselj(nu, u)`` or the same with ``besseli`` for
    ``u = c*x**r`` (DLMF 10.8.3)."""
    found = _bessel_argument(u, x)
    if found is None:
        return None
    c, r, step = found
    total = add(mu, nu)
    lower = (add(mu, ONE), add(nu, ONE), add(total, ONE))
    if not all(_not_a_pole(b, assumptions) for b in lower):
        return None
    lead = div(pow(div(c, TWO), total), mul(gamma(lower[0]), gamma(lower[1])))
    upper = (div(add(total, ONE), TWO), div(add(total, TWO), TWO))
    sign = -1 if kind is BesselJ else 1
    rates: tuple[Expr, ...] = (S.Zero,)
    if step == 2:
        rate = mul(TWO, I, c) if kind is BesselJ else mul(TWO, c)
        rates = (rate, neg(rate))
    return _Series(lead, mul(r, total), upper, lower, mul(Integer(sign), pow(c, 2)), step, rates)


def _parameters(f: Expr) -> tuple[Basic, ...]:
    """The arguments of a factor of the family other than the last (its
    variable): the orders, degrees and parameters, and the exponent of a
    power."""
    if isinstance(f, Pow):
        return (f.exp,) + _parameters(f.base)
    return f.args[:-1]


def _series(factors: tuple[Expr, ...], x: Symbol, assumptions: Assumptions) -> Optional[_Series]:
    """The hypergeometric series of the product of the factors of the
    family, ``None`` when they are not one of the families (or an order, a
    degree or a parameter depends on ``x``)."""
    if not factors:
        # a term without a factor of the family: the kernel alone
        return _Series(S.One, S.Zero, (), (), S.Zero, 1, (S.Zero,))
    if any(argument.has(x) for f in factors for argument in _parameters(f)):
        return None
    if len(factors) == 1:
        [f] = factors
        if isinstance(f, Hermite):
            return _hermite(as_expr(f.args[0]), as_expr(f.args[1]), x, assumptions)
        if isinstance(f, Laguerre):
            return _laguerre(as_expr(f.args[0]), S.Zero, as_expr(f.args[1]), x, assumptions)
        if isinstance(f, AssocLaguerre):
            return _laguerre(as_expr(f.args[0]), as_expr(f.args[1]), as_expr(f.args[2]), x, assumptions)
        if isinstance(f, (BesselJ, BesselI)):
            return _bessel(type(f), as_expr(f.args[0]), as_expr(f.args[1]), x, assumptions)
        if isinstance(f, BesselK):
            return _bessel_k(as_expr(f.args[0]), as_expr(f.args[1]), x, assumptions)
        if isinstance(f, BesselY):
            return _bessel_y(as_expr(f.args[0]), as_expr(f.args[1]), x, assumptions)
        if isinstance(f, Pow) and f.exp == 2 and isinstance(f.base, (BesselJ, BesselI)):
            nu = as_expr(f.base.args[0])
            return _bessel_product(type(f.base), nu, nu, as_expr(f.base.args[1]), x, assumptions)
        return None
    if len(factors) == 2:
        first, second = factors
        if isinstance(first, (BesselJ, BesselI)) and type(first) is type(second) \
                and first.args[1] == second.args[1]:
            return _bessel_product(type(first), as_expr(first.args[0]), as_expr(second.args[0]),
                                   as_expr(first.args[1]), x, assumptions)
    return None


def _closed(e: Expr) -> Expr:
    """``hyperexpand(e)`` within a part of the time limit, ``e`` when it
    takes longer."""
    budget = None if settings.timeout is None else settings.timeout / 8
    expanded = attempt(lambda: hyperexpand(e), budget, native=True)
    if expanded is None:
        return e
    # the elliptic integrals of 2F1(1/2, 1/2; 1; -c**2) come with the
    # parameter made polar, which needs no branch there; another polar
    # number (a function it cannot close comes back with its argument
    # made polar, exp_polar(I*pi)*c**2 for -c**2): the function as it was
    # given
    expanded = polar_elliptic(expanded)
    return e if expanded.has(ExpPolar) else expanded


def _right_half_plane(e: Expr, assumptions: Assumptions) -> Boolean:
    """``re(e) > 0``, the real part simplified under the assumptions
    (``re(s - I*(2*n + 1)*a)`` is ``s`` for real ``s``, ``a`` and ``n``)."""
    return gt(as_expr(refine(re(e), assumptions)), 0)


def _coefficient(series: _Series, j: int) -> Expr:
    """The coefficient of ``x**(power + step*j)`` in the series."""
    J = Integer(j)
    return mul(*[rf(a, J) for a in series.upper], *[pow(rf(b, J), -1) for b in series.lower],
               pow(factorial(J), -1), pow(series.argument, J))


def _transform(series: _Series, kernel: _Kernel, assumptions: Assumptions) -> Optional[ConditionalValue]:
    """The termwise Laplace transform of the series times the kernel: the
    moments ``gamma(mu + r*j)/P**(mu + r*j)`` of ``x**(mu - 1 + r*j)*exp(-P*x)``,
    ``P = p + shift``; for ``r = -1``, ``gamma(mu - j) = gamma(mu)*(-1)**j/(1 -
    mu)_j``, the term ``j`` integrable at 0 when ``re(mu - j) > 0``."""
    P = add(kernel.rate, series.shift)
    mu = add(kernel.power, series.power, ONE)
    r = series.step
    lowest = mu
    if r > 0:
        upper = series.upper + tuple(div(add(mu, Integer(i)), Integer(r)) for i in range(r))
        lower = series.lower
        z = mul(series.argument, Integer(r**r), pow(P, Integer(-r)))
    elif r == -1 and series.last is not None:
        lowest = sub(mu, series.last)
        if isinstance(series.last, Integer):
            # a finite sum, also when 1 - mu is a pole of the series
            total = add(*[mul(_coefficient(series, j), gamma(sub(mu, Integer(j))), pow(P, sub(Integer(j), mu)))
                          for j in range(int(series.last) + 1)])
            condition = and_(_right_half_plane(lowest, assumptions),
                             *[_right_half_plane(sub(kernel.rate, rate), assumptions) for rate in series.rates])
            return ConditionalValue(mul(kernel.constant, series.lead, total), condition)
        if not _not_a_pole(sub(ONE, mu), assumptions):
            return None
        upper, lower = series.upper, series.lower + (sub(ONE, mu),)
        z = neg(mul(series.argument, P))
    else:
        return None
    value = mul(kernel.constant, series.lead, gamma(mu), pow(P, neg(mu)), _closed(hyper(upper, lower, z)))
    condition = and_(_right_half_plane(lowest, assumptions),
                     *[_right_half_plane(sub(kernel.rate, rate), assumptions) for rate in series.rates])
    return ConditionalValue(value, condition)


#: ``(lead, trigonometric, zeta)`` of ``F(c*x)**m = lead**m*exp(alpha*x)*(1 + zeta*exp(gamma*x))**m``,
#: ``alpha = I*m*c`` and ``gamma = -2*I*c`` for the trigonometric functions, ``m*c`` and ``-2*c`` for the
#: hyperbolic ones
_BINOMIALS: Final[dict[type[Basic], tuple[Expr, bool, int]]] = {
    Sin: (div(ONE, mul(TWO, I)), True, -1),
    Cos: (HALF, True, 1),
    Sinh: (HALF, False, -1),
    Cosh: (HALF, False, 1),
}


def _paired(kind: type[Basic], m: Expr, c: Expr, p: Expr, assumptions: Assumptions) -> Optional[Expr]:
    """The Laplace transform of ``sin(c*x)**m`` or ``sinh(c*x)**m`` as real
    products of rising factorials, for ``m = 2*n`` or ``2*n + 1`` with a
    nonnegative integer ``n`` (the factors of ``(w + 1)_m`` paired)."""
    y = div(p, mul(TWO, c))
    for parity in (0, 1):
        n = div(sub(m, parity), TWO)
        if not _nonnegative_integer(n, assumptions):
            continue
        if parity == 0:
            if kind is Sin:
                pair = mul(rf(add(ONE, mul(I, y)), n), rf(sub(ONE, mul(I, y)), n))
            else:
                pair = mul(rf(add(ONE, y), n), rf(sub(y, n), n))
            return div(factorial(m), mul(pow(Integer(4), n), p, pair))
        if kind is Sin:
            pair = mul(rf(add(HALF, mul(I, y)), add(n, ONE)), rf(sub(HALF, mul(I, y)), add(n, ONE)))
        else:
            pair = mul(rf(add(y, HALF), add(n, ONE)), rf(sub(y, add(n, HALF)), add(n, ONE)))
        return div(factorial(m), mul(pow(Integer(4), add(n, ONE)), c, pair))
    return None


def _binomial_exponentials(kernel: _Kernel, x: Symbol, assumptions: Assumptions) -> Optional[ConditionalValue]:
    """``sin(c*x)**m``, ``cos``, ``sinh``, ``cosh`` with an integer ``m >= 0``
    which is not a number, times ``exp(-p*x)``: the binomial sum of
    exponentials, summed by the Chu–Vandermonde identity."""
    if len(kernel.factors) != 1 or kernel.power != 0:
        return None
    [f] = kernel.factors
    if not (isinstance(f, Pow) and type(f.base) in _BINOMIALS and not f.exp.is_number):
        return None
    m = f.exp
    if m.has(x):
        return None
    found = monomial(as_expr(f.base.args[0]), x)
    if found is None or found[1] != 1 or not _nonnegative_integer(m, assumptions):
        return None
    c = found[0]
    kind = type(f.base)
    lead, trigonometric, zeta = _BINOMIALS[kind]
    p = kernel.rate
    # the exponents alpha + gamma*k, k = 0, ..., m, run from alpha to -alpha;
    # w = -(p - alpha)/gamma
    alpha = mul(I, m, c) if trigonometric else mul(m, c)
    shifted = sub(p, alpha)
    half_m = div(m, TWO)
    w = sub(neg(div(mul(I, p), mul(TWO, c))), half_m) if trigonometric else sub(div(p, mul(TWO, c)), half_m)
    value: Optional[Expr] = None
    if zeta == -1:
        value = _paired(kind, m, c, p, assumptions)
        if value is None:
            value = mul(pow(lead, m), factorial(m), pow(mul(shifted, rf(add(w, ONE), m)), -1))
    else:
        value = mul(pow(lead, m), div(_closed(hyper((neg(m), w), (add(w, ONE),), Integer(-zeta))), shifted))
    condition = and_(ne(c, 0), _right_half_plane(shifted, assumptions), _right_half_plane(add(p, alpha), assumptions))
    return ConditionalValue(mul(kernel.constant, value), condition)


def _families(f: Expr, x: Symbol) -> bool:
    """Whether ``f`` has a factor of one of the families."""
    for node in preorder_traversal(f):
        if isinstance(node, (Hermite, Laguerre, AssocLaguerre, BesselJ, BesselI, BesselK, BesselY)) and node.has(x):
            return True
        if isinstance(node, Pow) and type(node.base) in _BINOMIALS and not node.exp.is_number and node.has(x):
            return True
    return False


def _term_integral(term: Expr, x: Symbol, assumptions: Assumptions) -> Optional[ConditionalValue]:
    kernel = _kernel(term, x)
    if kernel is None or kernel.rate == 0:
        return None
    found = _binomial_exponentials(kernel, x, assumptions)
    if found is not None:
        return found
    series = _series(kernel.factors, x, assumptions)
    if series is None:
        return None
    return _transform(series, kernel, assumptions)


def symbolic_order_integral(f: ExprLike, x: Symbol, a: ExprLike, b: ExprLike,
                            assumptions: Assumptions = None) -> Optional[ConditionalValue]:
    """``Integral(f, (x, 0, oo))`` for ``f`` a sum of terms ``C*x**beta*
    exp(-p*x)*F(x)`` with ``F`` one of the families of the module (the
    Hermite and Laguerre polynomials of a symbolic degree, the Bessel
    functions ``J`` and ``I`` and the products of two of one argument,
    the powers of symbolic integer exponent of ``sin``, ``cos``,
    ``sinh``, ``cosh``), with the condition under which the value holds
    (where the integral converges, the boundary of the half plane of
    convergence in ``p`` left out); ``None`` for another integrand or
    range.

    The degree ``m`` of a polynomial and the exponent of a power must be
    proved nonnegative integers from the assumptions (``n`` an integer
    with ``n >= 0``, ``m = 2*n`` or ``2*n + 1``; the parity of the degree
    of a Hermite polynomial must be known): ``None`` otherwise. The
    Bessel functions take any order at which the series is defined (the
    order is not proved a negative integer).

    >>> from sympy_extras.core import Symbol, oo, Rational
    >>> from sympy_extras.functions import exp, sinh
    >>> from sympy_extras.functions.special.bessel import besseli
    >>> from sympy_extras.integrals.symbolic_order import symbolic_order_integral
    >>> t, s = Symbol('t'), Symbol('s', positive=True)
    >>> n = Symbol('n', integer=True, nonnegative=True)
    >>> symbolic_order_integral(exp(-s*t)*sinh(t)**(2*n + 1), t, 0, oo)
    ConditionalValue(4**(-n - 1)*factorial(2*n + 1)/(RisingFactorial(s/2 + 1/2, n + 1)*RisingFactorial(-n + s/2 - 1/2, n + 1)), -2*n + s - 1 > 0)
    >>> symbolic_order_integral(exp(-s*t)*besseli(Rational(1, 2), t)**2, t, 0, oo)
    ConditionalValue(-log(1 - 4/s**2)/(2*pi), s - 2 > 0)
    """
    if to_expr(a) != 0 or to_expr(b) != oo:
        return None
    f_ = to_expr(f)
    if not _families(f_, x):
        return None
    total: Optional[ConditionalValue] = None
    for term in Add.make_args(expand_mul(f_, deep=False)):
        found = _term_integral(term, x, assumptions)
        if found is None:
            return None
        total = found if total is None else total.add(found)
    return total


def _half_odd(nu: Expr) -> Optional[int]:
    """``2*nu`` when it is an odd integer, else ``None``."""
    if isinstance(nu, Rational) and not isinstance(nu, Integer) and nu.q == 2:
        return int(nu.p)
    return None


def _elementary_half(kind: type[Basic], twice: int, z: Expr) -> Expr:
    """The Bessel function of order ``±1/2`` (``twice`` = ±1) as an
    elementary function, principal branches."""
    root = sqrt(z)
    if kind is BesselJ:
        return mul(sqrt(div(TWO, pi)), div(sin(z) if twice == 1 else cos(z), root))
    if kind is BesselI:
        return mul(sqrt(div(TWO, pi)), div(sinh(z) if twice == 1 else cosh(z), root))
    if kind is BesselY:
        # Y(1/2) = -J(-1/2), Y(-1/2) = J(1/2)
        return mul(sqrt(div(TWO, pi)), div(neg(cos(z)) if twice == 1 else sin(z), root))
    return mul(sqrt(div(pi, TWO)), div(exp(neg(z)), root))


def elementary_bessel(f: ExprLike) -> Expr:
    """``f`` with every Bessel function ``J``, ``Y``, ``I``, ``K`` of a
    half-odd-integer order written as an elementary function (DLMF 10.16.1,
    10.39.1 and the recurrences 10.6.1, 10.29.1), on the principal
    branches.

    >>> from sympy_extras.core import Symbol, Rational
    >>> from sympy_extras.functions.special.bessel import besseli, besselj
    >>> from sympy_extras.integrals.symbolic_order import elementary_bessel
    >>> z = Symbol('z')
    >>> elementary_bessel(besseli(Rational(1, 2), z)**2)
    2*sinh(z)**2/(pi*z)
    >>> elementary_bessel(besselj(Rational(3, 2), z))
    -sqrt(2)*cos(z)/(sqrt(pi)*sqrt(z)) + sqrt(2)*sin(z)/(sqrt(pi)*z**(3/2))
    """
    e = to_expr(f)
    kinds = (BesselJ, BesselY, BesselI, BesselK)

    def half_odd(node: Basic) -> bool:
        return isinstance(node, kinds) and _half_odd(as_expr(node.args[0])) is not None

    if not any(half_odd(node) for node in preorder_traversal(e)):
        return e
    # the recurrences first: every order is then 1/2 or -1/2
    lowered = e.replace(half_odd, lambda node: expand_func(as_expr(node)))
    replaced = lowered.replace(
        lambda node: isinstance(node, kinds) and _half_odd(as_expr(node.args[0])) in (1, -1),
        lambda node: _elementary_half(type(node), _half_odd(as_expr(node.args[0])) or 0, as_expr(node.args[1])))
    return as_expr(replaced)


def half_integer_bessel_integral(f: ExprLike, x: Symbol, a: ExprLike, b: ExprLike,
                                 assumptions: Assumptions = None) -> Optional[ConditionalValue]:
    """``Integral(f, (x, a, b))`` with its Bessel functions of half-odd-integer
    order written as elementary functions (:func:`elementary_bessel`), and
    the hyperbolic functions of the result as exponentials, by
    :func:`~sympy_extras.integrals.definite.conditional_integral`; ``None``
    when ``f`` has no such function or the integral is not found.

    >>> from sympy_extras.core import Symbol, oo, Rational
    >>> from sympy_extras.functions import exp
    >>> from sympy_extras.functions.special.bessel import besselj
    >>> from sympy_extras.integrals.symbolic_order import half_integer_bessel_integral
    >>> t, s = Symbol('t'), Symbol('s', positive=True)
    >>> half_integer_bessel_integral(t*exp(-s*t)*besselj(-Rational(1, 2), t)**2, t, 0, oo)
    ConditionalValue(2*(s**2 + 2)/(pi*s*(s**2 + 4)))
    """
    from .definite import conditional_integral
    e = to_expr(f)
    g = elementary_bessel(e)
    if g == e:
        return None
    if g.has(Sinh, Cosh, Tanh):
        g = expand(as_expr(g.rewrite(Sinh, Cosh, Tanh, exp)), power_base=False, log=False)
    return conditional_integral(g, x, to_expr(a), to_expr(b), assumptions)
