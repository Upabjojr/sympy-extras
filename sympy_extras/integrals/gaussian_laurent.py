"""Integrals of ``P(x)*exp(a*x**2 + b/x**2)`` by the error function.

For an even Laurent polynomial ``P`` (only even powers of ``x``, negative
ones allowed) and nonzero ``a``, ``b``, the integral of ``P(x)*exp(E)``,
``E = a*x**2 + b/x**2``, is elementary in ``exp(E)`` and two error
functions. With ``alpha**2 = -a`` and ``beta**2 = -b`` (any square
roots),

.. math::

    \\int e^{E} dx = \\frac{\\sqrt{\\pi}}{4\\alpha} (A + B), \\qquad
    \\int \\frac{e^{E}}{x^2} dx = -\\frac{\\sqrt{\\pi}}{4\\beta} (A - B),

    A = e^{2\\alpha\\beta} \\operatorname{erf}(\\alpha x + \\beta/x), \\quad
    B = e^{-2\\alpha\\beta} \\operatorname{erf}(\\alpha x - \\beta/x),

(differentiate: ``d/dx erf(alpha*x + beta/x) = 2/sqrt(pi)*(alpha -
beta/x**2)*exp(-2*alpha*beta)*exp(E)``, and the same with ``-beta``; the
first is the classical integral of [NG]_ and [GR]_ 3.325 in indefinite
form, the second follows by ``x = 1/u``). Changing the sign of ``alpha``
or ``beta`` changes the sign of ``B`` or of ``A`` together with the factor
in front, so the forms hold for either root. The other even powers
follow from the integration by parts

.. math::

    x^{n+1} e^{E} = (n + 1) I_n + 2a I_{n+2} - 2b I_{n-2},
    \\qquad I_n = \\int x^n e^{E} dx,

upwards from ``I_0, I_(-2)`` for ``n = 0, 2, 4, ...`` and downwards for
``n = -2, -4, ...``. (The odd powers lead to ``Integral(exp(a*t +
b/t), t)``, which is not elementary in the error functions: they are
refused.)

Maxima's tests ``x**2*exp(x**2 - 1/x**2)`` over ``(1/2, 1)`` and
``3*x**2*exp(-x**2 - 2/x**2)`` over ``(1, 2)`` are the examples: the
native ``indefinite_integral`` had ``exp(-x**2 - 1/x**2)`` alone. The
definite integrals are the antiderivative at the ends of a range which
does not contain ``0`` (where it is continuous: ``erf`` is entire), with
the limits at ``0`` (``b < 0``: the error functions tend to ``1`` and
``-1``) and at infinity (``a < 0``: both tend to ``1``) when they are
ends, the parts on either side of ``0`` folded by the evenness of the
integrand.

The module works on the objects of :mod:`sympy_extras.core` and imports
no SymPy.

Examples
========

>>> from sympy_extras.core import Symbol, Rational
>>> from sympy_extras.functions import exp
>>> from sympy_extras.integrals.gaussian_laurent import gaussian_laurent_antiderivative
>>> x = Symbol('x')
>>> gaussian_laurent_antiderivative(exp(-x**2 - 1/x**2), x)
sqrt(pi)*exp(-2)*erf(x - 1/x)/4 + sqrt(pi)*exp(2)*erf(x + 1/x)/4

References
==========

.. [NG] E. W. Ng, M. Geller, *A table of integrals of the error functions*,
   Journal of Research of the National Bureau of Standards 73B (1969)
   1–20.
.. [GR] I. S. Gradshteyn, I. M. Ryzhik, *Table of Integrals, Series, and
   Products*, 7th ed., Academic Press, 2007, 3.325.
"""
from __future__ import annotations

from typing import Final, Optional

from sympy_extras.assumptions.ask import Assumptions, ask
from sympy_extras.core.add import Add
from sympy_extras.core.basic import NonRealComparison
from sympy_extras.core.expr import Expr, ExprLike, to_expr
from sympy_extras.core.function import expand, expand_mul
from sympy_extras.core.mul import Mul
from sympy_extras.core.numbers import Integer, oo, pi
from sympy_extras.core.power import Pow, sqrt
from sympy_extras.core.relational import ne
from sympy_extras.core.singleton import S
from sympy_extras.core.symbol import Symbol
from sympy_extras.functions.elementary.exponential import Exp, exp
from sympy_extras.functions.special.error_functions import erf

from .conditions import ConditionalValue

__all__ = ['gaussian_laurent_antiderivative', 'gaussian_laurent_integral']


class _Integrand:
    """``f = constant * Sum(coefficients[n] * x**n) * exp(a*x**2 + b/x**2)``,
    ``n`` even."""

    __slots__ = ('constant', 'coefficients', 'a', 'b')

    def __init__(self, constant: Expr, coefficients: dict[int, Expr], a: Expr, b: Expr) -> None:
        self.constant: Final[Expr] = constant
        self.coefficients: Final[dict[int, Expr]] = coefficients
        self.a: Final[Expr] = a
        self.b: Final[Expr] = b


def _factors(e: Expr) -> tuple[Expr, ...]:
    if isinstance(e, Mul):
        return tuple(to_expr(g) for g in e.args)
    return (e,)


def _terms(e: Expr) -> tuple[Expr, ...]:
    if isinstance(e, Add):
        return tuple(to_expr(t) for t in e.args)
    return (e,)


def _power_of(e: Expr, x: Symbol) -> Optional[tuple[Expr, int]]:
    """``e`` as ``c*x**n`` with ``c`` free of ``x`` and ``n`` an integer."""
    coefficient, rest = e.as_independent(x)
    if rest == S.One:
        return (coefficient, 0)
    if rest == x:
        return (coefficient, 1)
    if isinstance(rest, Pow) and rest.base == x and isinstance(rest.exp, Integer):
        return (coefficient, int(rest.exp))
    return None


def _integrand(f: Expr, x: Symbol, assumptions: Assumptions, generic: bool) -> Optional[_Integrand]:
    """The form of :class:`_Integrand`, ``None`` for another integrand, for
    ``a`` or ``b`` zero, or (unless ``generic``) not known to be
    nonzero."""
    constant: Expr = S.One
    rest: Expr = S.One
    exponent: Expr = S.Zero
    for g in _factors(f):
        if not g.has(x):
            constant = constant * g
        elif isinstance(g, Exp):
            exponent = exponent + to_expr(g.args[0])
        else:
            rest = rest * g
    a: Expr = S.Zero
    b: Expr = S.Zero
    for t in _terms(expand(exponent)):
        found = _power_of(t, x)
        if found is None:
            return None
        c, n = found
        if n == 2:
            a = a + c
        elif n == -2:
            b = b + c
        elif n == 0:
            constant = constant * exp(c)
        else:
            return None
    if any(c == 0 or (not generic and ask(ne(c, 0), assumptions) is not True) for c in (a, b)):
        return None
    coefficients: dict[int, Expr] = {}
    for t in _terms(expand_mul(rest)):
        found = _power_of(t, x)
        if found is None or found[1] % 2 != 0:
            return None
        coefficients[found[1]] = coefficients.get(found[1], S.Zero) + found[0]
    return _Integrand(constant, coefficients, a, b)


class _Reduction:
    """The antiderivatives ``I_n = R_n*exp(E) + u_n*A + v_n*B`` of
    ``x**n*exp(E)`` for even ``n``, ``E = a*x**2 + b/x**2``, as the
    triples ``(R_n, u_n, v_n)``, by the integration by parts of the module
    documentation."""

    def __init__(self, x: Symbol, a: Expr, b: Expr, alpha: Expr, beta: Expr) -> None:
        self.x: Final[Symbol] = x
        self.a: Final[Expr] = a
        self.b: Final[Expr] = b
        root = sqrt(pi)
        self.known: Final[dict[int, tuple[Expr, Expr, Expr]]] = {
            0: (S.Zero, root / (4 * alpha), root / (4 * alpha)),
            -2: (S.Zero, -root / (4 * beta), root / (4 * beta))}

    def parts(self, n: int) -> tuple[Expr, Expr, Expr]:
        x, a, b = self.x, self.a, self.b
        top = max(self.known)
        while top < n:
            # x**(m+1)*exp(E) = (m + 1)*I_m + 2*a*I_(m+2) - 2*b*I_(m-2), m = top
            m = top
            r1, u1, v1 = self.known[m]
            r0, u0, v0 = self.known[m - 2]
            self.known[m + 2] = ((x**(m + 1) - (m + 1) * r1 + 2 * b * r0) / (2 * a),
                                 (-(m + 1) * u1 + 2 * b * u0) / (2 * a),
                                 (-(m + 1) * v1 + 2 * b * v0) / (2 * a))
            top = m + 2
        bottom = min(self.known)
        while bottom > n:
            # the same at m = bottom, solved for I_(m-2)
            m = bottom
            r1, u1, v1 = self.known[m]
            r2, u2, v2 = self.known[m + 2]
            self.known[m - 2] = (((m + 1) * r1 + 2 * a * r2 - x**(m + 1)) / (2 * b),
                                 ((m + 1) * u1 + 2 * a * u2) / (2 * b),
                                 ((m + 1) * v1 + 2 * a * v2) / (2 * b))
            bottom = m - 2
        return self.known[n]


class _Antiderivative:
    """The antiderivative ``F = R*exp(E) + u*A + v*B`` of an integrand of
    :class:`_Integrand` (the constant included)."""

    __slots__ = ('x', 'exponential', 'rational', 'u', 'v', 'alpha', 'beta')

    def __init__(self, form: _Integrand, x: Symbol) -> None:
        self.x: Final[Symbol] = x
        self.alpha: Final[Expr] = sqrt(-form.a)
        self.beta: Final[Expr] = sqrt(-form.b)
        reduction = _Reduction(x, form.a, form.b, self.alpha, self.beta)
        rational: Expr = S.Zero
        u: Expr = S.Zero
        v: Expr = S.Zero
        for n, c in sorted(form.coefficients.items()):
            r_n, u_n, v_n = reduction.parts(n)
            rational = rational + c * r_n
            u = u + c * u_n
            v = v + c * v_n
        self.exponential: Final[Expr] = exp(form.a * x**2 + form.b / x**2)
        self.rational: Final[Expr] = form.constant * rational
        self.u: Final[Expr] = form.constant * u * exp(2 * self.alpha * self.beta)
        self.v: Final[Expr] = form.constant * v * exp(-2 * self.alpha * self.beta)

    def expression(self) -> Expr:
        x, alpha, beta = self.x, self.alpha, self.beta
        return (expand_mul(self.rational) * self.exponential + self.u * erf(alpha * x + beta / x)
                + self.v * erf(alpha * x - beta / x))

    def at(self, point: Expr) -> Expr:
        e = self.expression().subs(self.x, point)
        if not isinstance(e, Expr):
            raise TypeError("%s is not an expression" % (e,))
        return e

    def at_zero(self) -> Expr:
        """The limit at ``0+`` for ``b < 0`` (``beta > 0``): ``erf(alpha*x
        +- beta/x)`` tends to ``+-1``, ``exp(E)`` faster than any power to
        ``0``."""
        return self.u - self.v

    def at_infinity(self) -> Expr:
        """The limit at infinity for ``a < 0`` (``alpha > 0``): both error
        functions tend to ``1``, ``exp(E)`` faster than any power to
        ``0``."""
        return self.u + self.v


def gaussian_laurent_antiderivative(f: ExprLike, x: Symbol, assumptions: Assumptions = None) -> Optional[Expr]:
    """An antiderivative of ``f = C*P(x)*exp(a*x**2 + b/x**2 + c)``, ``P`` a
    Laurent polynomial with even powers of ``x`` only and ``a``, ``b``
    nonzero, in ``exp`` and two error functions; ``None`` for any other
    integrand. See the module documentation.

    The antiderivative is generic in the parameters: it holds wherever
    ``a`` and ``b`` are not zero (``indefinite_integral`` gives the cases
    of the isolated values where it is undefined, see
    ``docs/conventions.md``); ``None`` when ``a`` or ``b`` is zero.

    Examples
    ========

    >>> from sympy_extras.core import Symbol
    >>> from sympy_extras.functions import exp
    >>> from sympy_extras.core.function import diff
    >>> from sympy_extras.simplify.simplify import simplify
    >>> from sympy_extras.integrals.gaussian_laurent import gaussian_laurent_antiderivative
    >>> x = Symbol('x')
    >>> f = x**2*exp(x**2 - 1/x**2)
    >>> F = gaussian_laurent_antiderivative(f, x)
    >>> simplify(diff(F, x) - f)
    0
    >>> gaussian_laurent_antiderivative(x*exp(x**2 - 1/x**2), x) is None
    True
    """
    form = _integrand(to_expr(f), x, assumptions, True)
    if form is None or not form.coefficients:
        return None
    return _Antiderivative(form, x).expression()


def _sign(e: Expr, assumptions: Assumptions) -> Optional[int]:
    """``1`` for ``e > 0``, ``-1`` for ``e < 0``, ``0`` for ``e = 0``,
    ``None`` when the assumptions do not settle it or ``e`` is not real
    (infinities included)."""
    if e == 0:
        return 0
    if e.is_extended_real is False:
        return None
    try:
        if e == oo or ask(e > 0, assumptions) is True:
            return 1
        if e == -oo or ask(e < 0, assumptions) is True:
            return -1
    except NonRealComparison:
        return None
    return None


def gaussian_laurent_integral(f: ExprLike, x: Symbol, a: ExprLike, b: ExprLike,
                              assumptions: Assumptions = None) -> Optional[ConditionalValue]:
    """``Integral(f, (x, a, b))`` for the integrands of
    :func:`gaussian_laurent_antiderivative`, by the antiderivative at the
    ends of a range not containing ``0``, with the limits at ``0`` (for a
    coefficient of ``1/x**2`` known to be negative, where the integral
    converges there) and at infinity (for a coefficient of ``x**2`` known
    to be negative); the parts on either side of ``0`` are folded by the
    evenness of the integrand. ``None`` for another integrand, an end
    whose sign the assumptions do not settle, a range reaching ``0`` or
    infinity where those coefficients are not known to be negative, or
    ``a >= b``.

    Examples
    ========

    >>> from sympy_extras.core import Symbol, Rational, oo
    >>> from sympy_extras.functions import exp
    >>> from sympy_extras.integrals.gaussian_laurent import gaussian_laurent_integral
    >>> x = Symbol('x')
    >>> gaussian_laurent_integral(exp(-x**2 - 1/x**2), x, 0, oo)
    ConditionalValue(sqrt(pi)*exp(-2)/2)
    >>> value = gaussian_laurent_integral(3*x**2*exp(-x**2 - 2/x**2), x, 1, 2).value
    >>> print(value.evalf(15))
    0.237581032165215
    """
    f_, a_, b_ = to_expr(f), to_expr(a), to_expr(b)
    form = _integrand(f_, x, assumptions, False)
    if form is None or not form.coefficients:
        return None
    lower, upper = _sign(a_, assumptions), _sign(b_, assumptions)
    if lower is None or upper is None or ask(a_ < b_, assumptions) is not True:
        return None
    if upper <= 0:
        # the integrand is even: the mirrored range
        return gaussian_laurent_integral(f_, x, -b_, -a_, assumptions)
    antiderivative = _Antiderivative(form, x)
    at_zero_known = _sign(form.b, assumptions) == -1
    if lower < 0:
        # (a, 0) is (0, -a) by evenness
        if not at_zero_known:
            return None
        left = gaussian_laurent_integral(f_, x, S.Zero, -a_, assumptions)
        right = gaussian_laurent_integral(f_, x, S.Zero, b_, assumptions)
        if left is None or right is None:
            return None
        return left.add(right)
    if b_ == oo:
        if _sign(form.a, assumptions) != -1:
            return None
        top = antiderivative.at_infinity()
    else:
        top = antiderivative.at(b_)
    if lower == 0:
        if not at_zero_known:
            return None
        bottom = antiderivative.at_zero()
    else:
        bottom = antiderivative.at(a_)
    return ConditionalValue(top - bottom)
