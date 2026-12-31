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

The generic antiderivative divides by ``alpha`` and ``beta``: a
coefficient ``a`` or ``b`` not known to be nonzero gets the case of its
value ``0`` (``docs/conventions.md``, "Isolated values of the
parameters"), where the same integration by parts starts from
``Integral(exp(b/x**2)/x**2, x) = -sqrt(pi)/(2*beta)*erf(beta/x)``
(``a = 0``), from ``Integral(exp(a*x**2), x) =
sqrt(pi)/(2*alpha)*erf(alpha*x)`` (``b = 0``), or integrates the Laurent
polynomial (both).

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
from sympy_extras.core.logic import Boolean, and_, true
from sympy_extras.core.mul import Mul
from sympy_extras.core.numbers import Integer, oo, pi
from sympy_extras.core.power import Pow, sqrt
from sympy_extras.core.relational import eq, ne
from sympy_extras.core.singleton import S
from sympy_extras.core.symbol import Symbol
from sympy_extras.functions.elementary.exponential import Exp, exp
from sympy_extras.functions.elementary.piecewise import piecewise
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


def _integrand(f: Expr, x: Symbol) -> Optional[_Integrand]:
    """The form of :class:`_Integrand`, ``None`` for another integrand or
    for ``a`` and ``b`` both zero (a Laurent polynomial)."""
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
    if a == 0 and b == 0:
        return None
    coefficients: dict[int, Expr] = {}
    for t in _terms(expand_mul(rest)):
        found = _power_of(t, x)
        if found is None or found[1] % 2 != 0:
            return None
        coefficients[found[1]] = coefficients.get(found[1], S.Zero) + found[0]
    return _Integrand(constant, coefficients, a, b)


#: ``(R, w_1, ..., w_k)``: the antiderivative ``R*exp(E) + sum(w_i*erf_i)``
#: for the error functions ``erf_i`` of the case (:class:`_Antiderivative`)
_Vector = tuple[Expr, ...]


def _combination(terms: list[tuple[Expr, _Vector]]) -> _Vector:
    size = len(terms[0][1])
    return tuple(sum((c * v[i] for c, v in terms), S.Zero) for i in range(size))


class _Reduction:
    """The antiderivatives ``I_n`` of ``x**n*exp(E)`` for even ``n``,
    ``E = a*x**2 + b/x**2``, as vectors (:data:`_Vector`), from those of
    ``base`` by the integration by parts of the module documentation,

        x**(m + 1)*exp(E) = (m + 1)*I_m + 2*a*I_(m + 2) - 2*b*I_(m - 2),

    solved for ``I_(m + 2)`` (``a != 0``) or ``I_m`` (``a = 0``) upwards,
    and for ``I_(m - 2)`` (``b != 0``) or ``I_m`` (``b = 0``) downwards
    (``m + 1`` is odd, never zero)."""

    def __init__(self, x: Symbol, a: Expr, b: Expr, base: dict[int, _Vector]) -> None:
        self.x: Final[Symbol] = x
        self.a: Final[Expr] = a
        self.b: Final[Expr] = b
        self.known: Final[dict[int, _Vector]] = dict(base)
        self.size: Final[int] = len(next(iter(base.values())))

    def _power(self, m: int) -> _Vector:
        # x**(m + 1)*exp(E)
        return (self.x**(m + 1),) + (S.Zero,) * (self.size - 1)

    def _known(self, m: int) -> _Vector:
        # (a term multiplied by a zero a or b may not be known: zero)
        return self.known.get(m, (S.Zero,) * self.size)

    def parts(self, n: int) -> _Vector:
        a, b = self.a, self.b
        top = max(self.known)
        while top < n:
            m = top
            if a != 0:
                found = _combination([(1 / (2 * a), self._power(m)), (-(m + 1) / (2 * a), self.known[m]),
                                      (b / a, self._known(m - 2))])
            else:
                found = _combination([(Integer(1) / (m + 3), self._power(m + 2)),
                                      (2 * b / (m + 3), self.known[m])])
            self.known[m + 2] = found
            top = m + 2
        bottom = min(self.known)
        while bottom > n:
            m = bottom
            if b != 0:
                found = _combination([((m + 1) / (2 * b), self.known[m]), (a / b, self._known(m + 2)),
                                      (-1 / (2 * b), self._power(m))])
            else:
                found = _combination([(Integer(1) / (m - 1), self._power(m - 2)),
                                      (-2 * a / (m - 1), self.known[m])])
            self.known[m - 2] = found
            bottom = m - 2
        return self.known[n]


class _ErrorFunction:
    """A term ``coefficient*erf(p*x + q/x)`` of an antiderivative, with the
    signs of ``p`` and ``q`` for its limits: ``erf`` tends to ``sign(q)`` at
    ``0+`` and to ``sign(p)`` at infinity (``p``, ``q`` are ``0`` or the
    roots ``alpha``, ``+-beta``, positive where the limits are taken)."""

    __slots__ = ('coefficient', 'argument', 'at_zero', 'at_infinity')

    def __init__(self, coefficient: Expr, argument: Expr, at_zero: int, at_infinity: int) -> None:
        self.coefficient: Final[Expr] = coefficient
        self.argument: Final[Expr] = argument
        self.at_zero: Final[int] = at_zero
        self.at_infinity: Final[int] = at_infinity


class _Antiderivative:
    """The antiderivative ``F = R*exp(E) + sum(w_i*erf_i)`` of an integrand
    of :class:`_Integrand` (the constant included) at the values ``a``,
    ``b`` of its coefficients (``0`` in the cases of the isolated values):

    - ``a != 0``, ``b != 0``: ``erf(alpha*x + beta/x)`` and ``erf(alpha*x -
      beta/x)`` (the module documentation);
    - ``a = 0``: ``erf(beta/x)``, from ``Integral(exp(b/x**2)/x**2, x) =
      -sqrt(pi)/(2*beta)*erf(beta/x)``;
    - ``b = 0``: ``erf(alpha*x)``, from ``Integral(exp(a*x**2), x) =
      sqrt(pi)/(2*alpha)*erf(alpha*x)``;
    - ``a = b = 0``: ``R`` alone, ``Integral(x**n, x) = x**(n + 1)/(n + 1)``."""

    __slots__ = ('x', 'exponential', 'rational', 'functions')

    def __init__(self, form: _Integrand, x: Symbol, a: Expr, b: Expr) -> None:
        self.x: Final[Symbol] = x
        root = sqrt(pi)
        alpha, beta = sqrt(-a), sqrt(-b)
        base: dict[int, _Vector]
        if a != 0 and b != 0:
            base = {0: (S.Zero, root / (4 * alpha), root / (4 * alpha)),
                    -2: (S.Zero, -root / (4 * beta), root / (4 * beta))}
            shapes = [(exp(2 * alpha * beta), alpha * x + beta / x, 1, 1),
                      (exp(-2 * alpha * beta), alpha * x - beta / x, -1, 1)]
        elif b != 0:
            base = {-2: (S.Zero, -root / (2 * beta))}
            shapes = [(S.One, beta / x, 1, 0)]
        elif a != 0:
            base = {0: (S.Zero, root / (2 * alpha))}
            shapes = [(S.One, alpha * x, 0, 1)]
        else:
            base = {0: (x,)}
            shapes = []
        reduction = _Reduction(x, a, b, base)
        total: _Vector = (S.Zero,) * (len(shapes) + 1)
        for n, c in sorted(form.coefficients.items()):
            total = _combination([(S.One, total), (c, reduction.parts(n))])
        self.exponential: Final[Expr] = exp(a * x**2 + b / x**2)
        self.rational: Final[Expr] = form.constant * total[0]
        self.functions: Final[list[_ErrorFunction]] = [
            _ErrorFunction(form.constant * w * factor, argument, at_zero, at_infinity)
            for w, (factor, argument, at_zero, at_infinity) in zip(total[1:], shapes)]

    def expression(self) -> Expr:
        found = expand_mul(self.rational) * self.exponential
        for g in self.functions:
            found = found + g.coefficient * erf(g.argument)
        return found

    def at(self, point: Expr) -> Expr:
        e = self.expression().subs(self.x, point)
        if not isinstance(e, Expr):
            raise TypeError("%s is not an expression" % (e,))
        return e

    def at_zero(self) -> Expr:
        """The limit at ``0+`` for ``b < 0`` (``beta > 0``): each ``erf``
        tends to the sign of the coefficient of ``1/x`` of its argument,
        ``exp(E)`` faster than any power to ``0``."""
        return sum((g.at_zero * g.coefficient for g in self.functions), S.Zero)

    def at_infinity(self) -> Expr:
        """The limit at infinity for ``a < 0`` (``alpha > 0``): each ``erf``
        tends to the sign of the coefficient of ``x`` of its argument,
        ``exp(E)`` faster than any power to ``0``."""
        return sum((g.at_infinity * g.coefficient for g in self.functions), S.Zero)


def _cases(form: _Integrand, assumptions: Assumptions) -> list[tuple[Boolean, Expr, Expr]]:
    """The cases ``(condition, a, b)`` of the antiderivatives, in the order
    of a ``Piecewise``: the isolated values ``a = 0`` and ``b = 0`` of
    coefficients not known to be nonzero first (where the generic form
    divides by ``alpha`` or ``beta``), the generic values last (condition
    ``True``)."""
    def values(c: Expr) -> list[tuple[Boolean, Expr]]:
        # (the condition of the value, the value)
        if c == 0:
            return [(true, S.Zero)]
        if ask(ne(c, 0), assumptions) is True:
            return [(true, c)]
        return [(eq(c, 0), S.Zero), (true, c)]
    # (in this order: both zero, a = 0, b = 0, generic; a and b both
    # zero, the Laurent polynomial alone, only as a case)
    return [(and_(condition_a, condition_b), a, b)
            for condition_a, a in values(form.a) for condition_b, b in values(form.b)]


def _piecewise(branches: list[tuple[Expr, Boolean]]) -> Expr:
    if len(branches) == 1:
        return branches[0][0]
    return piecewise(*branches[:-1], (branches[-1][0], true))


def gaussian_laurent_antiderivative(f: ExprLike, x: Symbol, assumptions: Assumptions = None) -> Optional[Expr]:
    """An antiderivative of ``f = C*P(x)*exp(a*x**2 + b/x**2 + c)``, ``P`` a
    Laurent polynomial with even powers of ``x`` only and ``a``, ``b`` not
    both zero, in ``exp`` and error functions; ``None`` for any other
    integrand. See the module documentation.

    A coefficient ``a`` or ``b`` not known to be nonzero gets the case of
    its value ``0``, where the generic antiderivative divides by zero
    (``docs/conventions.md``, "Isolated values of the parameters"): the
    integrand ``x**2*exp(a*x**2 - 1/x**2)`` has the case ``Eq(a, 0)``,
    whose antiderivative is in ``erf(1/x)``.

    Examples
    ========

    >>> from sympy_extras.core import Symbol
    >>> from sympy_extras.functions import exp
    >>> from sympy_extras.core.function import diff
    >>> from sympy_extras.simplify.simplify import simplify
    >>> from sympy_extras.integrals.gaussian_laurent import gaussian_laurent_antiderivative
    >>> x, a = Symbol('x'), Symbol('a')
    >>> f = x**2*exp(x**2 - 1/x**2)
    >>> F = gaussian_laurent_antiderivative(f, x)
    >>> simplify(diff(F, x) - f)
    0
    >>> gaussian_laurent_antiderivative(x**2*exp(a*x**2 - 1/x**2), x).args[0]
    ((x**3/3 - 2*x/3)*exp(-1/x**2) - 2*sqrt(pi)*erf(1/x)/3, Eq(a, 0))
    >>> gaussian_laurent_antiderivative(x*exp(x**2 - 1/x**2), x) is None
    True
    """
    form = _integrand(to_expr(f), x)
    if form is None or not form.coefficients:
        return None
    return _piecewise([(_Antiderivative(form, x, a, b).expression(), condition)
                       for condition, a, b in _cases(form, assumptions)])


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
    ``a >= b``. A coefficient not known to be nonzero gets the case of its
    value ``0`` (as in :func:`gaussian_laurent_antiderivative`).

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
    >>> c = Symbol('c')
    >>> gaussian_laurent_integral(exp(c*x**2 - 1/x**2), x, 0, 1).value.args[0]
    (-sqrt(pi) + exp(-1) + sqrt(pi)*erf(1), Eq(c, 0))
    """
    f_, a_, b_ = to_expr(f), to_expr(a), to_expr(b)
    form = _integrand(f_, x)
    if form is None or not form.coefficients:
        return None
    lower, upper = _sign(a_, assumptions), _sign(b_, assumptions)
    if lower is None or upper is None or ask(a_ < b_, assumptions) is not True:
        return None
    if upper <= 0:
        # the integrand is even: the mirrored range
        return gaussian_laurent_integral(f_, x, -b_, -a_, assumptions)
    if lower <= 0 and _sign(form.b, assumptions) != -1:
        # (the integral diverges at 0 unless b < 0; an end at 0 known only then)
        return None
    if (a_ == -oo or b_ == oo) and _sign(form.a, assumptions) != -1:
        return None
    branches: list[tuple[Expr, Boolean]] = []
    for condition, a_value, b_value in _cases(form, assumptions):
        antiderivative = _Antiderivative(form, x, a_value, b_value)
        top = antiderivative.at_infinity() if b_ == oo else antiderivative.at(b_)
        if lower > 0:
            value = top - antiderivative.at(a_)
        elif lower == 0:
            value = top - antiderivative.at_zero()
        else:
            # (a, 0) is (0, -a) by evenness
            left = antiderivative.at_infinity() if a_ == -oo else antiderivative.at(-a_)
            value = left + top - 2 * antiderivative.at_zero()
        branches.append((value, condition))
    return ConditionalValue(_piecewise(branches))
