"""Definite integrals by table lookup: a table of closed forms from
Gradshteyn and Ryzhik with the conditions on their parameters.

Mathematica's implementation notes say that "many definite integrals
are done by table lookup with the conditions on the parameters", and
every computer algebra system keeps such a table for the integrals which
no algorithm reaches: the log-sine integrals, the Dirichlet and Fejér
kernels, products of Bessel functions, Fourier transforms of hyperbolic
functions. The entries here are taken from [GR]_ (the values are facts
and are cited by section; nothing of the book's presentation is copied)
and each one is checked numerically in the tests at sample values of
its parameters, so that a transcription error cannot survive.

An entry is a pattern in the integration variable and ``Wild``
parameters, a range, the value in the same parameters, a condition on
them and the reference. :func:`lookup` matches the integrand (as given,
and in a few rewritten forms) against the entries of the range, and
:func:`table_integral` returns the value with the conditions the
assumptions do not settle, as a
:class:`~sympy_extras.integrals.conditions.ConditionalValue`.

The module works on the objects of the core (:mod:`sympy_extras.core`,
the functions of :mod:`sympy_extras.functions`) with the native
``decide`` of :mod:`~sympy_extras.integrals.conditions`, ``powsimp`` and
``trigsimp``, and imports no SymPy: :mod:`sympy_extras.integrals.tables_sympy`
is its face on SymPy objects.

Examples
========

>>> from sympy_extras.core import Symbol, oo, pi, symbols
>>> from sympy_extras.functions import sin, log, besselj
>>> from sympy_extras.integrals.tables import table_integral
>>> x = symbols('x')
>>> a = Symbol('a', positive=True)
>>> table_integral(sin(a*x)**3/x**3, x, 0, oo)
ConditionalValue(3*pi*a**2/8)
>>> table_integral(log(sin(x))**2, x, 0, pi/2)
ConditionalValue(pi*(log(2)**2 + pi**2/12)/2)
>>> table_integral(besselj(2, x)**2/x, x, 0, oo)
ConditionalValue(1/4)

References
==========

.. [GR] I. S. Gradshteyn, I. M. Ryzhik, *Table of Integrals, Series, and
   Products*, 7th edition, Academic Press, 2007.
"""
from __future__ import annotations

from typing import Final, Mapping, Optional

from sympy_extras.assumptions.ask import Assumptions
from sympy_extras.assumptions.facts import element
from sympy_extras.core.basic import Basic
from sympy_extras.core.expr import Expr, ExprLike, as_expr, to_expr
from sympy_extras.core.logic import Boolean, BooleanLike, and_, to_boolean, true
from sympy_extras.core.numbers import Catalan, EulerGamma, I, Integer, Rational, oo, pi
from sympy_extras.core.power import Pow, pow, sqrt
from sympy_extras.core.relational import eq, ne
from sympy_extras.core.singleton import S
from sympy_extras.core.symbol import Dummy, Symbol, Wild
from sympy_extras.functions.combinatorial.factorials import factorial
from sympy_extras.functions.elementary.exponential import exp, log
from sympy_extras.functions.elementary.hyperbolic import acosh, cosh, coth, sinh, tanh
from sympy_extras.functions.elementary.miscellaneous import min_
from sympy_extras.functions.elementary.trigonometric import acos, atan, cos, cot, sin, tan
from sympy_extras.functions.special.bessel import besseli, besselj, besselk
from sympy_extras.functions.special.error_functions import Ci, Ei, Si, erf, erfc
from sympy_extras.functions.special.gamma_functions import gamma, loggamma
from sympy_extras.functions.special.zeta_functions import zeta
from sympy_extras.sets.fancysets import Naturals0
from sympy_extras.simplify.powsimp import powsimp
from sympy_extras.simplify.trigsimp import trigsimp
from .conditions import ConditionalValue, decide

__all__ = ['TableEntry', 'TABLE', 'lookup', 'table_integral', 'X', 'A', 'B', 'N', 'M', 'C', 'K', 'Sample']

#: the integration variable of the patterns
X: Final[Dummy] = Dummy('x')
#: the parameters of the patterns (they never match the variable)
A: Final[Wild] = Wild('a', exclude=[X])
B: Final[Wild] = Wild('b', exclude=[X])
N: Final[Wild] = Wild('n', exclude=[X])
M: Final[Wild] = Wild('m', exclude=[X])
#: a coefficient which is not imaginary: exp(-I*c*x**n) must not match
#: exp(-v*x) with c = -I*v
C: Final[Wild] = Wild('c', exclude=[X, I])
#: the parameter of a range ``(K, oo)``
K: Final[Wild] = Wild('k', exclude=[X, I])

#: a sample of parameter values (for the numerical checks of the tests)
Sample = dict[Wild, Expr]


class TableEntry:
    """One entry of the table.

    Attributes
    ==========

    pattern : Expr
        The integrand in :data:`X` and the Wild parameters.
    lower, upper : Expr
        The range; the lower end may be the parameter :data:`K` (the
        Laplace transforms of functions of ``sqrt(x**2 - k**2)`` over
        ``(k, oo)``).
    value : Expr
        The value in the parameters.
    condition : Boolean
        The condition on the parameters under which the value holds.
    reference : str
        The section of Gradshteyn and Ryzhik.
    samples : tuple of dict
        Parameter values satisfying the condition, for the numerical
        checks of the tests.
    oscillatory : bool
        Whether the integrand oscillates on an infinite range (the checks
        then use ``mpmath.quadosc``).
    """

    __slots__ = ('pattern', 'lower', 'upper', 'value', 'condition', 'reference', 'samples', 'oscillatory')

    def __init__(self, pattern: ExprLike, lower: ExprLike, upper: ExprLike, value: ExprLike,
                 condition: BooleanLike, reference: str, samples: tuple[Sample, ...] = ({},),
                 oscillatory: bool = False) -> None:
        self.pattern: Final[Expr] = to_expr(pattern)
        self.lower: Final[Expr] = to_expr(lower)
        self.upper: Final[Expr] = to_expr(upper)
        self.value: Final[Expr] = to_expr(value)
        self.condition: Final[Boolean] = to_boolean(condition)
        self.reference: Final[str] = reference
        self.samples: Final[tuple[Sample, ...]] = samples
        self.oscillatory: Final[bool] = oscillatory

    def __repr__(self) -> str:
        return "TableEntry(%s, (%s, %s), %s)" % (self.pattern, self.lower, self.upper, self.reference)

    def integrand(self, x: Symbol, sample: Sample) -> Expr:
        """The integrand in ``x`` at the sample values."""
        variable: dict[Basic, Basic] = {X: x}
        return _replaced(_replaced(self.pattern, _rule(sample)), variable)

    def range(self, sample: Sample) -> tuple[Expr, Expr]:
        """The range at the sample values."""
        values = _rule(sample)
        return _replaced(self.lower, values), _replaced(self.upper, values)


def _rule(values: dict[Wild, Expr]) -> dict[Basic, Basic]:
    """The values of the parameters as a replacement rule."""
    rule: dict[Basic, Basic] = {}
    for key, value in values.items():
        rule[key] = value
    return rule


def _replaced(e: Expr, rule: Mapping[Basic, Basic]) -> Expr:
    """``e.xreplace(rule)`` with the rebuilt nodes evaluated (SymPy's
    ``xreplace``; the core's rebuilds the nodes as they are)."""
    return as_expr(e._xreplace_evaluated(dict(rule)))


def _positive(*symbols: Wild) -> Boolean:
    return and_(*[s > 0 for s in symbols])


def _natural(*symbols: Wild) -> Boolean:
    return and_(*[element(s, Naturals0) for s in symbols])


_HALF = S.Half

#: the table
TABLE: list[TableEntry] = [
    # ---------------------------------------------------- trigonometric, GR 3.6
    TableEntry(cos(N * X) / (1 - 2 * A * cos(X) + A**2), 0, pi, pi * A**N / (1 - A**2),
               _natural(N) & (A**2 < 1), 'GR 3.613.1', ({A: Rational(1, 3), N: Integer(2)}, {A: -Rational(1, 2), N: Integer(3)})),
    TableEntry(cos(X)**N * cos(N * X), 0, pi / 2, pi / 2**(N + 1), _natural(N), 'GR 3.631.9',
               ({N: Integer(3)}, {N: Integer(5)})),
    TableEntry(cos(X)**N * cos(N * X), 0, pi, pi / 2**N, _natural(N), 'GR 3.631.9',
               ({N: Integer(2)}, {N: Integer(4)})),
    TableEntry(sin((N + _HALF) * X) / sin(X / 2), 0, pi, pi, _natural(N), 'GR 3.612.7 (the Dirichlet kernel)',
               ({N: Integer(2)}, {N: Integer(5)})),
    TableEntry(sin(N * X)**2 / sin(X)**2, 0, pi, N * pi, _natural(N), 'GR 3.624.6 (the Fejer kernel)',
               ({N: Integer(3)}, {N: Integer(4)})),
    TableEntry(1 / (A + B * cos(X)), 0, pi, pi / sqrt(A**2 - B**2), (A > 0) & (A**2 > B**2), 'GR 3.613.1',
               ({A: Integer(3), B: Integer(2)}, {A: Integer(5), B: -Integer(3)})),
    TableEntry(1 / (A**2 * cos(X)**2 + B**2 * sin(X)**2), 0, pi / 2, pi / (2 * A * B), _positive(A, B), 'GR 3.642.1',
               ({A: Integer(2), B: Integer(3)}, {A: Rational(1, 2), B: Integer(1)})),
    TableEntry(1 / (A**2 * cos(X)**2 + B**2 * sin(X)**2)**2, 0, pi / 2, pi * (A**2 + B**2) / (4 * A**3 * B**3),
               _positive(A, B), 'GR 3.642.3', ({A: Integer(2), B: Integer(3)}, {A: Rational(1, 2), B: Integer(1)})),
    TableEntry(X * cot(X), 0, pi / 2, pi * log(2) / 2, true, 'GR 3.747.7'),
    TableEntry(X / sin(X), 0, pi / 2, 2 * Catalan, true, 'GR 3.747.1'),
    TableEntry(X**2 / sin(X)**2, 0, pi / 2, pi * log(2), true, 'GR 3.747.9'),
    # -------------------------------------------- sine integrals over the half line, GR 3.8
    TableEntry(sin(A * X)**2 / X**2, 0, oo, pi * A / 2, A > 0, 'GR 3.821.9', ({A: Integer(2)}, {A: Rational(1, 3)}),
               oscillatory=True),
    TableEntry(sin(A * X)**3 / X**3, 0, oo, 3 * pi * A**2 / 8, A > 0, 'GR 3.821.12',
               ({A: Integer(1)}, {A: Rational(3, 2)}), oscillatory=True),
    TableEntry(sin(A * X)**4 / X**4, 0, oo, pi * A**3 / 3, A > 0, 'GR 3.821.13',
               ({A: Integer(1)}, {A: Integer(2)}), oscillatory=True),
    TableEntry(sin(A * X) * sin(B * X) / X**2, 0, oo, pi * min_(A, B) / 2, _positive(A, B), 'GR 3.741.3',
               ({A: Integer(1), B: Integer(3)}, {A: Integer(2), B: Rational(1, 2)}), oscillatory=True),
    TableEntry(sin(A * X) * cos(B * X) / X, 0, oo, pi / 2, (A > B) & (B > 0), 'GR 3.741.1',
               ({A: Integer(3), B: Integer(1)},), oscillatory=True),
    TableEntry(sin(A * X) * cos(B * X) / X, 0, oo, S.Zero, (B > A) & (A > 0), 'GR 3.741.1',
               ({A: Integer(1), B: Integer(3)},), oscillatory=True),
    # (the case a = 1 of x**(a - 1)*sin(b*x)/(1 + x**2), at which the
    # Mellin method's formula has a double pole and the Meijer G-function
    # theorems spent 17 s on an unexpanded G-function)
    TableEntry(sin(A * X) / (B + X**2), 0, oo,
               (exp(-A * sqrt(B)) * Ei(A * sqrt(B)) - exp(A * sqrt(B)) * Ei(-A * sqrt(B))) / (2 * sqrt(B)),
               _positive(A, B), 'GR 3.723.1', ({A: Integer(1), B: Integer(1)}, {A: Integer(2), B: Rational(1, 4)}),
               oscillatory=True),
    TableEntry(sin(A * X) / (exp(X) - 1), 0, oo, pi * coth(pi * A) / 2 - 1 / (2 * A), A > 0, 'GR 3.911.1',
               ({A: Integer(1)}, {A: Rational(1, 2)})),
    TableEntry(sin(A * X) / (exp(X) + 1), 0, oo, 1 / (2 * A) - pi / (2 * sinh(pi * A)), A > 0, 'GR 3.911.3',
               ({A: Integer(1)}, {A: Integer(2)})),
    TableEntry(cos(A * X) / cosh(B * X), 0, oo, pi / (2 * B * cosh(pi * A / (2 * B))), _positive(A, B), 'GR 3.981.3',
               ({A: Integer(1), B: Integer(2)}, {A: Rational(1, 2), B: Integer(1)})),
    TableEntry(sin(A * X) / sinh(B * X), 0, oo, pi * tanh(pi * A / (2 * B)) / (2 * B), _positive(A, B), 'GR 3.981.1',
               ({A: Integer(1), B: Integer(2)}, {A: Integer(2), B: Integer(1)})),
    TableEntry(1 / (cosh(X) + cos(A)), 0, oo, A / sin(A), (A > 0) & (A < pi), 'GR 3.513.2',
               ({A: Integer(1)}, {A: Integer(2)})),
    TableEntry(1 / (cosh(X) + cos(A)), -oo, oo, 2 * A / sin(A), (A > 0) & (A < pi), 'GR 3.513.2',
               ({A: Integer(1)}, {A: Rational(5, 2)})),
    # ------------------------------------------------- logarithms, GR 4.2-4.3
    TableEntry(log(sin(X))**2, 0, pi / 2, pi * (log(2)**2 + pi**2 / 12) / 2, true, 'GR 4.224.7'),
    TableEntry(log(cos(X))**2, 0, pi / 2, pi * (log(2)**2 + pi**2 / 12) / 2, true, 'GR 4.224.7'),
    TableEntry(X * log(sin(X)), 0, pi, -pi**2 * log(2) / 2, true, 'GR 4.224.9'),
    TableEntry(log(1 + tan(X)), 0, pi / 4, pi * log(2) / 8, true, 'GR 4.225.?'),
    TableEntry(log(A**2 * cos(X)**2 + B**2 * sin(X)**2), 0, pi / 2, pi * log((A + B) / 2), _positive(A, B),
               'GR 4.225.5', ({A: Integer(2), B: Integer(3)}, {A: Integer(1), B: Rational(1, 2)})),
    TableEntry(log(1 - 2 * A * cos(X) + A**2), 0, pi, S.Zero, A**2 < 1, 'GR 4.224.14',
               ({A: Rational(1, 2)}, {A: -Rational(1, 3)})),
    TableEntry(log(1 - 2 * A * cos(X) + A**2), 0, pi, 2 * pi * log(A), A > 1, 'GR 4.224.14',
               ({A: Integer(2)}, {A: Integer(3)})),
    TableEntry(log(A + B * cos(X)), 0, pi, pi * log((A + sqrt(A**2 - B**2)) / 2), (A > 0) & (A**2 >= B**2),
               'GR 4.224.9', ({A: Integer(3), B: Integer(2)}, {A: Integer(2), B: -Integer(1)})),
    TableEntry(log(1 + X) / (1 + X**2), 0, 1, pi * log(2) / 8, true, 'GR 4.291.8'),
    TableEntry(log(X) / (1 + X**2), 0, 1, -Catalan, true, 'GR 4.231.12'),
    TableEntry(log(X) / (1 - X**2), 0, 1, -pi**2 / 8, true, 'GR 4.231.2'),
    TableEntry(log(X) / (X**2 - 1), 0, oo, pi**2 / 4, true, 'GR 4.231.1'),
    TableEntry(log(X)**2 / (1 + X), 0, 1, 3 * zeta(3) / 2, true, 'GR 4.261.4'),
    TableEntry(log(X) * log(1 - X), 0, 1, 2 - pi**2 / 6, true, 'GR 4.221.1'),
    TableEntry(log(X) * log(1 + X), 0, 1, 2 - pi**2 / 12 - 2 * log(2), true, 'GR 4.221.2'),
    TableEntry(loggamma(X), 0, 1, log(2 * pi) / 2, true, 'GR 6.441.1'),
    TableEntry(log(gamma(X)), 0, 1, log(2 * pi) / 2, true, 'GR 6.441.1'),
    # Kummer's Fourier series of log Gamma on (0, 1): the coefficients
    TableEntry(loggamma(X) * cos(2 * pi * N * X), 0, 1, 1 / (4 * N), _natural(N) & (N > 0), 'GR 6.443.1',
               ({N: Integer(1)}, {N: Integer(3)})),
    TableEntry(log(gamma(X)) * cos(2 * pi * N * X), 0, 1, 1 / (4 * N), _natural(N) & (N > 0), 'GR 6.443.1',
               ({N: Integer(2)}, {N: Integer(3)})),
    TableEntry(loggamma(X) * sin(2 * pi * N * X), 0, 1, (EulerGamma + log(2 * pi * N)) / (2 * pi * N),
               _natural(N) & (N > 0), 'GR 6.443.3', ({N: Integer(1)}, {N: Integer(3)})),
    TableEntry(log(gamma(X)) * sin(2 * pi * N * X), 0, 1, (EulerGamma + log(2 * pi * N)) / (2 * pi * N),
               _natural(N) & (N > 0), 'GR 6.443.3', ({N: Integer(2)}, {N: Integer(3)})),
    # ------------------------------------------------- oscillatory exponentials, GR 3.381 continued
    # exp(-I*c*x**n) over (0, oo): the Gamma integral rotated by -pi/(2n)
    # (Fresnel's integrals for n = 2), conditionally convergent for n > a
    TableEntry(exp(-I * C * X**N), 0, oo,
               gamma(1 + 1 / N) * exp(-I * pi / (2 * N)) / C**(1 / N),
               (C > 0) & (N > 1), 'GR 3.381.4, rotated', ({C: Integer(1), N: Integer(2)}, {C: Integer(2), N: Integer(3)}),
               True),
    TableEntry(exp(I * C * X**N), 0, oo,
               gamma(1 + 1 / N) * exp(I * pi / (2 * N)) / C**(1 / N),
               (C > 0) & (N > 1), 'GR 3.381.4, rotated', ({C: Integer(1), N: Integer(2)}, {C: Integer(2), N: Integer(3)}),
               True),
    TableEntry(X**(A - 1) * exp(-I * C * X**N), 0, oo,
               gamma(A / N) * exp(-I * pi * A / (2 * N)) / (N * C**(A / N)),
               (C > 0) & (A > 0) & (N > A), 'GR 3.381.4, rotated',
               ({A: Rational(3, 2), C: Integer(2), N: Integer(3)}, {A: Rational(1, 2), C: Integer(1), N: Integer(2)}),
               True),
    TableEntry(X**(A - 1) * exp(I * C * X**N), 0, oo,
               gamma(A / N) * exp(I * pi * A / (2 * N)) / (N * C**(A / N)),
               (C > 0) & (A > 0) & (N > A), 'GR 3.381.4, rotated',
               ({A: Rational(3, 2), C: Integer(2), N: Integer(3)}, {A: Rational(1, 2), C: Integer(1), N: Integer(2)}),
               True),
    # ------------------------------------------------- Laplace transforms over (k, oo), AS 29.3
    # (Abramowitz and Stegun, chapter 29, table 29.3, entries 91-96: the
    # transforms of functions of sqrt(t**2 - k**2) which vanish below k;
    # the exponential exp(C*X) carries the transform variable, s = -C)
    TableEntry(exp(C * X) / sqrt(X**2 - K**2), K, oo, besselk(0, -C * K), (C < 0) & (K > 0), 'GR 3.364.3',
               ({C: Integer(-2), K: Integer(1)}, {C: Rational(-1, 2), K: Integer(3)})),
    TableEntry(exp(C * X) * besselj(0, A * sqrt(X**2 - K**2)), K, oo,
               exp(-K * sqrt(C**2 + A**2)) / sqrt(C**2 + A**2), (C < 0) & (K > 0) & (A > 0), 'AS 29.3.91',
               ({A: Integer(1), C: Integer(-3), K: _HALF}, {A: Integer(2), C: Integer(-1), K: Integer(1)})),
    TableEntry(exp(C * X) * besseli(0, A * sqrt(X**2 - K**2)), K, oo,
               exp(-K * sqrt(C**2 - A**2)) / sqrt(C**2 - A**2), (C + A < 0) & (K > 0) & (A > 0), 'AS 29.3.92',
               ({A: Integer(1), C: Integer(-3), K: _HALF}, {A: Integer(2), C: Integer(-5), K: Integer(1)})),
    # (the constant a*k of the table's entries is taken out by the driver)
    TableEntry(exp(C * X) * besselj(1, A * sqrt(X**2 - K**2)) / sqrt(X**2 - K**2), K, oo,
               (exp(C * K) - exp(-K * sqrt(C**2 + A**2))) / (A * K), (C < 0) & (K > 0) & (A > 0), 'AS 29.3.93',
               ({A: Integer(1), C: Integer(-3), K: _HALF}, {A: Integer(2), C: Integer(-1), K: Integer(1)})),
    TableEntry(exp(C * X) * besseli(1, A * sqrt(X**2 - K**2)) / sqrt(X**2 - K**2), K, oo,
               (exp(-K * sqrt(C**2 - A**2)) - exp(C * K)) / (A * K), (C + A < 0) & (K > 0) & (A > 0), 'AS 29.3.94',
               ({A: Integer(1), C: Integer(-3), K: _HALF}, {A: Integer(2), C: Integer(-5), K: Integer(1)})),
    TableEntry(((X - K) / (X + K))**(N / 2) * exp(C * X) * besselj(N, A * sqrt(X**2 - K**2)), K, oo,
               A**N * exp(-K * sqrt(C**2 + A**2)) / (sqrt(C**2 + A**2) * (sqrt(C**2 + A**2) - C)**N),
               (C < 0) & (K > 0) & (A > 0) & (N > -1), 'AS 29.3.96',
               ({A: Integer(1), C: Integer(-3), K: _HALF, N: Rational(3, 2)}, {A: Integer(2), C: Integer(-1), K: Integer(1), N: Integer(2)})),
    # ------------------------------------------------- Laplace transforms of the error function, AS 29.3
    # exp(-k**2/(4*t))*exp(-s*t)/sqrt(t): the constant 1/sqrt(pi) taken
    # out by the driver, the two exponentials combined
    TableEntry(exp(C * X - K**2 / (4 * X)) / sqrt(X), 0, oo, sqrt(pi) * exp(-K * sqrt(-C)) / sqrt(-C),
               (C < 0) & (K > 0), 'AS 29.3.82', ({C: Integer(-2), K: Integer(1)}, {C: Rational(-1, 2), K: Integer(3)})),
    TableEntry(exp(C * X) * erfc(K / (2 * sqrt(X))), 0, oo, exp(-K * sqrt(-C)) / (-C), (C < 0) & (K > 0), 'AS 29.3.83',
               ({C: Integer(-2), K: Integer(1)}, {C: Rational(-1, 2), K: Integer(3)})),
    # exp(a*k)*exp(a**2*t)*erfc(a*sqrt(t) + k/(2*sqrt(t))) with the
    # constant exp(a*k) taken out and exp(a**2*t)*exp(-s*t) combined
    TableEntry(exp(C * X) * erfc(A * sqrt(X) + K / (2 * sqrt(X))), 0, oo,
               exp(-K * (A + sqrt(A**2 - C))) / (sqrt(A**2 - C) * (sqrt(A**2 - C) + A)),
               (C < A**2) & (K > 0) & (A > 0), 'AS 29.3.89',
               ({A: Integer(1), C: Integer(-2), K: Integer(1)}, {A: Integer(2), C: Integer(3), K: _HALF})),
    # exp(-p*t)*erf(a*sqrt(t)), the transform of Kummer's function (DLMF 13.10.3, with erf(z) = 2*z*
    # M(1/2, 3/2, -z**2)/sqrt(pi), DLMF 13.6.7): a/(p*sqrt(p + a**2)) for Re p > 0 and Re(p + a**2) > 0, so
    # that a**2 may be negative (erf(I*k*sqrt(t)) = I*erfi(k*sqrt(t)) grows like exp(k**2*t)); the value is
    # a times a function of a**2, like the integrand, for both roots a of a**2 (the constant factor B: the
    # census integrand erf(sqrt(b - a)*sqrt(t))/sqrt(b - a) of maxima/specint:54, with b < a in its samples;
    # integration round 32, task MG1)
    TableEntry(exp(C * X) * erf(A * sqrt(X)) * B, 0, oo, A * B / (-C * sqrt(A**2 - C)), (C < 0) & (A**2 - C > 0),
               'DLMF 13.10.3', ({A: Integer(2), B: Integer(1), C: Integer(-3)},
                                {A: I / 2, B: -2 * I, C: Rational(-1, 2)})),
    # exp(-s*t)*besselk(0, a*t): the value of the Marichev method (the Parseval integral of Gamma(z)*s**(-z)
    # and 2**(z - 2)*Gamma(z/2)**2/a**z, a G-function with a double pole, whose expansions on the two sides of
    # |s/a| = 1 are these), at once: that method spent a minute on its logarithmic case and on the choice of
    # the side (census maxima/specint:247; integration round 32, task MG1); s = a apart, where both are 0/0
    TableEntry(exp(C * X) * besselk(0, A * X), 0, oo, acosh(-C / A) / sqrt(C**2 - A**2), (A > 0) & (C + A < 0),
               'Laplace transform of K_0', ({A: Integer(1), C: Integer(-3)}, {A: Rational(7, 2), C: Integer(-15)})),
    TableEntry(exp(C * X) * besselk(0, A * X), 0, oo, 1 / A, (A > 0) & eq(C + A, 0),
               'Laplace transform of K_0', ({A: Integer(2), C: Integer(-2)},)),
    TableEntry(exp(C * X) * besselk(0, A * X), 0, oo, acos(-C / A) / sqrt(A**2 - C**2),
               (A > 0) & (C + A > 0) & (C < A), 'Laplace transform of K_0',
               ({A: Integer(2), C: Integer(-1)}, {A: Integer(1), C: Rational(1, 2)})),
    # ------------------------------------------------- the sine and cosine integrals, AS 29.3.101-102
    # (the auxiliary functions f = (pi/2) cos(x) - (cos(x) Si(x) - sin(x) Ci(x)) and g = (pi/2) sin(x) -
    # (sin(x) Si(x) + cos(x) Ci(x)), AS 5.2.6, 5.2.7, are the Laplace transforms of 1/(1 + v**2) and
    # v/(1 + v**2): their transforms are rational integrals; scaled by b and written with c = -s; each also
    # negated, as the integrands come; integration round 32, task MG1, census maxima/specint:119, :120)
    TableEntry(exp(C * X) * (cos(B * X) * Si(B * X) - sin(B * X) * Ci(B * X)), 0, oo,
               B * log(-C / B) / (B**2 + C**2), (C < 0) & (B > 0), 'AS 29.3.101',
               ({B: Integer(1), C: Rational(-3, 5)}, {B: Integer(2), C: Integer(-5)})),
    TableEntry(exp(C * X) * (sin(B * X) * Ci(B * X) - cos(B * X) * Si(B * X)), 0, oo,
               -B * log(-C / B) / (B**2 + C**2), (C < 0) & (B > 0), 'AS 29.3.101',
               ({B: Integer(1), C: Rational(-3, 5)}, {B: Rational(1, 2), C: Integer(-2)})),
    TableEntry(exp(C * X) * (-sin(B * X) * Si(B * X) - cos(B * X) * Ci(B * X)), 0, oo,
               -C * log(-C / B) / (B**2 + C**2), (C < 0) & (B > 0), 'AS 29.3.102',
               ({B: Integer(1), C: Rational(-9, 2)}, {B: Integer(3), C: Integer(-1)})),
    TableEntry(exp(C * X) * (sin(B * X) * Si(B * X) + cos(B * X) * Ci(B * X)), 0, oo,
               C * log(-C / B) / (B**2 + C**2), (C < 0) & (B > 0), 'AS 29.3.102',
               ({B: Integer(1), C: Rational(-9, 2)}, {B: Rational(1, 3), C: Integer(-2)})),
    # ------------------------------------------------- inverse trigonometric, GR 4.5
    TableEntry(atan(X) / X, 0, 1, Catalan, true, 'GR 4.531.1'),
    # Ahmed's integral (American Mathematical Monthly 109, 2002, problem
    # 10884; Z. Ahmed, "Definitely an integral", 2002)
    TableEntry(atan(sqrt(X**2 + 2)) / ((X**2 + 1) * sqrt(X**2 + 2)), 0, 1, 5 * pi**2 / 96, true, 'Ahmed 2002'),
    TableEntry(atan(X)**2 / X**2, 0, oo, pi * log(2), true, 'GR 4.535.1'),
    TableEntry(atan(A * X) * atan(B * X) / X**2, 0, oo,
               pi * ((A + B) * log(A + B) - A * log(A) - B * log(B)) / 2, _positive(A, B), 'GR 4.536.1',
               ({A: Integer(1), B: Integer(2)}, {A: Rational(1, 2), B: Integer(3)})),
    TableEntry(atan(A * X) / (X * (1 + X**2)), 0, oo, pi * log(1 + A) / 2, A > 0, 'GR 4.535.2',
               ({A: Integer(2)}, {A: Rational(1, 3)})),
    # ------------------------------------------------- Bessel functions, GR 6.5-6.6
    TableEntry(besselj(A, X), 0, oo, S.One, A > -1, 'GR 6.511.1', ({A: Integer(0)}, {A: Rational(3, 2)}),
               oscillatory=True),
    TableEntry(besselj(A, X)**2 / X, 0, oo, 1 / (2 * A), A > 0, 'GR 6.574.2 (mu = nu)',
               ({A: Integer(2)}, {A: Rational(1, 2)}), oscillatory=True),
    TableEntry(besselj(A, X) * besselj(B, X) / X, 0, oo,
               2 * sin(pi * (A - B) / 2) / (pi * (A**2 - B**2)), (A + B > 0) & ne(A, B), 'GR 6.574.2',
               ({A: Integer(2), B: Integer(1)}, {A: Rational(5, 2), B: Rational(1, 2)}), oscillatory=True),
    TableEntry(besselj(0, A * X) * besselj(1, B * X), 0, oo, 1 / B, (B > A) & (A > 0), 'GR 6.512.3',
               ({A: Integer(1), B: Integer(2)},), oscillatory=True),
    TableEntry(besselj(0, A * X) * besselj(1, B * X), 0, oo, S.Zero, (A > B) & (B > 0), 'GR 6.512.3',
               ({A: Integer(3), B: Integer(2)},), oscillatory=True),
    TableEntry(besselj(0, A * X) * sin(B * X), 0, oo, 1 / sqrt(B**2 - A**2), (B > A) & (A > 0), 'GR 6.671.7',
               ({A: Integer(1), B: Integer(2)},), oscillatory=True),
    TableEntry(besselj(0, A * X) * sin(B * X), 0, oo, S.Zero, (A > B) & (B > 0), 'GR 6.671.7',
               ({A: Integer(3), B: Integer(1)},), oscillatory=True),
    TableEntry(besselj(0, A * X) * cos(B * X), 0, oo, 1 / sqrt(A**2 - B**2), (A > B) & (B > 0), 'GR 6.671.8',
               ({A: Integer(3), B: Integer(1)},), oscillatory=True),
    TableEntry(besselj(0, A * X) * cos(B * X), 0, oo, S.Zero, (B > A) & (A > 0), 'GR 6.671.8',
               ({A: Integer(1), B: Integer(2)},), oscillatory=True),
    # ------------------------------------------------- error functions, GR 6.28
    TableEntry(erfc(X)**2, 0, oo, (2 - sqrt(2)) / sqrt(pi), true, 'GR 6.283.?'),
    TableEntry(exp(-X**2) * erf(X), 0, oo, sqrt(pi) / 4, true, 'GR 6.285.?'),
    TableEntry(erf(A * X) * exp(-B**2 * X**2), 0, oo, atan(A / B) / (B * sqrt(pi)), _positive(A, B), 'GR 6.285.1',
               ({A: Integer(1), B: Integer(2)}, {A: Integer(3), B: Integer(1)})),
    # ------------------------------------------------- even powers of the sine, GR 3.621
    TableEntry(sin(X)**(2 * N), 0, pi / 2, pi * factorial(2 * N) / (2**(2 * N + 1) * factorial(N)**2),
               _natural(N), 'GR 3.621.3', ({N: Integer(2)}, {N: Integer(3)})),
    TableEntry(sin(X)**(2 * N), 0, pi, pi * factorial(2 * N) / (2**(2 * N) * factorial(N)**2),
               _natural(N), 'GR 3.621.3', ({N: Integer(2)}, {N: Integer(3)})),
    TableEntry(cos(X)**(2 * N), 0, pi, pi * factorial(2 * N) / (2**(2 * N) * factorial(N)**2),
               _natural(N), 'GR 3.621.3', ({N: Integer(2)}, {N: Integer(3)})),
]



def _forms(g: Expr) -> list[Expr]:
    """The integrand as given and in the rewritten forms the patterns
    may need."""
    forms = [g]
    # the radicals of products recombined: the definite driver splits
    # sqrt(x**2 - k**2) into sqrt(x - k)*sqrt(x + k) over (k, oo)
    combined = as_expr(powsimp(g, force=True).replace(
        lambda node: isinstance(node, Pow) and node.has(X),
        lambda node: pow(as_expr(node.args[0]).expand(), as_expr(node.args[1]))))
    for candidate in (powsimp(g), g.expand(), trigsimp(g), combined):
        if candidate not in forms:
            forms.append(candidate)
    return forms


def lookup(f: ExprLike, x: Symbol, a: ExprLike, b: ExprLike,
           assumptions: Assumptions = None) -> Optional[tuple[TableEntry, dict[Wild, Expr], Boolean]]:
    """The first entry of the table matching ``Integral(f, (x, a, b))``
    whose condition is not refuted by the assumptions, with the values
    of its parameters and the part of the condition left undecided;
    ``None`` when no entry matches.

    Examples
    ========

    >>> from sympy_extras.core import oo, symbols
    >>> from sympy_extras.functions import sin
    >>> from sympy_extras.integrals.tables import lookup
    >>> x, a = symbols('x a')
    >>> entry, match, condition = lookup(sin(a*x)**2/x**2, x, 0, oo)
    >>> entry.reference, condition
    ('GR 3.821.9', a > 0)
    >>> lookup(sin(x)**2/x**3, x, 0, oo) is None
    True
    """
    g = _replaced(to_expr(f), {x: X})
    lower, upper = to_expr(a), to_expr(b)
    forms = _forms(g)
    for entry in TABLE:
        if entry.upper != upper:
            continue
        range_match: dict[Wild, Expr] = {}
        if entry.lower != lower:
            if not entry.lower.has(Wild) or lower.has(x):
                continue
            found = lower.match(entry.lower)
            if found is None:
                continue
            range_match = {key: as_expr(value) for key, value in found.items() if isinstance(key, Wild)}
        for candidate in forms:
            matched = candidate.match(entry.pattern)
            if matched is None:
                continue
            if any(key in matched and as_expr(matched[key]) != value for key, value in range_match.items()):
                continue
            match: dict[Basic, Basic] = dict(matched)
            match.update(_rule(range_match))
            values: dict[Wild, Expr] = {}
            for key, value in match.items():
                if not isinstance(key, Wild):
                    continue
                value_ = as_expr(value)
                if value_.has(X):
                    break
                values[key] = value_
            else:
                try:
                    condition = decide(to_boolean(entry.condition._xreplace_evaluated(_rule(values))), assumptions)
                except TypeError:
                    # a parameter matched by a non-real number (exp(-x) is
                    # exp(-I*c*x) for c = -I): the entry does not apply
                    continue
                if condition is None:
                    # refuted: another entry may hold (the other case of a
                    # case distinction)
                    continue
                return entry, values, condition
    return None


def table_integral(f: ExprLike, x: Symbol, a: ExprLike, b: ExprLike,
                   assumptions: Assumptions = None) -> Optional[ConditionalValue]:
    """``Integral(f, (x, a, b))`` from the table, with the condition on
    the parameters the assumptions do not settle; ``None`` when no entry
    matches.

    Examples
    ========

    >>> from sympy_extras.core import pi, symbols
    >>> from sympy_extras.functions import cos, log
    >>> from sympy_extras.integrals.tables import table_integral
    >>> x, a = symbols('x a')
    >>> table_integral(log(1 - 2*a*cos(x) + a**2), x, 0, pi, a > 1)
    ConditionalValue(2*pi*log(a))
    >>> table_integral(log(1 - 2*a*cos(x) + a**2), x, 0, pi, a < 1)
    ConditionalValue(0, a**2 < 1)
    """
    found = lookup(f, x, a, b, assumptions)
    if found is None:
        return None
    entry, values, condition = found
    return ConditionalValue(_replaced(entry.value, _rule(values)), condition)
