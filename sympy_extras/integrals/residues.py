"""Definite integrals by the residue theorem.

The residue theorem, `\\oint_\\gamma f(z)\\, dz = 2\\pi i \\sum \\operatorname{Res} f`
over the poles inside a closed contour `\\gamma` [Ahlfors]_, chapter 4.5,
evaluates the classical families of definite integrals of rational
functions; Mathematica's ``Integrate`` uses it for the same families
[Wolfram]_. Four of them are implemented here, each with the conditions
under which the contour integral equals the real integral:

1. **Rational functions over the real line**, `\\int_{-\\infty}^\\infty R(x)\\, dx`
   with `R = P/Q`, `\\deg Q \\ge \\deg P + 2` and no real poles: the
   contour is the real segment closed by a large semicircle in the upper
   half plane, whose contribution vanishes, so the integral is `2\\pi i`
   times the sum of the residues of `R` in the upper half plane
   ([Ahlfors]_, 4.5.3, example 1).

2. **Fourier integrals** `\\int_{-\\infty}^\\infty R(x) e^{ikx}\\, dx` with
   `\\deg Q \\ge \\deg P + 1` and `k > 0`: Jordan's lemma makes the
   semicircle vanish again, the value is `2\\pi i` times the residues of
   `R(z) e^{ikz}` in the upper half plane, and `k < 0` uses the lower one
   with the opposite sign. The integrals with `\\cos kx` and `\\sin kx` are
   the half sum and half difference of the two, so they stay exact for
   parametric `R`. The same integrals over `(0, \\infty)` are computed when
   the integrand is even.

3. **Powers of** `x` **times rational functions over** `(0, \\infty)`,
   `\\int_0^\\infty x^\\alpha R(x)\\, dx` with `\\alpha` not an integer, the
   integral converging at both ends and `R` without poles on the positive
   real axis: the keyhole contour around the branch cut of `z^\\alpha`
   along the positive axis gives

   .. math::

       \\int_0^\\infty x^\\alpha R(x)\\, dx =
       \\frac{2\\pi i}{1 - e^{2\\pi i \\alpha}} \\sum_{z_k \\ne 0}
       \\operatorname{Res}_{z = z_k} z^\\alpha R(z),
       \\qquad 0 < \\arg z < 2\\pi,

   ([Ahlfors]_, 4.5.3, example 3; [Marsden]_, section 4.3). For an
   integer `\\alpha` the integrand is rational and the same contour with
   `R(z) \\log z` gives `\\int_0^\\infty R(x)\\, dx = -\\sum \\operatorname{Res} R(z) \\log z`
   with the branch `0 < \\arg z < 2\\pi`. A factor `\\log^n x` is the `n`-th
   derivative of the power formula with respect to `\\alpha`.

4. **Rational functions of** `\\sin x` **and** `\\cos x` **over a period**:
   with `z = e^{ix}`, `\\sin x = (z - 1/z)/2i`, `\\cos x = (z + 1/z)/2` and
   `dx = dz/iz`, the integral over `(a, a + 2\\pi)` is the integral over
   the unit circle of a rational function of `z`, that is `2\\pi i` times
   the residues at the poles inside the circle ([Ahlfors]_, 4.5.3,
   example 2); over `(a, a + 2\\pi k)` it is `k` times that.

5. **Rational functions of** `\\sin x` **and** `\\cos x` **with a parameter
   over a part of a period** (:func:`partial_period_integral`): not a
   residue computation, but the companion of the fourth family, with
   `t = \\tan(x/2)`, partial fractions and the real forms of the
   antiderivative of `(\\alpha t + \\beta)/(p t^2 + q t + r)` chosen by the
   sign of the discriminant between the values of the parameter where a
   zero of the denominator enters the range.

6. **Rational functions with complex coefficients over a finite range**
   (:func:`finite_rational_integral`): not a contour either, but the
   same poles and principal parts. With the partial fractions
   `\\sum_r \\sum_j c_{r,j}/(x - r)^j` the integral over `(a, b)` is a sum of
   `c_{r,1} \\log((b - r)/(a - r))` and of powers; `x - r` keeps the sign
   of its imaginary part along the real path when `r` is not real, so
   the principal logarithm is continuous there and the difference of
   the two logarithms is the logarithm of the quotient.

7. **Products of oscillatory factors** (:func:`oscillatory_integral`):
   `R(x)` times a product of `e^{ikx + c}`, `\\sin(kx + c)`, `\\cos(kx + c)`
   and their powers is `R(x) \\sum_k c_k e^{ikx}`; each term is closed in
   its own half plane by Jordan's lemma (the constant term needs
   `\\deg Q \\ge \\deg P + 2`). Real poles of `R` at which the whole
   integrand is regular are passed above, so that every term is an
   integral along a path clear of its poles: they count for the negative
   frequencies only. Frequencies of undecided sign give cases.

8. **Poles which change half plane with the parameters**
   (:func:`crossing_poles_integral`): with the trigonometric and
   hyperbolic functions of the parameters written through `e^{iv}`, the
   denominator splits over `\\mathbb{Q}(i)`, the imaginary part of each
   pole is a positive factor times a real kernel, and each case of the
   signs of the kernels has its own residues in the upper half plane.

9. **Fourier integrals whose poles change half plane**
   (:func:`crossing_oscillatory_integral`, gaps round, task IC): 7. and 8.
   combined, ``x*sin(a*x)/(x**2 - b**2)`` over `(0, \\infty)` for complex
   `b` off the real line and real `a`; the isolated values of the
   parameters (a frequency which makes the integrand vanish, two poles
   which meet) get cases of their own.

The logarithmic family of 3. with an integer power uses the keyhole with
`L(z)^{n + 1}` rather than the derivative of the power formula: the two
edges give `-\\sum_{j \\le n} \\binom{n+1}{j} (2\\pi i)^{n+1-j} I_j = 2\\pi i
\\sum \\operatorname{Res} R L^{n+1}`, a triangular system for the integrals
`I_j` with `\\log^j x`; and when `x \\to 1/x` maps the integrand to minus
itself (`R(1/x)/x^2 = \\pm R(x)`) the integral is `0` wherever it converges.

The poles are the roots of the denominators (the native
:func:`~sympy_extras.polys.polyroots.roots`, the irrational constants of
the coefficients held by placeholders, since the typed polynomials have
no domain ``EX``), and their position -- in the upper half plane, inside
the unit circle, off the positive real axis -- is decided exactly for
numbers and by :func:`sympy_extras.assumptions.ask.ask` under the
assumptions for parameters; a pole whose position cannot be decided
makes the function give up, except that, with the numerical checks of
the settings on, the position may be read at a sample of the parameters
satisfying the assumptions and the value is then verified numerically
(by mpmath's rules of :mod:`.recognize`, or the validated quadrature of
:mod:`.validated`). In the integrals over a period a place read at a
sample is kept only where no pole can cross the circle: with one
parameter between the real roots of the crossing polynomials, with
several on a convex set of the parameters where these polynomials are
proved without a zero and the poles are continuous functions (the cases
of the signs of their linear factors otherwise). The residues at simple poles are `P(z_k)/Q'(z_k)`,
at multiple poles the derivative formula, the pole divided out of `Q`
by synthetic division; the branch of the logarithm is kept as a symbol
`L` with the derivation `d/dz + (1/z) d/dL` so that the derivatives are
branch-independent.

The module works on the expressions of the typed core
(:mod:`sympy_extras.core`) and imports no SymPy. The complex roots of a
numerical denominator whose roots in radicals are unwieldy are the native
:class:`~sympy_extras.polys.complexrootof.ComplexRootOf` (SymPy's
``CRootOf``, in SymPy's order); a value placed by sampling which no native
quadrature settles is verified by the quadratures of
:func:`~sympy_extras.integrals.definite.verify_numerically`. :mod:`.residues_sympy` is the
face of the module on SymPy objects.

Examples
========

>>> from sympy_extras.core import symbols, Symbol, oo, pi, sqrt
>>> from sympy_extras.functions import cos
>>> from sympy_extras.integrals.residues import residue_integral
>>> x = symbols('x')
>>> a, b = symbols('a b', positive=True)
>>> residue_integral(1/(x**4 + 1), x, -oo, oo)
ConditionalValue(sqrt(2)*pi/2)
>>> residue_integral(cos(b*x)/(x**2 + a**2), x, -oo, oo)
ConditionalValue(pi*exp(-a*b)/a)
>>> residue_integral(1/(2 + cos(x)), x, 0, 2*pi)
ConditionalValue(2*sqrt(3)*pi/3)
>>> residue_integral(sqrt(x)/(x**2 + 1), x, 0, oo)
ConditionalValue(sqrt(2)*pi/2)

References
==========

.. [Ahlfors] L. V. Ahlfors, *Complex analysis*, 3rd edition, McGraw-Hill,
   1979, chapter 4.5 (The calculus of residues).
.. [Marsden] J. E. Marsden, M. J. Hoffman, *Basic complex analysis*, 3rd
   edition, W. H. Freeman, 1999, section 4.3 (Evaluation of definite
   integrals).
.. [Wolfram] Wolfram Research, *Some notes on internal implementation*,
   https://reference.wolfram.com/language/tutorial/SomeNotesOnInternalImplementation.html
"""
from __future__ import annotations

import itertools
import math
import random
from fractions import Fraction
from typing import Callable, Final, Iterable, Optional, Sequence

import mpmath

from sympy_extras.core._precision import working_digits, working_precision

from sympy_extras._numeric import reliable_complex, reliable_value
from sympy_extras._timeout import Deadline, TimeLimitExceeded, attempt, time_limit
from sympy_extras.assumptions.ask import Assumptions, ask
from sympy_extras.assumptions.facts import Facts, element
from sympy_extras.assumptions.sat import find_instance, satisfiable
from sympy_extras.core.add import Add, add
from sympy_extras.core.basic import Basic
from sympy_extras.core.evalf import numeric_value
from sympy_extras.core.expr import Expr, ExprLike, to_expr
from sympy_extras.core.function import Application, count_ops, expand, expand_trig
from sympy_extras.core.limits import Limit, limit
from sympy_extras.core.logic import And, Boolean, BooleanFalse, BooleanTrue, and_, or_, to_boolean, true
from sympy_extras.core.mul import Mul, mul
from sympy_extras.core.numbers import (ComplexInfinity, Float, I, Infinity, Integer, NaN, NegativeInfinity, Rational,
                                       oo, pi)
from sympy_extras.core.power import Pow, pow, sqrt
from sympy_extras.core.relational import Eq, Ge, Gt, Le, Lt, Ne, Relational, eq, ge, gt, le, lt, ne
from sympy_extras.core.singleton import S
from sympy_extras.core.symbol import Dummy, Symbol
from sympy_extras.functions.combinatorial.factorials import binomial, factorial
from sympy_extras.functions.elementary.complexes import Arg, Atan2, Im, Re, abs_, arg, im, re
from sympy_extras.functions.elementary.complexes import sign as sign_function
from sympy_extras.functions.elementary.exponential import Exp, Log, exp, log
from sympy_extras.functions.elementary.hyperbolic import Cosh, Sinh
from sympy_extras.functions.elementary.piecewise import piecewise
from sympy_extras.functions.elementary.integers import ceiling, floor
from sympy_extras.functions.elementary.trigonometric import Cos, Cot, Csc, Sec, Sin, Tan, acos, atan, cos, sin, tan
from sympy_extras.polys.complexrootof import ComplexRootOf, all_roots
from sympy_extras.polys.domains.algebraicfield import AlgebraicField
from sympy_extras.polys.partfrac import apart
from sympy_extras.polys.polyerrors import BasePolynomialError
from sympy_extras.polys.polyroots import roots
from sympy_extras.polys.polytools import Poly, cancel, discriminant, factor, factor_list, gcd, resultant, sqf_list
from sympy_extras.polys.rationaltools import together
from sympy_extras.sets.sets import Reals
from sympy_extras.settings import settings
from sympy_extras.simplify.radsimp import radsimp
from sympy_extras.simplify.simplify import simplify
from sympy_extras.simplify.trigsimp import trigsimp
from .conditions import ConditionalValue, plain_symbols, sample_values, with_symbol_facts

__all__ = ['residue_integral', 'rational_function', 'poles', 'real_line_integral',
           'fourier_integral', 'keyhole_integral', 'period_integral', 'partial_period_integral',
           'finite_rational_integral', 'oscillatory_integral', 'crossing_poles_integral',
           'crossing_oscillatory_integral']

#: the trigonometric functions (SymPy's ``TrigonometricFunction``)
_TRIGONOMETRIC: Final[tuple[type, ...]] = (Sin, Cos, Tan, Cot, Sec, Csc)

_COUNTER = itertools.count()


def _fresh(name: str, real: bool = False) -> Dummy:
    """A dummy with a name of its own: the typed polynomials map their
    symbols by name, so a dummy ``z`` beside a parameter ``z`` would be
    taken for it."""
    if real:
        return Dummy('%s_%d' % (name, next(_COUNTER)), real=True)
    return Dummy('%s_%d' % (name, next(_COUNTER)))


def _expr(b: Basic) -> Expr:
    if not isinstance(b, Expr):
        raise TypeError("expected an expression, got %s" % (b,))
    return b


def _replace(e: Expr, rule: dict[Basic, Basic]) -> Expr:
    """``e`` with the replacements made and the rebuilt nodes evaluated
    (the core's ``xreplace`` does not evaluate)."""
    if not rule:
        return e
    return _expr(e._xreplace_evaluated(rule))


def _replace_boolean(b: Boolean, rule: dict[Basic, Basic]) -> Boolean:
    if not rule:
        return b
    return to_boolean(b._xreplace_evaluated(rule))


def _budget() -> Optional[float]:
    return settings.timeout


def _is_bad(e: Expr) -> bool:
    """Whether ``e`` contains ``nan`` or ``zoo``."""
    return e.has(NaN, ComplexInfinity)


# ---------------------------------------------------------------------------
# Polynomials with irrational constants in their coefficients

class _Placeholders:
    """The irrational constants of expressions (``sqrt(3)``, ``pi``,
    ``exp(a)``) replaced by dummies, so that the typed polynomials, which
    have no domain ``EX``, take them as parameters (SymPy's ``cancel``
    takes them as generators too); :meth:`restore` puts them back, the
    rebuilt nodes evaluated. Every subexpression free of the variable
    which is not a polynomial in symbols (``sqrt(a)``) is a placeholder,
    and ``I`` too when ``gaussian`` is false (the typed ``Poly`` has no
    domain ``QQ_I``)."""

    def __init__(self, variable: Symbol, gaussian: bool = False) -> None:
        self.variable: Final[Symbol] = variable
        self.gaussian: Final[bool] = gaussian
        self.forward: Final[dict[Expr, Dummy]] = {}
        self.back: Final[dict[Basic, Basic]] = {}

    def hide(self, e: Expr) -> Expr:
        if isinstance(e, (Rational, Symbol)):
            return e
        if self.gaussian and e == I:
            return e
        if isinstance(e, Add):
            return add(*[self.hide(_expr(a)) for a in e.args])
        if isinstance(e, Mul):
            return mul(*[self.hide(_expr(a)) for a in e.args])
        if isinstance(e, Pow) and isinstance(e.exp, Integer):
            return pow(self.hide(e.base), e.exp)
        if e.has(self.variable):
            return e
        if isinstance(e, Pow) and isinstance(e.exp, Rational) and e.exp.p != 1:
            # a**(p/q) is (a**(1/q))**p, as SymPy's generators are
            return pow(self._placeholder(pow(e.base, Rational(1, e.exp.q))), Integer(e.exp.p))
        if isinstance(e, Exp):
            # exp(k*t) is exp(t)**k for an integer k, as SymPy's generators
            # are: the discriminant of u**2 + (exp(a) + exp(-a))*u + 1 is
            # then the square (exp(a)**2 - 1)**2/exp(a)**2
            coefficient, rest = e.args[0].as_coeff_Mul()
            if isinstance(coefficient, Integer) and coefficient.p not in (0, 1):
                return pow(self._placeholder(exp(rest)), coefficient)
        return self._placeholder(e)

    def _placeholder(self, e: Expr) -> Expr:
        found = self.forward.get(e)
        if found is None:
            found = _fresh('c')
            self.forward[e] = found
            self.back[found] = e
        return found

    def restore(self, e: Expr) -> Expr:
        return _replace(e, self.back)


def _coefficients(e: Expr, s: Symbol) -> Optional[dict[int, Expr]]:
    """The coefficients of the polynomial ``e`` in ``s`` by degree, read
    from its expansion (``None`` when ``e`` is not a polynomial in
    ``s``); the zero coefficients are left out."""
    collected: dict[int, list[Expr]] = {}
    for term in Add.make_args(expand(e)):
        if term == 0:
            continue
        coefficient, power = term.as_independent(s, as_Add=False)
        if power == 1:
            degree = 0
        elif power == s:
            degree = 1
        elif isinstance(power, Pow) and power.base == s and isinstance(power.exp, Integer) and power.exp.p > 0:
            degree = power.exp.p
        else:
            return None
        collected.setdefault(degree, []).append(coefficient)
    result: dict[int, Expr] = {}
    for degree, parts in collected.items():
        total = add(*parts)
        if total != 0:
            result[degree] = total
    return result


class _Polynomial:
    """A polynomial in ``x`` with coefficients free of ``x`` (any
    expressions: radicals, ``I``, parameters), dense, the highest degree
    first and no leading zero; the zero polynomial has no coefficients
    and the degree ``-1`` (SymPy's ``Poly`` over ``EX``, which the typed
    polynomials do not have)."""

    __slots__ = ('coefficients', 'x')

    def __init__(self, coefficients: Sequence[Expr], x: Symbol) -> None:
        stripped = list(coefficients)
        while stripped and stripped[0] == 0:
            stripped.pop(0)
        self.coefficients: Final[tuple[Expr, ...]] = tuple(stripped)
        self.x: Final[Symbol] = x

    @staticmethod
    def from_expr(e: Expr, x: Symbol) -> Optional[_Polynomial]:
        """The polynomial of an expression polynomial in ``x``, ``None``
        otherwise."""
        found = _coefficients(e, x)
        if found is None or any(c.has(x) for c in found.values()):
            return None
        top = max(found, default=-1)
        return _Polynomial([found.get(d, S.Zero) for d in range(top, -1, -1)], x)

    def __repr__(self) -> str:
        return "_Polynomial(%s, %s)" % (self.as_expr(), self.x)

    def degree(self) -> int:
        return len(self.coefficients) - 1

    @property
    def is_zero(self) -> bool:
        return not self.coefficients

    def all_coeffs(self) -> list[Expr]:
        return list(self.coefficients)

    def coeffs(self) -> list[Expr]:
        """The nonzero coefficients."""
        return [c for c in self.coefficients if c != 0]

    def as_expr(self) -> Expr:
        n = self.degree()
        return add(*[mul(c, pow(self.x, Integer(n - i))) for i, c in enumerate(self.coefficients)])

    def diff(self) -> _Polynomial:
        n = self.degree()
        return _Polynomial([mul(Integer(n - i), c) for i, c in enumerate(self.coefficients[:-1])], self.x)

    def eval(self, value: Expr) -> Expr:
        """The value at ``value`` (Horner's scheme)."""
        total: Expr = S.Zero
        for c in self.coefficients:
            total = add(mul(total, value), c)
        return total

    def times_power(self, k: int) -> _Polynomial:
        """The polynomial multiplied by ``x**k``."""
        return _Polynomial(list(self.coefficients) + [S.Zero] * k, self.x)

    def quotient_by_root(self, point: Expr, m: int) -> _Polynomial:
        """The quotient by ``(x - point)**m`` by synthetic division, for a
        root ``point`` of multiplicity at least ``m``: the remainders,
        zero, are dropped (SymPy's division over ``EX``)."""
        current = list(self.coefficients)
        for _ in range(m):
            quotient: list[Expr] = []
            carry: Expr = S.Zero
            for c in current[:-1]:
                carry = expand(add(c, mul(point, carry)))
                quotient.append(carry)
            current = quotient
        return _Polynomial(current, self.x)

    def to_poly(self) -> Optional[tuple[Poly, _Placeholders]]:
        """The typed ``Poly`` of the polynomial, the constants held by
        placeholders; ``None`` when it does not take it."""
        hidden = _Placeholders(self.x)
        e = hidden.hide(self.as_expr())
        if any(isinstance(p, Pow) and p.exp.is_negative for p in e.atoms(Pow)):
            # the negative powers of the placeholders (exp(-a)) cleared: a
            # constant factor, which leaves the roots alone
            e = cancel(e).as_numer_denom()[0]
        try:
            return (Poly(e, self.x), hidden)
        except (BasePolynomialError, NotImplementedError, ValueError, TypeError):
            return None


class _Fraction:
    """A rational function ``numerator/denominator`` of ``x``, as
    polynomials with coefficients free of ``x``."""

    __slots__ = ('numerator', 'denominator', 'x')

    def __init__(self, numerator: _Polynomial, denominator: _Polynomial, x: Symbol) -> None:
        self.numerator: Final[_Polynomial] = numerator
        self.denominator: Final[_Polynomial] = denominator
        self.x: Final[Symbol] = x

    def __repr__(self) -> str:
        return "_Fraction(%s, %s)" % (self.as_expr(), self.x)

    def as_expr(self) -> Expr:
        return mul(self.numerator.as_expr(), pow(self.denominator.as_expr(), Integer(-1)))

    @property
    def excess(self) -> int:
        """``deg Q - deg P``."""
        return self.denominator.degree() - self.numerator.degree()


def rational_function(f: ExprLike, x: Symbol) -> Optional[_Fraction]:
    """``f`` as a quotient of polynomials in ``x`` with coefficients free of
    ``x`` and the common factors cancelled, or ``None``.

    >>> from sympy_extras.core import symbols, sqrt
    >>> from sympy_extras.integrals.residues import rational_function
    >>> x, a = symbols('x a')
    >>> rational_function((x + 1)/((x + 1)*(x**2 + sqrt(2)*a)), x)
    _Fraction(1/(sqrt(2)*a + x**2), x)
    """
    e = to_expr(f)
    if not e.has(x):
        return None
    if e.is_rational_function(x) is not True:
        return None
    hidden = _Placeholders(x, gaussian=True)
    h = hidden.hide(e)
    reduced = attempt(lambda: cancel(h), _budget(), native=True)
    if reduced is None:
        return None
    numerator, denominator = reduced.as_numer_denom()
    p = _Polynomial.from_expr(numerator, x)
    q = _Polynomial.from_expr(denominator, x)
    if p is None or q is None:
        return None
    p = _Polynomial([hidden.restore(c) for c in p.coefficients], x)
    q = _Polynomial([hidden.restore(c) for c in q.coefficients], x)
    if any(c.has(x) for c in p.coefficients + q.coefficients):
        return None
    if q.is_zero:
        return None
    return _Fraction(p, q, x)


class _Pole:
    """A pole with its multiplicity; ``numeric`` for a root of a numerical
    polynomial found as a ``CRootOf`` (whose position is read from its
    value)."""

    __slots__ = ('point', 'multiplicity', 'numeric')

    def __init__(self, point: Expr, multiplicity: int, numeric: bool = False) -> None:
        self.point: Final[Expr] = point
        self.multiplicity: Final[int] = multiplicity
        self.numeric: Final[bool] = numeric

    def __repr__(self) -> str:
        return "_Pole(%s, %s)" % (self.point, self.multiplicity)


def _gaussian_factors(q: _Polynomial) -> list[tuple[_Polynomial, int]]:
    """``q`` split into its factors over ``ZZ_I`` (the native ``factor``)
    when ``I`` is among its coefficients: a placeholder for ``I`` would
    hide the square ``(z**2 + 6*I*z - 1)**2`` of the denominator of
    ``1/(3 + sin(x))**2`` in ``z = exp(I*x)`` (SymPy's polynomials over
    ``QQ_I`` see it); ``q`` itself otherwise."""
    if not any(c.has(I) for c in q.coefficients):
        return [(q, 1)]
    factored = attempt(lambda: factor(q.as_expr()), _budget(), native=True)
    if factored is None:
        return [(q, 1)]
    result: list[tuple[_Polynomial, int]] = []
    for part in Mul.make_args(factored):
        base, multiplicity = part, 1
        if isinstance(part, Pow) and isinstance(part.exp, Integer) and part.exp.p > 0:
            base, multiplicity = part.base, part.exp.p
        if not base.has(q.x):
            continue
        p = _Polynomial.from_expr(base, q.x)
        if p is None:
            return [(q, 1)]
        result.append((p, multiplicity))
    if sum(p.degree() * m for p, m in result) != q.degree():
        return [(q, 1)]
    return result


def _roots_in_radicals(q: _Polynomial) -> Optional[dict[Expr, int]]:
    """The roots of ``q`` with their multiplicities by the native ``roots``
    (the constants held by placeholders, put back afterwards, equal roots
    merged; the factors over ``ZZ_I`` first when ``I`` is a coefficient);
    ``None`` when the native polynomials do not take ``q``."""
    result: dict[Expr, int] = {}
    for part, multiplicity in _gaussian_factors(q):
        converted = part.to_poly()
        if converted is None:
            return None
        poly, hidden = converted
        try:
            found = roots(poly)
        except (BasePolynomialError, NotImplementedError, ValueError, TypeError):
            return None
        if not isinstance(found, dict):
            return None
        for r, m in found.items():
            point = hidden.restore(r)
            result[point] = result.get(point, 0) + m * multiplicity
    return result


def poles(q: _Polynomial) -> Optional[list[_Pole]]:
    """The roots of ``q`` with multiplicities, or ``None`` when they cannot
    all be found (``roots`` for parametric coefficients, the native
    ``CRootOf`` for numerical ones whose radicals are unwieldy).

    >>> from sympy_extras.core import symbols
    >>> from sympy_extras.integrals.residues import rational_function, poles
    >>> x = symbols('x')
    >>> fraction = rational_function(1/((x**2 + 1)**2*(x - 3)), x)
    >>> sorted((str(p.point), p.multiplicity) for p in poles(fraction.denominator))
    [('-I', 2), ('3', 1), ('I', 2)]
    """
    if q.degree() <= 0:
        return []
    parametric = any(c.free_symbols for c in q.coeffs())
    found = attempt(lambda: _roots_in_radicals(q), _budget(), native=True)
    if found is not None and sum(found.values()) == q.degree() \
            and (parametric or not any(_unwieldy(r) for r in found)):
        return [_Pole(r, m) for r, m in found.items()]
    if parametric:
        return None
    if not all(isinstance(c, Rational) for c in q.coefficients):
        return _algebraic_poles(q)
    try:
        _, factors = Poly(q.as_expr(), q.x).factor_list()
    except (BasePolynomialError, NotImplementedError, ValueError, TypeError):
        return None
    result: list[_Pole] = []
    for g, e in factors:
        if g.degree() <= 0:
            continue
        if g.degree() <= 2:
            low = _roots_in_radicals(_Polynomial(g.all_coeffs(), q.x))
            if low is None:
                return None
            result.extend(_Pole(r, m * e) for r, m in low.items())
            continue
        found_roots = _complex_roots(g, q.x)
        if found_roots is None:
            return None
        result.extend(_Pole(r, e, True) for r in found_roots)
    if sum(p.multiplicity for p in result) != q.degree():
        return None
    return result


def _algebraic_poles(q: _Polynomial) -> Optional[list[_Pole]]:
    """The roots of ``q`` whose coefficients are polynomials with
    rational coefficients in ``I`` and in roots ``b**(p/k)`` of positive
    rational numbers, as ``CRootOf`` of the irreducible factors of its norm over
    the rationals (the resultants with ``y**k - b**p`` for each root
    ``y``, a multiple of ``q``), each kept where ``q`` vanishes at it
    (at 60 digits, a value below ``1e-40`` of the size of the terms; one
    between that and ``1e-20`` decides nothing), with the multiplicity
    the number of the derivatives of ``q`` which vanish there by the same
    test, at most the exponent of the factor in the norm (a root of
    ``q`` of multiplicity ``m`` is a root of the norm of multiplicity at
    least ``m``); ``None`` when the multiplicities of the roots kept do not
    add up to the degree of ``q``, or the norm is too large (the bugs:
    ``x/(x**4 + sqrt(2)*x + 3)`` over ``(-oo, oo)``, whose roots in
    radicals are unwieldy, stayed unevaluated; so did
    ``1/((x**2 + sqrt(2)*x + 3)**2*(x**4 + sqrt(2)*x + 3))``, whose
    double roots were refused)."""
    x = q.x
    roots_: list[Pow] = []
    for c in q.coefficients:
        for node in c.atoms(Pow):
            if not isinstance(node, Pow) or not isinstance(node.exp, Rational) or node.exp.q == 1:
                continue
            if not isinstance(node.base, Rational) or node.base.p <= 0:
                return None
            if node not in roots_:
                roots_.append(node)
    # the imaginary unit as a root of y**2 + 1 (the roots of x**3 + x + I
    # in radicals are nested cube roots of complex numbers)
    imaginary = any(c.has(I) for c in q.coefficients)
    if not roots_ and not imaginary:
        return None
    ys = [_fresh('y') for _ in roots_]
    rule: dict[Basic, Basic] = {node: y for node, y in zip(roots_, ys)}
    minimal: list[Expr] = []
    for node, y in zip(roots_, ys):
        exponent = node.exp
        assert isinstance(exponent, Rational)
        minimal.append(y**exponent.q - node.base**exponent.p)
    if imaginary:
        unit = _fresh('y')
        rule[I] = unit
        ys.append(unit)
        minimal.append(unit**2 + 1)
    norm = _replace(q.as_expr(), rule)
    if norm.free_symbols - set(ys) - {x}:
        return None
    try:
        for y, relation in zip(ys, minimal):
            norm = resultant(norm, relation, y, x, *[v for v in ys if v != y])
        if norm.free_symbols - {x}:
            return None
        polynomial = Poly(norm, x)
        if polynomial.degree() < 1 or polynomial.degree() > _MAX_NORM_DEGREE:
            return None
        _, factors = polynomial.factor_list()
    except (BasePolynomialError, NotImplementedError, ValueError, TypeError, ZeroDivisionError):
        return None
    derivatives = [q]
    while derivatives[-1].degree() > 0:
        derivatives.append(derivatives[-1].diff())
    result: list[_Pole] = []
    for g, power in factors:
        found_roots = _complex_roots(g, x) if g.degree() > 0 else []
        if found_roots is None:
            return None
        for r in found_roots:
            multiplicity = 0
            for derivative in derivatives[:power + 1]:
                vanishes = _vanishes_at(derivative, r)
                if vanishes is None:
                    return None
                if not vanishes:
                    break
                multiplicity += 1
            if multiplicity > power:
                return None
            if multiplicity:
                result.append(_Pole(r, multiplicity, True))
    if sum(pole.multiplicity for pole in result) != q.degree():
        return None
    return result


def _vanishes_at(q: _Polynomial, r: Expr) -> Optional[bool]:
    """Whether ``q`` vanishes at the algebraic number ``r``: at 60 digits,
    a value below ``1e-40`` of the size of the terms is zero, one above
    ``1e-20`` is not, one between decides nothing (``None``)."""
    with working_digits(60):
        value = numeric_value(_replace(q.as_expr(), {q.x: r}), mpmath.mp.prec)
        scale = numeric_value(add(*[abs_(c) for c in q.coefficients]) * (1 + abs_(r))**q.degree(),
                              mpmath.mp.prec)
    if value is None or scale is None:
        return None
    if abs(value) < mpmath.mpf(10)**-40 * abs(scale):
        return True
    if abs(value) < mpmath.mpf(10)**-20 * abs(scale):
        return None
    return False


#: the degree of the norm of a polynomial with algebraic coefficients
#: beyond which its roots are not looked for
_MAX_NORM_DEGREE: Final = 32


def _complex_roots(g: Poly, x: Symbol) -> Optional[list[Expr]]:
    """The roots of the irreducible ``g`` with rational coefficients as
    SymPy's ``Poly.all_roots`` gives them (the native ``CRootOf``, radicals
    for a binomial), ``None`` when they are not found within the budget."""
    return attempt(lambda: all_roots(g.as_expr(), x), _budget(), native=True)


def _unwieldy(root: Expr) -> bool:
    """Whether a root in radicals is too large to work with: the roots
    of x**4 + x**2 + x + 1 are nested cube roots of complex numbers, for
    which ``CRootOf`` is the better form."""
    return _size(root) > 60


# ---------------------------------------------------------------------------
# Deciding where a pole lies

class _Locator:
    """Answers ``query`` about a pole: exactly, or under the assumptions,
    or (with the numerical checks on) at a sample of the parameters."""

    def __init__(self, assumptions: Assumptions) -> None:
        self.assumptions: Final[Assumptions] = assumptions
        self.sampled = False
        self._sample: Optional[dict[Symbol, Expr]] = None
        self._no_sample = False
        self._slow = False

    def decide(self, query: Boolean) -> Optional[bool]:
        q = query
        if isinstance(q, BooleanTrue):
            return True
        if isinstance(q, BooleanFalse):
            return False
        if not q.free_symbols:
            # a question about numbers (the imaginary part of a root of
            # x**4 + x**2 + x + 1 in radicals, or a CRootOf): the sides
            # evaluated
            verdict = _numerically(q)
            if verdict is not None:
                return verdict
        # a question about radicals of the parameters is expensive for the
        # exact decision procedures: the sample is consulted first, and
        # the value found with it is verified numerically afterwards
        if settings.numerical_checks and _has_radicals(q):
            verdict = self._at_sample(q)
            if verdict is not None:
                return verdict
        if self._slow:
            return None
        deadline: Optional[Deadline] = None
        try:
            with time_limit(settings.timeout, native=True) as deadline:
                verdict = ask(q, self.assumptions)
        except TimeLimitExceeded as expiry:
            # an enclosing limit which expires is not this question being
            # slow: it goes on to the code which set it
            if not expiry.expired(deadline):
                raise
            self._slow = True
            return None
        if verdict is not None:
            return verdict
        if not settings.numerical_checks:
            return None
        return self._at_sample(q)

    def _at_sample(self, q: Boolean) -> Optional[bool]:
        sample = self.sample(_sorted_symbols(q.free_symbols))
        if sample is None:
            return None
        at_sample = _replace_boolean(q, {s: v for s, v in sample.items()})
        if isinstance(at_sample, BooleanTrue):
            self.sampled = True
            return True
        if isinstance(at_sample, BooleanFalse):
            self.sampled = True
            return False
        verdict = ask(at_sample)
        if verdict is not None:
            self.sampled = True
        return verdict

    def sample(self, symbols: Sequence[Symbol]) -> Optional[dict[Symbol, Expr]]:
        """A point of the parameter space satisfying the assumptions."""
        if self._no_sample:
            return None
        if self._sample is not None and all(s in self._sample for s in symbols):
            return self._sample
        facts = Facts(self.assumptions, symbols=symbols)
        wanted = _sorted_symbols(set(symbols) | facts.formula.free_symbols)
        # plain symbols, so that the flags of the symbols (positive=True)
        # are relations the SAT solver sees
        names = [s.name for s in wanted]
        distinct = len(set(names)) == len(names)
        plain: dict[Symbol, Symbol] = {s: Dummy(s.name) if distinct else _fresh(s.name) for s in wanted}
        flags: list[Boolean] = []
        for s in wanted:
            if s.is_positive:
                flags.append(gt(plain[s], 0))
            elif s.is_negative:
                flags.append(lt(plain[s], 0))
            elif s.is_nonnegative:
                flags.append(plain[s] >= 0)
            elif s.is_nonzero:
                flags.append(ne(plain[s], 0))
        formula = and_(_replace_boolean(facts.formula, {s: p for s, p in plain.items()}), *flags)
        if isinstance(formula, BooleanTrue):
            # nothing constrains the parameters: a sample says nothing
            self._no_sample = True
            return None
        witnesses = find_instance(formula, [plain[s] for s in wanted])
        if not witnesses:
            # irrational bounds (c > sqrt(3), an interval between two
            # crossings) are beyond the solver: the sampler of the checks
            # shrinks the region to rational bounds
            shrunk = sample_values(wanted, self.assumptions, random.Random(0))
            if shrunk is None:
                self._no_sample = True
                return None
            self._sample = shrunk
            return self._sample
        self._sample = {s: witnesses[0].get(plain[s], Rational(3, 2)) for s in wanted}
        return self._sample

    def imaginary_sign(self, pole: _Pole) -> Optional[int]:
        """The sign of the imaginary part of a pole: ``1``, ``-1``, ``0``
        (real) or ``None``."""
        point = pole.point
        if pole.numeric:
            if point.is_extended_real is True:
                return 0
            value = numeric_value(point, 100)
            if value is None:
                return None
            return 1 if value.imag > 0 else -1
        imaginary = im(point)
        if self.decide(gt(imaginary, 0)):
            return 1
        if self.decide(lt(imaginary, 0)):
            return -1
        real = self.decide(element(point, Reals))
        if real is True:
            return 0
        return None

    def inside_unit_circle(self, pole: _Pole) -> Optional[bool]:
        """Whether ``|point| < 1``; ``None`` on the circle or undecided."""
        point = pole.point
        if pole.numeric or not point.free_symbols:
            number = reliable_value(point, 30)
            if number is None:
                return None
            value = numeric_value(number, 120)
            if value is None:
                return None
            with working_precision(120):
                distance = abs(value) - 1
            if abs(distance) < mpmath.mpf(10)**(-20):
                return None
            return bool(distance < 0)
        modulus = abs_(point)
        inside = self.decide(lt(modulus, 1))
        if inside is not None:
            return inside if inside else (None if self.decide(gt(modulus, 1)) is not True else False)
        if self.decide(element(point, Reals)):
            square = pow(point, Integer(2))
            inside = self.decide(lt(square, 1))
            if inside is True:
                return True
            if self.decide(gt(square, 1)) is True:
                return False
        return None


def _sorted_symbols(symbols: Iterable[Basic]) -> list[Symbol]:
    """The symbols among ``symbols``, sorted by name (and by the order of
    creation of the dummies of one name)."""
    found = [s for s in symbols if isinstance(s, Symbol)]
    return sorted(found, key=lambda s: (s.name, s.dummy_index if isinstance(s, Dummy) else -1))


def _numerically(q: Boolean) -> Optional[bool]:
    """A relation between numbers decided by evaluation: ``None`` when
    the difference of the sides is not clearly of one sign (an equality
    is never confirmed this way, only refuted)."""
    if not isinstance(q, Relational):
        return None
    lhs, rhs = q.args[0], q.args[1]
    if not isinstance(lhs, Expr) or not isinstance(rhs, Expr):
        return None
    # not by a value whose branch a rounding error chooses (see
    # reliable_form): the sign of im(log(-2*sqrt(2) - 2*sqrt(z))) with z a
    # sum which is exactly zero is the sign of that error
    difference = reliable_value(add(lhs, mul(Integer(-1), rhs)), 50)
    if difference is None or not isinstance(difference, Float):
        return None
    value = numeric_value(difference, 200)
    if value is None or value.imag != 0:
        return None
    if abs(value.real) < mpmath.mpf('1e-40'):
        return None
    positive = bool(value.real > 0)
    if isinstance(q, (Gt, Ge)):
        return positive
    if isinstance(q, (Lt, Le)):
        return not positive
    if isinstance(q, Eq):
        return False
    if isinstance(q, Ne):
        return True
    return None


def _has_radicals(q: Boolean) -> bool:
    """Whether the question involves non-polynomial functions of the
    parameters (radicals, absolute values, ...)."""
    for node in q.atoms(Pow):
        if isinstance(node, Pow) and not isinstance(node.exp, Integer):
            return True
    return bool(q.atoms(Application))


# ---------------------------------------------------------------------------
# Residues

def _derivative(h: Expr, x: Symbol, branch: Optional[Symbol]) -> Expr:
    """``dh/dx``, the symbol ``branch`` standing for ``log(x)``
    (``d branch/dx = 1/x``)."""
    found = h.diff(x)
    if branch is not None and h.has(branch):
        found = add(found, mul(h.diff(branch), pow(x, Integer(-1))))
    return found


def _residue(fraction: _Fraction, pole: _Pole, factor: Expr, z: Symbol,
             branch: Optional[Symbol] = None) -> Optional[Expr]:
    """The residue of ``fraction(z) * factor(z)`` at the pole, ``factor``
    holomorphic there: ``P(z_k) factor(z_k)/Q'(z_k)`` at a simple pole,
    the derivative formula otherwise (the branch of a logarithm written
    as the symbol ``branch``, with the derivation ``d/dz + (1/z) d/dL``,
    is left in place)."""
    x = fraction.x
    point = pole.point
    g = _replace(factor, {z: x})
    if pole.multiplicity == 1:
        derivative = fraction.denominator.diff().eval(point)
        at = _replace(g, {x: point})
        return mul(fraction.numerator.eval(point), at, pow(derivative, Integer(-1)))
    m = pole.multiplicity
    quotient = fraction.denominator.quotient_by_root(point, m)
    h = mul(fraction.numerator.as_expr(), pow(quotient.as_expr(), Integer(-1)), g)
    for _ in range(m - 1):
        h = _derivative(h, x, branch)
    value = mul(_replace(h, {x: point}), pow(factorial(Integer(m - 1)), Integer(-1)))
    if _is_bad(value):
        found = attempt(lambda: limit(h, x, point), _budget(), native=True)
        if found is None or isinstance(found, Limit) or _is_bad(found) or found.has(Infinity, NegativeInfinity):
            return None
        value = mul(found, pow(factorial(Integer(m - 1)), Integer(-1)))
    return value


def _branch_log(point: Expr, imaginary_sign: int) -> Expr:
    """``log|point| + i theta`` with ``0 < theta < 2 pi`` (``theta = pi``
    for a negative real pole)."""
    if imaginary_sign == 0:
        return add(log(mul(Integer(-1), point)), mul(I, pi))
    theta = arg(point)
    if imaginary_sign < 0:
        theta = add(theta, mul(Integer(2), pi))
    return add(log(abs_(point)), mul(I, theta))


def _tidy(value: Expr, assumptions: Assumptions) -> Expr:
    """The value simplified, with the imaginary parts which cancel for
    real parameters removed; each simplification under an eighth of the
    time limit (``simplify`` on the roots of x**4 + x**2 + x + 1 took the
    whole budget of the definite driver)."""
    result = value
    budget = None if settings.timeout is None else settings.timeout / 8
    parameters = _sorted_symbols(result.free_symbols)
    reals: dict[Basic, Basic] = {s: _fresh(s.name, real=True) for s in parameters
                                 if s.is_extended_real or ask(element(s, Reals), assumptions)}
    if reals and result.has(I):
        back: dict[Basic, Basic] = {d: s for s, d in reals.items()}
        replaced = _replace(result, reals)
        expanded = attempt(lambda: expand(replaced, complex=True), budget, native=True)
        if expanded is not None and not expanded.has(I):
            result = _replace(expanded, back)
    current = result
    simpler = attempt(lambda: simplify(cancel(current)), budget, native=True)
    if simpler is not None and _size(simpler) <= _size(result):
        result = simpler
    if result.has(I):
        # the half-integer powers of a base negative under the assumptions
        # written through the positive one (2*I*pi/sqrt(r**2 - 1) is
        # 2*pi/sqrt(1 - r**2) for -1 < r < 1)
        rule: dict[Basic, Basic] = {}
        for node in result.atoms(Pow):
            if isinstance(node, Pow) and isinstance(node.exp, Rational) and node.exp.q == 2 \
                    and node.base.free_symbols and ask(lt(node.base, 0), assumptions) is True:
                rule[node] = mul(pow(I, Integer(node.exp.p)), pow(mul(Integer(-1), node.base), node.exp))
        if rule:
            rewritten = _replace(result, rule)
            current = rewritten
            simpler = attempt(lambda: simplify(current), budget, native=True)
            result = simpler if simpler is not None and _size(simpler) <= _size(rewritten) else rewritten
    if any(isinstance(node, Pow) and isinstance(node.exp, Rational) and not isinstance(node.exp, Integer)
           and node.base.free_symbols for node in result.atoms(Pow)):
        # radicals of the parameters in a denominator rationalised first:
        # the residues of sin(x)**2/(a + cos(x)) summed to a quotient of
        # polynomials in sqrt(a**2 - 1) which simplify alone keeps, and
        # which is 2*pi*(a - sqrt(a**2 - 1))
        current = result
        rationalised = attempt(lambda: simplify(radsimp(current)), budget, native=True)
        if rationalised is not None and _size(rationalised) < _size(result):
            result = rationalised
    if result.has(I) and not reals and not parameters:
        current = result
        simpler = attempt(lambda: simplify(expand(current, complex=True)), budget, native=True)
        if simpler is not None and not simpler.has(I):
            result = simpler
    return result


def _size(e: Expr) -> int:
    counted = count_ops(e, visual=False)
    return counted.p if isinstance(counted, Integer) else 0


# ---------------------------------------------------------------------------
# 1. and 2.: the real line

def _sum_residues(fraction: _Fraction, factor: Expr, z: Symbol, locator: _Locator,
                  upper: bool) -> Optional[Expr]:
    """The sum of the residues of ``fraction * factor`` in the upper (or
    lower) half plane; ``None`` with a real pole or an undecided one."""
    found = poles(fraction.denominator)
    if found is None:
        return None
    total: Expr = S.Zero
    for pole in found:
        s = locator.imaginary_sign(pole)
        if s is None or s == 0:
            return None
        if (s > 0) == upper:
            value = _residue(fraction, pole, factor, z)
            if value is None:
                return None
            total = add(total, value)
    return total


def real_line_integral(f: ExprLike, x: Symbol, assumptions: Assumptions = None) -> Optional[ConditionalValue]:
    """``Integral(R(x), (x, -oo, oo))`` for a rational function with
    ``deg Q >= deg P + 2`` and no real poles.

    Examples
    ========

    >>> from sympy_extras.core import symbols
    >>> from sympy_extras.integrals.residues import real_line_integral
    >>> x = symbols('x')
    >>> real_line_integral(1/(x**2 + 1)**2, x)
    ConditionalValue(pi/2)
    """
    e = to_expr(f)
    fraction = rational_function(e, x)
    if fraction is None or fraction.excess < 2:
        return None
    locator = _Locator(assumptions)
    z = _fresh('z')
    total = _sum_residues(fraction, S.One, z, locator, True)
    if total is None:
        return None
    return _checked(ConditionalValue(_tidy(mul(Integer(2), pi, I, total), assumptions)),
                    e, x, S.NegativeInfinity, oo, assumptions, locator, fraction.denominator)


def _fourier_factor(f: Expr, x: Symbol) -> Optional[tuple[Expr, Expr, str]]:
    """``(R, k, kind)`` when ``f == R(x) * g(k x)`` with ``g`` one of
    ``exp(I*.)``, ``cos``, ``sin`` (``kind`` ``'exp'``, ``'cos'``,
    ``'sin'``) and ``R`` rational."""
    rest: list[Expr] = []
    found: Optional[tuple[Expr, str]] = None
    for e in Mul.make_args(f):
        kind: Optional[str] = None
        if isinstance(e, Exp):
            kind = 'exp'
        elif isinstance(e, Cos):
            kind = 'cos'
        elif isinstance(e, Sin):
            kind = 'sin'
        if kind is None or found is not None or not e.has(x):
            rest.append(e)
            continue
        inner = _expr(e.args[0])
        coefficient, variable = inner.as_independent(x, as_Add=False)
        if variable != x:
            return None
        k = coefficient
        if kind == 'exp':
            k = mul(k, pow(I, Integer(-1)))
            if k.is_extended_real is not True and not (k.is_number and im(k) == 0 and k != 0):
                return None
        found = (k, kind)
    if found is None:
        return None
    return (mul(*rest), found[0], found[1])


def _real_parameters(e: Expr, assumptions: Assumptions) -> Optional[dict[Basic, Basic]]:
    """Real dummies for the parameters of ``e``, or ``None`` when one is
    not known to be real."""
    reals: dict[Basic, Basic] = {}
    for s in _sorted_symbols(e.free_symbols):
        if s.is_extended_real or ask(element(s, Reals), assumptions):
            reals[s] = _fresh(s.name, real=True)
        else:
            return None
    return reals


def _part(e: Expr, real: bool, assumptions: Assumptions) -> Optional[Expr]:
    """The real (or imaginary) part of ``e`` for real parameters, when it
    comes out free of ``re``, ``im`` and ``I``."""
    reals = _real_parameters(e, assumptions)
    if reals is None:
        return None
    back: dict[Basic, Basic] = {d: s for s, d in reals.items()}
    replaced = _replace(e, reals)
    found = attempt(lambda: expand(re(replaced) if real else im(replaced), complex=True), _budget(), native=True)
    if found is None or found.has(Re, Im, I):
        return None
    return _replace(found, back)


def _real_fraction(fraction: _Fraction, assumptions: Assumptions) -> bool:
    """Whether the coefficients of the numerator and the denominator of
    ``fraction`` are real for the real values of the parameters."""
    for c in fraction.numerator.coefficients + fraction.denominator.coefficients:
        if c.is_extended_real is True:
            continue
        imaginary = _part(c, False, assumptions)
        if imaginary is None or imaginary != 0:
            return False
    return True


def fourier_integral(f: ExprLike, x: Symbol, assumptions: Assumptions = None,
                     half: bool = False) -> Optional[ConditionalValue]:
    """``Integral(R(x)*exp(I*k*x), (x, -oo, oo))``, and with ``cos(k*x)`` or
    ``sin(k*x)``, for a rational ``R`` with ``deg Q >= deg P + 1`` and no
    real poles, by Jordan's lemma; with ``half=True`` the integral over
    ``(0, oo)`` of an even integrand.

    Examples
    ========

    >>> from sympy_extras.core import symbols
    >>> from sympy_extras.functions import cos, sin
    >>> from sympy_extras.integrals.residues import fourier_integral
    >>> x, k = symbols('x k')
    >>> fourier_integral(cos(2*x)/(x**2 + 1), x)
    ConditionalValue(pi*exp(-2))
    >>> fourier_integral(x*sin(k*x)/(x**2 + 4), x)
    ConditionalValue(pi*exp(-2*k), k > 0)
    """
    e = to_expr(f)
    found = _fourier_factor(e, x)
    if found is None:
        return None
    r, k, kind = found
    fraction = rational_function(r, x)
    if fraction is None or fraction.excess < 1:
        return None
    if half:
        mirrored = _replace(e, {x: mul(Integer(-1), x)})
        even = attempt(lambda: cancel(add(e, mul(Integer(-1), mirrored))), _budget(), native=True)
        if even is None or even != 0:
            return None
    locator = _Locator(assumptions)
    z = _fresh('z')
    condition: Boolean = S.true
    sign_k = 0
    if k.is_positive:
        sign_k = 1
    elif k.is_negative:
        sign_k = -1
    else:
        verdict = ask(gt(k, 0), assumptions)
        if verdict is True:
            sign_k = 1
        elif verdict is False and ask(lt(k, 0), assumptions) is True:
            sign_k = -1
        elif verdict is None:
            condition = gt(k, 0)
            sign_k = 1
        else:
            return None
    kappa = k if sign_k > 0 else mul(Integer(-1), k)
    # E(kappa) = 2 pi i sum_upper Res R e^{i kappa z}, E(-kappa) = -2 pi i sum_lower Res R e^{-i kappa z}
    upper = _sum_residues(fraction, exp(mul(I, kappa, z)), z, locator, True)
    if upper is None:
        return None
    plus = mul(Integer(2), pi, I, upper)
    value: Optional[Expr] = None
    if kind == 'exp':
        if sign_k > 0:
            value = plus
        else:
            lower = _sum_residues(fraction, exp(mul(Integer(-1), I, kappa, z)), z, locator, False)
            if lower is None:
                return None
            value = mul(Integer(-2), pi, I, lower)
    else:
        # the real and imaginary parts of E(kappa) when the coefficients are
        # real (the bug: the integral of (1 + I*x**2)*cos(3*x)/((x**2 + 3)*(x**2
        # + 4)) over the real line was its real part)
        value = _part(plus, kind == 'cos', assumptions) if _real_fraction(fraction, assumptions) else None
        if value is None:
            lower = _sum_residues(fraction, exp(mul(Integer(-1), I, kappa, z)), z, locator, False)
            if lower is None:
                return None
            minus = mul(Integer(-2), pi, I, lower)
            if kind == 'cos':
                value = mul(add(plus, minus), S.Half)
            else:
                value = mul(add(plus, mul(Integer(-1), minus)), pow(mul(Integer(2), I), Integer(-1)))
        if kind == 'sin' and sign_k < 0:
            value = mul(Integer(-1), value)
    if half:
        value = mul(value, S.Half)
    return _checked(ConditionalValue(_tidy(value, assumptions), condition), e, x,
                    S.Zero if half else S.NegativeInfinity, oo, assumptions, locator, fraction.denominator)


# ---------------------------------------------------------------------------
# 3.: the keyhole contour

def _power_and_logs(f: Expr, x: Symbol) -> Optional[tuple[Expr, int, Expr]]:
    """``(alpha, n, R)`` when ``f == x**alpha * log(x)**n * R(x)``."""
    alpha: Expr = S.Zero
    n = 0
    rest: list[Expr] = []
    for e in Mul.make_args(f):
        if e == x:
            alpha = add(alpha, S.One)
        elif isinstance(e, Pow) and e.base == x and not e.exp.has(x):
            alpha = add(alpha, e.exp)
        elif isinstance(e, Log) and e.args[0] == x:
            n += 1
        elif isinstance(e, Pow) and isinstance(e.base, Log) and e.base.args[0] == x \
                and isinstance(e.exp, Integer) and e.exp.p > 0:
            n += e.exp.p
        else:
            rest.append(e)
    return (alpha, n, mul(*rest))


def _place_off_axis(pole: _Pole, locator: _Locator) -> Optional[int]:
    """The sign of the imaginary part of a pole which is neither 0 nor on
    the positive real axis, ``None`` otherwise or when undecided."""
    if pole.point == 0:
        return None
    s = locator.imaginary_sign(pole)
    if s is None:
        return None
    if s == 0 and locator.decide(gt(re(pole.point), 0)) is not False:
        return None
    return s


def _keyhole_sum(fraction: _Fraction, alpha: Expr, locator: _Locator, z: Symbol) -> Optional[Expr]:
    """``sum Res z^alpha R(z)`` over the poles off the positive real axis,
    with ``z^alpha = exp(alpha L(z))``, ``0 < arg z < 2 pi``."""
    found = poles(fraction.denominator)
    if found is None:
        return None
    branch = _fresh('L')
    total: Expr = S.Zero
    for pole in found:
        s = _place_off_axis(pole, locator)
        if s is None:
            return None
        value = _residue(fraction, pole, exp(mul(alpha, branch)), z, branch)
        if value is None:
            return None
        total = add(total, _replace(value, {branch: _branch_log(pole.point, s)}))
    return total


def _log_sum(fraction: _Fraction, locator: _Locator, z: Symbol) -> Optional[Expr]:
    """``-sum Res R(z) L(z)`` over the poles, ``0 < arg z < 2 pi``."""
    found = poles(fraction.denominator)
    if found is None:
        return None
    branch = _fresh('L')
    total: Expr = S.Zero
    for pole in found:
        s = _place_off_axis(pole, locator)
        if s is None:
            return None
        value = _residue(fraction, pole, branch, z, branch)
        if value is None:
            return None
        total = add(total, _replace(value, {branch: _branch_log(pole.point, s)}))
    return mul(Integer(-1), total)


def _absorb_zero(fraction: _Fraction, alpha: Expr) -> tuple[_Fraction, Expr]:
    """The factor ``x**m`` of the numerator or the denominator moved into
    the power."""
    x = fraction.x
    p, q = fraction.numerator, fraction.denominator
    while p.degree() > 0 and p.coefficients[-1] == 0:
        p = _Polynomial(p.coefficients[:-1], x)
        alpha = add(alpha, S.One)
    while q.degree() > 0 and q.coefficients[-1] == 0:
        q = _Polynomial(q.coefficients[:-1], x)
        alpha = add(alpha, Integer(-1))
    return _Fraction(p, q, x), alpha


def keyhole_integral(f: ExprLike, x: Symbol, assumptions: Assumptions = None) -> Optional[ConditionalValue]:
    """``Integral(x**alpha * log(x)**n * R(x), (x, 0, oo))`` for a rational
    ``R`` without poles on the positive real axis, by the keyhole contour
    (a plain rational function, ``alpha`` an integer, by the logarithm).

    Examples
    ========

    >>> from sympy_extras.core import symbols
    >>> from sympy_extras.functions import log
    >>> from sympy_extras.integrals.residues import keyhole_integral
    >>> x, a = symbols('x a')
    >>> keyhole_integral(x**a/(x + 1), x)
    ConditionalValue(-pi/sin(pi*a), (a > -1) & (a < 0))
    >>> keyhole_integral(1/(x**3 + 1), x)
    ConditionalValue(2*sqrt(3)*pi/9)
    >>> keyhole_integral(log(x)/(x**2 + 1), x)
    ConditionalValue(0)
    """
    e = to_expr(f)
    found = _power_and_logs(e, x)
    if found is None:
        return None
    alpha, n, r = found
    fraction = rational_function(r, x)
    if fraction is None:
        return None
    fraction, alpha = _absorb_zero(fraction, alpha)
    locator = _Locator(assumptions)
    z = _fresh('z')
    lower_bound = gt(alpha, -1)
    upper_bound = lt(alpha, fraction.excess - 1)
    condition = and_(lower_bound, upper_bound)
    if isinstance(condition, BooleanFalse):
        return None
    if isinstance(alpha, Integer) and alpha.p >= 0:
        # an integer power: the substitution x -> 1/x, then the keyhole
        # with log(z)**(n + 1) (integration round 32, task CR1)
        folded = _Fraction(fraction.numerator.times_power(alpha.p), fraction.denominator, x)
        found_logs = _integer_power_logs(folded, n, locator, z, e, x, assumptions)
        if found_logs is not None:
            return found_logs
    if n > 0:
        return _keyhole_with_logs(fraction, alpha, n, locator, z, condition, e, x, assumptions)
    if alpha.is_integer:
        if not isinstance(alpha, Integer):
            return None
        p, q = fraction.numerator, fraction.denominator
        shift = alpha.p
        if shift >= 0:
            p = p.times_power(shift)
        else:
            q = q.times_power(-shift)
        folded = _Fraction(p, q, x)
        if folded.excess < 2 or shift < 0:
            return None
        total = _log_sum(folded, locator, z)
        if total is None:
            return None
        return _checked(ConditionalValue(_tidy(total, assumptions)), e, x, S.Zero, oo, assumptions, locator,
                        folded.denominator, True)
    total = _keyhole_sum(fraction, alpha, locator, z)
    if total is None:
        return None
    value = mul(Integer(2), pi, I, total, pow(add(S.One, mul(Integer(-1), exp(mul(Integer(2), pi, I, alpha)))),
                                              Integer(-1)))
    return _checked(ConditionalValue(_tidy(value, assumptions), condition), e, x, S.Zero, oo,
                    assumptions, locator, fraction.denominator, True)


def _inversion_parity(fraction: _Fraction) -> Optional[int]:
    """``e`` with ``R(1/x)/x**2 == e*R(x)``, ``1`` or ``-1``; ``None`` when
    there is none."""
    x = fraction.x
    r = fraction.as_expr()
    inverted = mul(_replace(r, {x: pow(x, Integer(-1))}), pow(x, Integer(-2)))
    for parity in (1, -1):
        difference = attempt(lambda: cancel(add(inverted, mul(Integer(-parity), r))), _budget(), native=True)
        if difference is not None and difference == 0:
            return parity
    return None


def _crossing_excluded(q: _Polynomial, half_line: bool, assumptions: Assumptions) -> bool:
    """Whether the assumptions describe a convex (hence connected) region of
    real parameters in which ``q`` has no root on the real line (on
    ``[0, oo)`` with ``half_line``): the poles then never reach the path,
    and a place read at one sample holds on the whole region."""
    if any(c.has(I) for c in q.coefficients) or not _convex_region(assumptions):
        return False
    if half_line:
        return _no_root_on_half_line(q, assumptions)
    if any(not (s.is_extended_real or ask(element(s, Reals), assumptions))
           for c in q.coefficients for s in c.free_symbols):
        return False
    t = _fresh('t', real=True)
    verdict = attempt(lambda: satisfiable(eq(_replace(q.as_expr(), {q.x: t}), 0), assumptions), _budget(),
                      native=True)
    return verdict is False


def _no_root_on_half_line(q: _Polynomial, assumptions: Assumptions) -> bool:
    """Whether ``q`` has no root in ``[0, oo)`` for any real value of the
    parameters allowed by the assumptions (all of them real): the formula
    ``q(t) = 0 & t >= 0`` refuted by :func:`~sympy_extras.assumptions.sat.satisfiable`
    (a cylindrical decomposition for polynomial coefficients)."""
    if any(not (s.is_extended_real or ask(element(s, Reals), assumptions))
           for c in q.coefficients for s in c.free_symbols):
        return False
    t = _fresh('t', real=True)
    formula = and_(eq(_replace(q.as_expr(), {q.x: t}), 0), t >= 0)
    verdict = attempt(lambda: satisfiable(formula, assumptions), _budget(), native=True)
    return verdict is False


def _log_keyhole(fraction: _Fraction, n: int, locator: _Locator, z: Symbol) -> Optional[Expr]:
    """``Integral(F(x)*log(x)**n, (x, 0, oo))`` for a rational ``F`` regular
    at ``0`` with ``deg Q >= deg P + 2`` and no pole on the positive real
    axis, by the keyhole contour with ``L(z)**(n + 1)``, ``L`` the
    logarithm with ``0 < arg z < 2 pi``: the two edges of the cut give
    ``-sum_{j <= n} C(n + 1, j) (2 pi i)**(n + 1 - j) I_j = 2 pi i S_{n + 1}``
    with ``S_m`` the sum of the residues of ``F L**m`` and ``I_j`` the
    integral with ``log(x)**j``, a triangular system solved from
    ``I_0 = -S_1`` ([Ahlfors]_, 4.5.3, example 3, with a power of the
    logarithm in place of ``z**alpha``); no limit in the exponent is
    taken, unlike :func:`_keyhole_with_logs`."""
    found = poles(fraction.denominator)
    if found is None:
        return None
    placed: list[tuple[_Pole, Expr]] = []
    for pole in found:
        parts: Optional[tuple[Expr, Expr]] = None
        s: Optional[int] = None
        if pole.point.free_symbols:
            # the side of the axis proved from the imaginary part, never
            # read at a sample: a sample of the parameters can miss the
            # values where a pole reaches the positive axis and the integral
            # diverges (log(x)/(x**2 - b*x + 1) under -2 < b < 3 got a value
            # for every b, checked at two samples below 2)
            parts = _cartesian(pole.point, locator)
            s = None if parts is None else _proved_sign(parts[1], locator)
            if s is None or s == 0:
                return None
        else:
            s = _place_off_axis(pole, locator)
        if s is None:
            return None
        placed.append((pole, _keyhole_log(pole.point, s, locator, parts)))
    branch = _fresh('L')
    sums: list[Expr] = []
    for m in range(1, n + 2):
        total: Expr = S.Zero
        for pole, logarithm in placed:
            value = _residue(fraction, pole, pow(branch, Integer(m)), z, branch)
            if value is None:
                return None
            total = add(total, _replace(value, {branch: logarithm}))
        sums.append(total)
    turn = mul(Integer(2), pi, I)
    integrals: list[Expr] = []
    for j in range(n + 1):
        accumulated = mul(Integer(-1), sums[j])
        for i in range(j):
            accumulated = add(accumulated, mul(Integer(-1), binomial(Integer(j + 1), Integer(i)),
                                               pow(turn, Integer(j - i)), integrals[i]))
        integrals.append(mul(accumulated, Rational(1, j + 1)))
    return integrals[n]


def _cartesian(point: Expr, locator: _Locator) -> Optional[tuple[Expr, Expr]]:
    """``(u, v)`` with ``point == u + I*v`` and ``u``, ``v`` proved real
    under the assumptions, the square roots of bases negative under them
    written through the positive ones first (``sqrt(b**2 - 4)`` is
    ``I*sqrt(4 - b**2)`` for ``-2 < b < 2``); ``None`` otherwise."""
    w = _fresh('w')
    coefficients = _coefficients(expand(_replace(_positive_radicands(point, locator.assumptions), {I: w})), w)
    if coefficients is None or any(c.has(I) for c in coefficients.values()):
        return None
    u: Expr = S.Zero
    v: Expr = S.Zero
    for k, c in coefficients.items():
        term = mul(Integer(-1 if k % 4 in (2, 3) else 1), c)
        if k % 2 == 0:
            u = add(u, term)
        else:
            v = add(v, term)
    for part in (u, v):
        if part.free_symbols and ask(element(part, Reals), locator.assumptions) is not True:
            return None
        if not part.free_symbols and not _real_number(part):
            return None
    return (u, v)


def _positive_radicands(e: Expr, assumptions: Assumptions) -> Expr:
    """``e`` with the half-integer powers of bases negative under the
    assumptions written through the positive ones: ``sqrt(b**2 - 4)`` is
    ``I*sqrt(4 - b**2)`` for ``-2 < b < 2``."""
    rule: dict[Basic, Basic] = {}
    for node in e.atoms(Pow):
        if isinstance(node, Pow) and isinstance(node.exp, Rational) and node.exp.q == 2 \
                and node.base.free_symbols and ask(lt(node.base, 0), assumptions) is True:
            rule[node] = mul(pow(I, Integer(node.exp.p)), pow(mul(Integer(-1), node.base), node.exp))
    return _replace(e, rule)


def _proved_sign(e: Expr, locator: _Locator) -> Optional[int]:
    """The sign of the real ``e`` proved without a sample: factor by
    factor, a square root of a base ``ask`` proves positive being
    positive (``ask`` on the root itself took seconds), ``ask`` on the
    whole otherwise."""
    if e == 0:
        return 0
    sign = 1
    for part in Mul.make_args(e):
        if part.is_number:
            if part.is_positive:
                continue
            if part.is_negative:
                sign = -sign
                continue
            return None
        if isinstance(part, Pow) and isinstance(part.exp, Rational) and part.exp.q == 2 \
                and ask(gt(part.base, 0), locator.assumptions) is True:
            continue
        if ask(gt(part, 0), locator.assumptions) is True:
            continue
        if ask(lt(part, 0), locator.assumptions) is True:
            sign = -sign
            continue
        return None
    return sign


def _without_imaginary_unit(value: Expr) -> Expr:
    """``u`` when ``value == u + I*v`` (``I`` read as a symbol with
    ``I**2 = -1``) with ``v`` expanding to zero; ``value`` otherwise. No
    assumption is needed: the identity is algebraic."""
    w = _fresh('w')
    coefficients = _coefficients(expand(_replace(value, {I: w})), w)
    if coefficients is None or any(c.has(I) for c in coefficients.values()):
        return value
    u: Expr = S.Zero
    v: Expr = S.Zero
    for k, c in coefficients.items():
        term = mul(Integer(-1 if k % 4 in (2, 3) else 1), c)
        if k % 2 == 0:
            u = add(u, term)
        else:
            v = add(v, term)
    return u if expand(v) == 0 else value


def _keyhole_log(point: Expr, imaginary_sign: int, locator: _Locator,
                 parts: Optional[tuple[Expr, Expr]]) -> Expr:
    """``log|point| + i theta`` with ``0 < theta < 2 pi`` as
    :func:`_branch_log` gives it, but for a pole ``u + I*v`` of the
    parameters with ``u`` and ``v`` proved real, as ``log(u**2 + v**2)/2``
    and ``theta = acos(u/sqrt(u**2 + v**2))`` (or ``2*pi`` minus it below
    the axis), which simplify where ``Abs`` and ``arg`` of the radicals do
    not (``|p| = 1`` and ``theta = acos(b/2)`` for the roots of
    ``x**2 - b*x + 1`` with ``-2 < b < 2``)."""
    if imaginary_sign == 0 or not point.free_symbols or parts is None or parts[1] == 0:
        return _branch_log(point, imaginary_sign)
    u, v = parts
    squared = attempt(lambda: cancel(expand(add(pow(u, Integer(2)), pow(v, Integer(2))))), _budget(), native=True)
    if squared is None:
        return _branch_log(point, imaginary_sign)
    theta = acos(mul(u, pow(squared, Rational(-1, 2))))
    if imaginary_sign < 0:
        theta = add(mul(Integer(2), pi), mul(Integer(-1), theta))
    return add(mul(log(squared), S.Half), mul(I, theta))


def _integer_power_logs(fraction: _Fraction, n: int, locator: _Locator, z: Symbol, f: Expr, x: Symbol,
                        assumptions: Assumptions) -> Optional[ConditionalValue]:
    """``Integral(F(x)*log(x)**n, (x, 0, oo))`` for a rational ``F`` (the
    integer power of ``x`` folded in) regular at ``0`` and decaying like
    ``x**-2``: ``0`` when ``x -> 1/x`` maps the integrand to minus itself
    (``F(1/x)/x**2 = e*F(x)`` with ``e*(-1)**n = -1``: ``log(x)/(x**2 - b*x
    + 1)`` for ``-2 < b < 2``) and ``F`` is proved to have no pole on
    ``[0, oo)``; the keyhole with ``log(z)**(n + 1)`` (:func:`_log_keyhole`)
    for ``n > 0`` otherwise."""
    if fraction.excess < 2 or fraction.denominator.is_zero or fraction.denominator.coefficients[-1] == 0:
        return None
    parity = _inversion_parity(fraction)
    if parity is not None and parity * (-1)**n == -1 and _no_root_on_half_line(fraction.denominator, assumptions):
        return ConditionalValue(S.Zero)
    if n == 0:
        return None
    total = _log_keyhole(fraction, n, locator, z)
    if total is None or _is_bad(total):
        return None
    # the imaginary unit of the logarithms cancels algebraically: the
    # expansion of the real part with acos(b/2) and the radicals as real
    # symbols took most of the time limit in _tidy
    total = _without_imaginary_unit(_positive_radicands(total, assumptions))
    return _checked(ConditionalValue(_tidy(total, assumptions)), f, x, S.Zero, oo, assumptions, locator,
                    fraction.denominator, True)


def _keyhole_with_logs(fraction: _Fraction, alpha: Expr, n: int, locator: _Locator, z: Symbol,
                       condition: Boolean, f: Expr, x: Symbol, assumptions: Assumptions) -> Optional[ConditionalValue]:
    """The power formula with a symbolic exponent, differentiated ``n``
    times; the limit at an integer exponent."""
    a = _fresh('alpha', real=True)
    total = _keyhole_sum(fraction, a, locator, z)
    if total is None:
        return None
    value = mul(Integer(2), pi, I, total, pow(add(S.One, mul(Integer(-1), exp(mul(Integer(2), pi, I, a)))),
                                              Integer(-1)))
    for _ in range(n):
        value = value.diff(a)
    if alpha.is_integer:
        current = value
        at = attempt(lambda: limit(current, a, alpha), _budget(), native=True)
        if at is None or isinstance(at, Limit) or at.has(Infinity, NegativeInfinity):
            return None
        value = at
    else:
        value = _replace(value, {a: alpha})
    return _checked(ConditionalValue(_tidy(value, assumptions), condition), f, x, S.Zero, oo,
                    assumptions, locator, fraction.denominator, True)


# ---------------------------------------------------------------------------
# 4.: a period

def _periods(a: Expr, b: Expr) -> Optional[int]:
    """``k`` when ``b - a == 2*pi*k`` for a positive integer ``k``."""
    k = mul(add(b, mul(Integer(-1), a)), pow(mul(Integer(2), pi), Integer(-1)))
    if isinstance(k, Integer) and k.p > 0:
        return k.p
    return None


def period_integral(f: ExprLike, x: Symbol, a: ExprLike, b: ExprLike,
                    assumptions: Assumptions = None) -> Optional[ConditionalValue]:
    """``Integral(f, (x, a, b))`` over ``k`` periods, ``b - a = 2*pi*k``,
    for a rational function of ``sin(x)`` and ``cos(x)`` (also of
    multiple angles), through ``z = exp(I*x)`` and the residues inside
    the unit circle. A pole whose place against the unit circle depends
    on the sign of a real parameter which the assumptions leave open
    splits the computation into the cases of that sign (``b > 0``, ``b <
    0`` and ``b = 0``), joined when they agree; the value then holds for
    the real values of the parameter.

    Examples
    ========

    >>> from sympy_extras.core import symbols, Symbol, pi
    >>> from sympy_extras.functions import cos, abs_
    >>> from sympy_extras.integrals.residues import period_integral
    >>> x, b, c = symbols('x b c')
    >>> a = Symbol('a', positive=True)
    >>> period_integral(1/(1 - 2*a*cos(x) + a**2), x, 0, 2*pi, a < 1)
    ConditionalValue(2*pi/(1 - a**2))
    >>> period_integral(1/(c + b*cos(x)), x, 0, 2*pi, [c > abs_(b), b > -1, b < 1])
    ConditionalValue(2*pi/sqrt(-b**2 + c**2))
    """
    e, lower, upper = to_expr(f), to_expr(a), to_expr(b)
    k = _periods(lower, upper)
    if k is None or not e.has(*_TRIGONOMETRIC):
        return None
    return _period_cases(e, x, lower, upper, k, assumptions, _SPLITS)


def _period_cases(e: Expr, x: Symbol, lower: Expr, upper: Expr, k: int, assumptions: Assumptions,
                  splits: int) -> Optional[ConditionalValue]:
    """:func:`period_integral` under the assumptions, with at most
    ``splits`` parameters split by their signs."""
    found, undecided = _period_value(e, x, lower, upper, k, assumptions)
    if found is not None or splits == 0:
        return found
    for s in undecided:
        if ask(s > 0, assumptions) is not None or ask(s < 0, assumptions) is not None:
            continue
        # the parameters in turn: under a > Abs(b) the sign of a is not
        # decided either, and its case a < 0, which never holds, fails
        split = _sign_cases(e, x, lower, upper, k, assumptions, splits, s)
        if split is not None:
            return split
    parameters = _sorted_symbols(e.free_symbols - {x})
    if len(parameters) == 1 and parameters[0] in undecided:
        return _interval_cases(e, x, lower, upper, k, assumptions, parameters[0])
    if len(parameters) >= 2 and splits == _SPLITS:
        return _guard_cases(e, x, lower, upper, k, assumptions, parameters)
    return None


#: the parameters split by their signs by :func:`period_integral`
_SPLITS: Final = 2

#: the most linear factors of the crossing polynomials whose signs are
#: enumerated by :func:`_guard_cases` (two cells each)
_MAX_GUARD_FACTORS: Final = 4


def _guard_cases(e: Expr, x: Symbol, lower: Expr, upper: Expr, k: int, assumptions: Assumptions,
                 parameters: Sequence[Symbol]) -> Optional[ConditionalValue]:
    """The integral with two or more parameters in the cases of the signs
    of the linear factors of the crossing polynomials
    (:func:`_crossing_guards`) which the assumptions leave open: under
    linear assumptions every cell of these signs is convex, and in a cell
    where every crossing polynomial is proved of one sign the poles keep
    their places (:func:`_placement_proved`), so that the value found
    there holds on the whole cell. Two cells which differ by the sign of
    one factor are joined when their values agree and are the value on
    the hyperplane between them (``1/(c + d*cos(x))`` under ``c > 1`` is
    ``2*pi/sqrt(c**2 - d**2)`` for ``c - d > 0`` and ``c + d > 0``, the
    cases ``d > 0``, ``d < 0`` and ``d = 0`` joined); otherwise the
    hyperplane is a case of its own (``d = 0`` for ``cos(x)/(c +
    d*cos(x))``, where the value of the cells is not defined). The cells without a
    value (a pole on the circle, a sign which is not proved) get no case.
    ``None`` when there is nothing to split or no cell has a value."""
    if not _convex_region(assumptions):
        return None
    guards = _crossing_guards(e, x, parameters)
    if guards is None:
        return None
    factors: list[Expr] = []
    for alternatives in guards:
        for polynomial in alternatives:
            for base in _factors(polynomial):
                if not base.free_symbols or not _linear(base, parameters) \
                        or any(base == g or expand(add(base, g)) == 0 for g in factors):
                    continue
                if not _nonzero(base, assumptions):
                    factors.append(base)
    if not factors or len(factors) > _MAX_GUARD_FACTORS:
        return None
    cells: list[tuple[list[int], Expr]] = []
    for signs in itertools.product((1, -1), repeat=len(factors)):
        facts = _sign_facts(factors, signs)
        if not _feasible(facts, assumptions):
            continue
        found, _ = _period_value(e, x, lower, upper, k, _with_facts(assumptions, facts))
        if found is not None and isinstance(found.condition, BooleanTrue):
            cells.append((list(signs), found.value))
    if not cells:
        return None
    # the hyperplanes between two cells with values: one case with them
    # when the three values agree, a case of its own otherwise
    planes: list[tuple[Expr, Boolean]] = []
    tried: set[tuple[int, tuple[int, ...]]] = set()
    joined = True
    while joined:
        joined = False
        for i, j in itertools.combinations(range(len(cells)), 2):
            differing = [n for n in range(len(factors)) if cells[i][0][n] != cells[j][0][n]]
            if len(differing) != 1 or cells[i][0][differing[0]] == 0 or cells[j][0][differing[0]] == 0:
                continue
            n = differing[0]
            common = list(cells[i][0])
            common[n] = 0
            if (n, tuple(common)) in tried:
                continue
            tried.add((n, tuple(common)))
            plane = _plane_value(e, x, lower, upper, k, assumptions, parameters, factors, common, n)
            if plane is None:
                continue
            value, rule, there = plane
            facts = _sign_facts(factors, common)
            at_plane = _replace(cells[i][1], rule)
            if _same(cells[i][1], cells[j][1], _with_facts(assumptions, facts)) and not _is_bad(at_plane) \
                    and _same(at_plane, value, there):
                cells[i] = (common, cells[i][1])
                del cells[j]
                joined = True
                break
            on_plane: Boolean = Eq(factors[n], 0)
            planes.append((value, and_(on_plane, *_independent(facts, _with_facts(assumptions, [on_plane])))))
    cases: list[tuple[Expr, Boolean]] = []
    for signs_, value in cells:
        facts = _independent(_sign_facts(factors, signs_), assumptions)
        # a parameter which no remaining fact makes real is said to be
        for s in parameters:
            if not (s.is_extended_real or ask(element(s, Reals), _with_facts(assumptions, facts))):
                facts.append(element(s, Reals))
        cases.append((value, and_(*facts)))
    grouped: list[tuple[Expr, Boolean]] = []
    for value, condition in cases + planes:
        for n, (other_value, other_condition) in enumerate(grouped):
            if other_value == value:
                # one case for the cells with one value
                grouped[n] = (value, or_(other_condition, condition))
                break
        else:
            grouped.append((value, condition))
    if len(grouped) == 1:
        return ConditionalValue(grouped[0][0], grouped[0][1])
    return ConditionalValue(piecewise(*grouped), or_(*[c for _, c in grouped]))


def _independent(facts: Sequence[Boolean], assumptions: Assumptions) -> list[Boolean]:
    """The facts without those which the others imply under the
    assumptions."""
    kept = list(facts)
    for fact in facts:
        others = [other for other in kept if other is not fact]
        if ask(fact, _with_facts(assumptions, others)) is True:
            kept = others
    return kept


def _sign_facts(factors: Sequence[Expr], signs: Sequence[int]) -> list[Boolean]:
    """``g > 0`` or ``g < 0`` for the factors with the sign ``1`` or ``-1``
    (``0``: no statement)."""
    return [gt(g, 0) if sign > 0 else lt(g, 0) for g, sign in zip(factors, signs) if sign != 0]


def _plane_value(e: Expr, x: Symbol, lower: Expr, upper: Expr, k: int, assumptions: Assumptions,
                 parameters: Sequence[Symbol], factors: Sequence[Expr], common: Sequence[int],
                 n: int) -> Optional[tuple[Expr, dict[Basic, Basic], list[Boolean]]]:
    """The integral on the hyperplane ``factors[n] = 0`` under the signs
    ``common`` of the other factors: its value, the rule which puts a
    point on the hyperplane (a parameter solved for) and the assumptions
    there; ``None`` when no value is found."""
    g = expand(factors[n])
    for s in parameters:
        coefficient = g.coeff(s)
        if coefficient == 0:
            continue
        rule: dict[Basic, Basic] = {s: mul(Integer(-1), add(g, mul(Integer(-1), coefficient, s)),
                                           pow(coefficient, Integer(-1)))}
        on_plane = _replace(e, rule)
        there = [_replace_boolean(item, rule) for item in _with_facts(assumptions, _sign_facts(factors, common))]
        if _is_bad(on_plane) or ask(and_(*there)) is False:
            return None
        if not on_plane.has(x):
            return mul(on_plane, add(upper, mul(Integer(-1), lower))), rule, there
        found, _ = _period_value(on_plane, x, lower, upper, k, there)
        if found is None or not isinstance(found.condition, BooleanTrue):
            return None
        return found.value, rule, there
    return None


def _factors(polynomial: Expr) -> list[Expr]:
    """The irreducible factors of a polynomial in the parameters (itself
    when it cannot be factored)."""
    try:
        return [base for base, _ in factor_list(polynomial)[1]]
    except (BasePolynomialError, NotImplementedError, ValueError, TypeError):
        return [polynomial]


def _linear(e: Expr, symbols: Sequence[Symbol]) -> bool:
    """Whether ``e`` is a polynomial of degree at most one in the symbols
    with real numbers as coefficients."""
    if not symbols:
        return False
    for term in Add.make_args(expand(e)):
        constant, rest = term.as_independent(*symbols, as_Add=False)
        if constant.free_symbols or constant.is_extended_real is not True:
            return False
        if rest != 1 and not isinstance(rest, Symbol):
            return False
    return True


def _convex_region(assumptions: Assumptions) -> bool:
    """Whether the assumptions are a conjunction of linear equations and
    inequalities between real numbers (and statements that a symbol is
    real): the set where they hold is then convex, hence connected."""
    pending = _with_facts(assumptions, [])
    while pending:
        item = pending.pop()
        if isinstance(item, BooleanTrue):
            continue
        if isinstance(item, And):
            pending.extend(to_boolean(part) for part in item.args)
            continue
        symbols = _sorted_symbols(item.free_symbols)
        if len(symbols) == 1 and item == element(symbols[0], Reals):
            continue
        if not isinstance(item, (Gt, Ge, Lt, Le, Eq)):
            return False
        lhs, rhs = item.args[0], item.args[1]
        if not isinstance(lhs, Expr) or not isinstance(rhs, Expr) \
                or not _linear(add(lhs, mul(Integer(-1), rhs)), symbols):
            return False
    return True


def _real_parameter(s: Symbol, assumptions: Assumptions) -> bool:
    """Whether the parameter ranges over the reals, or over a half-line,
    as far as its own flags go (not over the integers, nor the reals
    without 0), and is real under the assumptions."""
    if s.is_integer is True or s.is_rational is True or s.is_irrational is True:
        return False
    if s.is_nonzero is True and not (s.is_positive is True or s.is_negative is True):
        return False
    return s.is_extended_real is True or ask(element(s, Reals), assumptions) is True


def _nonzero(polynomial: Expr, assumptions: Assumptions) -> bool:
    """Whether every factor of the real polynomial in the parameters is
    proved positive, negative or without a real zero under the
    assumptions."""
    stated = set(_with_facts(assumptions, []))
    for base in _factors(polynomial):
        if not base.free_symbols:
            if base.is_zero is not False:
                return False
            continue
        opposite = expand(mul(Integer(-1), base))
        if any(fact in stated for fact in (gt(base, 0), lt(base, 0), gt(opposite, 0), lt(opposite, 0))):
            # the sign is one of the assumptions (the cell of a case)
            continue
        if ask(gt(base, 0), assumptions) is True or ask(lt(base, 0), assumptions) is True:
            continue
        # beyond ask (c**2 - d**2 - e**2 under c > d + e, d > 0, e > 0):
        # no real zero where the assumptions hold, by the decision
        # procedure for polynomial relations
        if _feasible([Eq(base, 0)], assumptions):
            return False
    return True


def _feasible(facts: Sequence[Boolean], assumptions: Assumptions) -> bool:
    """``False`` when the facts are proved to hold nowhere under the
    assumptions (by the decision procedure for polynomial relations, the
    flags of the symbols given to it as statements)."""
    formula = and_(*facts)
    symbols = _sorted_symbols(formula.free_symbols | and_(*_with_facts(assumptions, [])).free_symbols)
    plain = plain_symbols(symbols)
    rule: dict[Basic, Basic] = {s: v for s, v in plain.items()}
    return satisfiable(_replace_boolean(formula, rule), with_symbol_facts(assumptions, symbols, plain)) is not False


def _continuous(e: Expr, assumptions: Assumptions, real: bool = False) -> bool:
    """Whether the expression in the real parameters (a pole in radicals)
    is proved a continuous function of them where the assumptions hold
    (with ``real``, a real-valued one): sums, products and integer powers
    of such functions, the bases of the negative powers proved nonzero,
    and the roots of real-valued ones, which are continuous at every real
    value of the radicand (``sqrt(r)`` is ``I*sqrt(-r)`` for ``r < 0`` and
    both tend to 0 at ``r = 0``). A root of a complex radicand jumps where
    the radicand crosses the negative real axis, and two poles exchange
    their expressions there: not continuous."""
    if not e.free_symbols:
        return not _is_bad(e) and (not real or e.is_extended_real is True)
    if isinstance(e, Symbol):
        return True
    if isinstance(e, (Add, Mul)):
        return all(isinstance(part, Expr) and _continuous(part, assumptions, real) for part in e.args)
    if isinstance(e, Pow) and isinstance(e.exp, Rational):
        if e.exp.p < 0:
            # a denominator: its real or its imaginary part never zero
            parts = _real_and_imaginary(e.base)
            if parts is None or not any(part != 0 and _nonzero(part, assumptions) for part in parts):
                return False
        if isinstance(e.exp, Integer):
            return _continuous(e.base, assumptions, real)
        if not _continuous(e.base, assumptions, True):
            return False
        return not real or ask(e.base >= 0, assumptions) is True
    return False


def _placement_proved(e: Expr, x: Symbol, found: Sequence[_Pole], parameters: Sequence[Symbol],
                      assumptions: Assumptions) -> bool:
    """Whether the places of the poles against the unit circle, read at
    one sample of the parameters, are proved for every value of the
    parameters satisfying the assumptions: the assumptions describe a
    convex set of real parameters, each pole is a continuous function of
    them there (:func:`_continuous`), and no pole meets the circle, every
    crossing polynomial (:func:`_crossing_guards`) being of one sign. A
    continuous function on a connected set which never takes a value of
    modulus 1 stays on one side of the circle."""
    if not _convex_region(assumptions) or not all(_real_parameter(s, assumptions) for s in parameters):
        return False
    guards = _crossing_guards(e, x, parameters)
    if guards is None:
        return False

    def proved() -> bool:
        return all(any(_nonzero(polynomial, assumptions) for polynomial in alternatives) for alternatives in guards) \
            and all(_continuous(pole.point, assumptions) for pole in found)
    return attempt(proved, settings.timeout, native=True) is True


def _interval_cases(e: Expr, x: Symbol, lower: Expr, upper: Expr, k: int, assumptions: Assumptions,
                    s: Symbol) -> Optional[ConditionalValue]:
    """The integral in the cases of the only parameter ``s``, taken real:
    the real line cut at the values where a pole may cross the unit circle
    (:func:`_crossings`), the value computed on each interval and at each
    cut, and the neighbouring cases with equal values joined
    (``1/(a + cos(x))`` is ``2*pi/sqrt(a**2 - 1)`` for ``a > 1`` and its
    opposite for ``a < -1``; for ``-1 <= a <= 1`` a pole lies on the circle,
    the integral diverges and no case is written). ``None`` when no case
    has a value."""
    points = _crossings(e, x, s)
    if points is None:
        return None
    # the pieces in order: (lower end, upper end, value), a point being a
    # piece whose ends are equal, None where nothing was found
    pieces: list[tuple[Expr, Expr, Optional[Expr]]] = []
    ends: list[Expr] = [S.NegativeInfinity] + points + [oo]
    for i in range(len(ends) - 1):
        lo, hi = ends[i], ends[i + 1]
        if i > 0:
            pieces.append((lo, lo, _value_at(e, x, lower, upper, k, assumptions, s, lo)))
        interval: list[Boolean] = [] if lo == S.NegativeInfinity else [gt(s, lo)]
        interval += [] if hi == oo else [lt(s, hi)]
        value: Optional[Expr] = None
        if ask(and_(*interval), assumptions) is not False:
            found, _ = _period_value(e, x, lower, upper, k, _with_facts(assumptions, interval))
            if found is not None and isinstance(found.condition, BooleanTrue):
                value = found.value
        pieces.append((lo, hi, value))
    return _joined_pieces(pieces, s, assumptions)


def _joined_pieces(pieces: Sequence[tuple[Expr, Expr, Optional[Expr]]], s: Symbol,
                   assumptions: Assumptions) -> Optional[ConditionalValue]:
    """The cases of the parameter ``s`` from the pieces of its real line
    in order, ``(lower end, upper end, value)``, a cut being a piece whose
    ends are equal and the value ``None`` where there is none: the
    neighbouring pieces with equal values are joined. A cut joins the
    interval before it when the interval's value takes the cut's value
    there, an interval joins the segment before it when their values are
    equal (or the segment is a cut whose value the interval's takes).
    ``None`` when no piece has a value."""
    joined: list[tuple[Expr, bool, Expr, bool, Expr]] = []
    adjacent = False
    for lo, hi, value in pieces:
        if value is None:
            adjacent = False
            continue
        if adjacent:
            start, start_closed, end, end_closed, current = joined[-1]
            if lo == hi:
                at_cut = _replace(current, {s: lo})
                if not _is_bad(at_cut) and _same(at_cut, value, _with_facts(assumptions, [Eq(s, lo)])):
                    joined[-1] = (start, start_closed, lo, True, current)
                    continue
            elif start == end:
                at_cut = _replace(value, {s: lo})
                if not _is_bad(at_cut) and _same(at_cut, current, _with_facts(assumptions, [Eq(s, lo)])):
                    joined[-1] = (start, True, hi, False, value)
                    continue
            elif end_closed:
                interval = [gt(s, lo)] if hi == oo else [gt(s, lo), lt(s, hi)]
                if _same(value, current, _with_facts(assumptions, interval)):
                    joined[-1] = (start, start_closed, hi, False, current)
                    continue
        joined.append((lo, lo == hi, hi, lo == hi, value))
        adjacent = True
    if not joined:
        return None
    cases: list[tuple[Expr, Boolean]] = []
    for start, start_closed, end, end_closed, value in joined:
        if start == end:
            cases.append((value, Eq(s, start)))
            continue
        bounds: list[Boolean] = []
        if start != S.NegativeInfinity:
            bounds.append(s >= start if start_closed else gt(s, start))
        if end != oo:
            bounds.append(s <= end if end_closed else lt(s, end))
        cases.append((value, and_(*bounds)))
    grouped: list[tuple[Expr, Boolean]] = []
    for value, condition in cases:
        for n, (other_value, other_condition) in enumerate(grouped):
            if other_value == value:
                # one case for the pieces with one value which are not
                # neighbours
                grouped[n] = (value, or_(other_condition, condition))
                break
        else:
            grouped.append((value, condition))
    if len(grouped) == 1:
        return ConditionalValue(grouped[0][0], grouped[0][1])
    return ConditionalValue(piecewise(*grouped), or_(*[c for _, c in grouped]))


def _value_at(e: Expr, x: Symbol, lower: Expr, upper: Expr, k: int, assumptions: Assumptions,
              s: Symbol, point: Expr) -> Optional[Expr]:
    """The integral at ``s = point``; ``None`` when it has no value found
    (a pole on the circle) or the problem is not defined there."""
    if ask(Eq(s, point), assumptions) is False:
        return None
    at_point = _replace(e, {s: point})
    if _is_bad(at_point):
        return None
    if not at_point.has(x):
        return mul(at_point, add(upper, mul(Integer(-1), lower)))
    found, _ = _period_value(at_point, x, lower, upper, k, assumptions)
    if found is None or not isinstance(found.condition, BooleanTrue):
        return None
    return found.value


def _with_facts(assumptions: Assumptions, facts: Sequence[Boolean]) -> list[Boolean]:
    """The assumptions with more facts."""
    items: list[Boolean]
    if assumptions is None:
        items = []
    elif isinstance(assumptions, (Basic, bool)):
        items = [to_boolean(assumptions)]
    else:
        items = [to_boolean(item) for item in assumptions]
    return items + list(facts)


def _sign_cases(e: Expr, x: Symbol, lower: Expr, upper: Expr, k: int, assumptions: Assumptions,
                splits: int, s: Symbol) -> Optional[ConditionalValue]:
    """The integral in the cases ``s > 0``, ``s < 0`` and ``s = 0`` of the
    real parameter ``s``, joined when they agree; ``None`` when a case
    fails. The case ``s = 0`` is left out when the problem is not defined
    there."""
    cases: list[tuple[Expr, Boolean]] = []
    for condition, sign in ((gt(s, 0), 1), (lt(s, 0), -1)):
        if ask(condition, assumptions) is False:
            continue
        value = _period_cases(e, x, lower, upper, k, _with_fact(assumptions, s, condition, sign), splits - 1)
        if value is None or not isinstance(value.condition, BooleanTrue):
            return None
        cases.append((value.value, condition))
    complete = True
    at_zero = _replace(e, {s: S.Zero})
    if ask(Eq(s, 0), assumptions) is False:
        pass
    elif not at_zero.has(x):
        if _is_bad(at_zero):
            # the problem is not defined at s = 0: no case there
            complete = False
        else:
            cases.append((mul(at_zero, add(upper, mul(Integer(-1), lower))), Eq(s, 0)))
    else:
        value = _period_cases(at_zero, x, lower, upper, k, assumptions, splits - 1)
        if value is None or not isinstance(value.condition, BooleanTrue):
            return None
        cases.append((value.value, Eq(s, 0)))
    if not cases:
        return None
    # the cases cover every real value of s (or every one where the
    # problem is defined); a parameter not known to be real gets that
    # condition
    covered: Boolean = true if complete else ne(s, 0)
    if not (s.is_extended_real or ask(element(s, Reals), assumptions)):
        covered = and_(covered, element(s, Reals))
    first = cases[0][0]
    # every case's value is the first one's, at s = 0 with s substituted
    if all(_same(value, _replace(first, {s: S.Zero}) if isinstance(c, Eq) else first,
                 _with_fact(assumptions, s, c, 1)) for value, c in cases[1:]):
        return ConditionalValue(first, covered)
    return ConditionalValue(piecewise(*cases), covered)


def _with_fact(assumptions: Assumptions, s: Symbol, fact: Boolean, sign: int) -> list[Boolean]:
    """The assumptions with the sign ``fact`` of ``s`` added, and ``Abs(s)``
    in them written ``sign*s`` (``a > Abs(b)`` is ``a > b`` in the case
    ``b > 0``, a form the decisions about the poles read)."""
    items: list[Boolean]
    if assumptions is None:
        items = []
    elif isinstance(assumptions, (Basic, bool)):
        items = [to_boolean(assumptions)]
    else:
        items = [to_boolean(item) for item in assumptions]
    rule: dict[Basic, Basic] = {abs_(s): mul(Integer(sign), s)}
    return [_replace_boolean(item, rule) for item in items] + [fact]


def _same(value: Expr, other: Expr, assumptions: Assumptions) -> bool:
    """Whether the two values are equal, by ``simplify`` with the
    parameters the assumptions make positive, negative or real taken as
    such (``2*pi/sqrt(a**2)`` is ``2*pi/a`` for ``a > 0``)."""
    rule: dict[Basic, Basic] = {}
    for p in _sorted_symbols(value.free_symbols | other.free_symbols):
        if p.is_positive or p.is_negative:
            continue
        if ask(p > 0, assumptions) is True:
            rule[p] = Dummy(p.name, positive=True)
        elif ask(p < 0, assumptions) is True:
            rule[p] = Dummy(p.name, negative=True)
        elif p.is_extended_real or ask(element(p, Reals), assumptions):
            rule[p] = Dummy(p.name, real=True)
    difference = _replace(add(value, mul(Integer(-1), other)), rule)
    budget = None if settings.timeout is None else settings.timeout / 8
    simplified = attempt(lambda: simplify(difference), budget, native=True)
    return simplified is not None and simplified == 0


def _period_fraction(e: Expr, x: Symbol, z: Symbol) -> Optional[_Fraction]:
    """The integrand over a period as a rational function of ``z = exp(I*x)``,
    ``dx = dz/(I*z)`` included; ``None`` when it is not one."""
    g = expand_trig(e.rewrite(Cos).rewrite(Sin))
    for node in g.atoms(*_TRIGONOMETRIC):
        if node.has(x) and not (isinstance(node, (Sin, Cos)) and node.args[0] == x):
            return None
    inverse = pow(z, Integer(-1))
    rule: dict[Basic, Basic] = {sin(x): mul(add(z, mul(Integer(-1), inverse)), pow(mul(Integer(2), I), Integer(-1))),
                                cos(x): mul(add(z, inverse), S.Half)}
    substituted = mul(_replace(g, rule), pow(mul(I, z), Integer(-1)))
    if substituted.has(x):
        return None
    return rational_function(substituted, z)


def _period_value(e: Expr, x: Symbol, lower: Expr, upper: Expr, k: int,
                  assumptions: Assumptions) -> tuple[Optional[ConditionalValue], list[Symbol]]:
    """The value over ``k`` periods; with ``None``, the parameters of the
    poles whose place against the unit circle was undecided."""
    z = _fresh('z')
    fraction = _period_fraction(e, x, z)
    if fraction is None:
        return None, []
    found = poles(fraction.denominator)
    if found is None:
        return None, []
    locator = _Locator(assumptions)
    total: Expr = S.Zero
    for pole in found:
        inside = locator.inside_unit_circle(pole)
        if inside is None:
            return None, _sorted_symbols(pole.point.free_symbols)
        if inside:
            value = _residue(fraction, pole, S.One, z)
            if value is None:
                return None, []
            total = add(total, value)
    parameters = _sorted_symbols(e.free_symbols - {x})
    if locator.sampled and len(parameters) == 1:
        # a place decided at a sample holds where the poles do not cross
        # the unit circle: the assumptions must keep the parameter on one
        # side of every value where one may (the bug: 1/(2 + a*cos(x))
        # under a > 0 was 2*pi/sqrt(4 - a**2), decided at a sample below
        # 2 and checked at two more, and wrong for a > 2, where a pole is
        # on the circle)
        s = parameters[0]
        crossings = _crossings(e, x, s)
        if crossings is None:
            return None, []
        for c in crossings:
            if ask(gt(s, c), assumptions) is None and ask(lt(s, c), assumptions) is None:
                return None, [s]
    proved = locator.sampled and len(parameters) > 1
    if proved and not _placement_proved(e, x, found, parameters, assumptions):
        # with two or more parameters the places read at a sample are
        # kept only when they are proved for the whole set of the
        # assumptions (the bug: 1/(c + d*cos(x)) under c > 1 was
        # 2*pi/sqrt(c**2 - d**2) for every real d, the poles placed at one
        # sample with d < c and the value checked at two more; for
        # Abs(d) >= c a pole is on the circle and the integral diverges)
        return None, list(parameters)
    value = mul(Integer(2), pi, I, Integer(k), total)
    result = ConditionalValue(_tidy(value, assumptions))
    if proved:
        # and the value must agree with a quadrature (not only not
        # disagree): a pole on the circle at the sample which a rounding
        # error placed diverges, and nothing is then checked
        return (result if _confirmed(result.value, e, x, lower, upper, assumptions) else None), []
    return _checked(result, e, x, lower, upper, assumptions, locator), []


#: the most values of a parameter at which a pole may cross the unit
#: circle for which the cases are written
_MAX_CROSSINGS: Final = 6


def _crossings(e: Expr, x: Symbol, s: Symbol) -> Optional[list[Expr]]:
    """The real values of the parameter ``s`` (the only one) at which a
    pole in ``z = exp(I*x)`` of the rational function ``e`` of ``sin(x)``
    and ``cos(x)`` may meet the unit circle, sorted; ``None`` when they are
    not found in radicals: the real roots of the crossing polynomials
    (:func:`_crossing_guards`, a superset of the crossings)."""
    guards = _crossing_guards(e, x, [s])
    if guards is None:
        return None
    points: list[tuple[float, Expr]] = []
    for alternatives in guards:
        product = alternatives[0]
        try:
            for other in alternatives[1:]:
                # the common real roots
                product = gcd(product, other, s)
            if not product.has(s):
                continue
            polynomial = Poly(product, s)
            found = roots(polynomial)
        except (BasePolynomialError, NotImplementedError, ValueError, TypeError):
            return None
        if not isinstance(found, dict) or sum(found.values()) != polynomial.degree():
            return None
        for root in found:
            if root.free_symbols or root.is_extended_real is False:
                continue
            value = numeric_value(root, 120)
            if value is None:
                return None
            if root.is_extended_real is not True and abs(value.imag) > mpmath.mpf(10)**(-30):
                continue
            if root.is_extended_real is not True and value.imag != 0:
                # a real root which evaluates with a rounding error in the
                # imaginary part, or a complex one close to the line
                return None
            if all(root != other for _, other in points):
                points.append((float(value.real), root))
    if len(points) > _MAX_CROSSINGS:
        return None
    return [root for _, root in sorted(points, key=lambda item: item[0])]


def _crossing_guards(e: Expr, x: Symbol, parameters: Sequence[Symbol]) -> Optional[list[list[Expr]]]:
    """The crossing polynomials of the rational function ``e`` of
    ``sin(x)`` and ``cos(x)``: lists of real polynomials in the real
    ``parameters`` such that a pole in ``z = exp(I*x)`` can meet the unit
    circle, or leave to infinity, only at values of the parameters where
    every polynomial of one of the lists vanishes. ``None`` when they are
    not found.

    A pole on the circle is a real zero ``x`` of the denominator, a real
    zero ``t`` of its form ``D`` in ``t = tan(x/2)`` (or ``x = pi``, a fall
    of its degree). When ``D`` has real coefficients, the real zeros of a
    square-free polynomial appear and disappear where two of them meet or
    one goes to infinity: at the zeros of the content, of the leading
    coefficients and of the discriminants of the square-free factors of
    ``D``. When it has complex ones, ``D = u + I*v``, a real zero is a
    common zero of ``u`` and ``v``, where their resultant vanishes (the
    discriminant says nothing about it: ``1/(a + 2*cos(x) + I*(sin(x) -
    1/2))`` has a pole on the circle at ``a = sqrt(3)`` only), and the
    degree falls where the two top coefficients do. To these are added the
    first and the last coefficient of the denominator in ``z``, where a
    pole goes to infinity or to 0 (the pole ``1/r`` of the Poisson kernel
    at ``r = 0``), and the imaginary parts of the complex radicands of the
    poles, where two poles may exchange their expressions."""
    g = expand_trig(e.rewrite(Cos).rewrite(Sin))
    t = _fresh('t', real=True)
    square = add(Integer(1), pow(t, Integer(2)))
    rule: dict[Basic, Basic] = {sin(x): mul(Integer(2), t, pow(square, Integer(-1))),
                                cos(x): mul(add(Integer(1), mul(Integer(-1), pow(t, Integer(2)))),
                                            pow(square, Integer(-1)))}
    substituted = _replace(g, rule)
    if substituted.has(x) or substituted.free_symbols - ({t} | set(parameters)):
        return None
    reduced = attempt(lambda: cancel(substituted), _budget(), native=True)
    if reduced is None:
        return None
    parts = _real_and_imaginary(reduced.as_numer_denom()[1])
    if parts is None:
        return None
    u, v = parts
    guards: list[list[Expr]] = []
    try:
        if u != 0 and v != 0:
            if u.has(t) and v.has(t):
                common = resultant(u, v, t)
                if common == 0:
                    return None
                guards.append([common])
            else:
                guards.append([part for part in (u, v) if not part.has(t)])
            first, second = Poly(u, t), Poly(v, t)
            top = max(first.degree(), second.degree())
            if top > 0:
                guards.append([polynomial.LC() for polynomial in (first, second) if polynomial.degree() == top])
        else:
            content, factors = sqf_list(add(u, v), t)
            guards.append([content])
            for part, _ in factors:
                polynomial = Poly(part, t)
                guards.append([polynomial.LC()])
                if polynomial.degree() >= 2:
                    guards.append([discriminant(part, t)])
    except (BasePolynomialError, NotImplementedError, ValueError, TypeError):
        return None
    fraction = _period_fraction(e, x, _fresh('z'))
    if fraction is None:
        return None
    for coefficient in (fraction.denominator.coefficients[0], fraction.denominator.coefficients[-1]):
        components = _real_and_imaginary(coefficient)
        if components is None:
            return None
        if components[0] != 0 or components[1] != 0:
            # (identically zero: a pole which stays at 0)
            guards.append(list(components))
    # and where two poles may exchange their expressions in radicals: a
    # root jumps where its radicand crosses the negative real axis, hence
    # where the imaginary part of a complex radicand vanishes (a real
    # radicand has continuous roots)
    found = poles(fraction.denominator)
    if found is None:
        return None
    for pole in found:
        for node in pole.point.atoms(Pow):
            if not isinstance(node, Pow) or isinstance(node.exp, Integer) or not node.base.free_symbols:
                continue
            components = _real_and_imaginary(node.base)
            if components is None or not components[1].free_symbols \
                    or (components[0].free_symbols | components[1].free_symbols) - set(parameters):
                # a real radicand, one which is never real, or a nested
                # one, which is not analysed (with two or more parameters
                # _continuous refuses it)
                continue
            guards.append([components[1]])
    cleaned: list[list[Expr]] = []
    for alternatives in guards:
        polynomials = [expand(polynomial) for polynomial in alternatives]
        polynomials = [polynomial for polynomial in polynomials if polynomial != 0]
        if any(polynomial.free_symbols - set(parameters) for polynomial in polynomials):
            return None
        if any(not polynomial.free_symbols for polynomial in polynomials):
            # a nonzero constant: never zero
            continue
        if not polynomials:
            # identically zero: a pole on the circle for every value
            return None
        cleaned.append(polynomials)
    return cleaned


def _real_and_imaginary(c: Expr) -> Optional[tuple[Expr, Expr]]:
    """The real and the imaginary part, for real values of the symbols, of
    a polynomial with Gaussian rational coefficients (``I`` written as a
    symbol ``w`` and reduced by ``w**2 = -1``); ``None`` when ``c`` is not
    such a polynomial."""
    w = _fresh('w')
    written = expand(_replace(c, {I: w}))
    if written.has(I):
        return None
    if not written.has(w):
        return written, S.Zero
    try:
        coefficients = Poly(written, w).all_coeffs()
    except (BasePolynomialError, NotImplementedError, ValueError, TypeError):
        return None
    real: Expr = S.Zero
    imaginary: Expr = S.Zero
    for k, coefficient in enumerate(reversed(coefficients)):
        sign = Integer(-1 if k % 4 in (2, 3) else 1)
        if k % 2 == 0:
            real = add(real, mul(sign, coefficient))
        else:
            imaginary = add(imaginary, mul(sign, coefficient))
    return expand(real), expand(imaginary)


# ---------------------------------------------------------------------------
# 5. Rational functions of sin and cos over a part of a period

#: the most quarter periods a range is cut into
_MAX_QUARTERS: Final = 4


class _HalfAngleForm:
    """The integrand of a piece of the range in ``t = tan(y/2)``, in
    partial fractions: polynomial terms ``c*t**j``, the terms
    ``c*t**j/(t**2 + 1)**m`` with ``j`` 0 or 1, and at most one fraction
    ``(alpha*t + beta)/(p*t**2 + q*t + r)`` whose denominator has the
    parameter; the ends in ``t`` (``-oo`` and ``oo`` at ``y = -pi`` and
    ``y = pi``) and their arctangents, the halves of the ends in ``y``."""

    def __init__(self, t: Symbol, lower: Expr, upper: Expr, lower_angle: Expr, upper_angle: Expr) -> None:
        self.t: Final[Symbol] = t
        self.lower: Final[Expr] = lower
        self.upper: Final[Expr] = upper
        self.lower_angle: Final[Expr] = lower_angle
        self.upper_angle: Final[Expr] = upper_angle
        self.polynomial: Final[list[tuple[Expr, int]]] = []
        self.fixed: Final[list[tuple[Expr, int, int]]] = []
        self.numerator: tuple[Expr, Expr] = (S.Zero, S.Zero)
        self.denominator: Optional[tuple[Expr, Expr, Expr]] = None

    def finite(self) -> bool:
        return self.lower != S.NegativeInfinity and self.upper != oo

    def decays(self) -> bool:
        """Whether every term has an antiderivative with a limit at
        infinity (no polynomial, no logarithm)."""
        return not self.polynomial and self.numerator[0] == 0 \
            and not any(j == 1 and m == 1 for _, j, m in self.fixed) \
            and (self.denominator is None or self.denominator[0] != 0)


def _half_tangent(angle: Expr) -> Expr:
    if angle == pi:
        return oo
    if angle == mul(Integer(-1), pi):
        return S.NegativeInfinity
    return tan(mul(angle, S.Half))


def _half_angle_form(e: Expr, y: Symbol, lower: Expr, upper: Expr) -> Optional[_HalfAngleForm]:
    """The rational function ``e`` of ``sin(y)`` and ``cos(y)`` over
    ``(lower, upper)``, a range inside ``[-pi, pi]``, as a
    :class:`_HalfAngleForm` (``dy = 2 dt/(1 + t**2)`` included); ``None``
    when its partial fractions are not of that form."""
    t = _fresh('t', real=True)
    square = add(Integer(1), pow(t, Integer(2)))
    rule: dict[Basic, Basic] = {sin(y): mul(Integer(2), t, pow(square, Integer(-1))),
                                cos(y): mul(add(Integer(1), mul(Integer(-1), pow(t, Integer(2)))),
                                            pow(square, Integer(-1)))}
    h = mul(_replace(e, rule), Integer(2), pow(square, Integer(-1)))
    if h.has(y):
        return None
    try:
        decomposed = attempt(lambda: apart(cancel(h), t), _budget(), native=True)
    except (BasePolynomialError, NotImplementedError, ValueError, TypeError):
        return None
    if decomposed is None:
        return None
    form = _HalfAngleForm(t, _half_tangent(lower), _half_tangent(upper), mul(lower, S.Half), mul(upper, S.Half))
    for term in Add.make_args(decomposed):
        numerator, denominator = term.as_numer_denom()
        constant, rest = denominator.as_independent(t, as_Add=False)
        top, bottom = _coefficients(numerator, t), _coefficients(rest, t)
        if top is None or bottom is None or not top or not bottom:
            return None
        degree = max(bottom)
        scale = pow(mul(constant, bottom[degree]), Integer(-1))
        if degree == 0:
            form.polynomial.extend((mul(c, scale), j) for j, c in top.items())
        elif degree % 2 == 0 and expand(add(rest, mul(Integer(-1), bottom[degree],
                                                     pow(square, Integer(degree // 2))))) == 0:
            if max(top) > 1:
                return None
            form.fixed.extend((mul(c, scale), j, degree // 2) for j, c in top.items())
        elif degree <= 2 and max(top) <= 1 and form.denominator is None:
            inverse = pow(constant, Integer(-1))
            form.numerator = (mul(top.get(1, S.Zero), inverse), mul(top.get(0, S.Zero), inverse))
            form.denominator = (bottom.get(2, S.Zero), bottom.get(1, S.Zero), bottom.get(0, S.Zero))
        else:
            return None
    return form


def _quarter_charts(g: Expr, x: Symbol, lower: Expr, upper: Expr) -> Optional[list[tuple[Expr, Expr, Expr]]]:
    """The range cut at the multiples of ``pi/2`` inside it and each piece
    moved onto a part of ``(0, pi/2)`` by ``x = y + j*pi/2``, which
    permutes ``sin`` and ``cos`` with signs: the integrands in ``y`` (the
    variable still ``x``) and the ends; ``None`` for more than
    :data:`_MAX_QUARTERS` pieces."""
    quarter = mul(pi, S.Half)
    first = floor(mul(lower, pow(quarter, Integer(-1))))
    last = ceiling(mul(upper, pow(quarter, Integer(-1))))
    if not isinstance(first, Integer) or not isinstance(last, Integer) or not 0 < last.p - first.p <= _MAX_QUARTERS:
        return None
    sine, cosine = sin(x), cos(x)
    turns: list[tuple[Expr, Expr]] = [(sine, cosine), (cosine, mul(Integer(-1), sine)),
                                      (mul(Integer(-1), sine), mul(Integer(-1), cosine)),
                                      (mul(Integer(-1), cosine), sine)]
    charts: list[tuple[Expr, Expr, Expr]] = []
    for j in range(first.p, last.p):
        shift = mul(Integer(j), quarter)
        lo = S.Zero if j > first.p else add(lower, mul(Integer(-1), shift))
        hi = quarter if j < last.p - 1 else add(upper, mul(Integer(-1), shift))
        rule: dict[Basic, Basic] = {sine: turns[j % 4][0], cosine: turns[j % 4][1]}
        charts.append((_replace(g, rule), lo, hi))
    return charts


def _half_angle_forms(g: Expr, x: Symbol, lower: Expr, upper: Expr) -> Optional[list[_HalfAngleForm]]:
    """The forms of the pieces of the range: one for a range inside
    ``[-pi, pi]`` whose ends in ``tan(x/2)`` are finite, or infinite with
    antiderivatives which have limits there (``1/(a + cos(x))`` over ``(0,
    pi)``); the quarter periods otherwise, whose ends in ``t`` lie in
    ``[0, 1]``."""
    if add(lower, pi).is_nonnegative is True and add(pi, mul(Integer(-1), upper)).is_nonnegative is True:
        whole = _half_angle_form(g, x, lower, upper)
        if whole is not None and (whole.finite() or whole.decays()):
            return [whole]
    charts = _quarter_charts(g, x, lower, upper)
    if charts is None:
        return None
    forms: list[_HalfAngleForm] = []
    for integrand, lo, hi in charts:
        form = _half_angle_form(integrand, x, lo, hi)
        if form is None:
            return None
        forms.append(form)
    return forms


def _arctangent_power(m: int, t: Symbol) -> tuple[Expr, Expr]:
    """``Integral(1/(t**2 + 1)**m, t)`` as a rational function of ``t``
    which vanishes at infinity and a multiple of ``atan(t)``:
    ``J(m + 1) = t/(2*m*(t**2 + 1)**m) + (2*m - 1)/(2*m)*J(m)``."""
    rational: Expr = S.Zero
    angle: Expr = S.One
    square = add(Integer(1), pow(t, Integer(2)))
    for k in range(1, m):
        ratio = Rational(2 * k - 1, 2 * k)
        rational = add(mul(t, pow(mul(Integer(2 * k), pow(square, Integer(k))), Integer(-1))), mul(ratio, rational))
        angle = mul(ratio, angle)
    return rational, angle


def _sign_at(e: Expr, sample: dict[Basic, Basic]) -> Optional[int]:
    """The sign of the real number ``e`` at the sample; ``None`` when it
    is zero, not real or not computed reliably."""
    value = reliable_value(_replace(e, sample), 30)
    number = None if value is None else numeric_value(value, 120)
    if number is None or abs(number.imag) > mpmath.mpf(10)**(-25) or abs(number.real) < mpmath.mpf(10)**(-25):
        return None
    return 1 if number.real > 0 else -1


def _real_at(e: Expr, sample: dict[Basic, Basic]) -> Optional[mpmath.mpf]:
    """The real number ``e`` at the sample (``inf`` and ``-inf`` kept)."""
    if e == oo:
        return mpmath.mpf('inf')
    if e == S.NegativeInfinity:
        return mpmath.mpf('-inf')
    number = numeric_value(_replace(e, sample), 120)
    if number is None or abs(number.imag) > mpmath.mpf(10)**(-25):
        return None
    return number.real


def _fraction_value(form: _HalfAngleForm, sample: dict[Basic, Basic]) -> Optional[Expr]:
    """``Integral((alpha*t + beta)/(p*t**2 + q*t + r), (t, T0, T1))`` in
    its real form, for the values of the parameter with the signs which
    ``p`` and the discriminant have at the sample; ``None`` when a zero of
    the denominator lies in the closed range there (the integral
    diverges), or the integral does not converge at an infinite end.

    With ``Q = p*t**2 + q*t + r`` and ``D = q**2 - 4*p*r``, an
    antiderivative is ``alpha/(2*p)*log(Abs(Q)) + (beta - alpha*q/(2*p))*H``
    with ``H = 2*atan((2*p*t + q)/sqrt(-D))/sqrt(-D)`` for ``D < 0`` and
    ``H = log(Abs((2*p*t + q - sqrt(D))/(2*p*t + q + sqrt(D))))/sqrt(D)``
    for ``D > 0``. Without a zero of ``Q`` between the ends the quotients
    of the values at the two ends are positive, so that no absolute value
    is written."""
    alpha, beta = form.numerator
    if form.denominator is None:
        return S.Zero
    p, q, r = form.denominator
    lower, upper = form.lower, form.upper
    low, high = _real_at(lower, sample), _real_at(upper, sample)
    if low is None or high is None:
        return None
    tolerance = mpmath.mpf(10)**(-20)

    def outside(root: Expr) -> bool:
        number = _real_at(root, sample)
        return number is not None and (number < low - tolerance or number > high + tolerance)

    def q_at(point: Expr) -> Expr:
        return add(mul(p, pow(point, Integer(2))), mul(q, point), r)

    if p == 0:
        if q == 0 or not form.finite() or not outside(mul(Integer(-1), r, pow(q, Integer(-1)))):
            return None
        inverse = pow(q, Integer(-1))
        return add(mul(alpha, inverse, add(upper, mul(Integer(-1), lower))),
                   mul(add(beta, mul(Integer(-1), alpha, r, inverse)), inverse,
                       log(mul(q_at(upper), pow(q_at(lower), Integer(-1))))))
    discriminant_ = expand(add(pow(q, Integer(2)), mul(Integer(-4), p, r)))
    sign, leading = _sign_at(discriminant_, sample), _sign_at(p, sample)
    if sign is None or leading is None:
        return None
    half = pow(mul(Integer(2), p), Integer(-1))
    logarithms: Expr = S.Zero
    if alpha != 0:
        if not form.finite():
            return None
        logarithms = mul(alpha, half, log(mul(q_at(upper), pow(q_at(lower), Integer(-1)))))
    weight = add(beta, mul(Integer(-1), alpha, q, half))

    def linear(point: Expr) -> Expr:
        return add(mul(Integer(2), p, point), q)

    if sign < 0:
        width = sqrt(mul(Integer(-1), discriminant_))

        def angle(point: Expr) -> Expr:
            if point == oo:
                return mul(Integer(leading), pi, S.Half)
            if point == S.NegativeInfinity:
                return mul(Integer(-leading), pi, S.Half)
            return atan(mul(linear(point), pow(width, Integer(-1))))
        return add(logarithms, mul(Integer(2), weight, pow(width, Integer(-1)),
                                   add(angle(upper), mul(Integer(-1), angle(lower)))))
    width = sqrt(discriminant_)
    if not all(outside(mul(add(mul(Integer(-1), q), mul(Integer(k), width)), half)) for k in (1, -1)):
        return None

    def quotient(point: Expr) -> Expr:
        return mul(add(linear(point), mul(Integer(-1), width)), pow(add(linear(point), width), Integer(-1)))
    term: Expr
    if form.finite():
        term = log(mul(quotient(upper), pow(quotient(lower), Integer(-1))))
    else:
        # at an infinite end the quotient tends to 1
        term = add(S.Zero if upper == oo else log(quotient(upper)),
                   S.Zero if lower == S.NegativeInfinity else mul(Integer(-1), log(quotient(lower))))
    return add(logarithms, mul(weight, pow(width, Integer(-1)), term))


def _half_angle_value(form: _HalfAngleForm, sample: dict[Basic, Basic]) -> Optional[Expr]:
    """The integral of the form over its range, for the values of the
    parameter around the sample (see :func:`_fraction_value`); ``None``
    when it diverges or is not found."""
    t, lower, upper = form.t, form.lower, form.upper
    if not form.finite() and not form.decays():
        return None

    def difference(antiderivative: Expr) -> Expr:
        # (the rational antiderivatives vanish at infinity)
        high = S.Zero if upper == oo else _replace(antiderivative, {t: upper})
        low = S.Zero if lower == S.NegativeInfinity else _replace(antiderivative, {t: lower})
        return add(high, mul(Integer(-1), low))

    square = add(Integer(1), pow(t, Integer(2)))
    total: list[Expr] = []
    for c, j in form.polynomial:
        total.append(mul(c, difference(mul(pow(t, Integer(j + 1)), Rational(1, j + 1)))))
    for c, j, m in form.fixed:
        if j == 1 and m == 1:
            total.append(mul(c, S.Half, log(mul(add(Integer(1), pow(upper, Integer(2))),
                                                pow(add(Integer(1), pow(lower, Integer(2))), Integer(-1))))))
        elif j == 1:
            total.append(mul(c, difference(mul(Rational(-1, 2 * (m - 1)), pow(square, Integer(1 - m))))))
        else:
            rational, angle = _arctangent_power(m, t)
            total.append(mul(c, add(difference(rational),
                                    mul(angle, add(form.upper_angle, mul(Integer(-1), form.lower_angle))))))
    fraction = _fraction_value(form, sample)
    if fraction is None:
        return None
    return add(*total, fraction)


def _half_angle_guards(form: _HalfAngleForm) -> list[Expr]:
    """Polynomials in the parameter between whose real zeros the form and
    the shape of its integral stay the same: the denominators of the
    coefficients, the leading coefficient and the discriminant of the
    denominator with the parameter, and its values at the finite ends
    (where one of its zeros enters the range)."""
    coefficients = [c for c, _ in form.polynomial] + [c for c, _, _ in form.fixed] + list(form.numerator)
    guards = [c.as_numer_denom()[1] for c in coefficients]
    if form.denominator is not None:
        p, q, r = form.denominator
        guards.append(q if p == 0 else p)
        if p != 0:
            guards.append(add(pow(q, Integer(2)), mul(Integer(-4), p, r)))
        for end in (form.lower, form.upper):
            if end not in (oo, S.NegativeInfinity):
                guards.append(add(mul(p, pow(end, Integer(2))), mul(q, end), r))
    return guards


def _real_roots(polynomial: Expr, s: Symbol) -> Optional[list[Expr]]:
    """The real roots of a polynomial in ``s`` with real numbers as
    coefficients (``tan(1/2)`` among them): of degree one or two by the
    formulas, the sign of the discriminant evaluated; of a higher degree
    with rational coefficients in radicals. ``None`` when they are not
    found."""
    coefficients = _coefficients(polynomial, s)
    if coefficients is None or not coefficients or any(c.free_symbols for c in coefficients.values()):
        return None
    degree = max(coefficients)
    if degree == 0:
        return []
    c0, c1 = coefficients.get(0, S.Zero), coefficients.get(1, S.Zero)
    if degree == 1:
        return [mul(Integer(-1), c0, pow(c1, Integer(-1)))]
    if degree == 2:
        half = pow(mul(Integer(2), coefficients[2]), Integer(-1))
        inner = add(pow(c1, Integer(2)), mul(Integer(-4), coefficients[2], c0))
        proved = reliable_value(inner, 30)
        if proved == 0:
            return [mul(Integer(-1), c1, half)]
        relation = gt(inner, 0)
        positive = _numerically(relation) if isinstance(relation, Relational) else isinstance(relation, BooleanTrue)
        if positive is None:
            return None
        if not positive:
            return []
        return [mul(add(mul(Integer(-1), c1), mul(Integer(k), sqrt(inner))), half) for k in (-1, 1)]
    try:
        typed = Poly(expand(polynomial), s)
        found = roots(typed)
    except (BasePolynomialError, NotImplementedError, ValueError, TypeError):
        return None
    if not isinstance(found, dict) or sum(found.values()) != typed.degree():
        return None
    real: list[Expr] = []
    for root in found:
        if root.is_extended_real is False:
            continue
        value = numeric_value(root, 120)
        if value is None:
            return None
        if root.is_extended_real is not True and abs(value.imag) > mpmath.mpf(10)**(-30):
            continue
        if root.is_extended_real is not True and value.imag != 0:
            return None
        real.append(root)
    return real


def _pole_in_range(e: Expr, x: Symbol, lower: Expr, upper: Expr) -> Optional[bool]:
    """Whether the rational function ``e`` of ``sin(x)`` and ``cos(x)``,
    free of parameters, has a pole in the closed range (or within
    ``1e-9`` of it in ``tan`` of the half angle, which errs on the side
    of a pole); ``None`` when the zeros of a denominator are not found."""
    charts = _quarter_charts(e, x, lower, upper)
    if charts is None:
        return None
    t = _fresh('t', real=True)
    square = add(Integer(1), pow(t, Integer(2)))
    rule: dict[Basic, Basic] = {sin(x): mul(Integer(2), t, pow(square, Integer(-1))),
                                cos(x): mul(add(Integer(1), mul(Integer(-1), pow(t, Integer(2)))),
                                            pow(square, Integer(-1)))}
    for integrand, lo, hi in charts:
        try:
            reduced = attempt(lambda: cancel(_replace(integrand, rule)), _budget(), native=True)
        except (BasePolynomialError, NotImplementedError, ValueError, TypeError):
            return None
        if reduced is None or reduced.has(x):
            return None
        coefficients = _coefficients(reduced.as_numer_denom()[1], t)
        low, high = _real_at(_half_tangent(lo), {}), _real_at(_half_tangent(hi), {})
        if coefficients is None or not coefficients or low is None or high is None:
            return None
        numbers: list[mpmath.mpc] = []
        for degree in range(max(coefficients), -1, -1):
            number = numeric_value(coefficients.get(degree, S.Zero), 120)
            if number is None:
                return None
            numbers.append(number)
        if len(numbers) == 1:
            continue
        try:
            with working_digits(30):
                zeros = mpmath.polyroots(numbers, maxsteps=200, extraprec=200)
        except (mpmath.libmp.NoConvergence, ZeroDivisionError, ValueError):
            return None
        margin = mpmath.mpf(10)**(-9)
        if any(abs(zero.imag) < margin and low - margin <= zero.real <= high + margin for zero in zeros):
            return True
    return False


def _partial_value_at(e: Expr, x: Symbol, lower: Expr, upper: Expr, s: Symbol, point: Expr,
                      assumptions: Assumptions) -> Optional[Expr]:
    """The integral at ``s = point``, a value of the parameter where the
    form of the integrand changes: by the definite driver on the integrand
    without parameter, when it has no pole in the range and a quadrature
    agrees; ``None`` otherwise (no case)."""
    if ask(Eq(s, point), assumptions) is False:
        return None
    at_point = _replace(e, {s: point})
    if _is_bad(at_point):
        return None
    if not at_point.has(x):
        return mul(at_point, add(upper, mul(Integer(-1), lower)))
    if _pole_in_range(at_point, x, lower, upper) is not False:
        return None
    from .definite import conditional_integral
    budget = None if settings.timeout is None else settings.timeout / 4
    found = attempt(lambda: conditional_integral(at_point, x, lower, upper), budget, native=True)
    if found is None or not isinstance(found.condition, BooleanTrue) or _is_bad(found.value) \
            or found.value.has(oo, S.NegativeInfinity) or found.value.free_symbols:
        return None
    if settings.numerical_checks and not _confirmed(found.value, at_point, x, lower, upper, None):
        return None
    return found.value


def partial_period_integral(f: ExprLike, x: Symbol, a: ExprLike, b: ExprLike,
                            assumptions: Assumptions = None) -> Optional[ConditionalValue]:
    """``Integral(f, (x, a, b))`` for a rational function of ``sin(x)`` and
    ``cos(x)`` with one real parameter over a finite range between
    numbers which is not a whole number of periods, in a real form, with
    the cases of the parameter.

    With ``t = tan(x/2)`` on a range inside ``[-pi, pi]`` (on the quarter
    periods of the range otherwise, each moved onto ``(0, pi/2)``) the
    integrand is a rational function of ``t``, whose partial fractions
    have the parameter in one denominator ``Q`` of degree at most two.
    The real line of the parameter is cut at the real zeros of the
    leading coefficient and of the discriminant of ``Q``, of its values
    at the ends of the range and of the denominators of the coefficients:
    between two cuts the number of zeros of ``Q`` inside the range does
    not change, so that one sample of the interval decides whether the
    integral diverges (a pole in the range: no case) and which of the two
    real forms of the antiderivative holds, the arctangent or the
    logarithm of a positive quotient. The values at the cuts are computed
    without the parameter, and are cases of their own unless a neighbour
    takes them. Every case is compared with a quadrature at samples of
    its interval.

    Examples
    ========

    >>> from sympy_extras.core import Symbol
    >>> from sympy_extras.functions import cos
    >>> from sympy_extras.integrals.residues import partial_period_integral
    >>> x, a = Symbol('x'), Symbol('a')
    >>> partial_period_integral(1/(a + cos(x)), x, 0, 1, a > 1)
    ConditionalValue(2*atan((a - 1)*tan(1/2)/sqrt(a**2 - 1))/sqrt(a**2 - 1))
    """
    e, lower, upper = to_expr(f), to_expr(a), to_expr(b)
    parameters = _sorted_symbols(e.free_symbols - {x})
    if len(parameters) != 1 or lower.free_symbols or upper.free_symbols or not e.has(*_TRIGONOMETRIC):
        return None
    if lower.is_extended_real is not True or upper.is_extended_real is not True \
            or add(upper, mul(Integer(-1), lower)).is_positive is not True \
            or lower.is_finite is not True or upper.is_finite is not True or _periods(lower, upper) is not None:
        return None
    s = parameters[0]
    g = expand_trig(e.rewrite(Cos).rewrite(Sin))
    for node in g.atoms(*_TRIGONOMETRIC):
        if node.has(x) and not (isinstance(node, (Sin, Cos)) and node.args[0] == x):
            return None
    forms = _half_angle_forms(g, x, lower, upper)
    if forms is None:
        return None
    cuts: list[tuple[mpmath.mpf, Expr]] = []
    for form in forms:
        for guard in _half_angle_guards(form):
            product = expand(guard)
            if not product.has(s):
                if product == 0:
                    return None
                continue
            found = _real_roots(product, s)
            if found is None:
                return None
            for root in found:
                number = numeric_value(root, 120)
                if number is None:
                    return None
                if all(abs(number.real - other) > mpmath.mpf(10)**(-25) for other, _ in cuts):
                    cuts.append((number.real, _simpler_number(root)))
    cuts.sort(key=lambda item: item[0])
    if len(cuts) > 2 * _MAX_CROSSINGS:
        return None
    rng = random.Random(str((e, lower, upper)))
    pieces: list[tuple[Expr, Expr, Optional[Expr]]] = []
    ends: list[Expr] = [S.NegativeInfinity] + [root for _, root in cuts] + [oo]
    for i in range(len(ends) - 1):
        lo, hi = ends[i], ends[i + 1]
        if i > 0:
            pieces.append((lo, lo, _partial_value_at(e, x, lower, upper, s, lo, assumptions)))
        interval: list[Boolean] = [] if lo == S.NegativeInfinity else [gt(s, lo)]
        interval += [] if hi == oo else [lt(s, hi)]
        value: Optional[Expr] = None
        if ask(and_(*interval), assumptions) is not False:
            facts = _with_facts(assumptions, interval)
            values = sample_values([s], facts, rng)
            if values is not None:
                sample: dict[Basic, Basic] = {symbol: number_ for symbol, number_ in values.items()}
                parts = [_half_angle_value(form, sample) for form in forms]
                total = add(*[part for part in parts if part is not None])
                if all(part is not None for part in parts) and not _is_bad(total):
                    total = _smaller(total)
                    if not settings.numerical_checks or _confirmed(total, e, x, lower, upper, facts):
                        value = total
        pieces.append((lo, hi, value))
    result = _joined_pieces(pieces, s, assumptions)
    if result is None:
        return None
    if isinstance(result.condition, BooleanTrue) and not (s.is_extended_real or ask(element(s, Reals), assumptions)):
        # no cut on the real line: the value holds for the real values of
        # the parameter, which a condition on an interval would say
        return result.with_condition(element(s, Reals))
    if result.cases() is None and ask(result.condition, assumptions) is True:
        return ConditionalValue(result.value)
    return result


def _smaller(value: Expr) -> Expr:
    """The value simplified under an eighth of the time limit, when that
    makes it smaller."""
    budget = None if settings.timeout is None else settings.timeout / 8
    simpler = attempt(lambda: simplify(value), budget, native=True)
    if simpler is not None and not _is_bad(simpler) and _size(simpler) < _size(value):
        return simpler
    return value


def _simpler_number(root: Expr) -> Expr:
    """A cut written in a smaller form when ``simplify`` finds one which
    is the same number (``(tan(1/2)**2 - 1)/(tan(1/2)**2 + 1)`` is
    ``-cos(1)``)."""
    rule: dict[Basic, Basic] = {}
    for node in root.atoms(Tan, Cot):
        if isinstance(node, Tan):
            rule[node] = mul(sin(_expr(node.args[0])), pow(cos(_expr(node.args[0])), Integer(-1)))
        elif isinstance(node, Cot):
            rule[node] = mul(cos(_expr(node.args[0])), pow(sin(_expr(node.args[0])), Integer(-1)))
    written = _replace(root, rule)
    budget = None if settings.timeout is None else settings.timeout / 8
    simpler = attempt(lambda: trigsimp(cancel(written)), budget, native=True)
    if simpler is None or _is_bad(simpler) or _size(simpler) >= _size(root):
        return root
    # cancel and trigsimp are identities; the numbers compared all the same
    difference = numeric_value(add(simpler, mul(Integer(-1), root)), 300)
    return simpler if difference is not None and abs(difference) < mpmath.mpf(10)**(-60) else root


# ---------------------------------------------------------------------------
# 6.: rational functions with complex coefficients over a finite range

#: the degree of the polynomials of the CRootOf poles beyond which
#: :func:`finite_rational_integral` does not tidy the coefficients
_MAX_ROOT_DEGREE: Final = 8


def _divide(p: _Polynomial, q: _Polynomial) -> tuple[_Polynomial, _Polynomial]:
    """The quotient and the remainder of ``p`` by ``q`` (long division,
    the coefficients expanded)."""
    remainder = list(p.coefficients)
    quotient: list[Expr] = []
    lead = q.coefficients[0]
    n = q.degree()
    while len(remainder) > n:
        c = expand(mul(remainder[0], pow(lead, Integer(-1))))
        quotient.append(c)
        for i in range(n + 1):
            remainder[i] = expand(add(remainder[i], mul(Integer(-1), c, q.coefficients[i])))
        remainder.pop(0)
    return _Polynomial(quotient, p.x), _Polynomial(remainder, p.x)


def _pole_is_real(point: Expr) -> Optional[bool]:
    """Whether a numerical pole is real: exactly when the core says so,
    by its reliable value otherwise; ``None`` when undecided."""
    if point.is_extended_real is True:
        return True
    if point.is_extended_real is False:
        return False
    z = reliable_complex(point, 30)
    if z is None or z.imag == 0:
        return None
    return False


def _light(c: Expr) -> Expr:
    """A number tidied by ``cancel`` and ``radsimp`` (the denominators
    rationalised) when that is smaller: ``simplify`` on the whole value
    spent seconds on sums of a few logarithms."""
    found = attempt(lambda: radsimp(cancel(c)), _budget(), native=True)
    if found is None or _is_bad(found) or _size(found) > _size(c):
        return c
    return found


def _cube_or_higher_root(point: Expr) -> bool:
    """Whether a root in radicals has a radical of index above 2."""
    return any(isinstance(node, Pow) and isinstance(node.exp, Rational) and node.exp.q > 2
               for node in point.atoms(Pow))


def _principal_part(fraction: _Fraction, pole: _Pole) -> list[Expr]:
    """The coefficients ``c_1, ..., c_m`` of ``sum c_j/(x - r)**j``, the
    principal part of ``fraction`` at the pole ``r`` of multiplicity ``m``:
    ``c_j`` is the ``(m - j)``-th Taylor coefficient of ``(x - r)**m
    fraction`` at ``r``."""
    x = fraction.x
    m = pole.multiplicity
    quotient = fraction.denominator.quotient_by_root(pole.point, m)
    h = mul(fraction.numerator.as_expr(), pow(quotient.as_expr(), Integer(-1)))
    found: list[Expr] = []
    for k in range(m):
        found.append(mul(_replace(h, {x: pole.point}), pow(factorial(Integer(k)), Integer(-1))))
        h = h.diff(x)
    # found[k] is c_{m - k}
    return list(reversed(found))


def finite_rational_integral(f: ExprLike, x: Symbol, a: ExprLike, b: ExprLike,
                             assumptions: Assumptions = None) -> Optional[ConditionalValue]:
    """``Integral(R(x), (x, a, b))`` for a rational function ``R`` whose
    coefficients are numbers, some of them not real, between real
    numbers ``a`` and ``b``, by its partial fractions at the poles.

    With the principal part ``sum c_j/(x - r)**j`` at each pole ``r``
    (the Taylor coefficients of ``(x - r)**m R`` at ``r``, as for the
    residues) and the polynomial part ``S``, the integral is

    .. math::

        \\int_a^b S\\, dx + \\sum_r \\Big( c_1 \\log\\frac{b - r}{a - r} +
        \\sum_{j \\ge 2} \\frac{c_j}{1 - j} \\big((b - r)^{1 - j} - (a - r)^{1 - j}\\big) \\Big).

    The logarithm is the principal one and is continuous along the path:
    for a pole off the real axis ``x - r`` keeps the sign of its
    imaginary part as ``x`` runs over the real segment, so ``log(x - r)``
    never meets its cut, and ``log(b - r) - log(a - r)``, a difference of
    arguments in one open half plane, is ``log((b - r)/(a - r))``; for a
    real pole outside the range the quotient is positive. ``None`` when
    a real pole lies on the closed range (the integral diverges there or
    is a principal value), when the poles cannot all be found, or when
    the integrand is not of this form; the coefficients real, the other
    methods have the real forms, but for rational coefficients and ends
    with a factor of degree three or more in the denominator, whose sum
    over its roots is a ``RootSum`` (:func:`_root_sum_rational_integral`).

    Real parameters may be among the coefficients (``I`` among them too):
    the formula holds at every value of the parameters at which no pole
    is on the range, which are found exactly
    (:func:`_parametric_rational_integral`); the isolated values which put
    a pole on the range get cases computed at the point, ``oo`` or
    ``-oo`` where the integral diverges to an infinity of one sign.

    Examples
    ========

    >>> from sympy_extras.core import symbols, I, Integer
    >>> from sympy_extras.integrals.residues import finite_rational_integral
    >>> x = symbols('x')
    >>> finite_rational_integral(1/(x - I)**2, x, Integer(0), Integer(1))
    ConditionalValue(-1/2 + I/2)
    >>> a = symbols('a')
    >>> finite_rational_integral(1/(x - a*I), x, Integer(0), Integer(1))
    ConditionalValue(Piecewise((oo, Eq(a, 0)), (log(1 + I/a), True)))
    """
    e, lower, upper = to_expr(f), to_expr(a), to_expr(b)
    if x not in e.free_symbols or lower.free_symbols or upper.free_symbols:
        return None
    if lower.is_extended_real is not True or upper.is_extended_real is not True \
            or lower.is_finite is not True or upper.is_finite is not True:
        return None
    parameters = _sorted_symbols(e.free_symbols - {x})
    if any(s.is_extended_real is False for s in parameters):
        return None
    fraction = rational_function(e, x)
    if fraction is None:
        return None
    coefficients = fraction.numerator.coefficients + fraction.denominator.coefficients
    if parameters:
        if not any(c.has(I) for c in coefficients):
            return None
        return _parametric_rational_integral(e, fraction, x, lower, upper, parameters, assumptions)
    if all(isinstance(c, Rational) for c in coefficients):
        return _root_sum_rational_integral(e, x, lower, upper, assumptions)
    if any(not c.is_number for c in coefficients) or all(c.is_extended_real is True for c in coefficients):
        return None
    gaussian = _gaussian_root_sum_integral(fraction, x, lower, upper, assumptions)
    if gaussian is not None:
        return gaussian
    found = poles(fraction.denominator)
    if found is not None and any(_cube_or_higher_root(pole.point) for pole in found):
        # Cardano's roots of complex numbers (those of x**3 + x + I) made
        # values of thousands of operations: the CRootOf of the norm
        found = _algebraic_poles(fraction.denominator) or found
    if found is None:
        return None
    # the CRootOf of the norms of degree 12 of x**6 + x + I and of degree 20 of
    # x**5 + sqrt(3)*x + I were refused (SymPy's evalf spent minutes on them);
    # the native ones are fast, but radsimp of their coefficients spent ten
    # seconds rationalising nothing: those are left as they are
    large = any(isinstance(node, ComplexRootOf) and len(node.coefficients) > _MAX_ROOT_DEGREE + 1
                for pole in found for node in pole.point.atoms(ComplexRootOf))
    span = _span(lower, upper)
    if span is None:
        return None
    low, high = span
    if not _poles_off_the_path(found, low, high):
        return None
    value = _partial_fractions_value(fraction, found, lower, upper, not large)
    return None if value is None else ConditionalValue(value)


def _root_sum_rational_integral(e: Expr, x: Symbol, lower: Expr, upper: Expr,
                                assumptions: Assumptions) -> Optional[ConditionalValue]:
    """:func:`finite_rational_integral` for rational coefficients and
    rational ends when the denominator has an irreducible factor of
    degree three or more (the other methods have the real forms of the
    others, and for these Cardano's radicals with complex logarithms or
    nothing: 1/(x**5 + x + 1) over (0, 1) stayed unevaluated): Hermite's
    reduction (:func:`~.risch.rationaltools.ratint_ratpart`) for the
    rational part, and the logarithmic part ``A/D`` split over the
    irreducible factors ``d`` of ``D``: those of degree two by their real
    antiderivative (:func:`~.risch.rationaltools.ratint`), the others as
    the sum over the roots ``r`` of ``d`` of ``c(r)*log((b - r)/(a -
    r))`` with ``c = A_d/d'`` reduced modulo ``d`` (a
    :class:`~sympy_extras.polys.rootoftools.RootSum` for degree three or
    more), the principal logarithm being continuous along the range as
    in :func:`finite_rational_integral`. ``None`` when a pole lies on the
    closed range, when no factor has degree three or more, or when the
    value is not confirmed by a quadrature."""
    from sympy_extras.core.function import Lambda
    from sympy_extras.polys.densearith import dup_mul, dup_quo, dup_rem
    from sympy_extras.polys.densetools import dup_diff, dup_eval
    from sympy_extras.polys.domains.rationalfield import QQ
    from sympy_extras.polys.euclidtools import dup_invert
    from sympy_extras.polys.rootisolation import dup_count_real_roots
    from sympy_extras.polys.rootoftools import root_sum
    from .risch.rationaltools import ratint, ratint_ratpart
    if not (isinstance(lower, Rational) and isinstance(upper, Rational)) or lower == upper:
        return None
    low, high = (lower, upper) if lower < upper else (upper, lower)

    def dense(p: Expr) -> Optional[list[Fraction]]:
        found: list[Fraction] = []
        for c in Poly(p, x).all_coeffs():
            if not isinstance(c, Rational):
                return None
            found.append(c.as_fraction())
        return found

    def expr_of(f: list[Fraction], v: Expr) -> Expr:
        n = len(f) - 1
        return add(*[mul(Rational(c.numerator, c.denominator), pow(v, Integer(n - i))) for i, c in enumerate(f) if c])

    try:
        numerator, denominator = cancel(e).as_numer_denom()
        P, Q = dense(numerator), dense(denominator)
        if P is None or Q is None or len(Q) < 4:
            return None
        lo, hi = low.as_fraction(), high.as_fraction()
        if dup_eval(Q, lo, QQ) == 0 or dup_count_real_roots(Q, lo, hi) > 0:
            return None
        _, factors = Poly(denominator, x).factor_list()
        if all(f.degree() < 3 for f, _ in factors):
            return None
        polynomial = dup_quo(P, Q, QQ)
        remainder = dup_rem(P, Q, QQ)
        rational, logarithmic = ratint_ratpart(expr_of(remainder, x), expr_of(Q, x), x)
        A_expr, D_expr = cancel(logarithmic).as_numer_denom()
        A, D = dense(A_expr), dense(D_expr)
        if A is None or D is None:
            return None
        terms: list[Expr] = []
        primitive = ratint(expr_of(polynomial, x), x) if polynomial else S.Zero
        for F in (primitive, rational):
            terms.append(add(_replace(F, {x: upper}), mul(Integer(-1), _replace(F, {x: lower}))))
        if A:
            t = _fresh('t')
            ends = (upper, lower)
            for d_poly, _ in Poly(D_expr, x).factor_list()[1]:
                d = dense(d_poly.as_expr())
                if d is None:
                    return None
                cofactor = dup_quo(D, d, QQ)
                # the numerator of A/D at the factor d, A/(D/d) modulo d, over d' (the residue at a root)
                c = dup_rem(dup_mul(A, dup_invert(dup_mul(cofactor, dup_diff(d, 1, QQ), QQ), d, QQ), QQ), d, QQ)
                if not c:
                    continue
                if len(d) == 3:
                    G = ratint(mul(expr_of(dup_rem(dup_mul(c, dup_diff(d, 1, QQ), QQ), d, QQ), x),
                                   pow(expr_of(d, x), Integer(-1))), x)
                    terms.append(add(_replace(G, {x: ends[0]}), mul(Integer(-1), _replace(G, {x: ends[1]}))))
                    continue
                quotient = mul(add(ends[0], mul(Integer(-1), t)), pow(add(ends[1], mul(Integer(-1), t)), Integer(-1)))
                terms.append(root_sum(expr_of(d, t), Lambda(t, mul(expr_of(c, t), log(quotient))), t))
        value = add(*terms)
    except (BasePolynomialError, NotImplementedError, ValueError, TypeError, ZeroDivisionError):
        return None
    if _is_bad(value) or not _confirmed(value, e, x, lower, upper, assumptions):
        return None
    return ConditionalValue(value)


def _gaussian_root_sum_integral(fraction: _Fraction, x: Symbol, lower: Expr, upper: Expr,
                                assumptions: Assumptions) -> Optional[ConditionalValue]:
    """:func:`finite_rational_integral` for coefficients in ``QQ(I)``,
    not all real, and rational ends when the denominator has an
    irreducible factor of degree three or more over ``QQ(I)``: the full
    partial fraction decomposition over ``QQ(I)``
    (:func:`~sympy_extras.polys.partfrac.full_decomposition`), each term
    ``c(r)/(x - r)**k`` integrated over the range and summed over the
    roots ``r`` of its factor (a :class:`~sympy_extras.polys.rootoftools.RootSum`),
    ``c(r)*log((b - r)/(a - r))`` for ``k = 1``, the principal logarithm
    being continuous along the range as in :func:`finite_rational_integral`.
    The poles are not isolated: the integral of ``1/(x**16 + x + I)``
    spent ten seconds isolating the complex roots of the norm of degree
    32 of its denominator. ``None`` when a pole lies on the closed range
    (the real roots of the gcd of the real and the imaginary parts of the
    denominator), when no factor has degree three or more, or when the
    value is not confirmed by a quadrature."""
    from sympy_extras.polys.densearith import dup_div, dup_quo
    from sympy_extras.polys.densebasic import dup_degree, dup_strip
    from sympy_extras.core.function import Lambda
    from sympy_extras.polys.densetools import dup_diff, dup_eval, dup_monic
    from sympy_extras.polys.domains.rationalfield import QQ
    from sympy_extras.polys.euclidtools import dup_gcd
    from sympy_extras.polys.partfrac import full_decomposition
    from sympy_extras.polys.rootoftools import root_sum
    from sympy_extras.polys.rootisolation import dup_count_real_roots
    if not (isinstance(lower, Rational) and isinstance(upper, Rational)) or lower == upper:
        return None
    low, high = (lower, upper) if lower < upper else (upper, lower)
    K = AlgebraicField([Fraction(1), Fraction(0), Fraction(1)], I)
    try:
        P = dup_strip([K.from_expr(c) for c in fraction.numerator.coefficients], K)
        Q = dup_strip([K.from_expr(c) for c in fraction.denominator.coefficients], K)
        if not Q or dup_degree(Q) < 3:
            return None
        # a pole on the closed range: a common real root of the real and the imaginary parts of Q
        real = dup_strip([c[-1] if c else Fraction(0) for c in Q], QQ)
        imaginary = dup_strip([c[0] if len(c) == 2 else Fraction(0) for c in Q], QQ)
        common = dup_gcd(real, imaginary, QQ)
        lo, hi = low.as_fraction(), high.as_fraction()
        if dup_degree(common) >= 1 and (dup_eval(common, lo, QQ) == 0 or dup_eval(common, hi, QQ) == 0
                                        or dup_count_real_roots(common, lo, hi) > 0):
            return None
        _, factors = K.factor_dense(Q)
        if all(dup_degree(g) < 3 for g, _ in factors):
            return None
        h = dup_gcd(P, Q, K)
        P, Q = dup_quo(P, h, K), dup_quo(Q, h, K)
        polynomial, P = dup_div(P, Q, K)
        lead = Q[0]
        P = [K.quo(c, lead) for c in P]
        Q = dup_monic(Q, K)
        terms: list[Expr] = []
        n = len(polynomial) - 1
        for i, c in enumerate(polynomial):
            k = Integer(n - i + 1)
            terms.append(mul(K.to_expr(c), pow(k, Integer(-1)), add(pow(upper, k), mul(Integer(-1), pow(lower, k)))))

        def integrated(c: Expr, r: Expr, k: int) -> Expr:
            to_upper = add(upper, mul(Integer(-1), r))
            to_lower = add(lower, mul(Integer(-1), r))
            if k == 1:
                return mul(c, log(mul(to_upper, pow(to_lower, Integer(-1)))))
            power = Integer(1 - k)
            return mul(c, pow(power, Integer(-1)), add(pow(to_upper, power), mul(Integer(-1), pow(to_lower, power))))

        if P:
            if all(k == 1 for _, k in factors):
                # (simple poles: the residue P(r)/Q'(r), not reduced modulo Q, whose coefficients have hundreds
                # of digits for 1/(x**16 + x + I))
                r = _fresh('r')
                derivative = dup_diff(Q, 1, K)
                residue = mul(_dense_expr(P, r, K), pow(_dense_expr(derivative, r, K), Integer(-1)))
                terms.append(root_sum(_dense_expr(Q, r, K), Lambda(r, integrated(residue, r, 1)), r))
            else:
                terms.append(full_decomposition(P, Q, x, K, K.to_expr, integrated))
        value = add(*terms)
        expected = _gaussian_quadrature(fraction, K, lower, upper)
    except (BasePolynomialError, NotImplementedError, ValueError, TypeError, ZeroDivisionError):
        return None
    if _is_bad(value):
        return None
    if expected is not None:
        ours = reliable_complex(value, 20)
        if ours is None or abs(ours - expected) > 1e-9 * (1 + abs(expected)):
            return None
    elif not _confirmed(value, fraction.as_expr(), x, lower, upper, assumptions):
        return None
    return ConditionalValue(value)


def _dense_expr(f: list[list[Fraction]], v: Expr, K: AlgebraicField) -> Expr:
    n = len(f) - 1
    return add(*[mul(K.to_expr(c), pow(v, Integer(n - i))) for i, c in enumerate(f) if c])


def _gaussian_quadrature(fraction: _Fraction, K: AlgebraicField, lower: Rational,
                         upper: Rational) -> Optional[complex]:
    """The integral of a rational function with coefficients in ``K =
    QQ(I)`` over a finite range by mpmath's tanh-sinh and Gauss-Legendre
    rules at 20 digits, the integrand evaluated by Horner's scheme in
    mpmath; ``None`` when the two rules differ by more than ``10**-12``."""
    def coefficients(p: _Polynomial) -> list[mpmath.mpc]:
        found: list[mpmath.mpc] = []
        for c in p.coefficients:
            e = K.from_expr(c)
            real = e[-1] if e else Fraction(0)
            imaginary = e[0] if len(e) == 2 else Fraction(0)
            found.append(mpmath.mpc(mpmath.mpf(real.numerator)/real.denominator,
                                    mpmath.mpf(imaginary.numerator)/imaginary.denominator))
        return found

    with working_digits(20):
        numerator = coefficients(fraction.numerator)
        denominator = coefficients(fraction.denominator)

        def g(t: mpmath.mpf) -> mpmath.mpc:
            return mpmath.polyval(numerator, t)/mpmath.polyval(denominator, t)

        ends = [mpmath.mpf(lower.p)/lower.q, mpmath.mpf(upper.p)/upper.q]
        try:
            first = mpmath.quad(g, ends, method='tanh-sinh')
            second = mpmath.quad(g, ends, method='gauss-legendre')
        except (ValueError, TypeError, ZeroDivisionError, OverflowError):
            return None
        if abs(first - second) > mpmath.mpf(10)**-12 * (1 + abs(first)):
            return None
        return complex(first)


def _real_and_imaginary_parts(q: _Polynomial, parameters: Sequence[Symbol]) -> Optional[tuple[Expr, Expr]]:
    """``(A, B)`` with ``q = A + I*B`` and ``A``, ``B`` polynomials in
    ``x`` with real coefficients for real values of the parameters;
    ``None`` when the coefficients of ``q`` are not polynomials in ``I``
    with real parts of that kind."""
    j = Dummy('j')
    real: dict[Basic, Basic] = {s: Dummy(s.name, real=True) for s in parameters}
    real_terms: list[Expr] = []
    imaginary_terms: list[Expr] = []
    n = q.degree()
    for i, c in enumerate(q.coefficients):
        found = _coefficients(_replace(c, {I: j}), j)
        if found is None:
            return None
        parts: list[Expr] = [S.Zero, S.Zero]
        for d, v in found.items():
            sign = Integer(-1 if d % 4 in (2, 3) else 1)
            parts[d % 2] = add(parts[d % 2], mul(sign, v))
        for part in parts:
            if part.has(I, j) or (part != 0 and _replace(part, real).is_extended_real is not True):
                return None
        power = pow(q.x, Integer(n - i))
        real_terms.append(mul(parts[0], power))
        imaginary_terms.append(mul(parts[1], power))
    return (add(*real_terms), add(*imaginary_terms))


class _RealPoles:
    """Where the poles of a fraction with real parameters can be real:
    ``values``, the values of the one parameter at which a pole may be
    real (isolated), and ``conditions``, under which the poles which are
    real at every value of the parameters (those of the real factor
    ``x - r``) lie off the range."""

    __slots__ = ('values', 'conditions')

    def __init__(self, values: list[Expr], conditions: list[Boolean]) -> None:
        self.values: Final[list[Expr]] = values
        self.conditions: Final[list[Boolean]] = conditions


def _resultant(f: Expr, g: Expr, x: Symbol, parameters: Sequence[Symbol]) -> Optional[Expr]:
    try:
        found = attempt(lambda: resultant(f, g, x, *parameters), _budget(), native=True)
    except (BasePolynomialError, NotImplementedError, ValueError, TypeError):
        return None
    return None if found is None else expand(found)


def _real_pole_parameters(q: _Polynomial, parameters: Sequence[Symbol], lower: Expr, upper: Expr,
                          assumptions: Assumptions) -> Optional[_RealPoles]:
    """The values of the one parameter at which ``q`` may have a real
    root, which the assumptions allow: the real roots of the resultant
    of the real and the imaginary parts of ``q`` (a real root of ``q`` is
    a common root of both). When the two parts have a common factor
    ``x - r`` (``x - a`` in ``(x - a)*(x - I)``), its root is real at
    every value of the parameters, and the condition that it lies off the
    range is returned, the resultant being that of the cofactors. The
    values are empty when the assumptions keep every other root off the
    real axis; ``None`` when this cannot be told (a common factor of
    another kind, the roots of the resultant not found, several
    parameters with a resultant whose sign the assumptions do not
    settle)."""
    parts = _real_and_imaginary_parts(q, parameters)
    if parts is None or parts[1] == 0:
        return None
    real_part, imaginary_part = parts
    x = q.x
    conditions: list[Boolean] = []
    r = _resultant(real_part, imaginary_part, x, parameters)
    if r is not None and r == 0:
        common = attempt(lambda: gcd(real_part, imaginary_part, x, *parameters), _budget(), native=True)
        factor_ = None if common is None else _Polynomial.from_expr(common, x)
        if common is None or factor_ is None or factor_.degree() != 1 or not factor_.coefficients[0].is_number \
                or factor_.coefficients[0] == 0:
            return None
        root = mul(Integer(-1), factor_.coefficients[1], pow(factor_.coefficients[0], Integer(-1)))
        left, right = (lower, upper) if ask(lt(lower, upper)) is True else (upper, lower)
        off = or_(lt(root, left), gt(root, right))
        decided = ask(off, assumptions)
        if decided is False:
            return None
        if decided is None:
            conditions.append(off)
        real_part = cancel(mul(real_part, pow(common, Integer(-1))))
        imaginary_part = cancel(mul(imaginary_part, pow(common, Integer(-1))))
        r = _resultant(real_part, imaginary_part, x, parameters)
    if r is None or r == 0:
        return None
    if not r.free_symbols:
        return _RealPoles([], conditions)
    if len(parameters) > 1:
        return _RealPoles([], conditions) if ask(ne(r, 0), assumptions) is True else None
    p = parameters[0]
    degree = _coefficients(r, p)
    if degree is None:
        return None
    try:
        zeros = attempt(lambda: roots(r, p), _budget(), native=True)
    except (BasePolynomialError, NotImplementedError, ValueError, TypeError):
        return None
    if zeros is None or not isinstance(zeros, dict) or sum(zeros.values()) != max(degree):
        return None
    values: list[Expr] = []
    for zero in zeros:
        if not isinstance(zero, Expr) or zero.free_symbols:
            return None
        if zero.is_extended_real is not True:
            z = reliable_complex(zero, 30)
            if z is None:
                return None
            if z.imag != 0 or zero.is_extended_real is False:
                continue
        if ask(ne(p, zero), assumptions) is True:
            continue
        values.append(zero)
    return _RealPoles(sorted(values, key=str), conditions)


def _parametric_rational_integral(e: Expr, fraction: _Fraction, x: Symbol, lower: Expr, upper: Expr,
                                  parameters: Sequence[Symbol],
                                  assumptions: Assumptions) -> Optional[ConditionalValue]:
    """:func:`finite_rational_integral` with real parameters in the
    coefficients: the formula holds wherever no pole lies on the range,
    so at every value of the parameters except those at which a pole is
    real (:func:`_real_pole_parameters`); at those which put a pole on
    the range the integral is computed again at the point, a case of its
    own (``1/(x - 1/2 - a*I)`` at ``a = 0``, where the integral
    diverges and the formula gives ``I*pi``), the point being left out
    of the condition when it has no value."""
    real_poles = _real_pole_parameters(fraction.denominator, parameters, lower, upper, assumptions)
    if real_poles is None:
        return None
    span = _span(lower, upper)
    if span is None:
        return None
    low, high = span
    found = poles(fraction.denominator)
    if found is None:
        return None
    radicals = any(isinstance(node, Pow) and not isinstance(node.exp, Integer) and bool(node.free_symbols)
                   for pole in found for node in pole.point.atoms(Pow))
    generic = _partial_fractions_value(fraction, found, lower, upper, not radicals)
    if generic is None:
        return None
    # (sampled where the real poles which move with the parameters are off
    # the range: x/((x - a)*(x - I)) over (-1, 3) holds for a > 3 only)
    from .conditions import _items
    within = _items(assumptions) + real_poles.conditions
    if settings.numerical_checks and not _rational_samples_agree(generic, fraction, parameters, lower, upper,
                                                                 within):
        return None
    cases: list[tuple[Expr, Boolean]] = []
    excluded: list[Boolean] = []
    for v in real_poles.values:
        p = parameters[0]
        rule: dict[Basic, Basic] = {p: v}
        if all(_off_the_path(reliable_complex(_replace(pole.point, rule), 30), low, high) for pole in found):
            continue
        at_point = _value_at_point(_replace(e, rule), x, lower, upper, low, high)
        if at_point is None:
            excluded.append(ne(p, v))
        else:
            cases.append((at_point, eq(p, v)))
    condition = and_(*real_poles.conditions, *excluded)
    if not cases:
        return ConditionalValue(generic, condition)
    return ConditionalValue(piecewise(*cases, (generic, condition)), or_(*[c for _, c in cases], condition))


def _rational_samples_agree(value: Expr, fraction: _Fraction, parameters: Sequence[Symbol], lower: Expr,
                            upper: Expr, assumptions: Assumptions) -> bool:
    """Whether ``value`` agrees with a quadrature of the fraction at two
    samples of the parameters (mpmath at 30 digits, the range cut at the
    real parts of the poles near it); ``True`` also when no sample could
    be had or evaluated (nothing refutes the value)."""
    rng = random.Random(str((fraction.as_expr(), lower, upper)))
    ends = [reliable_complex(lower, 30), reliable_complex(upper, 30)]
    if ends[0] is None or ends[1] is None:
        return True
    start, stop = ends[0].real, ends[1].real
    for _ in range(2):
        values = sample_values(list(parameters), assumptions, rng)
        if values is None:
            return True
        rule: dict[Basic, Basic] = {s: v for s, v in values.items()}
        numerator = [reliable_complex(_replace(c, rule), 30) for c in fraction.numerator.coefficients]
        denominator = [reliable_complex(_replace(c, rule), 30) for c in fraction.denominator.coefficients]
        ours = reliable_complex(value, 20, values)
        if ours is None or any(c is None for c in numerator + denominator):
            continue
        top = [mpmath.mpc(c) for c in numerator if c is not None]
        bottom = [mpmath.mpc(c) for c in denominator if c is not None]
        with working_digits(30):
            try:
                cuts = [r for r in mpmath.polyroots(bottom, maxsteps=200, extraprec=60)
                        if min(start, stop) < float(mpmath.re(r)) < max(start, stop)]
                points = sorted([start, stop] + [float(mpmath.re(r)) for r in cuts])
                if start > stop:
                    points.reverse()
                expected = complex(mpmath.quad(lambda t: mpmath.polyval(top, t) / mpmath.polyval(bottom, t),
                                               points))
            except (ZeroDivisionError, ValueError, mpmath.libmp.NoConvergence):
                continue
        if abs(ours - expected) > 1e-8 * (1 + abs(expected)):
            return False
    return True


def _value_at_point(e: Expr, x: Symbol, lower: Expr, upper: Expr, low: float, high: float) -> Optional[Expr]:
    """``Integral(e, (x, lower, upper))`` for a rational function ``e``
    with numbers for coefficients, at a value of the parameters which may
    put a pole on the range: ``oo`` or ``-oo`` when it diverges to an
    infinity of one sign (the poles on the range at an end, or inside
    with an even order, the highest coefficients of their principal parts
    real and the infinities of one sign), the value when no pole remains
    on the range (a factor cancelled there), ``None`` otherwise."""
    fraction = rational_function(e, x)
    if fraction is None:
        return None
    found = poles(fraction.denominator)
    if found is None:
        return None
    on: list[_Pole] = []
    for pole in found:
        if _off_the_path(reliable_complex(pole.point, 30), low, high):
            continue
        if pole.point.is_extended_real is not True:
            return None
        on.append(pole)
    if not on:
        computed = finite_rational_integral(e, x, lower, upper)
        if computed is None:
            from .definite import conditional_integral
            computed = attempt(lambda: conditional_integral(e, x, lower, upper), _budget(), native=True)
        if computed is None or computed.condition is not true or _is_bad(computed.value):
            return None
        return computed.value
    _, remainder = _divide(fraction.numerator, fraction.denominator)
    proper = _Fraction(remainder, fraction.denominator, x)
    lower_value = reliable_complex(lower, 30)
    if lower_value is None:
        return None
    left, right = (lower, upper) if lower_value.real == low else (upper, lower)
    signs: set[int] = set()
    for pole in on:
        m = pole.multiplicity
        leading = reliable_complex(_principal_part(proper, pole)[-1], 30)
        if leading is None or leading.imag != 0 or leading.real == 0:
            return None
        sign = 1 if leading.real > 0 else -1
        if add(pole.point, mul(Integer(-1), left)) == 0:
            signs.add(sign)
        elif add(pole.point, mul(Integer(-1), right)) == 0:
            signs.add(sign * (-1)**m)
        elif m % 2 == 0:
            z = reliable_complex(pole.point, 30)
            if z is None or not low + 1e-20 < z.real < high - 1e-20:
                return None
            signs.add(sign)
        else:
            return None
    if len(signs) != 1:
        return None
    direction = 1 if left == lower else -1
    return oo if signs.pop() * direction > 0 else S.NegativeInfinity


def _span(lower: Expr, upper: Expr) -> Optional[tuple[float, float]]:
    """The ends of the range as floats, in increasing order."""
    ends = [reliable_complex(lower, 30), reliable_complex(upper, 30)]
    if ends[0] is None or ends[1] is None:
        return None
    low, high = sorted((ends[0].real, ends[1].real))
    return (low, high)


def _off_the_path(z: Optional[complex], low: float, high: float) -> bool:
    """Whether a pole of value ``z`` is clearly off the closed segment
    ``[low, high]`` of the real axis (the margin of the reliable values:
    a pole at an end is not separated from it)."""
    if z is None:
        return False
    if abs(z.imag) > 1e-20:
        return True
    return not low - 1e-20 <= z.real <= high + 1e-20


def _poles_off_the_path(found: list[_Pole], low: float, high: float) -> bool:
    """Whether every pole, a number, is off the range."""
    for pole in found:
        real = _pole_is_real(pole.point)
        if real is None:
            return False
        if real and not _off_the_path(reliable_complex(pole.point, 30), low, high):
            return False
    return True


def _unchanged(e: Expr) -> Expr:
    return e


def _partial_fractions_value(fraction: _Fraction, found: list[_Pole], lower: Expr, upper: Expr,
                             tidy: bool = True) -> Optional[Expr]:
    """The integral of the fraction over ``(lower, upper)`` by its
    partial fractions at the poles ``found``, none of which lies on the
    range: the formula of :func:`finite_rational_integral`; with ``tidy``
    the numbers rationalised by :func:`_light` (with parameters under
    the radicals of the poles it spent seconds on each term: the value is
    left as it is, the caller tidying it)."""
    x = fraction.x
    light: Callable[[Expr], Expr] = _light if tidy else _unchanged
    quotient, remainder = _divide(fraction.numerator, fraction.denominator)
    proper = _Fraction(remainder, fraction.denominator, x)
    terms: list[Expr] = []
    if not quotient.is_zero:
        n = quotient.degree()
        for i, c in enumerate(quotient.coefficients):
            k = Integer(n - i + 1)
            terms.append(mul(c, pow(k, Integer(-1)), add(pow(upper, k), mul(Integer(-1), pow(lower, k)))))
    if not remainder.is_zero:
        for pole in found:
            r = pole.point
            to_upper = add(upper, mul(Integer(-1), r))
            to_lower = add(lower, mul(Integer(-1), r))
            for j, raw in enumerate(_principal_part(proper, pole), start=1):
                c = light(raw)
                if c == 0:
                    continue
                if j == 1:
                    terms.append(mul(c, log(light(mul(to_upper, pow(to_lower, Integer(-1)))))))
                else:
                    power = Integer(1 - j)
                    terms.append(mul(c, pow(power, Integer(-1)),
                                     add(pow(to_upper, power), mul(Integer(-1), pow(to_lower, power)))))
    value = light(add(*terms))
    if _is_bad(value):
        return None
    return value


# ---------------------------------------------------------------------------
# Verification and the entry point

#: the samples of the parameters at which a value placed by sampling is
#: checked (those of definite's verify_numerically)
_SAMPLES = 2


def _quadrature(f: Expr, x: Symbol, a: Expr, b: Expr) -> Optional[tuple[complex, float]]:
    """``Integral(f, (x, a, b))`` of an integrand free of parameters with
    an error bound: mpmath's two rules when they agree to ten digits
    (:func:`.recognize.quadrature` at fifteen), else the validated
    quadrature (a proved enclosure to eight digits, slower: a minute for a
    rational function over the real line to ten); ``None`` when neither
    settles it."""
    from .recognize import quadrature
    rough = attempt(lambda: quadrature(f, x, a, b, 15), _budget(), native=True)
    if rough is not None:
        return (complex(rough), 1e-10 * (1 + abs(float(rough))))
    from .validated import validated_integral
    budget = None if settings.timeout is None else settings.timeout / 4
    found = attempt(lambda: validated_integral(f, x, a, b, 8), budget, native=True)
    if found is None:
        return None
    value, error = found
    center = numeric_value(value, 60)
    bound = numeric_value(error, 60)
    if center is None or bound is None:
        return None
    return (complex(center), float(abs(bound)))


def _verified(value: Expr, f: Expr, x: Symbol, a: Expr, b: Expr, assumptions: Assumptions) -> Optional[bool]:
    """Whether ``value`` agrees with a quadrature of ``Integral(f, (x, a,
    b))`` at samples of the parameters satisfying the assumptions:
    ``False`` when they disagree, ``True`` when they agree, ``None`` when
    nothing could be checked."""
    parameters = _sorted_symbols((f.free_symbols | a.free_symbols | b.free_symbols) - {x})
    rng = random.Random(str((f, a, b)))
    verdict: Optional[bool] = None
    for _ in range(_SAMPLES if parameters else 1):
        values = sample_values(parameters, assumptions, rng)
        if values is None:
            return None
        rule: dict[Basic, Basic] = {s: v for s, v in values.items()}
        integrand, lower, upper = _replace(f, rule), _replace(a, rule), _replace(b, rule)
        if integrand.free_symbols - {x} or lower.free_symbols or upper.free_symbols:
            return None
        expected = _quadrature(integrand, x, lower, upper)
        if expected is None:
            return None
        ours = reliable_complex(value, 20, values)
        if ours is None:
            return None
        center, error = expected
        if abs(ours - center) > error + 1e-6 * (1 + abs(center)):
            return False
        verdict = True
    return verdict


def _checked(result: ConditionalValue, f: Expr, x: Symbol, a: Expr, b: Expr,
             assumptions: Assumptions, locator: _Locator, denominator: Optional[_Polynomial] = None,
             half_line: bool = False) -> Optional[ConditionalValue]:
    """The result, verified numerically when a pole was placed by
    sampling (the numerical checks are then on): by the native
    quadratures, else by those of :mod:`.definite` through the face.
    With the ``denominator`` of the rational part, a placement read at a
    sample also needs the proof that no pole reaches the real line (the
    half line ``[0, oo)`` with ``half_line``) for any value of the
    parameters in a convex region of the assumptions
    (:func:`_crossing_excluded`): two samples can miss the values where a
    pole crosses and the integral diverges (the bug:
    ``1/(x**2 - b*x + 1)`` over ``(0, oo)`` under ``-2 < b < 3`` had a
    value for every ``b``, the samples below ``b = 2``)."""
    if not locator.sampled:
        return result
    if denominator is not None and any(c.free_symbols for c in denominator.coefficients) \
            and not _crossing_excluded(denominator, half_line, assumptions):
        return None
    verdict = _verified(result.value, f, x, a, b, assumptions)
    if verdict is None:
        from .definite import verify_numerically
        verdict = verify_numerically(result.value, f, x, a, b, assumptions)
    if verdict is False:
        return None
    return result


def _confirmed(value: Expr, f: Expr, x: Symbol, a: Expr, b: Expr, assumptions: Assumptions) -> bool:
    """Whether a quadrature at samples of the parameters agrees with the
    value (``False`` also when nothing could be checked)."""
    verdict = _verified(value, f, x, a, b, assumptions)
    if verdict is None:
        from .definite import verify_numerically
        verdict = verify_numerically(value, f, x, a, b, assumptions)
    return verdict is True


# ---------------------------------------------------------------------------
# 7.: products of oscillatory factors (integration round 32, task CR1)

#: the most frequencies of undecided sign split into cases
_MAX_FREQUENCY_SPLITS: Final = 2

#: the depth of the cases where a frequency is zero, each substituted and
#: integrated again
_MAX_FREQUENCY_DEPTH: Final = 2


def _affine(u: Expr, x: Symbol) -> Optional[tuple[Expr, Expr]]:
    """``(alpha, beta)`` with ``u == alpha*x + beta``, both free of ``x``."""
    alpha = expand(u.diff(x))
    if alpha.has(x):
        return None
    beta = expand(add(u, mul(Integer(-1), alpha, x)))
    if beta.has(x):
        return None
    return (alpha, beta)


def _times(first: dict[Expr, Expr], second: dict[Expr, Expr]) -> dict[Expr, Expr]:
    """The product of two sums ``sum_k c_k exp(I*k*x)`` given as
    ``{k: c_k}``."""
    product: dict[Expr, Expr] = {}
    for k1, c1 in first.items():
        for k2, c2 in second.items():
            k = expand(add(k1, k2))
            product[k] = add(product.get(k, S.Zero), mul(c1, c2))
    return product


def _spectrum(e: Expr, x: Symbol) -> Optional[dict[Expr, Expr]]:
    """The factor ``e`` -- ``exp``, ``sin`` or ``cos`` of an affine function
    of ``x``, a positive integer power of one, or a sum of products of
    those with polynomials in ``x`` -- as a sum ``sum_k c_k exp(I*k*x)``,
    ``{k: c_k}``, the ``c_k`` polynomials in ``x``; ``None`` for another
    factor."""
    if isinstance(e, Add):
        # a sum of products of oscillatory factors and constants: 1 - cos(x)
        total: dict[Expr, Expr] = {}
        for term in e.args:
            current: dict[Expr, Expr] = {S.Zero: S.One}
            for part in Mul.make_args(_expr(term)):
                if not part.has(x) or part.is_polynomial(x):
                    # a constant, or a polynomial coefficient: x - sin(x)
                    current = {k: mul(c, part) for k, c in current.items()}
                    continue
                inner = _spectrum(part, x)
                if inner is None:
                    return None
                current = _times(current, inner)
            for k, c in current.items():
                total[k] = add(total.get(k, S.Zero), c)
        return total
    if isinstance(e, Pow) and isinstance(e.exp, Integer) and e.exp.p > 0:
        base = _spectrum(e.base, x)
        if base is None:
            return None
        result: dict[Expr, Expr] = {S.Zero: S.One}
        for _ in range(e.exp.p):
            result = _times(result, base)
        return result
    if not isinstance(e, (Exp, Sin, Cos)):
        return None
    found = _affine(_expr(e.args[0]), x)
    if found is None:
        return None
    alpha, beta = found
    if isinstance(e, Exp):
        return {expand(mul(Integer(-1), I, alpha)): exp(beta)}
    plus, minus = exp(mul(I, beta)), exp(mul(Integer(-1), I, beta))
    negative = expand(mul(Integer(-1), alpha))
    if isinstance(e, Cos):
        return {alpha: mul(plus, S.Half), negative: mul(minus, S.Half)}
    half_i = pow(mul(Integer(2), I), Integer(-1))
    return {alpha: mul(plus, half_i), negative: mul(Integer(-1), minus, half_i)}


def _oscillation(f: Expr, x: Symbol) -> Optional[tuple[dict[Expr, Expr], Expr, bool]]:
    """``(spectrum, R, oscillating)`` with ``f == R(x) * sum_k c_k exp(I*k*x)``,
    the spectrum ``{k: c_k}`` without the zero coefficients, and whether
    ``f`` had an oscillatory factor at all."""
    spectrum: dict[Expr, Expr] = {S.Zero: S.One}
    oscillating = False
    rest: list[Expr] = []
    for part in Mul.make_args(f):
        found = _spectrum(part, x) if part.has(x) else None
        if found is None:
            rest.append(part)
            continue
        oscillating = True
        spectrum = _times(spectrum, found)
    cleaned: dict[Expr, Expr] = {}
    for k, c in spectrum.items():
        coefficient = expand(c)
        if coefficient != 0:
            cleaned[k] = coefficient
    return (cleaned, mul(*rest), oscillating)


def _real_number(c: Expr) -> bool:
    """Whether ``c`` is a real number."""
    if c.free_symbols or not c.is_number:
        return False
    if isinstance(c, Rational) or c.is_extended_real is True:
        return True
    return im(c) == 0


def _linear_form(k: Expr) -> Optional[tuple[Expr, list[tuple[Symbol, Expr]]]]:
    """``(constant, [(s, c_s)])`` with ``k == constant + sum c_s*s`` for real
    numbers ``constant`` and ``c_s``; ``None`` when ``k`` is not of this
    form."""
    pairs: list[tuple[Symbol, Expr]] = []
    rest = k
    for s in _sorted_symbols(k.free_symbols):
        c = expand(k.diff(s))
        if not _real_number(c):
            return None
        pairs.append((s, c))
        rest = add(rest, mul(Integer(-1), c, s))
    constant = expand(rest)
    if not _real_number(constant):
        return None
    return (constant, pairs)


def _rank(rows: Sequence[Sequence[Fraction]]) -> int:
    """The rank of a matrix of rationals (Gaussian elimination)."""
    matrix = [list(row) for row in rows]
    rank = 0
    columns = len(matrix[0]) if matrix else 0
    for column in range(columns):
        pivot = next((i for i in range(rank, len(matrix)) if matrix[i][column] != 0), None)
        if pivot is None:
            continue
        matrix[rank], matrix[pivot] = matrix[pivot], matrix[rank]
        for i in range(len(matrix)):
            if i != rank and matrix[i][column] != 0:
                factor = matrix[i][column] / matrix[rank][column]
                matrix[i] = [u - factor * v for u, v in zip(matrix[i], matrix[rank])]
        rank += 1
    return rank


def _reality(spectrum: dict[Expr, Expr], assumptions: Assumptions) -> Optional[list[Boolean]]:
    """The facts ``element(s, Reals)`` for the parameters of the
    frequencies not known to be real, when every frequency is a real
    linear form in the parameters and all of them are real exactly when
    these parameters are (the rational coefficients of the parameters
    not known to be real have full rank); ``[]`` when every frequency is
    known to be real, ``None`` otherwise."""
    forms: list[list[tuple[Symbol, Expr]]] = []
    for k in spectrum:
        found = _linear_form(k)
        if found is None:
            return None
        forms.append(found[1])
    unknown: list[Symbol] = []
    for pairs in forms:
        for s, _ in pairs:
            if s not in unknown and not (s.is_extended_real or ask(element(s, Reals), assumptions)):
                unknown.append(s)
    if not unknown:
        return []
    rows: list[list[Fraction]] = []
    for pairs in forms:
        coefficients = dict(pairs)
        row: list[Fraction] = []
        for s in unknown:
            c = coefficients.get(s, S.Zero)
            if not isinstance(c, Rational):
                return None
            row.append(Fraction(c.p, c.q))
        rows.append(row)
    if _rank(rows) != len(unknown):
        return None
    return [element(s, Reals) for s in _sorted_symbols(unknown)]


def _frequency_sign(k: Expr, assumptions: Assumptions) -> Optional[int]:
    """The sign of the real frequency ``k`` under the assumptions, or
    ``None``."""
    if k == 0:
        return 0
    if not k.free_symbols:
        if k.is_positive:
            return 1
        if k.is_negative:
            return -1
        verdict = _numerically(gt(k, 0))
        if verdict is None:
            return None
        return 1 if verdict else -1
    if ask(gt(k, 0), assumptions) is True:
        return 1
    if ask(lt(k, 0), assumptions) is True:
        return -1
    if ask(Eq(k, 0), assumptions) is True:
        return 0
    return None


def _monic(k: Expr) -> tuple[Expr, Expr]:
    """``(c, lambda)`` with ``k == c*lambda``, ``lambda`` a linear form whose
    first parameter (by name) has the coefficient 1."""
    found = _linear_form(k)
    assert found is not None and found[1]
    c = found[1][0][1]
    return (c, expand(mul(k, pow(c, Integer(-1)))))


def _vanishes(e: Expr) -> bool:
    """Whether ``e`` is identically zero (expansion, then ``simplify`` under
    an eighth of the time limit)."""
    expanded = expand(e)
    if expanded == 0:
        return True
    budget = None if settings.timeout is None else settings.timeout / 8
    simplified = attempt(lambda: simplify(expanded), budget, native=True)
    return simplified is not None and simplified == 0


def _even_spectrum(spectrum: dict[Expr, Expr], fraction: _Fraction) -> bool:
    """Whether ``R(x) sum_k c_k(x) exp(I*k*x)`` is even, the coefficients
    polynomials in ``x``: ``R(-x) c_{-k}(-x) = R(x) c_k(x)`` for every
    ``k``."""
    x = fraction.x
    r = fraction.as_expr()
    mirrored = _replace(r, {x: mul(Integer(-1), x)})
    for k, c in spectrum.items():
        other = _replace(spectrum.get(expand(mul(Integer(-1), k)), S.Zero), {x: mul(Integer(-1), x)})
        difference = add(mul(mirrored, other), mul(Integer(-1), r, c))
        cancelled = attempt(lambda: cancel(difference), _budget(), native=True)
        if cancelled is None or not _vanishes(cancelled):
            return False
    return True


def _spectrum_value(spectrum: dict[Expr, Expr], fraction: _Fraction, signs: dict[Expr, int],
                    locator: _Locator) -> Optional[Expr]:
    """``Integral(R(x) sum_k c_k exp(I*k*x), (x, -oo, oo))`` for frequencies of
    the given signs, along the real line indented above the real poles of
    ``R``: closed upwards for ``k >= 0``, downwards for ``k < 0`` (Jordan's
    lemma), so that a real pole counts for the negative frequencies only.
    ``None`` when the integrand is singular at a real pole (the sum does
    not vanish there to the order of the pole), when it does not decay
    (``deg Q - deg P`` below 1, or below 2 with a constant term), or a
    pole cannot be placed."""
    x = fraction.x
    denominator = fraction.denominator
    # the numerator of each frequency over the common denominator
    numerators: dict[Expr, _Polynomial] = {}
    for k, c in spectrum.items():
        numerator = _Polynomial.from_expr(expand(mul(c, fraction.numerator.as_expr())), x)
        if numerator is None:
            return None
        if numerator.is_zero:
            continue
        excess = denominator.degree() - numerator.degree()
        if excess < 1 or (k == 0 and excess < 2):
            return None
        numerators[k] = numerator
    if not numerators:
        return S.Zero
    found = poles(denominator)
    if found is None:
        return None
    placed: list[tuple[_Pole, int]] = []
    for pole in found:
        s = locator.imaginary_sign(pole)
        if s is None:
            return None
        if s == 0 and not _regular_at(numerators, pole):
            return None
        placed.append((pole, s))
    z = _fresh('z')
    total: Expr = S.Zero
    for k, numerator in numerators.items():
        direction = signs[k]
        if direction == 0 and k != 0:
            return None
        term = _Fraction(numerator, denominator, x)
        factor = exp(mul(I, k, z))
        part: Expr = S.Zero
        for pole, s in placed:
            if (direction >= 0 and s > 0) or (direction < 0 and s <= 0):
                value = _residue(term, pole, factor, z)
                if value is None or _is_bad(value):
                    return None
                part = add(part, value)
        total = add(total, part if direction >= 0 else mul(Integer(-1), part))
    return mul(Integer(2), pi, I, total)


def _regular_at(numerators: dict[Expr, _Polynomial], pole: _Pole) -> bool:
    """Whether the integrand ``sum_k P_k(x) exp(I*k*x)/Q(x)`` is regular
    at the real pole: ``g(x) = sum_k P_k(x) exp(I*k*x)`` vanishes there to
    the order of the pole."""
    for j in range(pole.multiplicity):
        terms: list[Expr] = []
        for k, numerator in numerators.items():
            derivative = numerator
            for i in range(j + 1):
                terms.append(mul(binomial(Integer(j), Integer(i)), derivative.eval(pole.point),
                                 pow(mul(I, k), Integer(j - i)), exp(mul(I, k, pole.point))))
                derivative = derivative.diff()
        if not _vanishes(add(*terms)):
            return False
    return True


def oscillatory_integral(f: ExprLike, x: Symbol, a: ExprLike, b: ExprLike,
                         assumptions: Assumptions = None) -> Optional[ConditionalValue]:
    """``Integral(R(x) * g(x), (x, -oo, oo))`` for a rational ``R`` and a
    product ``g`` of factors ``exp(I*k*x + c)``, ``sin(k*x + c)``,
    ``cos(k*x + c)`` and their powers, or of sums of such products with
    polynomial coefficients (``x - sin(x)``), with real frequencies; over
    ``(0, oo)`` for an even integrand. A sum is first put over a common
    denominator (``1/x**2 - cos(x)/x**2`` converges, its terms do not).

    The product is the sum ``sum_k P_k(x) exp(I*k*x)`` of its frequencies
    and each term ``R(x) P_k(x) exp(I*k*x)`` is closed in its own half
    plane by Jordan's lemma ([Ahlfors]_, 4.5.3): the upper one for
    ``k > 0`` (and for the constant term, which must decay at least like
    ``1/x**2``), the lower one for ``k < 0``; every other term must decay
    at least like ``1/x``. Real poles of ``R`` are allowed where the whole integrand
    is regular (the sum of the exponentials vanishes there to the order
    of the pole, as for ``sin(x)**2/x**2``): the real line is then
    indented above them, which leaves the integral of the regular
    integrand unchanged and makes each term an integral along a path
    clear of its poles, so the real poles count for the negative
    frequencies only (no principal values are involved).

    A frequency whose sign the assumptions do not settle splits the
    integral into the cases ``k > 0``, ``k < 0`` and ``k = 0`` (the last
    one by substitution), joined into ``sign`` and ``Abs`` when the
    values are odd or even in the parameter. A parameter of a frequency
    which is not known to be real must be real for the integral to
    converge (a frequency with a nonzero imaginary part makes the
    integrand grow exponentially at one end): it gets the condition
    ``element(s, Reals)``.

    Examples
    ========

    >>> from sympy_extras.core import symbols, oo, I
    >>> from sympy_extras.functions import exp, sin
    >>> from sympy_extras.integrals.residues import oscillatory_integral
    >>> x, a = symbols('x a')
    >>> oscillatory_integral(exp(-I*x)*sin(x)/(x**2 + 1), x, -oo, oo)
    ConditionalValue(I*pi*(1 - exp(2))*exp(-2)/2)
    >>> oscillatory_integral(sin(x)**2/x**2, x, 0, oo)
    ConditionalValue(pi/2)
    >>> oscillatory_integral((x - sin(x))/x**3, x, 0, oo)
    ConditionalValue(pi/4)
    >>> oscillatory_integral(sin(a*x)/x, x, 0, oo)
    ConditionalValue(pi*sign(a)/2, Contains(a, Reals))
    """
    e, lower, upper = to_expr(f), to_expr(a), to_expr(b)
    if not (lower == S.NegativeInfinity and upper == oo) and not (lower == 0 and upper == oo):
        return None
    if isinstance(e, Add):
        # the terms over a common denominator: 1/x**2 - cos(x)/x**2 converges,
        # its terms do not
        joined = attempt(lambda: together(e), _budget(), native=True)
        if joined is None:
            return None
        e = joined
    found = _oscillation(e, x)
    if found is None or not found[2]:
        return None
    value = _oscillatory(e, x, lower == 0, assumptions, 0)
    if value is None:
        # poles which change half plane with the parameters (gaps round,
        # task IC)
        value = crossing_oscillatory_integral(e, x, lower, upper, assumptions)
    return value


def _oscillatory(e: Expr, x: Symbol, half: bool, assumptions: Assumptions,
                 depth: int) -> Optional[ConditionalValue]:
    """:func:`oscillatory_integral` at the depth ``depth`` of the cases of a
    zero frequency."""
    if e == 0:
        return ConditionalValue(S.Zero)
    found = _oscillation(e, x)
    if found is None:
        return None
    spectrum, r, _ = found
    fraction = rational_function(r, x)
    if fraction is None:
        return None
    if not spectrum:
        return ConditionalValue(S.Zero)
    reality = _reality(spectrum, assumptions)
    if reality is None:
        return None
    if half and not _even_spectrum(spectrum, fraction):
        return None
    facts = _with_facts(assumptions, reality)
    signs: dict[Expr, int] = {}
    undecided: list[Expr] = []
    for k in spectrum:
        direction = _frequency_sign(k, facts)
        if direction is not None:
            signs[k] = direction
            continue
        if not k.free_symbols:
            return None
        _, normal = _monic(k)
        if normal not in undecided:
            undecided.append(normal)
    if len(undecided) > _MAX_FREQUENCY_SPLITS:
        return None
    cases: list[tuple[Expr, Boolean]] = []
    for choice in itertools.product((1, -1, 0), repeat=len(undecided)):
        conditions: list[Boolean] = []
        for normal, direction in zip(undecided, choice):
            conditions.append(_frequency_condition(normal, direction))
        condition = and_(*reality, *conditions)
        if isinstance(condition, BooleanFalse):
            continue
        if undecided:
            feasible = attempt(lambda: satisfiable(condition, assumptions), _budget(), native=True)
            if feasible is False:
                continue
        case_facts = _with_facts(assumptions, list(reality) + conditions)
        if 0 in choice:
            value = _zero_frequency_case(e, x, half, undecided, choice, case_facts, depth)
        else:
            value = _signed_case(spectrum, fraction, undecided, choice, signs, half, case_facts, e, x)
        if value is None:
            if undecided and 0 in choice:
                # an isolated value of the parameters left out: the
                # integral stays unevaluated there
                continue
            return None
        cases.append((value, _pruned(condition, assumptions)))
    if not cases:
        return None
    return _joined_cases(cases, undecided, reality, assumptions)


def _pruned(condition: Boolean, assumptions: Assumptions) -> Boolean:
    """The conjunction without the relations which the others imply under
    the assumptions (``a > 1`` for ``a > -1 & a > 1``); the memberships
    in the reals are kept, which the relations imply for the assumptions
    but which say that a complex value is outside the case."""
    if not isinstance(condition, And):
        return condition
    kept = [to_boolean(p) for p in condition.args]
    for part in list(kept):
        if not isinstance(part, Relational):
            continue
        others = [q for q in kept if q != part]
        if others and ask(part, _with_facts(assumptions, others)) is True:
            kept = others
    return and_(*kept)


def _frequency_condition(normal: Expr, direction: int) -> Boolean:
    """``lambda > 0``, ``< 0`` or ``= 0`` for the linear form ``lambda = s +
    rest``, written ``s > -rest`` (``a > b`` rather than ``a - b > 0``)."""
    found = _linear_form(normal)
    assert found is not None and found[1]
    s = found[1][0][0]
    other = expand(add(s, mul(Integer(-1), normal)))
    if direction > 0:
        return gt(s, other)
    if direction < 0:
        return lt(s, other)
    return Eq(s, other)


def _signed_case(spectrum: dict[Expr, Expr], fraction: _Fraction, undecided: Sequence[Expr],
                 choice: Sequence[int], signs: dict[Expr, int], half: bool, facts: list[Boolean],
                 e: Expr, x: Symbol) -> Optional[Expr]:
    """The value in the case where the undecided frequencies have the signs
    ``choice`` (none of them zero)."""
    case_signs = dict(signs)
    for k in spectrum:
        if k in case_signs:
            continue
        c, normal = _monic(k)
        direction = choice[undecided.index(normal)]
        case_signs[k] = direction if c.is_positive else -direction
    locator = _Locator(facts)
    value = _spectrum_value(spectrum, fraction, case_signs, locator)
    if value is None:
        return None
    if half:
        value = mul(value, S.Half)
    checked = _checked(ConditionalValue(_tidy(value, facts)), e, x, S.Zero if half else S.NegativeInfinity, oo,
                       facts, locator, fraction.denominator)
    return None if checked is None else checked.value


def _zero_frequency_case(e: Expr, x: Symbol, half: bool, undecided: Sequence[Expr], choice: Sequence[int],
                         facts: list[Boolean], depth: int) -> Optional[Expr]:
    """The value in a case where some undecided frequencies are zero: each
    solved for its first parameter, substituted, and the integral
    computed again (the other signs of the case among the facts)."""
    if depth >= _MAX_FREQUENCY_DEPTH:
        return None
    current = e
    for normal, direction in zip(undecided, choice):
        if direction != 0:
            continue
        found = _linear_form(normal)
        if found is None or not found[1]:
            return None
        s = found[1][0][0]
        solution = expand(add(s, mul(Integer(-1), normal)))
        current = _replace(current, {s: solution})
        facts = [_replace_boolean(fact, {s: solution}) for fact in facts]
    if _is_bad(current):
        return None
    if not current.has(x):
        return None if current != 0 else S.Zero
    value = _oscillatory(current, x, half, facts, depth + 1)
    if value is None or not isinstance(value.condition, BooleanTrue):
        return None
    return value.value


def _joined_cases(cases: list[tuple[Expr, Boolean]], undecided: Sequence[Expr], reality: Sequence[Boolean],
                  assumptions: Assumptions) -> ConditionalValue:
    """The cases of the signs of the frequencies as one value: ``V(|s|)``
    when the frequency is one parameter ``s`` and the value is even in it,
    ``sign(s)*V(|s|)`` when it is odd, a ``Piecewise`` otherwise."""
    merged: list[tuple[Expr, Boolean]] = []
    for value, condition in cases:
        for n, (other, other_condition) in enumerate(merged):
            if other == value:
                # one case for one value: a >= b rather than a > b and a = b
                merged[n] = (value, _union(other_condition, condition))
                break
        else:
            merged.append((value, condition))
    if len(merged) < len(cases) and len(merged) == 1:
        return ConditionalValue(merged[0][0], merged[0][1])
    covered = or_(*[c for _, c in cases])
    if len(cases) == 1:
        return ConditionalValue(cases[0][0], cases[0][1])
    if len(undecided) == 1 and isinstance(undecided[0], Symbol) and len(cases) == 3:
        s = undecided[0]
        values = {direction: value for (value, _), direction in zip(cases, (1, -1, 0))}
        positive = values[1]
        mirrored = _replace(positive, {s: mul(Integer(-1), s)})
        at_zero = _replace(positive, {s: S.Zero})
        facts = _with_facts(assumptions, list(reality))
        if not _is_bad(at_zero):
            negative_facts = _with_facts(facts, [lt(s, 0)])
            zero_facts = _with_facts(facts, [Eq(s, 0)])
            if _same(values[-1], mirrored, negative_facts) and _same(values[0], at_zero, zero_facts):
                return ConditionalValue(_replace(positive, {s: abs_(s)}), and_(*reality))
            if _same(values[-1], mul(Integer(-1), mirrored), negative_facts) and _same(values[0], S.Zero, zero_facts):
                return ConditionalValue(mul(sign_function(s), _replace(positive, {s: abs_(s)})), and_(*reality))
    if len(merged) < len(cases):
        return ConditionalValue(piecewise(*merged), or_(*[c for _, c in merged]))
    return ConditionalValue(piecewise(*cases), covered)


def _union(first: Boolean, second: Boolean) -> Boolean:
    """``first | second``, with ``s > t | Eq(s, t)`` (inside conjunctions with
    the same other members) written ``s >= t``."""
    first_parts = [to_boolean(p) for p in first.args] if isinstance(first, And) else [first]
    second_parts = [to_boolean(p) for p in second.args] if isinstance(second, And) else [second]
    common = [p for p in first_parts if p in second_parts]
    one = [p for p in first_parts if p not in common]
    other = [p for p in second_parts if p not in common]
    if len(one) == 1 and len(other) == 1:
        strict, equal = (one[0], other[0]) if isinstance(other[0], Eq) else (other[0], one[0])
        if isinstance(equal, Eq) and isinstance(strict, (Gt, Lt)) and equal.args == strict.args:
            lhs, rhs = _expr(strict.args[0]), _expr(strict.args[1])
            joined = ge(lhs, rhs) if isinstance(strict, Gt) else le(lhs, rhs)
            return and_(*common, joined)
    return or_(first, second)


# ---------------------------------------------------------------------------
# 8.: poles which change half plane with the parameters (round 32, task CR1)

#: the most distinct signs of imaginary parts of poles split into cases
_MAX_KERNELS: Final = 2


class _Angles:
    """The trigonometric and hyperbolic functions of the parameters in the
    coefficients of a rational function written through ``W = exp(I*g*v)``
    (``H = exp(g*v)`` for the hyperbolic ones), ``g`` the greatest common
    rational divisor of the multiples of one argument ``v``: ``cos(2*a)`` is
    ``(W**2 + W**-2)/2`` with ``W = exp(I*a)``, so that the polynomials
    factor over ``QQ(I)[W]`` where their roots in ``cos(2*a)`` are nested
    radicals."""

    def __init__(self) -> None:
        self.forward: Final[dict[Basic, Basic]] = {}
        self.back: Final[dict[Basic, Basic]] = {}

    @staticmethod
    def of(coefficients: Sequence[Expr]) -> Optional[_Angles]:
        nodes: list[Expr] = []
        for c in coefficients:
            for node in c.atoms(Sin, Cos, Sinh, Cosh):
                if isinstance(node, Expr) and node not in nodes:
                    nodes.append(node)
        multiples: dict[tuple[bool, Expr], list[Fraction]] = {}
        parts: dict[Expr, tuple[bool, Expr, Fraction]] = {}
        for node in nodes:
            coefficient, v = _expr(node.args[0]).as_coeff_Mul()
            if not isinstance(coefficient, Rational) or coefficient == 0 or not v.free_symbols or v.has(I):
                return None
            trigonometric = isinstance(node, (Sin, Cos))
            multiple = Fraction(coefficient.p, coefficient.q)
            multiples.setdefault((trigonometric, v), []).append(multiple)
            parts[node] = (trigonometric, v, multiple)
        angles = _Angles()
        bases: dict[tuple[bool, Expr], tuple[Dummy, Fraction]] = {}
        for key, found in multiples.items():
            g = Fraction(0)
            for multiple in found:
                g = Fraction(math.gcd(g.numerator * multiple.denominator, multiple.numerator * g.denominator),
                             g.denominator * multiple.denominator)
            # half the common angle: the roots of x**4 + 2*x**2*cos(2*a) + 1
            # are I*exp(I*a) and its relatives, rational in exp(I*a) but not
            # in exp(2*I*a)
            g = g / 2
            w = _fresh('w')
            bases[key] = (w, g)
            trigonometric, v = key
            exponent = mul(Rational(g.numerator, g.denominator), v)
            angles.back[w] = exp(mul(I, exponent)) if trigonometric else exp(exponent)
        for node, (trigonometric, v, multiple) in parts.items():
            w, g = bases[(trigonometric, v)]
            ratio = multiple / g
            assert ratio.denominator == 1
            n = ratio.numerator
            up, down = pow(w, Integer(n)), pow(w, Integer(-n))
            if isinstance(node, (Cos, Cosh)):
                angles.forward[node] = mul(add(up, down), S.Half)
            elif isinstance(node, Sin):
                angles.forward[node] = mul(add(up, mul(Integer(-1), down)), pow(mul(Integer(2), I), Integer(-1)))
            else:
                angles.forward[node] = mul(add(up, mul(Integer(-1), down)), S.Half)
        return angles


def _split_poles(q: _Polynomial) -> Optional[list[_Pole]]:
    """The roots of ``q`` from its factors over ``QQ(I)`` with the
    parameters among the coefficients: linear factors and quadratics
    (whose discriminant is left under a square root); ``None`` for a
    higher factor or when the factorisation fails."""
    x = q.x
    factored = attempt(lambda: factor(q.as_expr(), gaussian=True), _budget(), native=True)
    if factored is None:
        return None
    found: list[_Pole] = []
    for part in Mul.make_args(factored):
        base, multiplicity = part, 1
        if isinstance(part, Pow) and isinstance(part.exp, Integer) and part.exp.p > 0:
            base, multiplicity = part.base, part.exp.p
        if not base.has(x):
            continue
        p = _Polynomial.from_expr(base, x)
        if p is None or p.degree() > 2:
            return None
        if p.degree() == 1:
            c1, c0 = p.coefficients
            found.append(_Pole(cancel(mul(Integer(-1), c0, pow(c1, Integer(-1)))), multiplicity))
            continue
        c2, c1, c0 = p.coefficients
        root = sqrt(expand(add(pow(c1, Integer(2)), mul(Integer(-4), c2, c0))))
        for s in (1, -1):
            found.append(_Pole(cancel(mul(add(mul(Integer(-1), c1), mul(Integer(s), root)),
                                          pow(mul(Integer(2), c2), Integer(-1)))), multiplicity))
    if sum(p.multiplicity for p in found) != q.degree():
        return None
    return found


def _clean(e: Expr) -> bool:
    """Whether ``e`` is free of ``I``, of ``arg`` and ``atan2`` (the sign of
    the imaginary part of ``sqrt(b**2 - 1)`` came out as
    ``sin(atan2(0, b**2 - 1)/2)``, undefined at ``b = 1``) and of
    ``re``/``im`` of anything but a symbol."""
    if e.has(I) or e.has(Arg) or e.has(Atan2):
        return False
    for node in e.atoms(Re, Im):
        if not isinstance(node.args[0], Symbol):
            return False
    return True


def _positive_factor(e: Expr, assumptions: Assumptions) -> bool:
    """Whether the factor ``e`` of a product is positive for every value of
    the parameters: a positive number, the exponential of a real
    expression, or proved so by ``ask``."""
    if e.is_number:
        return bool(e.is_positive)
    if isinstance(e, Exp) and _clean(_expr(e.args[0])):
        return True
    return ask(gt(e, 0), assumptions) is True


def _imaginary_kernel(point: Expr, angles: _Angles, assumptions: Assumptions) -> Optional[tuple[int, Expr]]:
    """``(s, kappa)`` with ``Im(point) = s * kappa * (a positive factor)``,
    ``kappa`` a real expression of the parameters (the real ones as they
    are, the others through ``re`` and ``im``) or ``1``; ``None`` when no
    such form is found."""
    value = _replace(point, angles.back)
    parameters = _sorted_symbols(value.free_symbols)
    reals: dict[Basic, Basic] = {}
    for s in parameters:
        if s.is_extended_real or ask(element(s, Reals), assumptions):
            reals[s] = _fresh(s.name, real=True)
    back: dict[Basic, Basic] = {d: s for s, d in reals.items()}
    replaced = _replace(value, reals)
    budget = None if settings.timeout is None else settings.timeout / 8
    imaginary = attempt(lambda: expand(im(replaced), complex=True), budget, native=True)
    if imaginary is None or not _clean(imaginary):
        return None
    current = imaginary
    simpler = attempt(lambda: simplify(trigsimp(current)), budget, native=True)
    if simpler is not None and _size(simpler) <= _size(imaginary):
        imaginary = simpler
    if not _clean(imaginary):
        return None
    if imaginary == 0:
        return (0, S.One)
    numerator, denominator = imaginary.as_numer_denom()
    sign = 1
    kept: list[Expr] = []
    for factor_ in list(Mul.make_args(numerator)) + list(Mul.make_args(denominator)):
        if factor_.is_number:
            if factor_.is_negative:
                sign = -sign
            elif not factor_.is_positive:
                return None
            continue
        if _positive_factor(factor_, assumptions):
            continue
        kept.append(factor_)
    kernel = _replace(mul(*kept), back)
    if kernel.could_extract_minus_sign():
        kernel, sign = mul(Integer(-1), kernel), -sign
    return (sign, kernel)


def _angle_value(value: Expr, angles: _Angles, assumptions: Assumptions) -> Expr:
    """The value back in the parameters, the exponentials of the angles
    rewritten as trigonometric functions when that is smaller."""
    restored = _replace(value, angles.back)
    if not angles.back:
        return _tidy(restored, assumptions)
    budget = None if settings.timeout is None else settings.timeout / 8
    rewritten = attempt(lambda: simplify(restored.rewrite(Cos)), budget, native=True)
    if rewritten is not None and _size(rewritten) <= _size(restored):
        restored = rewritten
    return _tidy(restored, assumptions)


def crossing_poles_integral(f: ExprLike, x: Symbol, a: ExprLike, b: ExprLike,
                            assumptions: Assumptions = None) -> Optional[ConditionalValue]:
    """``Integral(R(x), (x, -oo, oo))`` for a rational ``R`` with
    ``deg Q >= deg P + 2`` whose poles move between the half planes with
    the parameters (which may be complex), as cases of the signs of the
    imaginary parts of the poles; over ``(0, oo)`` for an even ``R``.

    The trigonometric and hyperbolic functions of the parameters in the
    coefficients are written through ``W = exp(I*v)`` first, so that the
    denominator splits over ``QQ(I)[W]`` (``x**4 + 2*x**2*cos(2*a) + 1``
    is ``(x - I*W)*(x + I*W)*(W*x - I)*(W*x + I)``). The imaginary part of
    each pole is a positive factor times a real kernel (``cos(re(a))``
    for ``I*exp(I*a)``), and in each case of the signs of the kernels the
    poles of the upper half plane are known: the value there is
    ``2*pi*I`` times the sum of their residues ([Ahlfors]_, 4.5.3). The
    cases cover every value of the parameters except those where a pole
    is real, where the integral diverges (the condition is exactly the
    convergence of the integral).

    Examples
    ========

    >>> from sympy_extras.core import symbols, oo
    >>> from sympy_extras.functions import cos
    >>> from sympy_extras.integrals.residues import crossing_poles_integral
    >>> x, a = symbols('x a')
    >>> crossing_poles_integral(x**2/(x**4 + 2*x**2*cos(2*a) + 1), x, 0, oo)
    ConditionalValue(Piecewise((pi/(4*cos(a)), cos(re(a)) > 0), (-pi/(4*cos(a)), cos(re(a)) < 0)), (cos(re(a)) > 0) | (cos(re(a)) < 0))
    >>> crossing_poles_integral(1/(x**2 + a**2), x, -oo, oo)
    ConditionalValue(Piecewise((pi/a, re(a) > 0), (-pi/a, re(a) < 0)), (re(a) > 0) | (re(a) < 0))
    """
    e, lower, upper = to_expr(f), to_expr(a), to_expr(b)
    half = lower == 0 and upper == oo
    if not half and not (lower == S.NegativeInfinity and upper == oo):
        return None
    fraction = rational_function(e, x)
    if fraction is None or fraction.excess < 2 or not fraction.denominator.coeffs():
        return None
    if not any(c.free_symbols for c in fraction.denominator.coefficients):
        return None
    if half:
        r = fraction.as_expr()
        mirrored = _replace(r, {x: mul(Integer(-1), x)})
        even = attempt(lambda: cancel(add(mirrored, mul(Integer(-1), r))), _budget(), native=True)
        if even is None or even != 0:
            return None
    angles = _Angles.of(fraction.numerator.coefficients + fraction.denominator.coefficients)
    if angles is None:
        return None
    converted = rational_function(_replace(fraction.as_expr(), angles.forward), x)
    if converted is None:
        return None
    found = _split_poles(converted.denominator)
    if found is None:
        return None
    kernels: list[Expr] = []
    placed: list[tuple[_Pole, int, int]] = []
    for pole in found:
        kernel = _imaginary_kernel(pole.point, angles, assumptions)
        if kernel is None:
            return None
        s, kappa = kernel
        if s == 0:
            # a pole on the real line for every value of the parameters
            return None
        if kappa == 1:
            placed.append((pole, s, -1))
            continue
        index = next((i for i, k in enumerate(kernels) if k == kappa), None)
        if index is None:
            kernels.append(kappa)
            index = len(kernels) - 1
        placed.append((pole, s, index))
    if len(kernels) > _MAX_KERNELS or not kernels:
        return None
    z = _fresh('z')
    residues: list[Expr] = []
    for pole, _, _ in placed:
        value = _residue(converted, pole, S.One, z)
        if value is None or _is_bad(value):
            return None
        residues.append(value)
    cases: list[tuple[Expr, Boolean]] = []
    for choice in itertools.product((1, -1), repeat=len(kernels)):
        conditions = [gt(k, 0) if c > 0 else lt(k, 0) for k, c in zip(kernels, choice)]
        condition = and_(*conditions)
        if isinstance(condition, BooleanFalse) or ask(condition, assumptions) is False:
            continue
        total: Expr = S.Zero
        for (pole, s, index), residue_ in zip(placed, residues):
            if s * (1 if index < 0 else choice[index]) > 0:
                total = add(total, residue_)
        value = mul(Integer(2), pi, I, total)
        if half:
            value = mul(value, S.Half)
        current = value
        cancelled = attempt(lambda: cancel(current), _budget(), native=True)
        cases.append((_angle_value(value if cancelled is None else cancelled, angles,
                                   _with_facts(assumptions, conditions)), condition))
    if not cases:
        return None
    covered = or_(*[c for _, c in cases])
    if len(cases) == 1 or all(value == cases[0][0] for value, _ in cases[1:]):
        return ConditionalValue(cases[0][0], covered)
    return ConditionalValue(piecewise(*cases), covered)


# ---------------------------------------------------------------------------
# 9.: oscillatory integrals whose poles change half plane with the parameters
# (gaps round, task IC)

class _PlacedPole:
    """A pole with the sign ``s`` and the kernel ``index`` of its imaginary
    part, ``Im(point) = s * kernel * (a positive factor)``; ``index`` -1
    for a pole whose half plane is fixed (the kernel ``1``)."""

    __slots__ = ('pole', 'sign', 'index')

    def __init__(self, pole: _Pole, sign: int, index: int) -> None:
        self.pole: Final[_Pole] = pole
        self.sign: Final[int] = sign
        self.index: Final[int] = index

    def side(self, choice: Sequence[int]) -> int:
        """The sign of the imaginary part in the case ``choice`` of the
        signs of the kernels."""
        return self.sign * (1 if self.index < 0 else choice[self.index])


def _crossing_placements(fraction: _Fraction, angles: _Angles,
                         assumptions: Assumptions) -> Optional[tuple[_Fraction, list[_PlacedPole], list[Expr]]]:
    """The rational function with the trigonometric functions of the
    parameters written through ``angles``, its poles placed by the
    kernels of their imaginary parts (:func:`_imaginary_kernel`; the sign
    ``0`` for a pole on the real line for every value of the parameters),
    and the kernels; ``None`` when a kernel is not found, or there are no
    kernels or too many."""
    converted = rational_function(_replace(fraction.as_expr(), angles.forward), fraction.x)
    if converted is None:
        return None
    found = _split_poles(converted.denominator)
    if found is None:
        return None
    kernels: list[Expr] = []
    placed: list[_PlacedPole] = []
    for pole in found:
        kernel = _imaginary_kernel(pole.point, angles, assumptions)
        if kernel is None:
            return None
        s, kappa = kernel
        if s == 0 or kappa == 1:
            # a pole on the real line for every value of the parameters
            # (the integrand must be regular there), or one whose half
            # plane is fixed
            placed.append(_PlacedPole(pole, s, -1))
            continue
        index = next((i for i, k in enumerate(kernels) if k == kappa), None)
        if index is None:
            kernels.append(kappa)
            index = len(kernels) - 1
        placed.append(_PlacedPole(pole, s, index))
    if not kernels or len(kernels) > _MAX_KERNELS:
        return None
    return converted, placed, kernels


def _crossing_spectrum_value(spectrum: dict[Expr, Expr], fraction: _Fraction, placed: Sequence[_PlacedPole],
                             choice: Sequence[int], signs: dict[Expr, int]) -> Optional[Expr]:
    """``Integral(R(x) sum_k c_k exp(I*k*x), (x, -oo, oo))`` in the case
    ``choice`` of the signs of the kernels: each frequency closed in its
    own half plane (Jordan's lemma, the upper one for ``k >= 0``), the
    poles on the real line for every value of the parameters passed
    above, as in :func:`_spectrum_value`; ``None`` when a term does not
    decay, the integrand is singular at such a pole, or a residue is not
    found."""
    x = fraction.x
    denominator = fraction.denominator
    numerators: dict[Expr, _Polynomial] = {}
    for k, c in spectrum.items():
        numerator = _Polynomial.from_expr(expand(mul(c, fraction.numerator.as_expr())), x)
        if numerator is None:
            return None
        if numerator.is_zero:
            continue
        excess = denominator.degree() - numerator.degree()
        if excess < 1 or (k == 0 and excess < 2):
            return None
        numerators[k] = numerator
    for placed_pole in placed:
        # a real pole: the integrand regular there, and the path indented
        # above it, so that it counts for the negative frequencies only
        if placed_pole.sign == 0 and not _regular_at(numerators, placed_pole.pole):
            return None
    z = _fresh('z')
    total: Expr = S.Zero
    for k, numerator in numerators.items():
        direction = signs[k]
        if direction == 0 and k != 0:
            return None
        term = _Fraction(numerator, denominator, x)
        factor = exp(mul(I, k, z))
        part: Expr = S.Zero
        for placed_pole in placed:
            side = placed_pole.side(choice)
            if (direction >= 0 and side > 0) or (direction < 0 and side <= 0):
                value = _residue(term, placed_pole.pole, factor, z)
                if value is None or _is_bad(value):
                    return None
                part = add(part, value)
        total = add(total, part if direction >= 0 else mul(Integer(-1), part))
    return mul(Integer(2), pi, I, total)


def _zero_frequency_spectrum(spectrum: dict[Expr, Expr], undecided: Sequence[Expr], choice: Sequence[int],
                             fraction: _Fraction) -> Optional[dict[Expr, Expr]]:
    """The spectrum in a case where some undecided frequencies are zero:
    each solved for its first parameter and substituted, the equal
    frequencies merged; ``None`` when that parameter is in the rational
    function too."""
    rule: dict[Basic, Basic] = {}
    for normal, direction in zip(undecided, choice):
        if direction != 0:
            continue
        found = _linear_form(normal)
        if found is None or not found[1]:
            return None
        s = found[1][0][0]
        if fraction.as_expr().has(s):
            return None
        rule[s] = expand(add(s, mul(Integer(-1), normal)))
    merged: dict[Expr, Expr] = {}
    for k, c in spectrum.items():
        key = expand(_replace(k, rule))
        merged[key] = add(merged.get(key, S.Zero), _replace(c, rule))
    return {k: c for k, c in merged.items() if expand(c) != 0}


def _crossing_case(spectrum: dict[Expr, Expr], converted: _Fraction, placed: Sequence[_PlacedPole],
                   kernel_choice: Sequence[int], undecided: Sequence[Expr], choice: Sequence[int],
                   signs: dict[Expr, int], facts: list[Boolean]) -> Optional[Expr]:
    """The value in the case ``kernel_choice`` of the kernels and ``choice``
    of the undecided frequencies."""
    current = spectrum
    if 0 in choice:
        zeroed = _zero_frequency_spectrum(spectrum, undecided, choice, converted)
        if zeroed is None:
            return None
        current = zeroed
    case_signs: dict[Expr, int] = {}
    for k in current:
        if k in signs:
            case_signs[k] = signs[k]
            continue
        if k.free_symbols and all(d != 0 for d in choice):
            c, normal = _monic(k)
            if normal in undecided:
                direction = choice[list(undecided).index(normal)]
                case_signs[k] = direction if c.is_positive else -direction
                continue
        decided = _frequency_sign(k, facts)
        if decided is None:
            return None
        case_signs[k] = decided
    return _crossing_spectrum_value(current, converted, placed, kernel_choice, case_signs)


def crossing_oscillatory_integral(f: ExprLike, x: Symbol, a: ExprLike, b: ExprLike,
                                  assumptions: Assumptions = None) -> Optional[ConditionalValue]:
    """``Integral(R(x) * g(x), (x, -oo, oo))`` for ``g`` as in
    :func:`oscillatory_integral` (products of ``exp(I*k*x + c)``,
    ``sin(k*x + c)``, ``cos(k*x + c)``) and a rational ``R`` whose poles
    change half plane with the parameters, which may be complex; over
    ``(0, oo)`` for an even integrand.

    The two methods combined: the frequencies of undecided sign split
    into cases (their parameters must be real, the condition
    ``element(s, Reals)``: a frequency with a nonzero imaginary part makes
    the integrand grow exponentially at one end), and the imaginary part
    of each pole is a positive factor times a real kernel
    (:func:`crossing_poles_integral`), whose signs give further cases
    (``None`` when the assumptions decide them all: no pole changes half
    plane, the case of :func:`oscillatory_integral`). In
    each case no pole is real and each frequency is closed in its own
    half plane by Jordan's lemma ([Ahlfors]_, 4.5.3): ``2*pi*I`` times the
    residues of ``R(z)*exp(I*k*z)`` in the upper half plane for ``k > 0``,
    ``-2*pi*I`` times those in the lower one for ``k < 0``. The cases
    cover every value of the parameters where the integral converges
    absolutely or by Dirichlet's test, except the values where a kernel
    vanishes: a pole is real there, and the integral diverges unless the
    integrand is regular at it (``x*sin(a*x)/(x**2 - b**2)`` at real ``b``
    with ``sin(a*b) = 0``); those values are left out of the condition
    (the principal value of ``definite_integral(..., principal_value=True)``
    covers the real poles). The isolated values of the parameters come
    first, as cases of their own: a frequency whose zero makes the
    integrand vanish (``Eq(a, 0)``), and the values at which two poles meet
    (``Eq(b, 0)``), computed there (:func:`_isolated_cases`).

    Examples
    ========

    >>> from sympy_extras.core import symbols, oo
    >>> from sympy_extras.functions import cos, sin
    >>> from sympy_extras.integrals.residues import crossing_oscillatory_integral
    >>> x, a, b = symbols('x a b')
    >>> crossing_oscillatory_integral(x*sin(a*x)/(x**2 - b**2), x, 0, oo)
    ConditionalValue(Piecewise((0, Eq(a, 0)), (pi*sign(a)/2, Contains(a, Reals) & Eq(b, 0)), (pi*exp(I*b*Abs(a))*sign(a)/2, Contains(a, Reals) & (im(b) > 0)), (pi*exp(-I*b*Abs(a))*sign(a)/2, Contains(a, Reals) & (im(b) < 0))), Eq(a, 0) | (Contains(a, Reals) & Eq(b, 0)) | (Contains(a, Reals) & (im(b) > 0)) | (Contains(a, Reals) & (im(b) < 0)))
    >>> crossing_oscillatory_integral(cos(2*x)/(x**2 + b**2), x, -oo, oo)
    ConditionalValue(Piecewise((pi*exp(-2*b)/b, re(b) > 0), (-pi*exp(2*b)/b, re(b) < 0)), (re(b) > 0) | (re(b) < 0))
    """
    e, lower, upper = to_expr(f), to_expr(a), to_expr(b)
    half = lower == 0 and upper == oo
    if not half and not (lower == S.NegativeInfinity and upper == oo):
        return None
    if isinstance(e, Add):
        together_ = attempt(lambda: together(e), _budget(), native=True)
        if together_ is None:
            return None
        e = together_
    found = _oscillation(e, x)
    if found is None or not found[2]:
        return None
    spectrum, r, _ = found
    fraction = rational_function(r, x)
    if fraction is None or not any(c.free_symbols for c in fraction.denominator.coefficients):
        return None
    if not spectrum:
        return ConditionalValue(S.Zero)
    reality = _reality(spectrum, assumptions)
    if reality is None:
        return None
    if half and not _even_spectrum(spectrum, fraction):
        return None
    facts = _with_facts(assumptions, reality)
    angles = _Angles.of(fraction.numerator.coefficients + fraction.denominator.coefficients)
    if angles is None:
        return None
    placements = _crossing_placements(fraction, angles, facts)
    if placements is None:
        return None
    converted, placed, kernels = placements
    signs: dict[Expr, int] = {}
    undecided: list[Expr] = []
    for k in spectrum:
        direction = _frequency_sign(k, facts)
        if direction is not None:
            signs[k] = direction
            continue
        if not k.free_symbols:
            return None
        _, normal = _monic(k)
        if normal not in undecided:
            undecided.append(normal)
    if len(undecided) > _MAX_FREQUENCY_SPLITS:
        return None
    choices: list[tuple[tuple[int, ...], list[Boolean], Boolean]] = []
    for kernel_choice in itertools.product((1, -1), repeat=len(kernels)):
        kernel_conditions = [gt(k, 0) if c > 0 else lt(k, 0) for k, c in zip(kernels, kernel_choice)]
        kernel_condition = and_(*kernel_conditions)
        if isinstance(kernel_condition, BooleanFalse) or ask(kernel_condition, facts) is False:
            continue
        choices.append((kernel_choice, kernel_conditions, kernel_condition))
    if len(choices) < 2:
        # no pole changes half plane under the assumptions: the case of
        # oscillatory_integral
        return None
    cases: list[tuple[Expr, Boolean]] = []
    for kernel_choice, kernel_conditions, kernel_condition in choices:
        kernel_facts = _with_facts(facts, kernel_conditions)
        frequency_cases: list[tuple[Expr, Boolean]] = []
        for choice in itertools.product((1, -1, 0), repeat=len(undecided)):
            conditions = [_frequency_condition(normal, direction) for normal, direction in zip(undecided, choice)]
            condition = and_(*reality, *conditions)
            if isinstance(condition, BooleanFalse):
                continue
            case_facts = _with_facts(kernel_facts, conditions)
            value = _crossing_case(spectrum, converted, placed, kernel_choice, undecided, choice, signs, case_facts)
            if value is None:
                if undecided and 0 in choice:
                    continue
                return None
            if half:
                value = mul(value, S.Half)
            current = value
            cancelled = attempt(lambda: cancel(current), _budget(), native=True)
            tidied = _angle_value(value if cancelled is None else cancelled, angles, case_facts)
            frequency_cases.append((tidied, _pruned(condition, assumptions)))
        if not frequency_cases:
            continue
        joined = _joined_cases(frequency_cases, undecided, reality, kernel_facts)
        branches = joined.cases()
        for value, condition in [(joined.value, joined.condition)] if branches is None else branches:
            cases.append((value, and_(condition, kernel_condition)))
    if not cases:
        return None
    isolated = _isolated_cases(e, x, lower, upper, fraction, undecided, cases, assumptions)
    if isolated is None:
        return None
    cases = isolated
    if len(cases) == 1:
        return ConditionalValue(cases[0][0], cases[0][1])
    return ConditionalValue(piecewise(*cases), or_(*[c for _, c in cases]))


_MAX_ISOLATED: Final = 6


def _single_root(k: Expr) -> Optional[tuple[Symbol, Expr]]:
    """``(s, v)`` when ``k == c*(s - v)`` for a parameter ``s`` and
    numbers ``c != 0`` and ``v``."""
    symbols = sorted(k.free_symbols, key=lambda t: str(t))
    if len(symbols) != 1 or not isinstance(symbols[0], Symbol):
        return None
    s = symbols[0]
    slope = expand(k.diff(s))
    offset = expand(add(k, mul(Integer(-1), slope, s)))
    if slope.free_symbols or offset.free_symbols or slope == 0:
        return None
    return s, mul(Integer(-1), offset, pow(slope, Integer(-1)))


def _merging_values(fraction: _Fraction, x: Symbol) -> Optional[list[tuple[Symbol, Expr]]]:
    """The values of a parameter alone at which two poles of the
    fraction meet: the roots of the factors of one parameter of the
    discriminant of its squarefree denominator; ``None`` when there are
    too many, or a root is not found exactly."""
    denominator = fraction.denominator.as_expr()
    factors = attempt(lambda: sqf_list(denominator, x), _budget(), native=True)
    if factors is None:
        return None
    found: list[tuple[Symbol, Expr]] = []
    for factor_, _ in factors[1]:
        if Poly(factor_, x).degree() < 2:
            continue
        current = factor_
        d = attempt(lambda: discriminant(current, x), _budget(), native=True)
        if d is None:
            return None
        listed = attempt(lambda: factor_list(d), _budget(), native=True)
        if listed is None:
            return None
        for part, _ in listed[1]:
            symbols = sorted(part.free_symbols, key=lambda t: str(t))
            if len(symbols) != 1 or not isinstance(symbols[0], Symbol):
                continue
            s = symbols[0]
            values = roots(part, s)
            if not isinstance(values, dict) or sum(values.values()) != Poly(part, s).degree():
                return None
            for v in values:
                if (s, v) not in found:
                    found.append((s, v))
    if len(found) > _MAX_ISOLATED:
        return None
    return found


def _isolated_cases(e: Expr, x: Symbol, lower: Expr, upper: Expr, fraction: _Fraction, undecided: list[Expr],
                    cases: list[tuple[Expr, Boolean]],
                    assumptions: Assumptions) -> Optional[list[tuple[Expr, Boolean]]]:
    """The cases of :func:`crossing_oscillatory_integral` with those of
    the isolated values of the parameters first: a frequency ``c*(s -
    v)`` whose value ``s = v`` makes the integrand vanish (``0`` for every
    value of the others), and the values of a parameter at which two poles
    meet (the discriminant of the denominator), the integral there by
    :func:`oscillatory_integral` of the integrand at that value. Where such
    a value is not found and the generic value divides by zero at it, the
    value is left out of the conditions of those cases (``Ne``)."""
    first: list[tuple[Expr, Boolean]] = []
    kept = list(cases)
    for normal in undecided:
        root = _single_root(normal)
        if root is None:
            continue
        s, v = root
        at = _replace(e, {s: v})
        if at == 0:
            first.append((S.Zero, eq(s, v)))
    merging = _merging_values(fraction, x)
    if merging is None:
        return None
    for s, v in merging:
        merged = _replace(e, {s: v})
        found = attempt(lambda: oscillatory_integral(merged, x, lower, upper, assumptions), _budget(), native=True)
        if found is not None:
            branches = found.cases()
            for value, condition in [(found.value, found.condition)] if branches is None else branches:
                first.append((value, and_(eq(s, v), condition)))
            continue
        kept = [(value, condition if _covers_regularly(value, condition, s, v) else and_(condition, ne(s, v)))
                for value, condition in kept]
    return first + kept


def _covers_regularly(value: Expr, condition: Boolean, s: Symbol, v: Expr) -> bool:
    """Whether the case ``(value, condition)`` may stand at ``s = v``:
    the condition does not hold there, or the value does not divide by
    zero there."""
    at = to_boolean(condition._xreplace_evaluated({s: v}))
    if isinstance(at, BooleanFalse):
        return True
    return not _replace(value, {s: v}).has(S.NaN, S.ComplexInfinity)


def residue_integral(f: ExprLike, x: Symbol, a: ExprLike, b: ExprLike,
                     assumptions: Assumptions = None) -> Optional[ConditionalValue]:
    """``Integral(f, (x, a, b))`` by the residue theorem when ``f`` is one
    of the families of the module documentation; ``None`` otherwise.

    Parameters
    ==========

    f : Expr
    x : Symbol
    a, b : Expr
        The bounds: ``(-oo, oo)``, ``(0, oo)``, a range of length
        ``2*pi*k``, or a finite range for a rational function with
        numbers, not all real, for coefficients
        (:func:`finite_rational_integral`).
    assumptions : Boolean or list of Booleans, optional
        Assumptions on the parameters, used to place the poles.

    Returns
    =======

    A :class:`~.conditions.ConditionalValue`: the value and the condition
    on the parameters (the sign of ``k`` in a Fourier integral, the
    convergence conditions on the exponent of a power).

    Examples
    ========

    >>> from sympy_extras.core import symbols, oo, pi, I
    >>> from sympy_extras.functions import sin, log
    >>> from sympy_extras.integrals.residues import residue_integral
    >>> x = symbols('x')
    >>> residue_integral(x*sin(x)/(x**2 + 1), x, -oo, oo)
    ConditionalValue(pi*exp(-1))
    >>> residue_integral(log(x)**2/(x**2 + 1), x, 0, oo)
    ConditionalValue(pi**3/8)
    >>> residue_integral(1/(5 + 3*sin(x)), x, 0, 2*pi)
    ConditionalValue(pi/2)
    >>> residue_integral(1/(x**2 + 1), x, 0, 1) is None
    True
    >>> residue_integral(1/(x - I)**2, x, 0, 1)
    ConditionalValue(-1/2 + I/2)
    """
    e, lower, upper = to_expr(f), to_expr(a), to_expr(b)
    if not e.has(x):
        return None
    constant, rest = e.as_independent(x, as_Add=False)
    if constant != 1:
        found = residue_integral(rest, x, lower, upper, assumptions)
        return None if found is None else found.scaled(constant)
    oscillating = any(node.has(x) for node in rest.atoms(Exp, Sin, Cos))
    if lower == S.NegativeInfinity and upper == oo:
        if oscillating:
            found = fourier_integral(rest, x, assumptions)
            if found is None:
                found = oscillatory_integral(rest, x, lower, upper, assumptions)
            return found
        found = real_line_integral(rest, x, assumptions)
        if found is None:
            found = crossing_poles_integral(rest, x, lower, upper, assumptions)
        return found
    if lower == 0 and upper == oo:
        if oscillating:
            found = fourier_integral(rest, x, assumptions, half=True)
            if found is None:
                found = oscillatory_integral(rest, x, lower, upper, assumptions)
            return found
        if rest.has(*_TRIGONOMETRIC):
            # trigonometric functions of the parameters only: poles which
            # change half plane with them
            if rest.is_rational_function(x) is True:
                return crossing_poles_integral(rest, x, lower, upper, assumptions)
            return None
        found = keyhole_integral(rest, x, assumptions)
        if found is None:
            found = crossing_poles_integral(rest, x, lower, upper, assumptions)
        return found
    if lower.is_number and upper.is_number and lower.is_finite and upper.is_finite \
            and rest.is_rational_function(x) is True:
        return finite_rational_integral(rest, x, lower, upper, assumptions)
    if lower.is_number and upper.is_number and _periods(lower, upper) is not None:
        return period_integral(rest, x, lower, upper, assumptions)
    return None
