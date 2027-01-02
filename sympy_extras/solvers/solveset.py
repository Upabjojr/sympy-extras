"""SymPy's ``solveset`` of one relation in one unknown over the real or
the complex numbers, on the objects of the core.

:func:`solveset` returns the solution set of a relation for ``x`` in a
domain, a :class:`~sympy_extras.sets.conditionset.ConditionSet` of the
relation when it is not solved (SymPy's answer then). The cases are those
of SymPy's ``_solveset`` which the callers of this package meet:

* over the reals, a relation rational in ``x`` with numbers as
  coefficients: the roots of the numerator (all of them, in radicals),
  the real ones told apart exactly or by reliable values (a real
  polynomial has its non-real roots in conjugate pairs, so that an
  isolated root with a negligible imaginary part is real), and the signs
  between the real roots for an inequality; with parameters, the roots
  of an equation (those not real for every value of the parameters
  intersected with the reals), a linear inequality whose coefficient has
  a known sign and the even binomials ``x**(2k) op c``;
* over the reals, a transcendental relation by
  :func:`~sympy_extras.solvers.transcendental.solve_transcendental` (its
  polynomial relations with constant coefficients solved by the case
  above), and an equation without trigonometric or hyperbolic functions
  of ``x`` by :func:`~sympy_extras.solvers.solvers.solve_equation`, its
  real candidates checked;
* over the complex numbers, a rational equation (the roots of the
  numerator which are not roots of the denominator), an equation
  ``g(a*x + b) = c`` for an exponential, a trigonometric or a hyperbolic
  function ``g`` (the inverse images, SymPy's ``_invert_complex``, as
  images of the integers; for an argument ``u(x)`` which is not linear,
  ``u(x) = v + n*p`` solved as an equation of its own, so that
  ``exp(exp(x)) = 1`` gives the images ``log(2*I*pi*n) + 2*I*pi*k`` of
  the pairs of integers with ``n != 0``; ``tan`` and ``tanh`` do not
  take the values ``±I`` and ``±1``), an equation rational in
  trigonometric and hyperbolic functions of linear arguments written with
  exponentials (SymPy's ``_solve_trig1``: ``sin(x) = cos(x)``), an
  equation ``(a*x + b)*exp(c*x + d) + e = 0`` or ``a*x + b + e*exp(c*x +
  d) = 0`` by all the branches of Lambert's function (not SymPy's, which
  leaves a ``ConditionSet``), a sum of logarithms of rational functions
  (the roots of their product at which the principal logarithms add up to
  the right side, not to it plus ``2*I*pi*k``), and an algebraic equation
  by :func:`~sympy_extras.solvers.solvers.solve_equation` with the
  candidates which provably fail dropped (rational powers of several bases
  among them, with their principal values).

A root which ``solve_equation`` gives under a condition on the
parameters (``a**2`` for ``sqrt(x) = a``, where ``a = 0`` or ``-pi/2 <
arg(a) <= pi/2``) is the ``ConditionSet`` of that root under its
condition, as Mathematica's ``ConditionalExpression`` (the equation was
left unsolved before, docs/conventions.md).

Over the reals the functions are the real ones (the logarithm of a
positive number, the root of a nonnegative one), and a value which they
are inverted at must be real: with a parameter which is not known to
be, the solutions come under the condition that it is,
``ConditionSet(x, Eq(im(a), 0), {exp(a)})`` for ``log(x) = a`` (it was
``Intersection({exp(a)}, Interval.open(0, oo))``, which is ``{1}`` at
``a = 2*I*pi``). An equation ``f(u(x)) = c`` for a function ``f`` which
is inverted on a range only comes under the condition of the range:
``ConditionSet(x, (-pi/2 <= r) & (r <= pi/2), {sin(r)})`` for
``asin(x) = r`` (SymPy's ``{sin(r)}`` holds for no other ``r``:
``asin(sin(2))`` is ``pi - 2``), ``{cosh(r)}`` under ``r >= 0`` for
``acosh(x) = r``, ``{-r, r}`` under ``r >= 0`` for ``Abs(x) = r``, the
two images of the integers under ``-1 <= r <= 1`` for ``sin(x) = r``,
the two real branches of Lambert's function by their ranges (the other
branches have no real value: ``EmptySet``), and the power ``x**s = r``
with a real exponent by the sign of ``x``, with another exponent by the
multiples of ``pi`` at which the principal power is real. An equation
with ``Abs``, ``sign``, ``Max``, ``Min``, ``Heaviside`` or ``Piecewise``
of real expressions and the unknown beside them (``Abs(x) + x = r``,
``x*Abs(x) = r``) is solved by cases on their signs, each solution under
the condition that it lies in its region
(:mod:`~sympy_extras.solvers.transcendental`).

The module imports no SymPy. It is a port of parts of SymPy's
``sympy/solvers/solveset.py``.

Examples
========

>>> from sympy_extras.core import Eq, Symbol, sqrt, I
>>> from sympy_extras.functions import cos, sinh
>>> from sympy_extras.sets import Reals, Complexes
>>> from sympy_extras.solvers.solveset import solveset
>>> x = Symbol('x')
>>> solveset(Eq(x**2*(sqrt(2) - 1)**2 - 1, 0), x, Reals)
{-sqrt(-1/(-3 + 2*sqrt(2))), sqrt(-1/(-3 + 2*sqrt(2)))}
>>> solveset(x**2 - 2 > sqrt(2), x, Reals)
Union(Interval.open(-oo, -sqrt(sqrt(2) + 2)), Interval.open(sqrt(sqrt(2) + 2), oo))
>>> solveset(Eq(sinh(x), I), x, Complexes)
ImageSet(Lambda(_n, 2*_n*I*pi + I*pi/2), Integers)
>>> solveset(Eq(x, cos(x)), x, Reals)
ConditionSet(x, Eq(x, cos(x)), Reals)
"""
# ---------------------------------------------------------------------
# PORTED FROM SYMPY: sympy/solvers/solveset.py (_solveset, _invert_complex,
# _solve_as_rational, _solve_radical, _transolve) (SymPy 1.14)
# Copyright (c) 2006-2023 SymPy Development Team. BSD 3-clause license,
# see sympy_extras/LICENSE-SymPy.
# Changes: strict typing; one relation; the real roots told apart by
# reliable values; the transcendental relations by the native
# solve_transcendental; a ConditionSet instead of NotImplementedError;
# _solve_trig1 through the native exponential polynomials.
# ---------------------------------------------------------------------
from __future__ import annotations

import math
from typing import Callable, Optional, Union as TUnion

from sympy_extras.core.parameters import evaluating
from sympy_extras._timeout import attempt
from sympy_extras.core.add import Add
from sympy_extras.core.basic import Basic
from sympy_extras.core.containers import Tuple
from sympy_extras.core.expr import Expr, ExprLike, as_expr, to_expr
from sympy_extras.core.function import Application, diff
from sympy_extras.core.logic import And, Boolean, BooleanFalse, BooleanTrue, Or, and_, to_boolean
from sympy_extras.core.mul import Mul
from sympy_extras.core.numbers import ComplexInfinity, I, Integer, NaN, NegativeInfinity, Rational, oo, pi
from sympy_extras.core.power import Pow
from sympy_extras.core.relational import Eq, Ne, Relational, eq
from sympy_extras.core.symbol import Dummy, Symbol
from sympy_extras.functions.elementary.exponential import Exp, log
from sympy_extras.functions.elementary.piecewise import ExprCondPair, Piecewise
from sympy_extras.sets.conditionset import condition_set
from sympy_extras.sets.fancysets import Complexes, ComplexesClass, Integers, IntegersClass, image_set
from sympy_extras.sets.sets import (EmptySet, Reals, RealsClass, Set, complement, finite_set, intersection,
    interval, union)
from sympy_extras.settings import settings

__all__ = ['solveset', 'real_polynomial_solutions']

_ZERO = Integer(0)
_ONE = Integer(1)


def _expr(b: Basic) -> Expr:
    return as_expr(b)


def _fraction(f: Expr) -> tuple[Expr, Expr]:
    from sympy_extras.polys.rationaltools import together
    from sympy_extras.simplify.radsimp import fraction
    return fraction(together(f))


def _cancelled_denominators(f: Expr, x: Symbol, denominator: Expr) -> list[Expr]:
    """The parts of the bases of the negative powers of ``f`` with ``x``
    in them which are not factors of ``denominator`` (the denominator of
    ``f`` brought together, where ``x**2/x`` became ``x``), and the
    arguments of its logarithms with ``x`` in them, which expanding may
    have cancelled (``log(x) - log(2*x) + log(2)`` is 0, but not at
    ``x = 0``, sympy/sympy#31254): ``f`` is not defined where they vanish
    either."""
    from sympy_extras.functions.elementary.exponential import Log
    from sympy_extras.polys.polytools import cancel
    found: list[Expr] = []
    for lg in f.atoms(Log):
        if isinstance(lg, Log) and lg.has(x):
            argument = as_expr(lg.args[0])
            if argument not in found:
                found.append(argument)
    for p in f.atoms(Pow):
        if not (isinstance(p, Pow) and p.base.has(x) and not p.exp.has(x) and p.exp.is_negative is True):
            continue
        base = p.base
        if denominator.has(x):
            # (the part of the base which is not a factor of the denominator)
            quotient = attempt(lambda: cancel(base/denominator), settings.timeout, native=True)
            if quotient is not None:
                base = _fraction(quotient)[0]
        if base.has(x) and base not in found:
            found.append(base)
    return found


def _without_hidden_zeros(e: Expr, x: Symbol, coefficients: dict[int, Expr]) -> Expr:
    """The polynomial ``e`` in ``x`` written from ``coefficients``, those of
    :func:`~sympy_extras.solvers.solvers._coefficients`, when a term of its
    expansion has a coefficient which they dropped, zero without being
    written 0 (:func:`~sympy_extras._numeric.vanishes`), or when ``e`` has
    ``x`` and they have no power of it; ``e`` itself otherwise. The roots
    were those of ``e`` with the term, or the zero test that of ``e``:
    ``((1 + I)**2 - 2*I)*x - 1 = 0``, with no solution, and ``(sin(a)**2 +
    cos(a)**2 - 1)*x**2 + x - 1 = 0`` over the reals, with the solution 1,
    were left unsolved (``ConditionSet``; known bugs, batch 39)."""
    from sympy_extras.core.add import add
    from sympy_extras.core.function import expand
    from sympy_extras.core.mul import mul
    from sympy_extras.core.power import pow
    expanded = expand(e)
    degrees: set[int] = set()
    for t in (expanded.args if isinstance(expanded, Add) else (expanded,)):
        k = _expr(t).as_coeff_exponent(x)[1]
        if isinstance(k, Integer):
            degrees.add(int(k.p))
    if degrees <= set(coefficients) and (max(coefficients, default=0) > 0 or not e.has(x)):
        return e
    return add(*[mul(c, pow(x, Integer(k))) for k, c in sorted(coefficients.items())])


def _polynomial_without_hidden_zeros(e: Expr, x: Symbol) -> Expr:
    """:func:`_without_hidden_zeros` of ``e`` when it is a polynomial in
    ``x``, ``e`` otherwise."""
    from .solvers import _coefficients
    coefficients = _coefficients(e, x)
    if coefficients is None or any(c.has(x) for c in coefficients.values()):
        return e
    return _without_hidden_zeros(e, x, coefficients)


def _flipped(op: str) -> str:
    return {'<': '>', '<=': '>=', '>': '<', '>=': '<=', '==': '==', '!=': '!='}[op]


def _expanded_numbers(found: list[Expr]) -> list[Expr]:
    """The roots which are numbers written ``a + b*I`` (SymPy's
    ``_solve_as_poly`` applies ``expand_complex`` to them): the formulas
    of Ferrari put a square root on its branch cut, where a numerical
    evaluation picks either branch."""
    if any(r.free_symbols for r in found):
        return [_distributed(r) if r.as_numer_denom()[1] != _ONE else r for r in found]
    from sympy_extras.core.function import expand_complex
    return [expand_complex(r) for r in found]


def _distributed(r: Expr) -> Expr:
    """A root with parameters with its quotient distributed when that is
    shorter, as SymPy's ``roots_quadratic`` writes it:
    ``-k - k/sqrt(c)`` for ``(-k*sqrt(c) - k)/sqrt(c)`` (the assumptions
    decide the short form much faster at the points of a solution set)."""
    from sympy_extras.core.function import count_ops, expand_mul
    candidate = expand_mul(r)
    shorter = count_ops(candidate)
    longer = count_ops(r)
    if isinstance(shorter, Integer) and isinstance(longer, Integer) and shorter.p < longer.p:
        return candidate
    return r


# ---------------------------------------------------------------------------
# the real roots

def _numeric(e: Expr) -> Optional[complex]:
    if not settings.numerical_checks:
        return None
    from sympy_extras._numeric import reliable_complex
    return attempt(lambda: reliable_complex(e, settings.precision), settings.timeout, native=True)


def _real_roots(found: list[Expr], real_coefficients: bool) -> Optional[tuple[list[Expr], list[Expr]]]:
    """The real roots among all the distinct roots of a polynomial, and
    those undecided; ``None`` when a value is not reliable. A root is real
    by the assumptions, or when its imaginary part is negligible and no
    other root lies near it (the conjugate of a non-real root of a real
    polynomial is another root)."""
    real: list[Expr] = []
    undecided: list[Expr] = []
    values: list[Optional[complex]] = [None if r.is_real is not None else _numeric(r) for r in found]
    tolerance = 10.0**(-(settings.precision//2))
    for r, value in zip(found, values):
        if r.is_real is True:
            real.append(r)
            continue
        if r.is_real is False:
            continue
        if value is None:
            undecided.append(r)
            continue
        if abs(value.imag) > tolerance*max(1.0, abs(value)):
            continue
        isolated = all(other is None or other is value or abs(other - value) > 4*tolerance*max(1.0, abs(value))
                       for other in values)
        if real_coefficients and isolated:
            real.append(r)
        else:
            undecided.append(r)
    return real, undecided


def _sorted_real(points: list[Expr]) -> Optional[list[Expr]]:
    """The real numbers in increasing order (by certified comparisons)."""
    from sympy_extras.solvers.isolation import compare_points
    result: list[Expr] = []
    for p in points:
        position = 0
        while position < len(result):
            s = compare_points(p, result[position])
            if s is None:
                return None
            if s < 0:
                break
            position += 1
        result.insert(position, p)
    return result


def _sign_at(f: Expr, x: Symbol, point: Expr) -> Optional[int]:
    from sympy_extras.assumptions.analysis import certified_sign
    value = f.subs(x, point)
    if not isinstance(value, Expr):
        return None
    s = certified_sign(value)
    return None if s is None else int(s)


def _sample(p: Expr, q: Expr) -> Optional[Expr]:
    """A rational point between two real numbers (or beyond one of them
    when the other is infinite)."""
    from sympy_extras.solvers.isolation import point_between
    return point_between(p, q)


def real_polynomial_solutions(f: Expr, x: Symbol, op: str) -> Optional[Set]:
    """The real solutions of ``f op 0`` for ``f`` rational in ``x`` with
    numbers as coefficients (all the roots of the numerator found, the
    real ones decided); ``None`` otherwise.

    >>> from sympy_extras.core import Symbol, sqrt, pi
    >>> from sympy_extras.solvers.solveset import real_polynomial_solutions
    >>> x = Symbol('x')
    >>> real_polynomial_solutions(x**3 - pi, x, '==')
    {pi**(1/3)}
    >>> real_polynomial_solutions(x**2 - sqrt(2), x, '<')
    Interval.open(-2**(1/4), 2**(1/4))
    """
    from .solvers import _coefficients, _polynomial_roots
    numerator, denominator = _fraction(f)
    if numerator.free_symbols - {x} or denominator.free_symbols - {x}:
        return None
    coefficients = _coefficients(numerator, x)
    den_coefficients = _coefficients(denominator, x)
    if coefficients is None or den_coefficients is None:
        return None
    if not coefficients:
        return Reals if op in ('==', '<=', '>=') else EmptySet
    numerator = _without_hidden_zeros(numerator, x, coefficients)
    degree = max(coefficients)
    real_coefficients = all(c.is_real is True for c in list(coefficients.values()) + list(den_coefficients.values()))
    roots: list[Expr] = []
    if degree > 0:
        found = _polynomial_roots(numerator, x, degree)
        if found is None:
            return None
        decided = _real_roots(_expanded_numbers(found), real_coefficients)
        if decided is None:
            return None
        roots, undecided = decided
        if undecided:
            return None
    poles: list[Expr] = []
    # (with the zeros of the denominators which together cancelled: 1 + (x**2 - x)/x = 0 had the
    # solution 0, where (x**2 - x)/x is not defined)
    for d in [denominator] + _cancelled_denominators(f, x, denominator):
        d_coefficients = _coefficients(d, x)
        if d_coefficients is None or any(c.free_symbols for c in d_coefficients.values()):
            return None
        if not d_coefficients or max(d_coefficients) == 0:
            continue
        found_poles = _polynomial_roots(_without_hidden_zeros(d, x, d_coefficients), x, max(d_coefficients))
        if found_poles is None:
            return None
        decided_poles = _real_roots(_expanded_numbers(found_poles), real_coefficients)
        if decided_poles is None or decided_poles[1]:
            return None
        poles.extend(q for q in decided_poles[0] if q not in poles)
    from .solvers import zero_truth
    roots = [r for r in roots if not any(zero_truth(r - p) is True for p in poles)]
    if op == '==':
        return finite_set(*roots) if roots else EmptySet
    if not real_coefficients:
        return None
    ordered_points = _sorted_real(roots + poles)
    if ordered_points is None:
        return None
    if op == '!=':
        return _complement_of_points(ordered_points, roots)
    wanted = 1 if op in ('>', '>=') else -1
    strict = op in ('>', '<')
    bounds: list[Expr] = [NegativeInfinity()] + ordered_points + [oo]
    parts: list[Set] = []
    for p, q in zip(bounds, bounds[1:]):
        point = _sample(p, q)
        if point is None:
            return None
        s = _sign_at(f, x, point)
        if s is None:
            return None
        if s == wanted:
            parts.append(interval(p, q, True, True))
    if not strict:
        parts.extend(finite_set(r) for r in roots)
    return union(*parts) if parts else EmptySet


def _complement_of_points(points: list[Expr], removed: list[Expr]) -> Set:
    """The reals without the points ``removed`` (the others, the poles,
    are not solutions either)."""
    bounds: list[Expr] = [NegativeInfinity()] + points + [oo]
    return union(*[interval(p, q, True, True) for p, q in zip(bounds, bounds[1:])])


# ---------------------------------------------------------------------------
# a leading coefficient which vanishes for some values of the parameters

def _with_vanishing_lead(numerator: Expr, x: Symbol, coefficients: dict[int, Expr], generic: Set,
                         lower_solutions: Callable[[Expr, Optional[tuple[Symbol, Expr]]], Optional[Set]],
                         domain: Set, denominator: Expr = _ONE) -> Set:
    """The solutions ``generic`` of a polynomial equation whose roots were
    found for its degree, under the condition that its leading
    coefficient is not zero, and those of the equation of lower degree
    where it is: a coefficient linear in one parameter ``p`` gives the
    case ``Eq(p, v)``, solved with ``p = v`` substituted
    (``lower_solutions`` with the polynomial of lower degree and the
    substitution); another the case ``Eq(lead, 0)`` with the roots of the
    polynomial of lower degree (the bug: the roots of ``a*x**2 + x - 1``
    are ``(-1 +- sqrt(4*a + 1))/(2*a)``, ``nan`` at ``a = 0``, where the
    equation is ``x - 1 = 0``). A case which is not solved is a
    ``ConditionSet`` of the equation under its condition."""
    from sympy_extras.core.add import add
    from sympy_extras.core.function import expand
    from sympy_extras.core.logic import to_boolean
    from sympy_extras.core.mul import mul
    from sympy_extras.core.power import pow
    from sympy_extras.core.relational import eq, ne
    from .solvers import _coefficients
    degree = max(coefficients)
    lead = coefficients[degree]
    generic = _with_degenerate_formulas(numerator, x, coefficients, generic, domain, denominator)
    if not lead.free_symbols or lead.is_zero is False:
        return generic
    lower = expand(add(numerator, mul(Integer(-1), lead, pow(x, Integer(degree)))))
    parameters = sorted((s for s in lead.free_symbols if isinstance(s, Symbol) and s != x), key=lambda s: s.name)
    linear = _coefficients(lead, parameters[0]) if len(parameters) == 1 else None
    substitution: Optional[tuple[Symbol, Expr]] = None
    if linear is not None and max(linear, default=0) == 1:
        value = mul(Integer(-1), linear.get(0, _ZERO), pow(linear[1], Integer(-1)))
        if not value.free_symbols:
            substitution = (parameters[0], value)
    case: Boolean
    if substitution is not None:
        case = eq(substitution[0], substitution[1])
        lower = _expr(lower._xreplace_evaluated({substitution[0]: substitution[1]}))
    else:
        vanishing = lead.primitive()[1].as_coeff_Mul()[1]
        case = eq(vanishing, _ZERO)
        # (zero in the polynomial of lower degree as well: cos(pi*k/2) in the lower coefficients of
        # 2*k**2 - 2*cos(pi*k/2)*(k + m)**2, which at a numerator free of m no longer says that it is 2*k**2)
        if not isinstance(vanishing, Symbol):
            lower = _expr(lower._xreplace_evaluated({vanishing: _ZERO}))
    if isinstance(case, BooleanFalse):
        return generic
    found = lower_solutions(lower, substitution)
    if found is None:
        found = condition_set(x, to_boolean(eq(lower, _ZERO)), domain)
    # (the condition on the leading coefficient without its numerical factor: Ne(b, 0), not Ne(-b, 0))
    nonzero = lead.primitive()[1].as_coeff_Mul()[1]
    return union(condition_set(x, ne(nonzero, _ZERO), generic), condition_set(x, case, found))


def _with_degenerate_formulas(numerator: Expr, x: Symbol, coefficients: dict[int, Expr], generic: Set,
                              domain: Set, denominator: Expr) -> Set:
    """The roots of a cubic or a quartic factor with parameters by the
    formulas of Cardano and Ferrari, with a case of its own for each set
    of values of the parameters on which the formula may be ``0/0``
    (:func:`~sympy_extras.polys.polyroots.roots_cases`): the zeros of
    the coefficient of degree one of the depressed cubic, where
    Cardano's cube root vanishes for one branch of its square root, and
    of the depressed quartic, where Ferrari's square root does (the
    bugs: the roots of ``(1 - a)*x**3 + 3*x**2 + 3*x - a - 1`` were
    ``nan`` at ``a = 0``, where the real root is ``2**(1/3) - 1``, those
    of ``x**3 + (2 - a - b)*x + 5 - 3*a + 2*b`` at ``a = 4, b = -2``,
    those of ``x**4 + 2*a*x - 3`` at ``a = 0``). The solutions of a case
    are the roots of the formula on its zeros (with the values of a case
    ``p = v`` substituted), the real ones over the reals, under the
    condition that they are no pole of ``denominator``."""
    from sympy_extras.polys.polyerrors import BasePolynomialError
    from sympy_extras.polys.polyroots import roots_cases
    if max(coefficients) < 3 or not (numerator.free_symbols - {x}):
        return generic
    try:
        cases = attempt(lambda: roots_cases(numerator, x), settings.timeout, native=True)
    except (BasePolynomialError, NotImplementedError, ValueError, TypeError):
        return generic
    if cases is None or len(cases) == 1:
        return generic
    sets: list[Set] = []
    for case in cases[:-1]:
        # (the roots of the formulas on the zeros, the point substituted: the equation solved again at a
        # point which leaves parameters was nan again, the coefficient of its depressed cubic zero but not
        # written 0, (-3*a - 1)**2 - 9*a**2 - 6*a - 1 for x**3 - (3*a + 1)*x**2 - (3*b + 3)*x - 1 at
        # b = -a**2 - 2*a/3 - 10/9)
        values = [r for r in case.roots]
        solved: Set
        if domain is Reals:
            kept = [r for r in values if r.is_real is True]
            undecided = [r for r in values if r.is_real is None]
            solved = finite_set(*kept) if kept else EmptySet
            if undecided:
                solved = union(solved, intersection(finite_set(*undecided), Reals))
        else:
            solved = finite_set(*values)
        if denominator.has(x):
            at = denominator if case.point is None else \
                _expr(denominator._xreplace_evaluated({p: v for p, v in case.point.items()}))
            solved = condition_set(x, Ne(at, _ZERO), solved)
        sets.append(condition_set(x, case.condition, solved))
    sets.append(condition_set(x, cases[-1].condition, generic))
    return union(*sets)


# ---------------------------------------------------------------------------
# polynomials with parameters over the reals

def _parametric_real(f: Expr, x: Symbol, op: str, generic: bool = False) -> Optional[Set]:
    from .solvers import _coefficients, _polynomial_roots
    numerator, denominator = _fraction(f)
    coefficients = _coefficients(numerator, x)
    if coefficients is None or any(c.has(x) for c in coefficients.values()):
        return None
    if denominator.has(x) or _cancelled_denominators(f, x, denominator):
        return None
    if not coefficients:
        return Reals if op in ('==', '<=', '>=') else EmptySet
    numerator = _without_hidden_zeros(numerator, x, coefficients)
    degree = max(coefficients)
    if op == '==':
        if degree == 0:
            return EmptySet
        found = _polynomial_roots(numerator, x, degree)
        if found is None:
            return None
        kept = [r for r in found if r.is_real is True]
        undecided = [r for r in found if r.is_real is None]
        result = finite_set(*kept) if kept else EmptySet
        if undecided:
            result = union(result, intersection(finite_set(*undecided), Reals))

        def lower_solutions(g: Expr, substitution: Optional[tuple[Symbol, Expr]]) -> Optional[Set]:
            if g == 0:
                return Reals
            from sympy_extras.core.relational import eq
            relation = eq(g, _ZERO)
            if isinstance(relation, BooleanFalse):
                return EmptySet
            return _solve_real(relation, x) if isinstance(relation, Relational) else None

        if generic:
            # (the generic solutions keep the cases of the formulas, which fail where the equation is of the
            # same degree, not those of a vanishing leading coefficient)
            return _with_degenerate_formulas(numerator, x, coefficients, result, Reals, denominator)
        return _with_vanishing_lead(numerator, x, coefficients, result, lower_solutions, Reals)
    if any(c.is_real is not True for c in coefficients.values()):
        return None
    lead = coefficients[degree]
    if lead.is_positive is not True and lead.is_negative is not True:
        return None
    if lead.is_negative is True:
        op = _flipped(op)
    if degree == 1:
        root = -coefficients.get(0, _ZERO)/lead
        if op in ('>', '>='):
            return interval(root, oo, op == '>', True)
        if op in ('<', '<='):
            return interval(NegativeInfinity(), root, True, op == '<')
        return None
    if set(coefficients) <= {0, degree} and degree % 2 == 0:
        # x**(2k) op c
        c = -coefficients.get(0, _ZERO)/lead
        if c.is_positive is not True:
            return None
        from sympy_extras.core.power import pow
        r = pow(c, Rational(1, degree))
        if op in ('<', '<='):
            return interval(-r, r, op == '<', op == '<')
        if op in ('>', '>='):
            return union(interval(NegativeInfinity(), -r, True, op == '>'), interval(r, oo, op == '>', True))
    return None


# ---------------------------------------------------------------------------
# the real relations

def _algebraic(f: Expr, x: Symbol) -> bool:
    """Whether ``x`` occurs in ``f`` only in sums, products and powers
    with exponents free of ``x``."""
    for a in f.atoms(Application):
        if a.has(x):
            return False
    for p in f.atoms(Pow):
        if isinstance(p, Pow) and isinstance(p.exp, Expr) and p.exp.has(x):
            return False
    return True


def _without_periodic(f: Expr, x: Symbol) -> bool:
    """Whether the functions of ``x`` in ``f`` are exponentials,
    logarithms and powers only (their real solutions are the principal
    ones)."""
    from sympy_extras.functions.elementary.exponential import LambertW, Log
    for a in f.atoms(Application):
        if a.has(x) and not isinstance(a, (Exp, Log, LambertW)):
            return False
    return True


def _has_periodic_power(f: Expr, x: Symbol) -> bool:
    """Whether ``f`` has a power ``b**u(x)`` of a base free of ``x`` which
    is not known to be positive: ``b**u = exp(u*log(b))`` is periodic in a
    direction which is not the imaginary one, and real solutions may lie on
    any of its branches."""
    return any(isinstance(p, Pow) and p.exp.has(x) and not p.base.has(x) and p.base.is_positive is not True
               for p in f.atoms(Pow))


def _has_complex_exponential(f: Expr, x: Symbol) -> bool:
    """Whether ``f`` has an exponential ``exp(u(x))`` whose argument is not
    known to be real for a real ``x``: the real solvers take the
    exponentials for real ones, which have no period, and lost the
    solutions ``2*pi*n +- 2*pi/3`` of ``exp(I*x) + 1 + exp(-I*x) = 0``
    (and gave ``{0}`` alone for ``exp(I*x) = 1``)."""
    real = Dummy('x', real=True)
    for a in f.atoms(Exp):
        if isinstance(a, Exp) and a.has(x) and a.args[0].has(I) \
                and as_expr(a.args[0]._xreplace_evaluated({x: real})).is_extended_real is not True:
            return True
    return False


def _real_members(solutions: Set, f: Expr, x: Symbol) -> Optional[Set]:
    """The real members of a set of complex solutions of ``f = 0``: numbers
    and images ``a + b*n`` of the integers; ``None`` when they are not told
    apart. (The bug: the principal value ``log(4)/(log(2) + I*pi)`` alone
    was tried for ``(-2)**x = 4``, so that the real solution ``2``, of the
    branch ``n = 1``, was lost.)"""
    from sympy_extras.sets.fancysets import ImageSet
    from sympy_extras.sets.sets import FiniteSet
    from sympy_extras.sets.sets import Union as SetUnion
    if solutions == EmptySet:
        return EmptySet
    if isinstance(solutions, SetUnion):
        parts = [_real_members(piece, f, x) for piece in solutions.sets]
        found = [part for part in parts if part is not None]
        return union(*found) if len(found) == len(parts) else None
    if isinstance(solutions, FiniteSet):
        members: list[Expr] = []
        for v in solutions.args:
            value = _numeric(_expr(v))
            if value is None:
                return None
            if abs(value.imag) > 10.0**(-(settings.precision//2))*max(1.0, abs(value)):
                continue
            if _expr(v).is_real is not True:
                return None
            members.append(_expr(v))
        return finite_set(*members)
    if not isinstance(solutions, ImageSet) or solutions.base_sets != (Integers,) or len(solutions.variables) != 1 \
            or not isinstance(solutions.image, Expr):
        return None
    [n] = solutions.variables
    image = solutions.image
    if image.is_real is True:
        return solutions
    step = _expr(diff(image, n))
    start = _expr(image.subs(n, _ZERO))
    if step.has(n) or image.free_symbols - {n}:
        return None
    a, b = _numeric(start), _numeric(step)
    if a is None or b is None or abs(b) < 1e-9:
        return None
    if abs(b.imag) <= 1e-12*abs(b):
        # a step which is real, or too close to it to tell
        if abs(a.imag) > 1e-9*max(1.0, abs(a)) and step.is_real is True:
            return EmptySet
        return None
    index = -a.imag/b.imag
    if abs(index) > 1e9:
        return None
    nearest = round(index)
    if abs(index - nearest) > 1e-9*max(1.0, abs(index)):
        return EmptySet
    member = _expr(image.subs(n, Integer(nearest)))
    # an integer value is recognised and checked exactly
    value = _numeric(member)
    if value is None:
        return None
    exact = Integer(round(value.real))
    if abs(value - exact.p) < 1e-9 and _expr(f.subs(x, exact)).expand() == _ZERO:
        return finite_set(exact)
    if member.is_real is True:
        return finite_set(member)
    return None


def _candidates_real(f: Expr, x: Symbol) -> Optional[Set]:
    """The real solutions of ``f = 0`` from the candidates of
    :func:`~sympy_extras.solvers.solvers.solve_equation`: the real ones
    which do not provably fail; ``None`` when it has no method, a
    candidate cannot be decided, or a root holds under a condition on
    the parameters (a case of ``solve_equation``: the equation is left
    unsolved rather than given a root which is none for some values)."""
    from .solvers import checksol, solve_equation
    found = attempt(lambda: solve_equation(f, x, lead_cases=False), settings.timeout, native=True)
    if found is None:
        # (an eliminant of the radicals free of x: solutions only where it vanishes; sqrt(x + a) = sqrt(x)
        # was left unsolved)
        return _constant_eliminant_set(f, x, Reals) if f.free_symbols - {x} else None
    if f.free_symbols - {x}:
        radical = _radical_roots_real(f, x, found)
        if radical is not None:
            return radical
    if any(isinstance(v, Piecewise) for v in found):
        return None
    kept: list[Expr] = []
    for v in found:
        real = v.is_real
        if real is None:
            value = _numeric(v)
            if value is None:
                return None
            if abs(value.imag) > 10.0**(-(settings.precision//2))*max(1.0, abs(value)):
                real = False
            else:
                return None
        if real is False:
            continue
        verdict = checksol(f, x, v)
        if verdict is False:
            continue
        if verdict is None:
            return None
        # checksol decides with the complex functions: log(3*x + 4) - log(x - 4)
        # = -3/2 held at a negative x, where neither logarithm is real
        real_valued = _real_functions_at(f, x, v)
        if real_valued is False:
            continue
        if real_valued is None:
            return None
        kept.append(v)
    # (the inverses are the principal ones: another real root which the
    # isolation finds shows that the candidates are not all the roots)
    from .isolation import isolate_real_roots
    isolated = attempt(lambda: isolate_real_roots(f, x), settings.timeout, native=True) \
        if not f.free_symbols - {x} else None
    if isolated is not None and len(isolated) > len(kept):
        return None
    return finite_set(*kept) if kept else EmptySet


def _radical_roots_real(f: Expr, x: Symbol, found: list[Expr]) -> Optional[Set]:
    """The real solutions of an equation with radicals and parameters from
    the roots of :func:`~sympy_extras.solvers.solvers.solve_equation`
    (with or without their conditions over the complex numbers): each root
    under the condition of a real solution,
    :func:`~sympy_extras.solvers.solvers.radical_condition` with
    ``real=True`` (the root real, each radical a nonnegative real number
    at it); ``None`` when a root has no such condition (gaps round, task SR:
    ``sqrt(x) + sqrt(x + a) = 1`` over the reals was left unsolved)."""
    from sympy_extras.core.logic import BooleanFalse
    from .solvers import radical_condition
    parts: list[Set] = []
    for v in found:
        root = v
        if isinstance(v, Piecewise):
            pair = _conditional_root(v)
            if pair is None:
                return None
            root = pair[0]
        condition = attempt(lambda: radical_condition(f, x, root, real=True), settings.timeout, native=True)
        if condition is None:
            return None
        if isinstance(condition, BooleanFalse):
            continue
        parts.append(finite_set(root) if isinstance(condition, BooleanTrue) else
                     condition_set(x, condition, finite_set(root)))
    return _with_radical_degree_sets(f, x, union(*parts) if parts else EmptySet, Reals)


def _with_radical_degree_sets(f: Expr, x: Symbol, generic: Set, domain: Set) -> Set:
    """The solutions ``generic`` of an equation with radicals and
    parameters with those at the isolated values of a parameter where
    the eliminant of its radicals drops its degree
    (:func:`~sympy_extras.solvers.solvers.radical_degree_values`), each
    under ``Eq(p, value)``: the roots there may be none of the generic
    ones, which may not be defined there (``sqrt(x) = a*x + 1`` at ``a =
    0``: ``x = 1``); the equation at such a value which is not solved
    stays, as a ``ConditionSet`` under ``Eq(p, value)``.

    Likewise the values where a factor of the eliminant free of ``x``
    vanishes (:func:`_content_values`), at which the eliminant is zero
    for every ``x`` and the generic solutions, the roots of its other
    factors, need not be all (batch 40, task B40S: ``sqrt(x + a) -
    sqrt(x) + a*b = 0``, whose eliminant is ``a**2*(4*b**2*x - (a*b**2 -
    1)**2)``, had no solution at ``a = 0``, where every ``x`` is one);
    where these values are not found, the equation stays unsolved under
    the condition that the factor vanishes. The solutions at a value are
    those of :func:`_solutions_at`: every point where ``f`` is defined
    when it vanishes there for every ``x``.

    And the values where a statement ``Ne(e, 0)`` on the parameters in
    the conditions of the generic solutions fails (the subresultant
    which gives the value of a radical, a pole:
    :func:`~sympy_extras.solvers.solvers.radical_condition`): the
    generic solutions exclude them, and the equation may have solutions
    there (``x - a*sqrt(x) - 2*a**2 = 0`` had none at ``a = 0``, where ``x = 0`` is one; batch 40, task
    B40S)."""
    from sympy_extras.core.relational import eq
    from sympy_extras.sets.sets import FiniteSet
    from sympy_extras.sets.sets import Union as SetUnion
    from .solvers import _defined_at, radical_degree_values
    pieces: list[Set] = [generic]
    # (the solutions for every value of the parameters are not repeated under Eq(p, value))
    plain = [e for part in (generic.args if isinstance(generic, SetUnion) else (generic,))
             if isinstance(part, FiniteSet) for e in part.elements]
    pairs = radical_degree_values(f, x)
    content, values = _content_values(f, x)
    vanishing: list[tuple[Expr, Optional[list[tuple[Symbol, Expr]]]]] = [(content, values)]
    vanishing += [(e, _eliminant_values(e)) for e in _nonzero_conditions(generic, x)]
    for e, found in vanishing:
        if found is None:
            pieces.append(condition_set(x, and_(eq(e, _ZERO), eq(f, _ZERO)), domain))
        else:
            pairs += [pair for pair in found if pair not in pairs and _defined_at(f, *pair)]
    for p, value in pairs:
        # (an equation not solved at the value stays, as the ConditionSet of its case)
        specialized = _solutions_at(f, x, p, value, domain)
        if isinstance(specialized, FiniteSet):
            specialized = finite_set(*[e for e in specialized.elements if e not in plain])
        pieces.append(condition_set(x, eq(p, value), specialized))
    return union(*pieces)


# ---------------------------------------------------------------------------
# an eliminant free of the unknown (batch 40, task B40S)

def _eliminant_values(e: Expr) -> Optional[list[tuple[Symbol, Expr]]]:
    """The values of the parameters at which a polynomial ``e`` in them
    vanishes, as pairs ``(p, value)``, one or more for each irreducible
    factor: a factor linear in a parameter with a number for its
    coefficient gives ``p`` in the other parameters (``a = b`` for ``a -
    b``), a factor in one parameter its roots (``a = -1`` and ``a = 1``
    for ``a**2 - 1``); ``None`` for another factor, or when ``e`` is no
    polynomial."""
    from sympy_extras.core.sorting import default_sort_key
    from sympy_extras.polys.polyerrors import BasePolynomialError
    from sympy_extras.polys.polytools import factor_list
    from .solvers import _coefficients, _polynomial_roots
    parameters = sorted((s for s in e.free_symbols if isinstance(s, Symbol)), key=default_sort_key)
    if not parameters or len(parameters) != len(e.free_symbols) or e.is_polynomial(*parameters) is not True:
        return None
    try:
        _, factors = factor_list(e, *parameters)
    except (BasePolynomialError, NotImplementedError, ValueError, TypeError):
        return None
    values: list[tuple[Symbol, Expr]] = []
    for factor_, _ in factors:
        own = sorted((s for s in factor_.free_symbols if isinstance(s, Symbol)), key=default_sort_key)
        if not own:
            continue
        found: Optional[list[tuple[Symbol, Expr]]] = None
        for p in own:
            coefficients = _coefficients(factor_, p)
            if coefficients is None or max(coefficients, default=0) != 1 or coefficients[1].free_symbols \
                    or coefficients[1].is_zero is not False:
                continue
            found = [(p, _expanded(-coefficients.get(0, _ZERO)/coefficients[1]))]
            break
        if found is None and len(own) == 1:
            coefficients = _coefficients(factor_, own[0])
            if coefficients is None or not coefficients:
                return None
            roots = _polynomial_roots(factor_, own[0], max(coefficients))
            found = None if roots is None else [(own[0], r) for r in roots]
        if found is None:
            return None
        values.extend(pair for pair in found if pair not in values)
    return values


def _expanded(e: Expr) -> Expr:
    from sympy_extras.core.function import expand
    return expand(e)


def _zero_factors(expressions: list[Expr], x: Symbol) -> list[Expr]:
    """Expressions in ``x`` which vanish exactly where one of
    ``expressions`` does: the factors of a product, the bases of positive
    powers (``x + a`` for ``sqrt(x + a)``, a factor of the denominator
    ``sqrt(x)*sqrt(x + a)`` of ``1/sqrt(x + a) - 1/sqrt(x)``)."""
    found: list[Expr] = []
    pending = list(expressions)
    while pending:
        e = pending.pop()
        if not e.has(x):
            continue
        if isinstance(e, Mul):
            pending.extend(as_expr(a) for a in e.args)
        elif isinstance(e, Pow) and isinstance(e.exp, Rational) and e.exp.is_positive is True:
            pending.append(e.base)
        elif e not in found:
            found.append(e)
    return found


def _poles_at(f: Expr, x: Symbol, rule: dict[Basic, Basic]) -> Optional[list[Expr]]:
    """The points where ``f`` is not defined over the complex numbers once
    ``rule`` is applied to the parameters: the roots of its denominator
    and of the bases of its negative powers, taken before the rule, which
    may cancel them (``a/x`` at ``a = 0``); ``None`` when they are not
    found."""
    from .solvers import _coefficients, _polynomial_roots
    _, denominator = _fraction(f)
    poles: list[Expr] = []
    for d in _zero_factors([denominator] + _cancelled_denominators(f, x, denominator), x):
        at = _expr(d._xreplace_evaluated(rule))
        if not at.has(x):
            if at.is_zero is not False:
                return None
            continue
        coefficients = _coefficients(at, x)
        if coefficients is None or any(c.has(x) for c in coefficients.values()):
            return None
        roots = _polynomial_roots(_without_hidden_zeros(at, x, coefficients), x, max(coefficients))
        if roots is None:
            return None
        poles.extend(r for r in roots if r not in poles)
    return poles


def _real_domain_at(f: Expr, x: Symbol, rule: dict[Basic, Basic]) -> Optional[Set]:
    """The real ``x`` at which the real functions of ``f``, an expression
    in radicals, are defined once ``rule`` is applied to the parameters:
    each radical real (its base nonnegative, positive under a negative
    exponent: :func:`~sympy_extras.solvers.solvers.sign_statement`, exact
    for parameters which are not known to be real) and no pole; the
    conditions of the terms which the rule cancels are kept (``0*sqrt(-x)``
    is not real at ``x > 0``). ``None`` when they are not solved."""
    from sympy_extras.core.relational import ne
    from .solvers import sign_statement
    # (the unknown is real: the statements on a plain symbol would be written with re and im)
    t = x if x.is_real is True else Dummy('x', real=True)
    real_rule: dict[Basic, Basic] = dict(rule)
    real_rule[x] = t
    conditions: list[Boolean] = []
    for p in f.atoms(Pow):
        if not isinstance(p, Pow) or not p.base.has(x) or not isinstance(p.exp, Rational):
            continue
        base = _expr(p.base._xreplace_evaluated(real_rule))
        if isinstance(p.exp, Integer):
            if p.exp.is_negative is True:
                conditions.append(ne(base, _ZERO))
            continue
        conditions.append(sign_statement(base, '>=' if p.exp.is_positive is True else '>'))
    _, denominator = _fraction(f)
    if denominator.has(x):
        conditions.append(ne(_expr(denominator._xreplace_evaluated(real_rule)), _ZERO))
    formula = and_(*conditions)
    if not formula.has(t):
        return None if formula.free_symbols else (Reals if isinstance(formula, BooleanTrue) else
                                                  EmptySet if isinstance(formula, BooleanFalse) else None)
    found = _formula_solver(formula, t)
    from .inequalities import is_solved
    if found is None or not is_solved(found):
        if not formula.free_symbols - {t}:
            return None
        # (parameters which are not known to be real: the exact conditions, Eq(im(b), 0) & (x + re(b) >= 0)
        # for sqrt(x + b))
        found = condition_set(t, formula, Reals)
    if t == x:
        return found
    back = found._xreplace_evaluated({t: x})
    return back if isinstance(back, Set) else None


def _solutions_at(f: Expr, x: Symbol, p: Symbol, value: Expr, domain: Set) -> Set:
    """The solutions of ``f = 0`` at ``p = value`` (see
    :func:`_constant_eliminant_set`): every point where ``f`` is defined
    when ``f`` vanishes there for every ``x``, else the solutions of the
    equation there without the points where ``f`` is not defined; the
    ``ConditionSet`` of the equation when they are not found."""
    from .solvers import _subs
    unsolved = condition_set(x, eq(f, _ZERO), domain)
    rule: dict[Basic, Basic] = {p: value}
    try:
        g = _subs(f, p, value)
    except (TypeError, ValueError, ZeroDivisionError):
        return unsolved
    real = isinstance(domain, RealsClass)
    if real:
        defined = _real_domain_at(f, x, rule)
    else:
        poles = _poles_at(f, x, rule)
        defined = None if poles is None else \
            (complement(Complexes, finite_set(*poles)) if poles else Complexes)
    if not g.has(x):
        zero = _pole_truth(g)
        if zero is None and g.free_symbols and defined is not None:
            # (zero where the other parameters make it so: a*sqrt(x) + b at a = 0 is every x under Eq(b, 0))
            return condition_set(x, eq(g, _ZERO), defined)
        if zero is None or (zero and defined is None):
            return unsolved
        return defined if zero and defined is not None else EmptySet
    found = solveset(eq(g, _ZERO), x, domain)
    # (the terms which the value cancels may not be defined: 0*sqrt(-x) is not real at x > 0; where this is
    # not found, the solutions of the equation at the value as they are)
    return found if defined is None or not _lost_powers(f, g, x, rule) else intersection(found, defined)


def _lost_powers(f: Expr, g: Expr, x: Symbol, rule: dict[Basic, Basic]) -> bool:
    """Whether a power of ``f`` with ``x`` in its base and a fractional or
    negative exponent is not in ``g``, ``f`` with ``rule`` applied: the
    rule cancelled a term whose domain the equation still has."""
    kept = g.atoms(Pow)
    for q in f.atoms(Pow):
        if isinstance(q, Pow) and q.base.has(x) and isinstance(q.exp, Rational) \
                and (not isinstance(q.exp, Integer) or q.exp.is_negative is True):
            if q._xreplace_evaluated(rule) not in kept:
                return True
    return False


def _nonzero_conditions(generic: Set, x: Symbol) -> list[Expr]:
    """The expressions ``e`` of the statements ``Ne(e, 0)`` in the
    conditions of the ``ConditionSet`` parts of ``generic`` which are
    polynomials in parameters (``x`` not among them)."""
    from sympy_extras.core.relational import Ne as NeClass
    from sympy_extras.sets.conditionset import ConditionSet
    found: list[Expr] = []
    for part in generic.atoms(ConditionSet):
        if not isinstance(part, ConditionSet):
            continue
        for statement in part.condition.atoms(NeClass):
            if not isinstance(statement, NeClass):
                continue
            e = _expanded(_expr(statement.lhs - statement.rhs))
            symbols_ = [s for s in e.free_symbols if isinstance(s, Symbol)]
            if x in e.free_symbols or not symbols_ or len(symbols_) != len(e.free_symbols) \
                    or e.is_polynomial(*symbols_) is not True or e in found:
                continue
            found.append(e)
    return found


def _content_values(f: Expr, x: Symbol) -> tuple[Expr, Optional[list[tuple[Symbol, Expr]]]]:
    """The product of the factors free of ``x`` of the eliminant of the
    radicals of ``f`` (:mod:`~sympy_extras.solvers.radical_equations`)
    and the values of the parameters at which it vanishes
    (:func:`_eliminant_values`): ``(1, [])`` when there is no such
    factor (or the eliminant is not factored into polynomials in ``x``
    and the parameters), ``(content, None)`` when its zeros are not
    found."""
    from sympy_extras.core.mul import mul
    from sympy_extras.core.sorting import default_sort_key
    from sympy_extras.polys.polyerrors import BasePolynomialError
    from sympy_extras.polys.polytools import factor_list
    from .solvers import _elimination_of
    elimination = _elimination_of(f, x)
    if elimination is None:
        return _ONE, []
    eliminant = elimination.eliminant
    parameters = sorted((s for s in eliminant.free_symbols - {x} if isinstance(s, Symbol)), key=default_sort_key)
    if not parameters:
        return _ONE, []
    if eliminant.has(x):
        # (an eliminant which is no polynomial in the parameters, or not factored, is taken as it was before:
        # without such factors)
        if eliminant.is_polynomial(x, *parameters) is not True:
            return _ONE, []
        try:
            _, factors = factor_list(eliminant, x, *parameters)
        except (BasePolynomialError, NotImplementedError, ValueError, TypeError):
            return _ONE, []
        content = mul(*[g for g, _ in factors if not g.has(x) and g.free_symbols])
    else:
        content = eliminant
    if not content.free_symbols:
        return _ONE, []
    return content, _eliminant_values(content)


def _constant_eliminant_set(f: Expr, x: Symbol, domain: Set) -> Optional[Set]:
    """The solutions of an equation ``f = 0`` with radicals of ``x``
    whose eliminant (:mod:`~sympy_extras.solvers.radical_equations`) is
    free of ``x`` but not of the parameters: it vanishes at every
    solution, so there are none where it does not, and at the values of
    the parameters where it does (:func:`_eliminant_values`) the
    equation is solved again, each as a case ``Eq(p, value)``
    (:func:`_with_radical_degree_sets`): every ``x`` where ``f`` is
    defined when ``f`` is zero there (``sqrt(x + a) = sqrt(x)`` at ``a =
    0``: every complex number, over the reals ``[0, oo)``), else the
    roots of the equation there (``sqrt(x + a) + sqrt(x) = 0`` at ``a =
    0``: ``{0}``). ``None`` when the eliminant is not of this form or its
    zeros are not found. Batch 40, task B40S: such equations were left
    unsolved.

    The generic solutions (``generic=True`` of :func:`solveset`) are
    not given (the callers leave the equation unsolved): the generic
    values of the parameters have none, but the empty set would hide the
    cases from the callers which make them (``solve`` over the reals pins
    the values which the conditions of the generic solutions exclude),
    and the complex cases, restricted to the reals by such a caller,
    would keep the points where the real radicals are not defined."""
    from .solvers import _elimination_of
    elimination = _elimination_of(f, x)
    if elimination is None or elimination.eliminant.has(x) or not elimination.eliminant.free_symbols:
        return None
    if _content_values(f, x)[1] is None:
        return None
    return _with_radical_degree_sets(f, x, EmptySet, domain)


def _real_functions_at(f: Expr, x: Symbol, v: Expr) -> Optional[bool]:
    """Whether the logarithms of ``f`` have positive arguments and its
    powers with exponents which are not integers nonnegative bases at
    ``x = v`` (the real functions are defined there); ``None`` when a sign
    is not decided."""
    from sympy_extras.assumptions.analysis import certified_sign
    from sympy_extras.functions.elementary.exponential import Log
    for a in f.atoms(Log, Pow):
        if not a.has(x):
            continue
        if isinstance(a, Log):
            argument, strict = a.args[0], True
        elif isinstance(a, Pow) and not a.exp.has(x) and a.exp.is_integer is not True:
            argument, strict = a.base, a.exp.is_nonnegative is not True
        else:
            continue
        value = _expr(argument.subs(x, v))
        positive = value.is_positive if strict else value.is_nonnegative
        if positive is True:
            continue
        if positive is False and value.is_real is True:
            return False
        s = certified_sign(value) if value.is_number else None
        if s is None:
            return None
        if s < 0 or (strict and s == 0):
            return False
    return True


def _formula_solver(formula: Boolean, v: Symbol) -> Optional[Set]:
    """The solver given to the transcendental solver: a Boolean
    combination of relations polynomial in ``v``."""
    if isinstance(formula, BooleanTrue):
        return Reals
    if isinstance(formula, BooleanFalse):
        return EmptySet
    if isinstance(formula, Relational):
        found = _solve_real(formula, v)
        return found
    if isinstance(formula, (And, Or)):
        parts: list[Set] = []
        for a in formula.args:
            if not isinstance(a, Boolean):
                return None
            part = _formula_solver(a, v)
            if part is None:
                return None
            parts.append(part)
        return intersection(*parts) if isinstance(formula, And) else union(*parts)
    return None


# the inequalities being solved by inequality_set from _solve_real (its guard against solving one twice)
_INEQUALITIES_IN_PROGRESS: set[Relational] = set()


def _solve_real(relation: Relational, x: Symbol, generic: bool = False) -> Optional[Set]:
    """The real solutions of ``relation`` in ``x``, or ``None``: the direct
    methods first, then, for an inequality in ``x`` alone which they leave,
    the inequality solver (periodic, rounding and extremum inequalities such
    as ``sin(x) > 0``, ``Mod(x, pi) < 1``, ``Max(x, exp(x)) < 2``; gaps
    round, task SI), taken only when it solves it; the same for an
    equation with ``floor``, ``ceiling``, ``frac`` or ``Mod`` of ``x``
    (``floor(sin(x)) = 0``, which ``solve`` solved and this function left
    unsolved; batch 40, task B40S)."""
    found = _solve_real_direct(relation, x, generic)
    if found is not None or relation.free_symbols - {x} or relation in _INEQUALITIES_IN_PROGRESS \
            or (relation.rel_op == '==' and not _has_rounding(relation, x)):
        return found
    from .inequalities import inequality_set, is_solved
    _INEQUALITIES_IN_PROGRESS.add(relation)
    try:
        better = inequality_set(relation, x)
    finally:
        _INEQUALITIES_IN_PROGRESS.discard(relation)
    return better if is_solved(better) else None


def _has_rounding(relation: Relational, x: Symbol) -> bool:
    """Whether ``x`` occurs in a ``floor``, ``ceiling``, ``frac`` or ``Mod``
    of the relation."""
    from sympy_extras.core.mod import Mod
    from sympy_extras.functions.elementary.integers import Ceiling, Floor, Frac
    return any(a.has(x) for a in relation.atoms(Floor, Ceiling, Frac, Mod))


def _solve_real_direct(relation: Relational, x: Symbol, generic: bool = False) -> Optional[Set]:
    f = _expr(relation.lhs - relation.rhs)
    op = relation.rel_op
    if not f.has(x):
        return None
    from .solvers import _coefficients
    numerator, denominator = _fraction(f)
    # (rational as written: expanding cancels the logarithms of log(x) - log(2*x) + log(2), which is not defined
    # at x <= 0 over the reals; such a formula goes to the transcendental solver, sympy/sympy#31254)
    rational = _rational_as_written(f, x) and _coefficients(numerator, x) is not None \
        and _coefficients(denominator, x) is not None
    if rational:
        if not (f.free_symbols - {x}):
            return real_polynomial_solutions(f, x, op)
        parametric = _parametric_real(f, x, op, generic)
        return _band(f, x, op) if parametric is None and op not in ('==', '!=') else parametric
    if _has_complex_exponential(f, x):
        # (periodic along the real line: the real members of the complex solutions; inequalities between such
        # expressions are not solved here)
        if op != '==':
            return None
        complex_solutions = _solve_complex(f, x)
        if complex_solutions is not None:
            return _real_members(complex_solutions, f, x)
        # (a product the complex solver leaves: its factors one by one, x*exp(I*x) = 0 at x = 0)
        numerator, denominator = _fraction(f)
        if not isinstance(numerator, Mul) or denominator.has(x):
            return None
        parts: list[Set] = []
        for factor in numerator.args:
            if not factor.has(x):
                continue
            part = _solve_real(Eq(as_expr(factor), 0), x, generic)
            if part is None:
                return None
            parts.append(part)
        return union(*parts)
    from .transcendental import _complex_argument, solve_transcendental
    if op == '==' and _complex_argument(relation, x):
        # (a trigonometric or hyperbolic function of an argument which is not real for a real x: the real
        # members of the complex solutions, else the solutions of the real and imaginary parts together,
        # sympy/sympy#32176 SS3)
        complex_solutions = _solve_complex(f, x)
        members = None if complex_solutions is None else _real_members(complex_solutions, f, x)
        if members is not None:
            return members
    found = attempt(lambda: solve_transcendental(relation, x, _formula_solver), settings.timeout, native=True)
    if found is not None:
        return found
    if op == '==' and _has_periodic_power(f, x):
        complex_solutions = _solve_complex(f, x)
        return None if complex_solutions is None else _real_members(complex_solutions, f, x)
    if op != '==':
        return _band(f, x, op)
    if _positive_real_part(f, x):
        return EmptySet
    for method in (_logarithm_sum, _in_one_kernel, _real_identity):
        special = method(f, x)
        if special is not None:
            return special
    regions = _by_sign_regions(f, x)
    if regions is not None:
        return regions
    if _without_periodic(f, x):
        return _candidates_real(f, x)
    return _periodic_real(f, x, generic)


def _rational_as_written(e: Expr, x: Symbol) -> bool:
    """Whether ``x`` occurs in ``e`` in sums, products and integer powers
    only."""
    if not e.has(x) or e == x:
        return True
    if isinstance(e, (Add, Mul)):
        return all(_rational_as_written(as_expr(a), x) for a in e.args)
    if isinstance(e, Pow):
        return isinstance(e.exp, Integer) and _rational_as_written(e.base, x)
    return False

#: the most points at which :func:`_by_sign_regions` cuts the real line
_MAX_SIGN_POINTS = 12


def _rational_between(left: Expr, right: Expr) -> Optional[Expr]:
    """A rational number strictly between ``left`` and ``right`` (either
    may be infinite), ``None`` when the floats do not separate them."""
    from fractions import Fraction
    if left.is_infinite is True and right.is_infinite is True:
        return _ZERO
    if left.is_infinite is True:
        return _expr(Integer(math.floor(float(right))) - 1)
    if right.is_infinite is True:
        return _expr(Integer(math.ceil(float(left))) + 1)
    middle = Fraction((float(left) + float(right))/2).limit_denominator(10**12)
    probe = Rational(middle.numerator, middle.denominator)
    if not (bool(probe > left) and bool(probe < right)):
        return None
    return probe


def _by_sign_regions(f: Expr, x: Symbol) -> Optional[Set]:
    """The real solutions of ``f = 0``, ``f`` a rational function of
    ``x``, of ``Abs(u)``, ``sign(u)`` and of powers ``B**r`` with rational
    ``r``, ``u`` and ``B`` polynomials with rational coefficients: the
    real line is cut at the real roots of the ``u`` and ``B``; on each
    open piece ``Abs(u)`` is ``u`` or ``-u`` and ``sign(u)`` is ``1`` or
    ``-1``, and the powers of the positive bases are eliminated by
    resultants (``y**q = B``), whose polynomial in ``x`` has every
    solution among its roots; a piece on which a base of a fractional
    power is negative has none (the real functions are not defined
    there). The candidates and the cut points are kept when they are
    proved solutions. ``real_root(x, 3)**2/x = x/real_root(x**2 - 1,
    3)**2`` at ``x = +-1/sqrt(2)`` only (sympy/sympy#25711; ``0`` and
    ``+-1`` make a denominator zero). ``None`` when ``f`` is not such an
    expression or a candidate is not decided."""
    from sympy_extras.functions.elementary.complexes import Abs, Sign
    from sympy_extras.polys.complexrootof import real_roots
    from .solvers import _coefficients, checksol
    if f.free_symbols != {x}:
        return None
    nodes = [a for a in f.atoms(Abs, Sign, Pow) if a.has(x)]
    signed = [a for a in nodes if isinstance(a, (Abs, Sign))]
    powers = [a for a in nodes if isinstance(a, Pow) and not a.exp.has(x) and a.exp.is_integer is not True]
    if not signed:
        return None
    if any(isinstance(a, Pow) and a.exp.has(x) for a in nodes):
        return None
    arguments: set[Expr] = {_expr(a.args[0]) for a in signed}
    for a in powers:
        if not isinstance(a.exp, Rational):
            return None
    # the expression must be rational in x once the nodes are masked
    masks: dict[Basic, Basic] = {a: Dummy('m') for a in signed + powers}
    masked = _expr(f.xreplace(masks))
    numerator, denominator = _fraction(masked)
    for part in (numerator, denominator):
        if any(isinstance(a, (Abs, Sign)) or isinstance(a, Pow) and a.has(x) and a.exp.is_integer is not True
               for a in _expr(part).atoms(Abs, Sign, Pow)):
            return None
    for u in arguments:
        if any(isinstance(a, (Abs, Sign)) for a in u.atoms(Abs, Sign)) or _coefficients(u, x) is None:
            return None
    cuts_set: set[Expr] = set()
    for u in arguments:
        for r in real_roots(u, x):
            cuts_set.add(r)
    for power in powers:
        # the bases which are polynomials change sign at their roots too
        base = _expr(power.args[0])
        if not base.has(Abs, Sign) and _coefficients(base, x) is not None:
            for r in real_roots(base, x):
                cuts_set.add(r)
    if len(cuts_set) > _MAX_SIGN_POINTS:
        return None
    cuts = sorted(cuts_set, key=lambda r: float(r))
    ends: list[Expr] = [NegativeInfinity()] + cuts + [oo]
    found: list[Set] = []
    for left, right in zip(ends, ends[1:]):
        probe = _rational_between(left, right)
        if probe is None:
            return None
        rule: dict[Basic, Basic] = {}
        for node in signed:
            value = _expr(node.args[0]).subs(x, probe)
            if not isinstance(value, Rational) or value == _ZERO:
                return None
            sign_value = _ONE if bool(value > 0) else -_ONE
            rule[node] = _expr(sign_value*node.args[0]) if isinstance(node, Abs) else sign_value
        piece = _expr(f.xreplace(rule))
        solved = _positive_radicals(piece, x, left, right, probe)
        if solved is None:
            return None
        found.append(solved)
    points: list[Expr] = []
    for c in cuts:
        verdict = checksol(f, x, c)
        if verdict is None:
            try:
                value = f.subs(x, c)
            except ZeroDivisionError:
                continue
            if value.has(ComplexInfinity, NaN) or value.is_infinite is True:
                continue
            return None
        if verdict is True and _real_functions_at(f, x, c) is True:
            points.append(c)
    return union(finite_set(*points), *found)


def _positive_radicals(g: Expr, x: Symbol, left: Expr, right: Expr, probe: Expr) -> Optional[Set]:
    """The solutions of ``g = 0`` in the open interval ``(left, right)``,
    ``g`` a rational function of ``x`` and of powers ``B**r``, ``B`` a
    polynomial with rational coefficients without root in the interval:
    empty where a base is negative; the real roots of the resultant
    otherwise, kept when proved solutions (:func:`_by_sign_regions`)."""
    from sympy_extras.polys.complexrootof import real_roots
    from sympy_extras.polys.polytools import resultant
    from .solvers import _coefficients, checksol
    powers = [a for a in g.atoms(Pow) if isinstance(a, Pow) and a.base.has(x) and a.exp.is_integer is not True]
    bases: dict[Expr, int] = {}
    for a in powers:
        if not isinstance(a.exp, Rational) or a.exp.has(x) or _coefficients(a.base, x) is None:
            return None
        bases[a.base] = a.exp.q*bases.get(a.base, 1)//math.gcd(a.exp.q, bases.get(a.base, 1))
    for base in bases:
        value = base.subs(x, probe)
        if not isinstance(value, Rational):
            return None
        if any(bool(r > left) and bool(r < right) for r in real_roots(base, x)):
            return None  # the base changes sign inside the piece
        if bool(value < 0):
            return EmptySet
    roots_of: dict[Expr, Dummy] = {base: Dummy('y') for base in bases}
    rule: dict[Basic, Basic] = {}
    for a in powers:
        assert isinstance(a, Pow) and isinstance(a.exp, Rational)
        q = bases[a.base]
        rule[a] = roots_of[a.base]**(a.exp*q)
    eliminated = _fraction(_expr(g.xreplace(rule)))[0]
    from sympy_extras.polys.rationaltools import together
    eliminated = _fraction(together(eliminated))[0]
    for base, y in roots_of.items():
        if not eliminated.has(y):
            continue
        eliminated = resultant(eliminated, y**bases[base] - base, y)
    if eliminated.free_symbols != {x} or _coefficients(eliminated, x) is None:
        return None if eliminated.free_symbols else EmptySet
    kept: list[Expr] = []
    for c in set(real_roots(eliminated, x)):
        if not (bool(c > left) and bool(c < right)):
            continue
        verdict = checksol(g, x, c)
        if verdict is None:
            return None
        if verdict is True and _real_functions_at(g, x, c) is True:
            kept.append(c)
    return finite_set(*kept) if kept else EmptySet


def _band(f: Expr, x: Symbol, op: str) -> Optional[Set]:
    """``abs(a*x + b) < c`` and ``k*x**2 < c`` (or ``<=``) for a positive
    number ``c``, the coefficients free of ``x`` and real where the
    relation holds: by the sign of ``a`` (or ``k``), every real number
    where it is zero and the constant satisfies the relation (Wester's
    N15 and N16, sympy/sympy#31275 V300)."""
    from sympy_extras.core.logic import to_boolean
    from sympy_extras.core.relational import eq, gt, le, lt
    from sympy_extras.functions.elementary.complexes import Abs, abs_
    from .solvers import _coefficients
    if op in ('>', '>='):
        f, op = -f, '<' if op == '>' else '<='
    if op not in ('<', '<='):
        return None
    constant, rest = f.as_independent(x, as_Add=True)
    c = -constant
    if not c.is_number or c.is_positive is not True:
        return None
    strict = op == '<'

    def between(low: Expr, high: Expr) -> Set:
        return interval(low, high, strict, strict)

    def possible(condition: Boolean) -> bool:
        from sympy_extras.assumptions.ask import ask
        from sympy_extras.assumptions.facts import element
        real = [element(s, Reals) for s in condition.free_symbols if isinstance(s, Symbol)]
        return attempt(lambda: ask(condition, real), 2.0, native=True) is not False

    pieces: list[tuple[Boolean, Set]] = []
    if isinstance(rest, Abs):
        coefficients = _coefficients(_expr(rest.args[0]), x)
        if coefficients is None or max(coefficients) != 1 or any(v.has(x) for v in coefficients.values()):
            return None
        a, b = coefficients[1], coefficients.get(0, _ZERO)
        if not a.free_symbols:
            return None
        flat = abs_(b) < c if strict else abs_(b) <= c
        pieces = [(gt(a, _ZERO), between((-c - b)/a, (c - b)/a)), (lt(a, _ZERO), between((c - b)/a, (-c - b)/a)),
                  (and_(eq(a, _ZERO), to_boolean(flat)), Reals)]
    else:
        coefficients = _coefficients(rest, x)
        if coefficients is None or set(coefficients) != {2} or coefficients[2].has(x) \
                or not coefficients[2].free_symbols:
            return None
        k = coefficients[2]
        end = _expr((c/k)**Rational(1, 2))
        pieces = [(gt(k, _ZERO), between(-end, end)), (le(k, _ZERO), Reals)]
    return union(*[condition_set(x, condition, piece) for condition, piece in pieces if possible(condition)])


def _positive_real_part(f: Expr, x: Symbol) -> bool:
    """Whether ``f`` is a sum of positive numbers and of principal powers
    ``u**r``, ``Abs(r) <= 1/2``, with positive coefficients, one term at
    least a number: ``arg(u**r)`` is between ``-pi/2`` and ``pi/2``, so
    that ``re(f) > 0`` and ``f = 0`` has no solution
    (``root(x + 1, 3) + root(x**2 - 2, 5) + 1``, sympy/sympy#31275, V258)."""
    number = False
    for term in Add.make_args(f):
        coefficient, rest = _expr(term).as_independent(x, as_Add=False)
        if coefficient.is_positive is not True:
            return False
        if rest == _ONE:
            number = True
        elif not (isinstance(rest, Pow) and isinstance(rest.exp, Rational) and abs(2*rest.exp.p) <= rest.exp.q):
            return False
    return number


def _logarithm_sum(f: Expr, x: Symbol) -> Optional[Set]:
    """The real solutions of ``c_1 log(u_1) + ... + c_n log(u_n) + r = 0``
    with integers ``c_i``, rational functions ``u_i`` of ``x`` and a real
    number ``r``: the roots of ``u_1**c_1 ... u_n**c_n = exp(-r)`` at which
    every ``u_i`` is positive (``log(x - 3) + log(x + 3) = 0`` was
    unsolved: sympy/sympy#31275, V271)."""
    from sympy_extras.core.mul import mul
    from sympy_extras.core.power import pow
    from sympy_extras.functions.elementary.exponential import Log, exp
    from sympy_extras.sets.sets import FiniteSet
    if f.free_symbols != {x}:
        return None
    product: Expr = _ONE
    rest: Expr = _ZERO
    for term in Add.make_args(f):
        if not term.has(x):
            rest = rest + _expr(term)
            continue
        coefficient, logarithm = _expr(term).as_independent(x, as_Add=False)
        if not (isinstance(logarithm, Log) and isinstance(coefficient, Integer)):
            return None
        u = _expr(logarithm.args[0])
        if not u.is_rational_function(x):
            return None
        product = mul(product, pow(u, coefficient))
    if rest.is_real is not True:
        return None
    solved = _solve_real(Eq(product - exp(-rest), _ZERO), x)
    if solved is None or solved == EmptySet:
        return solved
    if not isinstance(solved, FiniteSet):
        return None
    kept: list[Expr] = []
    for v in solved.args:
        verdict = _real_functions_at(f, x, _expr(v))
        if verdict is None:
            return None
        if verdict:
            kept.append(_expr(v))
    return finite_set(*kept) if kept else EmptySet


def _in_one_kernel(f: Expr, x: Symbol) -> Optional[Set]:
    """The real solutions of ``g(h(x)) = 0``, ``h`` the sine or the cosine
    of ``x`` in every place where ``x`` occurs and ``g`` not a polynomial:
    those of ``h(x) = v`` for the roots ``v`` of ``g`` in ``[-1, 1]``
    (``3**cos(x) = cos(x)**3`` has none: sympy/sympy#31275, V263)."""
    from sympy_extras.assumptions.analysis import certified_sign
    from sympy_extras.functions.elementary.trigonometric import Cos, Sin
    from sympy_extras.sets.sets import FiniteSet
    kernels = [k for k in f.atoms(Sin, Cos) if k.has(x)]
    if len(kernels) != 1 or f.free_symbols != {x}:
        return None
    kernel = _expr(kernels[0])
    u = Dummy('u', real=True)
    g = _expr(f.xreplace({kernel: u}))
    if g.has(x) or g.is_polynomial(u):
        return None
    solved = _solve_real(Eq(g, _ZERO), u)
    if solved is None or solved == EmptySet:
        return solved
    if not isinstance(solved, FiniteSet):
        return None
    pieces: list[Set] = []
    for r in solved.args:
        v = _expr(r)
        outside = certified_sign(v**Integer(2) - 1)
        if outside is None:
            return None
        if outside > 0:
            continue
        piece = _periodic_real(kernel - v, x)
        if piece is None:
            return None
        pieces.append(piece)
    return union(*pieces) if pieces else EmptySet


def _real_identity(f: Expr, x: Symbol) -> Optional[Set]:
    """The real line when ``f`` is zero on it: its derivative is zero, it
    is zero at a point, and it is made of functions defined and continuous
    on the whole line, logarithms of positive functions among them
    (``log(exp(2*x) + 1) + log(1 - tanh(x)) = log(2)``, sympy/sympy#31275,
    V273)."""
    from sympy_extras.functions.elementary.exponential import Log
    from sympy_extras.functions.elementary.hyperbolic import Cosh, Sinh, Tanh
    from sympy_extras.functions.elementary.trigonometric import Cos, Sin
    from sympy_extras.simplify.structure import is_zero
    if f.free_symbols != {x}:
        return None
    for node in f.atoms(Application, Pow):
        if not node.has(x):
            continue
        if isinstance(node, Pow):
            entire = isinstance(node.exp, Integer) and node.exp.p >= 0 or node.base.is_positive is True
        else:
            entire = isinstance(node, (Log, Exp, Sin, Cos, Sinh, Cosh, Tanh))
        if not entire:
            return None
    value = _numeric(_expr(f.subs(x, Rational(1, 3))))
    if value is None or abs(value) > 1e-9 or is_zero(_expr(f.subs(x, _ZERO))) is not True \
            or is_zero(diff(f, x)) is not True:
        return None
    for node in f.atoms(Log):
        if not node.has(x):
            continue
        positive = _expr(node.args[0]) > 0
        if not (isinstance(positive, BooleanTrue) or
                isinstance(positive, Relational) and _solve_real(positive, x) == Reals):
            return None
    return Reals


# ---------------------------------------------------------------------------
# the complex equations

#: the inverse images of a function over the complex numbers: the base
#: values and the period
Branches = list[tuple[Expr, Expr]]


def _complex_branches(g: Expr, r: Expr) -> Optional[Branches]:
    """The solutions ``u`` of ``g(u) = r`` as ``u = v + n*period`` (SymPy's
    ``_invert_complex`` and ``_solve_trig``)."""
    from sympy_extras.functions.elementary import hyperbolic as h
    from sympy_extras.functions.elementary import trigonometric as t
    if type(r) is type(g) and isinstance(g, (Exp, t.Sin, t.Cos, t.Tan, h.Sinh, h.Cosh, h.Tanh)) \
            and r.is_number and _expr(r.args[0]).is_finite is True \
            and (not isinstance(g, t.Tan) or _pole_truth(t.cos(_expr(r.args[0]))) is False) \
            and (not isinstance(g, h.Tanh) or _pole_truth(h.cosh(_expr(r.args[0]))) is False):
        # g(u) = g(c), g(c) defined: u is c or its mirror image, up to the period, whatever the principal value
        # of the inverse at g(c) (tan(x + I) = tan(1 + I) gave n*pi - I + atan(tan(1 + I)), whose real members
        # were not found, sympy/sympy#32176 SS3)
        c = _expr(r.args[0])
        mirrored: dict[type, Branches] = {
            Exp: [(c, 2*pi*I)], t.Sin: [(c, 2*pi), (pi - c, 2*pi)], t.Cos: [(c, 2*pi), (-c, 2*pi)],
            t.Tan: [(c, pi)], h.Sinh: [(c, 2*pi*I), (I*pi - c, 2*pi*I)], h.Cosh: [(c, 2*pi*I), (-c, 2*pi*I)],
            h.Tanh: [(c, pi*I)]}
        return mirrored[type(g)]
    if isinstance(g, Exp):
        if r == _ZERO:
            return []
        return [(log(r), 2*pi*I)]
    if isinstance(g, t.Sin):
        a = t.asin(r)
        return [(a, 2*pi), (pi - a, 2*pi)]
    if isinstance(g, t.Cos):
        a = t.acos(r)
        return [(a, 2*pi), (2*pi - a, 2*pi)]
    if isinstance(g, t.Tan):
        return [(t.atan(r), pi)]
    if isinstance(g, h.Sinh):
        a = h.asinh(r)
        return [(a, 2*pi*I), (I*pi - a, 2*pi*I)]
    if isinstance(g, h.Cosh):
        a = h.acosh(r)
        return [(a, 2*pi*I), (2*pi*I - a, 2*pi*I)]
    if isinstance(g, h.Tanh):
        return [(h.atanh(r), pi*I)]
    return None


def _peel(f: Expr, x: Symbol) -> tuple[Expr, Expr]:
    """``(g, r)`` with ``f = 0`` equivalent to ``g = r``, the terms and
    factors free of ``x`` moved to the right (where the factors divided
    by are not zero: :func:`_peel_divisors`)."""
    g, r, _ = _peel_divisors(f, x)
    return g, r


#: the factors free of ``x`` which :func:`_peel_divisors` divides by, each
#: with the right side ``r`` of ``d*g = r`` at that step
Divisors = list[tuple[Expr, Expr]]


def _peel_divisors(f: Expr, x: Symbol) -> tuple[Expr, Expr, Divisors]:
    """:func:`_peel`, with the factors divided by: where one of them, ``d``,
    is zero, ``f = 0`` is ``0 = r`` for the right side ``r`` of that
    step, free of ``x``."""
    lhs: Expr = f
    r: Expr = _ZERO
    divisors: Divisors = []
    for _ in range(50):
        if isinstance(lhs, Add):
            independent, dependent = lhs.as_independent(x, as_Add=True)
            if independent == _ZERO:
                break
            lhs, r = dependent, r - independent
            continue
        if isinstance(lhs, Mul):
            independent, dependent = lhs.as_independent(x, as_Add=False)
            if independent == _ONE:
                break
            divisors.append((independent, r))
            lhs, r = dependent, r/independent
            continue
        break
    return lhs, r, divisors


def _with_vanishing_divisors(f: Expr, x: Symbol, divisors: Divisors, generic: Set, domain: Set) -> Set:
    """The solutions ``generic`` of ``f = 0``, found by :func:`_peel_divisors`,
    under the condition that the factors divided by are not zero, and
    where one is, the whole domain or nothing as the right side of its
    step vanishes or not (the bug: ``a*exp(x) = 1`` had the images
    ``log(1/a) + 2*I*pi*n``, ``zoo`` at ``a = 0``, where there is no
    solution)."""
    for d, r in reversed(divisors):
        if _pole_truth(d) is False:
            continue
        generic = _with_vanishing_slope(f, x, d, generic, domain, r)
    return generic


def _with_vanishing_slope(f: Expr, x: Symbol, slope: Expr, generic: Set, domain: Set,
                          constant: Optional[Expr] = None) -> Set:
    """The solutions ``generic`` of ``g(slope*x + b) = c``, found by a
    division by ``slope``, under the condition that it is not zero, and
    where it is, the whole domain or nothing as ``f``, then free of
    ``x``, vanishes or not (the bug: ``sin(a*x) = 1/2`` had the images
    ``(2*n*pi + pi/6)/a``, ``zoo`` at ``a = 0``, where there is no
    solution; ``sin(a*x) = 0`` holds for every ``x`` there). A slope
    linear in one parameter gives the case ``Eq(p, v)`` with ``p = v``
    substituted."""
    from sympy_extras.core.logic import to_boolean
    from sympy_extras.core.mul import mul
    from sympy_extras.core.power import pow
    from sympy_extras.core.relational import eq, ne
    from .solvers import _coefficients
    if not slope.free_symbols or slope.is_zero is False:
        return generic
    if constant is None:
        constant = _expr(f._xreplace_evaluated({x: _ZERO}))
    parameters = sorted((p for p in slope.free_symbols if isinstance(p, Symbol)), key=lambda p: p.name)
    linear = _coefficients(slope, parameters[0]) if len(parameters) == 1 else None
    case: Boolean
    if linear is not None and max(linear, default=0) == 1 and not linear[1].free_symbols \
            and not linear.get(0, _ZERO).free_symbols:
        p = parameters[0]
        value = mul(Integer(-1), linear.get(0, _ZERO), pow(linear[1], Integer(-1)))
        case = and_(eq(p, value), to_boolean(eq(_expr(constant._xreplace_evaluated({p: value})), _ZERO)))
    else:
        case = and_(eq(slope, _ZERO), eq(constant, _ZERO))
    return union(condition_set(x, ne(slope, _ZERO), generic), condition_set(x, case, domain))


def _periodic(f: Expr, x: Symbol, cases: bool = True) -> Optional[Set]:
    """``g(u(x)) = c`` for an exponential, trigonometric or hyperbolic
    ``g``: the images of the integers, ``u(x) = v + n*period`` solved for
    ``x`` (by a division for a linear ``u``, whose slope may vanish:
    :func:`_with_vanishing_slope`, unless not ``cases``; otherwise as an
    equation of its own, :func:`_images_over`). The factors free of ``x``
    divided by may vanish too (:func:`_with_vanishing_divisors`)."""
    from sympy_extras.polys.polytools import cancel
    g, r, divisors = _peel_divisors(f, x)
    if r.has(x):
        return None
    branches: Optional[Branches]
    # b**u(x) = r for a number b: exp(log(b)*u) (2**exp(y) = -2 was unsolved: sympy/sympy#31275, V268)
    number_power = isinstance(g, Pow) and not g.base.has(x) and g.base.is_number and g.base.is_zero is False \
        and _pole_truth(log(g.base)) is False
    if isinstance(g, Pow) and number_power:
        u = g.exp
        if not diff(u, x).has(x):
            return None    # (linear: by _exponential_polynomial, _two_exponentials)
        branches = [] if r == _ZERO else [(log(r)/log(g.base), 2*pi*I/log(g.base))]
    elif isinstance(g, Application) and len(g.args) == 1:
        u = _expr(g.args[0])
        branches = _complex_branches(g, r)
    else:
        return None
    if branches is None:
        return None
    n = Dummy('n', integer=True)
    a = diff(u, x)
    linear = not a.has(x) and a != _ZERO

    def finish(found_: Set) -> Set:
        if not cases:
            return found_
        if linear:
            found_ = _with_vanishing_slope(f, x, a, found_, Complexes)
        return _with_vanishing_divisors(f, x, divisors, found_, Complexes)

    # exp(u) = r has no solution where r = 0: the inverse images are under
    # Ne(r, 0) when r may vanish (exp(x) = a gave log(a) + 2*I*pi*n at a = 0)
    nonzero: Optional[Boolean] = None
    if (isinstance(g, Exp) or number_power) and r.free_symbols:
        verdict = _pole_truth(r)
        if verdict is True:
            return finish(EmptySet)
        if verdict is None:
            nonzero = Ne(r, _ZERO)
    # tan and tanh do not take their asymptotic values, ±I and ±1: tan(x) = I
    # gave the images n*pi + oo*I of atan(I) = oo*I, and tan(x) = a had no case
    # for a = ±I, where there is no solution
    from sympy_extras.functions.elementary import hyperbolic as h
    from sympy_extras.functions.elementary import trigonometric as t
    if isinstance(g, (t.Tan, h.Tanh)):
        omitted = [I, -I] if isinstance(g, t.Tan) else [_ONE, Integer(-1)]
        conditions: list[Boolean] = []
        for value in omitted:
            verdict = _pole_truth(_expr(r - value))
            if verdict is True:
                return finish(EmptySet)
            if verdict is None:
                conditions.append(Ne(r, value))
        if conditions:
            nonzero = and_(*conditions)
    b = _expr(u.subs(x, _ZERO)) if linear else _ZERO
    images: list[Set] = []
    seen: list[Expr] = []
    for value, period in branches:
        if linear:
            expression = cancel((value + n*period - b)/a)
            if any(cancel(expression - other) == _ZERO for other in seen):
                continue
            seen.append(expression)
            images.append(image_set(Tuple(n), expression, Integers))
            continue
        # u(x) = v + n*period solved as an equation of its own, with all its solutions: by solve_equation,
        # exp(exp(x)) = 1 had the images log(2*I*pi*n) only (not those plus 2*I*pi*k, the other
        # logarithms), log(0) at n = 0 among them, and sin(1/x) = 0 the images 1/(2*pi*n), zoo at n = 0
        inner = _solve_complex(_expr(u - (value + n*period)), x)
        if inner is None:
            return None
        pieces = _images_over(inner, n, x, [], [])
        if pieces is None:
            return None
        for piece in pieces:
            if piece not in images:
                images.append(piece)
    found_ = union(*images) if images else EmptySet
    found_ = found_ if nonzero is None else condition_set(x, nonzero, found_)
    return finish(found_)


def _integer_zeros(e: Expr, n: Symbol) -> Optional[list[Expr]]:
    """The integers ``n`` at which ``e`` vanishes, ``None`` when they are
    not found."""
    from .solvers import solve_equation
    if not e.has(n):
        return [] if _pole_truth(e) is False else None
    if e.free_symbols - {n}:
        # (the solutions for generic values of the parameters only)
        return None
    found = attempt(lambda: solve_equation(e, n), settings.timeout, native=True)
    if found is None:
        return None
    zeros: list[Expr] = []
    for v in found:
        if isinstance(v, Piecewise) or v.free_symbols:
            return None
        if v.is_integer is True:
            zeros.append(v)
        elif v.is_integer is not False:
            return None
    return zeros


def _images_over(s: Set, n: Symbol, x: Symbol, excluded: list[Expr],
                 conditions: list[Boolean]) -> Optional[list[Set]]:
    """The solutions ``s`` in ``x`` of an equation with the integer ``n`` in
    it, as images of the integers ``n`` other than ``excluded`` and
    satisfying the inequations ``conditions`` (and not those at which a
    solution has a pole): a finite set gives images over ``n``, an image
    over ``k`` images over ``(n, k)``, a condition on ``n`` the integers
    excluded (``Ne``; a base ``ConditionSet`` of ``n`` when they depend on
    the parameters) or the solutions at the integers where it holds
    (``Eq``), a condition on the parameters alone a ``ConditionSet`` of
    ``x``; ``None`` for anything else."""
    from sympy_extras.sets.conditionset import ConditionSet
    from sympy_extras.sets.fancysets import ImageSet
    from sympy_extras.sets.sets import EmptySetClass, FiniteSet
    from sympy_extras.sets.sets import Union as SetUnion
    from sympy_extras.sets.sets import complement

    def over(image: Expr, variables: tuple[Symbol, ...], bases: tuple[Set, ...]) -> Optional[Set]:
        # (the variables of the inner images renamed, which are Dummy('n') as well)
        renamed = tuple(Dummy('k', integer=True) for _ in variables)
        image = _expr(image._xreplace_evaluated(dict(zip(variables, renamed))))
        variables = renamed
        if not image.has(n):
            # (a solution for the integers but finitely many, or those of inequations)
            return image_set(Tuple(*variables), image, *bases) if variables else finite_set(image)
        denominator = _fraction(image)[1]
        if any(denominator.has(v) for v in variables):
            return None
        omitted: list[Expr] = []
        where = list(conditions)
        poles = _integer_zeros(denominator, n) if denominator.has(n) else []
        if poles is None:
            from sympy_extras.polys.polytools import cancel
            # (unless an inequation says so already)
            if not any(isinstance(c, Relational) and not cancel(_expr(c.lhs - c.rhs)/denominator).has(n)
                       for c in where):
                where.append(Ne(denominator, _ZERO))
            poles = []
        for v in excluded + poles:
            if v not in omitted:
                omitted.append(v)
        base = complement(Integers, finite_set(*omitted)) if omitted else Integers
        if where:
            base = condition_set(n, and_(*where), base)
        return image_set(Tuple(n, *variables), image, base, *bases)

    if isinstance(s, EmptySetClass):
        return []
    if isinstance(s, FiniteSet):
        result: list[Set] = []
        for e in s.elements:
            piece = over(e, (), ())
            if piece is None:
                return None
            result.append(piece)
        return result
    if isinstance(s, ImageSet):
        image = s.image
        if not isinstance(image, Expr) or n in s.variables:
            return None
        piece = over(image, s.variables, s.base_sets)
        return None if piece is None else [piece]
    if isinstance(s, SetUnion):
        result = []
        for t in s.sets:
            pieces = _images_over(t, n, x, excluded, conditions)
            if pieces is None:
                return None
            result.extend(pieces)
        return result
    if isinstance(s, ConditionSet):
        condition = s.condition
        if condition.has(x):
            # a condition at each of finitely many solutions
            base_set = s.base_set
            if not isinstance(base_set, FiniteSet):
                return None
            result = []
            for e in base_set.elements:
                at = condition._xreplace_evaluated({x: e})
                if not isinstance(at, Boolean):
                    return None
                pieces = _images_over(condition_set(x, at, finite_set(e)), n, x, excluded, conditions)
                if pieces is None:
                    return None
                result.extend(pieces)
            return result
        terms: list[Basic] = list(condition.args) if isinstance(condition, And) else [condition]
        relations = [term for term in terms if isinstance(term, Relational) and term.rel_op in ('==', '!=')]
        if len(relations) != len(terms):
            return None
        more = list(excluded)
        more_conditions = list(conditions)
        outer: list[Boolean] = []
        equations: list[Expr] = []
        for term in relations:
            e = _expr(term.lhs - term.rhs)
            if not e.has(n):
                # a condition on the parameters alone
                outer.append(term)
            elif term.rel_op == '==':
                equations.append(e)
            else:
                zeros = _integer_zeros(e, n)
                if zeros is None:
                    more_conditions.append(term)
                else:
                    more.extend(zeros)
        if not equations:
            result_ = _images_over(s.base_set, n, x, more, more_conditions)
        else:
            if len(equations) != 1 or len(more_conditions) != len(conditions):
                return None
            values = _integer_zeros(equations[0], n)
            if values is None:
                return None
            result_ = []
            for v in values:
                if v in more:
                    continue
                verdicts = [_pole_truth(_expr(_expr(c.lhs - c.rhs)._xreplace_evaluated({n: v})))
                            for c in more_conditions if isinstance(c, Relational)]
                if any(verdict is None for verdict in verdicts):
                    return None
                if any(verdicts):
                    continue
                at = s.base_set._xreplace_evaluated({n: v})
                if not isinstance(at, Set):
                    return None
                result_.append(at)
        if result_ is None or not outer:
            return result_
        return [condition_set(x, and_(*outer), piece) for piece in result_]
    return None


def _real_on_base(piece: Set) -> Optional[bool]:
    """Whether the image ``piece`` of integers (all of them or those but
    finitely many, its poles) is real at each of them, by the
    assumptions."""
    from sympy_extras.sets.fancysets import ImageSet, IntegersClass
    from sympy_extras.sets.sets import Complement, FiniteSet
    if not isinstance(piece, ImageSet) or not isinstance(piece.image, Expr):
        return None
    rule: dict[Basic, Basic] = {}
    for v, base in zip(piece.variables, piece.base_sets):
        if isinstance(base, IntegersClass):
            rule[v] = Dummy('n', integer=True)
        elif isinstance(base, Complement) and isinstance(base.args_sets[0], IntegersClass) \
                and isinstance(base.args_sets[1], FiniteSet) \
                and all(e.is_integer is True for e in base.args_sets[1].elements):
            # (the integers but the poles of the image)
            rule[v] = Dummy('n', integer=True, nonzero=True) if base.args_sets[1].elements == (_ZERO,) \
                else Dummy('n', integer=True)
        else:
            return None
    image = _expr(piece.image._xreplace_evaluated(rule))
    verdict = image.is_real
    if verdict is not None:
        return verdict
    # a quotient of real expressions: real wherever it is defined, and _images_over left the integers at
    # which its denominator vanishes out of the base (3/(pi*(2*n + 1)) for sin(3/x) = 0, where the
    # assumptions do not see that 2*n + 1 is not zero)
    numerator, denominator = _fraction(image)
    if denominator.has(*rule.values()) and numerator.is_real is True and denominator.is_real is True:
        return True
    return None


def _periodic_real(f: Expr, x: Symbol, generic: bool = False) -> Optional[Set]:
    """``g(u(x)) = c`` over the reals for a sine, a cosine or a tangent of
    a real argument and a real ``c`` (``|c| <= 1`` for the sine and the
    cosine): the images of the integers which are real."""
    from sympy_extras.functions.elementary import trigonometric as t
    g, r = _peel(f, x)
    if not isinstance(g, (t.Sin, t.Cos, t.Tan)) or r.has(x) or r.is_real is not True:
        return None
    if not isinstance(g, t.Tan):
        from sympy_extras.functions.elementary.complexes import abs_
        if not isinstance(abs_(r) <= 1, BooleanTrue):
            return None
    found = _periodic(f, x, False)
    if found is None:
        return None
    from sympy_extras.sets.fancysets import ImageSet
    from sympy_extras.sets.sets import Union as SetUnion
    pieces = found.sets if isinstance(found, SetUnion) else (found,)
    slope = diff(_expr(g.args[0]), x)
    for piece in pieces:
        if not isinstance(piece, ImageSet):
            return None
        image = piece.image
        if not isinstance(image, Expr) or image.is_real is False:
            return None
        # an argument which is not linear: the images must be real at every integer of their base (the
        # bug: sin(exp(x)) = 1/2 had the images log(2*pi*n + pi/6), not real for n < 0, and
        # sin(x*exp(x)) = 0 those of LambertW(2*pi*n), not real for n < 0)
        if slope.has(x) and _real_on_base(piece) is not True:
            return None
    return _with_vanishing_slope(f, x, slope, found, Reals) if not slope.has(x) and not generic else found


def _lambert(f: Expr, x: Symbol, depth: int = 0) -> Optional[Set]:
    """``(a*x + b)*exp(c*x + d) + e = 0`` with ``a``, ``c`` and ``e`` not
    zero and no ``x`` in the coefficients: with ``t = c*x + c*b/a`` it is
    ``t*exp(t) = z``, ``z = -(c*e/a)*exp(c*b/a - d)``, whose solutions are
    the values ``W_n(z)`` of the branches of Lambert's function, so that
    ``x = (W_n(z) - c*b/a)/c`` for the integers ``n`` (the branches are
    distinct and ``z`` is not zero). The exponentials of the terms may
    differ by factors free of ``x`` (``exp(2*x)`` and ``exp(2*x + y)``).
    An equation ``a*x + b + B*exp(c*x + d) = 0`` is this one times
    ``exp(-c*x)``, which does not vanish.
    """
    from sympy_extras.core.function import expand
    from sympy_extras.functions.elementary.exponential import exp, lambertw
    from sympy_extras.polys.polytools import cancel
    exponentials = [a for a in f.atoms(Exp) if isinstance(a, Exp) and a.has(x)]
    if not exponentials or any(a.has(x) for a in f.atoms(Application) if not isinstance(a, Exp)) \
            or any(isinstance(q, Pow) and q.exp.has(x) for q in f.atoms(Pow)):
        return None
    c = diff(_expr(exponentials[0].args[0]), x)
    if c.has(x) or c == _ZERO:
        return None
    t = Dummy('t')
    rule: dict[Basic, Basic] = {}
    for a in exponentials:
        shift = expand(_expr(a.args[0]) - c*x)
        if shift.has(x):
            return None
        rule[a] = exp(shift)*t
    g = expand(_expr(f.xreplace(rule)))
    # g = (a*x + b)*t + e
    e = _expr(g.subs(t, _ZERO))
    slope = expand(g - e)
    linear = cancel(slope/t)
    if e.has(x) and not linear.has(x) and not linear.has(t) and linear != _ZERO and depth == 0:
        # g = (a*x + b) + B*t: divided by the exponential, which does not vanish, it is (a*x + b)*exp(-c*x) + B
        # (x + exp(x) = 2 was left unsolved over the complex numbers; its solutions are 2 - W_n(exp(2)))
        return _lambert(expand(e*exp(-c*x)) + linear, x, 1)
    if e.has(x) or e == _ZERO or linear.has(t) or expand(linear*t - slope) != _ZERO:
        return None
    b = _expr(linear.subs(x, _ZERO))
    a_ = expand(linear - b)
    quotient = cancel(a_/x)
    if quotient.has(x) or quotient == _ZERO or expand(quotient*x - a_) != _ZERO:
        return None
    n = Dummy('n', integer=True)
    z = -(c*e/quotient)*exp(c*b/quotient)
    family = image_set(Tuple(n), lambertw(z, n)/c - b/quotient, Integers)
    if _pole_truth(e) is not False:
        # e = 0 for some values of the parameters: there the solution is the root -b/a of the linear factor
        # (x*exp(x) = a gave LambertW(0, n), -oo for n != 0, at a = 0)
        from sympy_extras.core.relational import Eq
        family = union(condition_set(x, Ne(e, _ZERO), family),
                       condition_set(x, Eq(e, _ZERO), finite_set(cancel(-b/quotient))))
    # the divisions by c and a: x*exp(a*x) = 1 gave LambertW(a, n)/a, not a number at a = 0, where
    # the equation is x = 1
    return _with_degenerate_divisor(f, x, c, _with_degenerate_divisor(f, x, quotient, family))


def _with_degenerate_divisor(f: Expr, x: Symbol, d: Expr, generic: Set) -> Set:
    """The solutions ``generic`` of ``f = 0``, found by a division by ``d``,
    under the condition that ``d`` is not zero, and where it is, the
    solutions of ``f = 0`` then: solved when ``d`` is linear in one
    parameter (the case ``Eq(p, v)``, ``p = v`` substituted), unsolved
    (a ``ConditionSet``) otherwise."""
    from sympy_extras.core.logic import to_boolean
    from sympy_extras.core.mul import mul
    from sympy_extras.core.power import pow
    from sympy_extras.core.relational import eq, ne
    from .solvers import _coefficients
    if not d.free_symbols or _pole_truth(d) is False:
        return generic
    parameters = sorted((p for p in d.free_symbols if isinstance(p, Symbol)), key=lambda p: p.name)
    linear = _coefficients(d, parameters[0]) if len(parameters) == 1 else None
    special: Set
    if linear is not None and max(linear, default=0) == 1 and not linear[1].free_symbols \
            and not linear.get(0, _ZERO).free_symbols:
        p = parameters[0]
        value = mul(Integer(-1), linear.get(0, _ZERO), pow(linear[1], Integer(-1)))
        at = _expr(f._xreplace_evaluated({p: value}))
        solved: Optional[Set]
        if not at.has(x):
            solved = condition_set(x, to_boolean(eq(at, _ZERO)), Complexes)
        else:
            solved = _solve_complex(at, x)
        if solved is None:
            solved = condition_set(x, Eq(at, _ZERO), Complexes)
        special = condition_set(x, eq(p, value), solved)
    else:
        special = condition_set(x, and_(eq(d, _ZERO), Eq(f, _ZERO)), Complexes)
    return union(condition_set(x, ne(d, _ZERO), generic), special)


def _exponential_atoms(f: Expr, x: Symbol) -> Optional[list[tuple[Expr, Expr, Expr]]]:
    """The exponentials of ``f`` with ``x`` in them, ``exp(c*x + d)`` and
    ``b**(c*x + d)`` for a nonzero number ``b`` free of ``x``, as triples
    ``(atom, slope, offset)`` with the slope and the value at ``x = 0``
    of the exponent of ``e`` (``c*log(b)``, ``d*log(b)``); ``None`` when ``x`` occurs elsewhere or in an
    exponent which is not linear."""
    found: list[tuple[Expr, Expr, Expr]] = []
    for a in f.atoms(Exp, Pow):
        if not isinstance(a, Expr) or not a.has(x):
            continue
        exponent: Expr
        if isinstance(a, Exp):
            exponent, base = _expr(a.args[0]), None
        elif isinstance(a, Pow) and a.exp.has(x) and not a.base.has(x) and a.base.is_number \
                and a.base.is_zero is False:
            exponent, base = _expr(a.exp), _expr(a.base)
        elif isinstance(a, Pow) and not a.exp.has(x):
            # (x in the base: an exponential there is replaced, x elsewhere stays and fails below)
            continue
        else:
            return None
        slope = diff(exponent, x)
        if slope.has(x) or slope == _ZERO:
            return None
        at_zero = _expr(exponent.subs(x, _ZERO))
        found.append((a, slope if base is None else slope*log(base), at_zero if base is None else at_zero*log(base)))
    return found


def _exponential_polynomial(f: Expr, x: Symbol) -> Optional[Set]:
    """``f = 0`` for ``f`` rational in exponentials ``exp(c_k*x + d_k)``
    and powers ``b_k**(c_k*x + d_k)`` whose slopes are rational multiples
    of one another (``exp(2*x) + 2*exp(x) = 4``, ``2**x = 5``,
    ``4**x - 2**x = 1``): with ``t = exp(c*x)`` for the common measure
    ``c`` of the slopes it is a rational equation in ``t``, and each of
    its roots ``r`` gives the images ``(log(r) + 2*I*pi*n)/c`` of the
    integers; a root ``0`` gives none, and a root which may vanish with
    the parameters gives them under ``Ne(r, 0)``."""
    from sympy_extras.functions.elementary.exponential import exp
    from sympy_extras.polys.polytools import cancel
    from sympy_extras.sets.conditionset import ConditionSet
    from sympy_extras.sets.sets import FiniteSet, Union as SetUnion
    atoms = _exponential_atoms(f, x)
    if not atoms:
        return None
    first = atoms[0][1]
    ratios: list[Rational] = []
    for _, slope, _ in atoms:
        q = cancel(slope/first)
        if not isinstance(q, Rational):
            return None
        ratios.append(q)
    common = 1
    for q in ratios:
        d = int(q.q)
        common = common*d//math.gcd(common, d)
    from sympy_extras.core.function import expand
    c = first/Integer(common)
    # t = exp(c*x + shift), the shift of the exponentials which most share it: exp(x + I) and
    # exp(2*x + 2*I) are t and t**2 (with numbers such as exp(I) as coefficients the roots in t were not found)
    powers = [int(q.p)*(common//int(q.q)) for q in ratios]
    shifts = [offset/Integer(m) for (_, _, offset), m in zip(atoms, powers)]
    shift = max(shifts, key=lambda d: sum(1 for (_, _, offset), m in zip(atoms, powers)
                                          if expand(offset - m*d) == _ZERO))
    t = Dummy('t')
    rule: dict[Basic, Basic] = {}
    for (atom, _, offset), m in zip(atoms, powers):
        rest = expand(offset - m*shift)
        coefficient = _ONE if rest == _ZERO else _expr(atom.subs(x, _ZERO))*exp(-m*shift)
        rule[atom] = coefficient*t**Integer(m)
    g = _expr(f.xreplace(rule))
    if g.has(x):
        return None
    solved = _solve_complex(g, t)
    if solved is None:
        return None
    pieces = solved.sets if isinstance(solved, SetUnion) else (solved,)
    n = Dummy('n', integer=True)
    images: list[Set] = []
    for piece in pieces:
        condition: Boolean = BooleanTrue()
        if isinstance(piece, ConditionSet):
            if t in piece.condition.free_symbols:
                return None
            condition = piece.condition
            piece = piece.base_set
        if piece == EmptySet:
            continue
        if not isinstance(piece, FiniteSet):
            return None
        for r in piece.args:
            root = _expr(r)
            verdict = _pole_truth(root)
            if verdict is True:
                continue
            image = image_set(Tuple(n), cancel((log(root) + 2*pi*I*n - shift)/c), Integers)
            where = condition if verdict is False else and_(condition, Ne(root, _ZERO))
            images.append(image if isinstance(where, BooleanTrue) else condition_set(x, where, image))
    return union(*images) if images else EmptySet


# PORTED FROM SYMPY: sympy/solvers/solveset.py:_solve_trig1
def _in_exponentials(f: Expr, x: Symbol) -> Optional[Set]:
    """``f = 0`` over the complex numbers for ``f`` rational in
    trigonometric and hyperbolic functions of arguments linear in ``x``
    (and in exponentials): each function written with exponentials
    (``sin(u) = -I*(exp(I*u) - exp(-I*u))/2``, ``tanh(u) = (exp(u) -
    exp(-u))/(exp(u) + exp(-u))``) and the equation solved by
    :func:`_exponential_polynomial` (SymPy's ``_solve_trig1``): ``sin(x)
    = cos(x)`` has the solutions ``pi/4 + 2*pi*n`` and ``-3*pi/4 +
    2*pi*n``. The poles of the functions (``tan``, ``sec``, ...) are roots
    of the denominator in the exponentials, which are no solutions.
    ``None`` when ``x`` occurs elsewhere, in an argument which is not
    linear, or the slopes of the arguments are not rational multiples of
    one another."""
    from sympy_extras.functions.elementary import hyperbolic, trigonometric
    kinds = (trigonometric.Sin, trigonometric.Cos, trigonometric.Tan, trigonometric.Cot, trigonometric.Sec,
             trigonometric.Csc, hyperbolic.Sinh, hyperbolic.Cosh, hyperbolic.Tanh, hyperbolic.Coth, hyperbolic.Sech,
             hyperbolic.Csch)
    atoms = [a for a in f.atoms(*kinds) if isinstance(a, Application) and a.has(x)]
    if not atoms:
        return None
    t = Dummy('t')
    rule: dict[Basic, Basic] = {}
    for a in atoms:
        if len(a.args) != 1:
            return None
        argument = _expr(a.args[0])
        if diff(argument, x).has(x):
            return None
        alone = _expr(_expr(a.func(t)).rewrite(Exp))
        if alone.has(*kinds):
            return None
        rule[a] = alone._xreplace_evaluated({t: argument})
    return _exponential_polynomial(_expr(f._xreplace_evaluated(rule)), x)


def _exponential_term(term: Expr, x: Symbol) -> Optional[tuple[Expr, Expr, Expr, list[Expr]]]:
    """``(k, s, d, bases)`` with ``term = k*exp(s*x + d)``, a product of
    exponentials and of powers ``b**(c*x + e)``: the bases with symbols,
    which are not zero there, are listed; ``None`` for another form."""
    k: Expr = _ONE
    slope: Expr = _ZERO
    offset: Expr = _ZERO
    bases: list[Expr] = []
    for factor in Mul.make_args(term):
        if not factor.has(x):
            k = k*_expr(factor)
            continue
        if isinstance(factor, Exp):
            exponent, scale = _expr(factor.args[0]), _expr(_ONE)
        elif isinstance(factor, Pow) and not factor.base.has(x) and factor.base.is_zero is not True:
            exponent, scale = factor.exp, log(factor.base)
            if _pole_truth(factor.base) is not False and factor.base not in bases:
                bases.append(factor.base)
        else:
            return None
        c = diff(exponent, x)
        if c.has(x):
            return None
        slope = slope + c*scale
        offset = offset + _expr(exponent.subs(x, _ZERO))*scale
    return k, slope, offset, bases


def _two_exponentials(f: Expr, x: Symbol, generic_only: bool) -> Optional[Set]:
    """``k_1*exp(s_1*x + d_1) + k_2*exp(s_2*x + d_2) = 0`` with numbers
    ``k_i`` which are not zero: ``x = (log(-k_2/k_1) + d_2 - d_1 +
    2*I*pi*n)/(s_1 - s_2)`` (``a**x = b**x`` and ``x**z*y**z = 2`` for ``z``
    were unsolved: sympy/sympy#31275, V267, V269). A slope ``s_1 - s_2``
    which may vanish gets its case, and the solutions are under the
    condition that the bases are not zero; the equation at a zero of a
    base is left as it is."""
    from sympy_extras.core.relational import eq, ne
    terms = Add.make_args(f)
    if len(terms) != 2:
        return None
    first, second = (_exponential_term(_expr(t), x) for t in terms)
    if first is None or second is None:
        return None
    if any(_pole_truth(k) is not False for k in (first[0], second[0])):
        return None
    slope = first[1] - second[1]
    if _pole_truth(slope) is True:
        return None
    n = Dummy('n', integer=True)
    root = (log(-second[0]/first[0]) + second[2] - first[2] + 2*I*pi*n)/slope
    found: Set = image_set(Tuple(n), root, Integers)
    if generic_only:
        return found
    found = _with_vanishing_slope(f, x, slope, found, Complexes)
    bases = first[3] + [b for b in second[3] if b not in first[3]]
    if bases:
        found = union(condition_set(x, and_(*[ne(b, _ZERO) for b in bases]), found),
                      *[condition_set(x, and_(eq(b, _ZERO), Eq(f, _ZERO)), Complexes) for b in bases])
    return found


def _logarithmic(f: Expr, x: Symbol) -> Optional[Set]:
    """``log(u(x)) = r`` with ``r`` free of ``x``: ``u(x) = exp(r)`` where
    ``-pi < im(r) <= pi`` (the range of the principal logarithm), no
    solution elsewhere; the condition is kept on the solutions when it is
    not decided."""
    from sympy_extras.functions.elementary.complexes import im
    from sympy_extras.functions.elementary.exponential import Log, exp
    g, r, divisors = _peel_divisors(f, x)
    if not isinstance(g, Log) or r.has(x):
        return None
    part = im(r)
    bounds = [-pi < part, part <= pi]
    if any(isinstance(b, BooleanFalse) for b in bounds):
        return _with_vanishing_divisors(f, x, divisors, EmptySet, Complexes)
    solved = _solve_complex(_expr(g.args[0]) - exp(r), x)
    if solved is None:
        return None
    open_ = [b for b in bounds if not isinstance(b, BooleanTrue)]
    found = condition_set(x, and_(*open_), solved) if open_ else solved
    return _with_vanishing_divisors(f, x, divisors, found, Complexes)


def _complex_logarithm_sum(f: Expr, x: Symbol) -> Optional[Set]:
    """The complex solutions of ``c_1 log(u_1) + ... + c_n log(u_n) + r =
    0`` with integers ``c_i``, rational functions ``u_i`` of ``x`` and a
    number ``r``, the logarithms principal: a solution is a root of
    ``u_1**c_1 ... u_n**c_n = exp(-r)``, at which the left side is ``2*I*pi*k``
    for an integer ``k``, and it is one exactly when ``k = 0``, which its
    reliable value decides (the values are ``2*pi`` apart). ``log(x) +
    log(5/2 - x) = 0`` has the roots ``1/2`` and ``2``; ``log(x) = log(2*x
    - 1)`` the root ``1``. ``None`` when a value is not decided or the
    equation is not of this kind."""
    from sympy_extras._numeric import reliable_complex
    from sympy_extras.core.mul import mul
    from sympy_extras.core.power import pow
    from sympy_extras.functions.elementary.exponential import Log, exp
    from sympy_extras.sets.sets import FiniteSet
    if f.free_symbols != {x}:
        return None
    product: Expr = _ONE
    rest: Expr = _ZERO
    logarithms = 0
    for term in Add.make_args(f):
        if not term.has(x):
            rest = rest + _expr(term)
            continue
        coefficient, logarithm = _expr(term).as_independent(x, as_Add=False)
        if not (isinstance(logarithm, Log) and isinstance(coefficient, Integer)):
            return None
        u = _expr(logarithm.args[0])
        if not u.is_rational_function(x):
            return None
        product = mul(product, pow(u, coefficient))
        logarithms += 1
    if logarithms < 2:
        return None
    from sympy_extras.polys.rationaltools import together
    numerator, denominator = _fraction(together(product - exp(-rest)))
    solved = _solve_complex(numerator, x)
    if solved is None or solved == EmptySet:
        return solved
    if not isinstance(solved, FiniteSet):
        return None
    kept: list[Expr] = []
    for v in solved.args:
        value = reliable_complex(_expr(f.subs(x, _expr(v))), max(settings.precision, 15)) \
            if _pole_truth(_expr(denominator.subs(x, _expr(v)))) is False else None
        if value is None or not math.isfinite(value.real) or not math.isfinite(value.imag):
            return None
        if abs(value.imag) < math.pi:
            kept.append(_expr(v))
    return finite_set(*kept) if kept else EmptySet


def _exponentials_only(e: Expr, x: Symbol) -> bool:
    """Whether ``e`` is a product of factors free of ``x`` and powers of
    exponentials (it is nowhere zero)."""
    factors = e.args if isinstance(e, Mul) else (e,)
    for factor in factors:
        base = factor.base if isinstance(factor, Pow) and not factor.exp.has(x) else factor
        if base.has(x) and not isinstance(base, Exp):
            return False
    return True


def _pole_truth(value: Expr) -> Optional[bool]:
    """Whether the denominator ``value`` at a root is zero for every value of
    the parameters (``True``), for none (``False``: a nonzero number over
    something, ``1/b``), or this is not decided."""
    from .solvers import zero_truth
    verdict = zero_truth(value, positive=False)
    if verdict is not None:
        return verdict
    from sympy_extras._numeric import vanishes
    if value.free_symbols and vanishes(value) is True:
        # (zero for every value of the parameters without being written 0: 2 was a root of x**2 - 4 under the
        # condition Ne(4*(sin(a)**2 + cos(a)**2 - 1), 0), a pole of (x**2 - 4)/((sin(a)**2 + cos(a)**2 - 1)*x**2
        # + x - 2) for every a; known bugs, batch 39)
        return True
    top = _fraction(value)[0]
    if top.is_number and top.is_zero is False:
        return False
    if value.is_number:
        # a number which a reliable value shows not to be zero (x + 1 at a quartic root in radicals: the root
        # was under Ne(x + 1, 0))
        from .solvers import _numeric_truth
        if _numeric_truth(value) is False:
            return False
    return None


def _defined_set(f: Expr, x: Symbol, denominator: Expr) -> Optional[Set]:
    """The complex numbers but the poles of the rational function ``f``
    with the denominator ``denominator`` (the roots of the denominators
    which bringing ``f`` together cancelled too), ``None`` when they are
    not found."""
    from sympy_extras.sets.sets import complement
    from .solvers import _coefficients, _polynomial_roots
    poles: list[Expr] = []
    for d in [denominator] + _cancelled_denominators(f, x, denominator):
        if not d.has(x):
            continue
        coefficients = _coefficients(d, x)
        if coefficients is None or any(c.has(x) for c in coefficients.values()):
            return None
        if not coefficients or max(coefficients) == 0:
            continue
        roots = _polynomial_roots(_without_hidden_zeros(d, x, coefficients), x, max(coefficients))
        if roots is None:
            return None
        poles.extend(r for r in roots if r not in poles)
    return complement(Complexes, finite_set(*poles)) if poles else Complexes


def _solve_complex(f: Expr, x: Symbol, generic_only: bool = False) -> Optional[Set]:
    from .solvers import _coefficients, _polynomial_roots, checksol, solve_equation
    numerator, denominator = _fraction(f)
    coefficients = _coefficients(numerator, x)
    if coefficients is not None and not any(c.has(x) for c in coefficients.values()) \
            and _coefficients(denominator, x) is not None:
        numerator = _without_hidden_zeros(numerator, x, coefficients)
        degree = max(coefficients) if coefficients else 0
        if degree == 0:
            # a numerator free of x: no solution unless it vanishes, and then every point where f is
            # defined (the bug: a/x = 0 was EmptySet, also at a = 0, where it holds for every x but 0)
            verdict = _pole_truth(numerator)
            # (an identity has every point where it is defined for solutions, generic or not: generic_only gave
            # EmptySet for log(x) - log(2*x) + log(2), sympy/sympy#31254)
            if verdict is False or (generic_only and verdict is not True):
                return EmptySet
            defined = _defined_set(f, x, denominator)
            if defined is None:
                return None
            if verdict is True:
                return defined
            from sympy_extras.core.logic import to_boolean
            from sympy_extras.core.relational import eq
            return condition_set(x, to_boolean(eq(numerator, _ZERO)), defined)
        found = _polynomial_roots(numerator, x, degree)
        if found is None:
            found = attempt(lambda: solve_equation(numerator, x, lead_cases=False), settings.timeout, native=True)
        if found is not None:
            found = _expanded_numbers(found)
            kept: list[Expr] = []
            open_: list[Expr] = []
            denominators = [_polynomial_without_hidden_zeros(d, x)
                            for d in [denominator] + _cancelled_denominators(f, x, denominator) if d.has(x)]
            for r in found:
                verdicts = [_pole_truth(_expr(d.subs(x, r))) for d in denominators]
                if all(v is False for v in verdicts):
                    kept.append(r)
                elif not any(v is True for v in verdicts):
                    open_.append(r)
            # a root which is a root of the denominator for some values of the
            # parameters is a solution under the condition that it is not
            # (SymPy's Complement with the roots of the denominator): {b - 1}
            # for (x**2 - 1)/(x - 1) = b held at b = 2, where b - 1 = 1 is a pole
            sure = finite_set(*kept) if kept else EmptySet
            generic = sure if not open_ else \
                union(sure, condition_set(x, Ne(Mul(*denominators), _ZERO), finite_set(*open_)))

            def lower_solutions(g: Expr, substitution: Optional[tuple[Symbol, Expr]]) -> Optional[Set]:
                d = denominator if substitution is None else \
                    _expr(denominator._xreplace_evaluated({substitution[0]: substitution[1]}))
                if g == 0:
                    # (every point where f is defined; was the whole plane, poles included)
                    at = f if substitution is None else _expr(f._xreplace_evaluated({substitution[0]: substitution[1]}))
                    return _defined_set(at, x, d)
                from sympy_extras.core.mul import mul
                from sympy_extras.core.power import pow
                return _solve_complex(mul(g, pow(d, Integer(-1))), x)

            if generic_only:
                # (the generic solutions keep the cases of the formulas, which fail where the equation is of
                # the same degree, not those of a vanishing leading coefficient)
                return _with_degenerate_formulas(numerator, x, coefficients, generic, Complexes, denominator)
            return _with_vanishing_lead(numerator, x, coefficients, generic, lower_solutions, Complexes,
                                        denominator)
        return None
    periodic = _periodic(f, x, not generic_only)
    if periodic is not None:
        return periodic
    trigonometric = _in_exponentials(f, x)
    if trigonometric is not None:
        return trigonometric
    exponential = _exponential_polynomial(f, x)
    if exponential is not None:
        return exponential
    two = _two_exponentials(numerator, x, generic_only) if not denominator.has(x) else None
    if two is not None:
        return two
    logarithmic = _logarithmic(f, x)
    if logarithmic is not None:
        return logarithmic
    logarithms = _complex_logarithm_sum(f, x)
    if logarithms is not None:
        return logarithms
    # (a denominator which is a product of exponentials does not vanish: x*exp(-x) = 6, brought together
    # as (x - 6*exp(x))/exp(x), was left unsolved)
    family = _lambert(numerator, x) if not denominator.has(x) else \
        (_lambert(f, x) if _exponentials_only(denominator, x) else None)
    if family is not None:
        return family
    if _positive_real_part(f, x):
        return EmptySet
    if _algebraic(f, x):
        candidates = attempt(lambda: solve_equation(f, x, lead_cases=False), settings.timeout, native=True)
        if candidates is None:
            # (an eliminant of the radicals free of x: sqrt(x + a) = sqrt(x) at a = 0 only, where every x is
            # a solution; it was left unsolved)
            return _constant_eliminant_set(f, x, Complexes) if f.free_symbols - {x} and not generic_only else None
        kept_: list[Expr] = []
        conditional: list[Set] = []
        for v in candidates:
            if isinstance(v, Piecewise):
                # a root under its exact condition on the parameters (solve_equation's cases): a**2 where
                # a = 0 or -pi/2 < arg(a) <= pi/2 for sqrt(x) = a, which was left unsolved
                pair = _conditional_root(v)
                if pair is None:
                    return None
                conditional.append(condition_set(x, pair[1], finite_set(pair[0])))
                continue
            verdict = checksol(f, x, v)
            if verdict is False:
                continue
            if verdict is None:
                return None
            kept_.append(v)
        generic_set = union(finite_set(*kept_) if kept_ else EmptySet, *conditional)
        return generic_set if generic_only else _with_radical_degree_sets(f, x, generic_set, Complexes)
    # rational in trigonometric and hyperbolic functions and exponentials of linear arguments, through t = exp(s*x),
    # and c*exp(u) + a*x + b by every branch of Lambert's function (solvers round, task TE: sin(x) = cos(x),
    # sin(x)**2 = -1, exp(x) = x + 2)
    from .transcendental import solve_complex_exponential
    return solve_complex_exponential(f, x)


def _conditional_root(v: Piecewise) -> Optional[tuple[Expr, Boolean]]:
    """The root and its condition of ``Piecewise((root, condition), (nan,
    True))``, the form of the roots of
    :func:`~sympy_extras.solvers.solvers.solve_equation` which hold for
    some values of the parameters only; ``None`` for another form."""
    pieces = v.args
    if len(pieces) != 2:
        return None
    first, last = pieces
    if not isinstance(first, ExprCondPair) or not isinstance(last, ExprCondPair) \
            or not isinstance(last.expr, NaN) or not isinstance(last.cond, BooleanTrue):
        return None
    if isinstance(first.expr, Piecewise) or first.expr.has(NaN):
        return None
    return first.expr, first.cond


# ---------------------------------------------------------------------------
# the entry point

#: the largest modulus (times the denominators) of :func:`_solve_modular_exponential`
_MAX_MODULUS = 10**5


def _solve_modular_exponential(e: Expr, x: Symbol) -> Optional[Set]:
    """The integer solutions of ``Mod(K*B**x + C, m) = r``, given as ``e =
    Mod(...) - r``, ``K``, ``C`` and ``r`` rational, ``B >= 2`` and ``m >
    0`` integers: for ``x >= 0`` the powers ``B**x`` modulo ``m`` (times
    the denominators) are periodic after a first stretch, so the solutions
    are finitely many points and families ``j + p*n``, ``n >= 0``; for ``x
    < 0``, ``K/B**k + C - r`` is a multiple of ``m`` for finitely many
    ``k = -x`` only, as it tends to ``C - r`` without reaching it.
    ``Mod(2*2**x - 1, 42) = 0`` holds at ``x = -1`` only
    (sympy/sympy#31048). ``None`` for another equation."""
    from fractions import Fraction
    from sympy_extras.core.mod import Mod
    from sympy_extras.sets.fancysets import Naturals0
    mods = [t for t in Add.make_args(e) if isinstance(t, Mod)]
    if len(mods) != 1:
        return None
    m_node = mods[0]
    rest = _expr(e - m_node)
    f, modulus = _expr(m_node.args[0]), _expr(m_node.args[1])
    if rest.has(x) or not isinstance(modulus, Integer) or modulus.p <= 0 or not isinstance(rest, Rational):
        return None
    r = Fraction(-rest.p, rest.q)
    m = modulus.p
    if not 0 <= r < m:
        return EmptySet
    C_expr, power_part = f.as_independent(x, as_Add=True)
    if not isinstance(C_expr, Rational):
        return None
    K_expr = power_part.subs(x, Integer(0))
    B_expr = _expr(power_part.subs(x, Integer(1))/K_expr) if isinstance(K_expr, Rational) and K_expr != 0 else None
    if not isinstance(K_expr, Rational) or not isinstance(B_expr, Integer) or B_expr.p < 2:
        return None
    if _expr(power_part - K_expr*B_expr**x).expand() != Integer(0):
        return None
    K, B = Fraction(K_expr.p, K_expr.q), B_expr.p
    D = Fraction(C_expr.p, C_expr.q) - r
    # x >= 0: L*K*B**x + L*D = 0 modulo L*m, L the common denominator
    L = K.denominator*D.denominator//math.gcd(K.denominator, D.denominator)
    big = L*m
    if big > _MAX_MODULUS:
        return None
    k_int, d_int = int(K*L), int(D*L)
    seen: dict[int, int] = {}
    residues: list[int] = []
    value = 1 % big
    while value not in seen:
        seen[value] = len(residues)
        residues.append(value)
        value = value*B % big
    start = seen[value]
    period = len(residues) - start
    points: list[Expr] = []
    families: list[Set] = []
    n = Dummy('n')
    for j, power in enumerate(residues):
        if (k_int*power + d_int) % big == 0:
            if j < start:
                points.append(Integer(j))
            else:
                families.append(image_set(Tuple(n), j + period*n, Naturals0))
    # x = -k < 0: K/B**k + D in m*Z; |K/B**k| is at least the distance
    # delta from D to the other multiples of m
    nearest = D/m
    below, above = math.floor(nearest), math.ceil(nearest)
    distances = [abs(D - q*m) for q in (below - 1, below, above, above + 1) if D != q*m]
    delta = min(distances)
    k = 1
    while Fraction(B)**k*delta <= abs(K):
        if (K/Fraction(B)**k + D) % m == 0:
            points.append(Integer(-k))
        k += 1
    return union(finite_set(*points), *families)


@evaluating
def solveset(relation: TUnion[Boolean, ExprLike], x: Symbol, domain: Set, *, generic: bool = False) -> Set:
    """The solutions of a relation in ``x`` in ``domain`` (SymPy's
    ``solveset(relation, x, domain)``): a set of the core, the
    ``ConditionSet`` of the relation when it is not solved (see the
    module).

    An expression which is not a relation is the equation ``expr = 0``,
    as in SymPy: ``solveset(x**2 - 1, x, Reals)`` is ``solveset(Eq(x**2 -
    1, 0), x, Reals)``, and a number is an equation without the unknown
    (``0`` gives the domain, ``1`` the empty set); ``True`` and ``False``
    give the domain and the empty set (known bugs, batch 34: a bare
    expression raised ``TypeError``).

    >>> from sympy_extras.core import Eq, Symbol, I
    >>> from sympy_extras.functions import sin, log
    >>> from sympy_extras.sets import Reals, Complexes
    >>> from sympy_extras.solvers.solveset import solveset
    >>> x, a = Symbol('x'), Symbol('a')
    >>> solveset(Eq(2*x - I, 0), x, Reals), solveset(Eq(2*x - I, 0), x, Complexes)
    (EmptySet, {I/2})
    >>> solveset(Eq(sin(a*x), 0), x, Complexes, generic=True)
    ImageSet(Lambda(_n, _n*pi/a), Integers)
    >>> solveset(Eq(sin(a*x), 0), x, Complexes)
    Union(ConditionSet(x, Eq(a, 0), Complexes), ConditionSet(x, Ne(a, 0), ImageSet(Lambda(_n, _n*pi/a), Integers)))
    >>> solveset(Eq(log(x) + log(x - 1), log(2)), x, Reals)
    {2}

    Over the reals a relation holds only where its sides are defined,
    also when terms cancel in their difference (sympy/sympy#32063 IT2):

    >>> from sympy_extras.core import sqrt
    >>> solveset(sqrt(x) + x > sqrt(x) - 1, x, Reals)
    Interval(0, oo)

    The values of the parameters at which a formula fails get cases of
    their own: a vanishing leading coefficient, a slope ``c`` of
    ``g(c*x + d) = r`` which vanishes, the degenerate values of Cardano's
    and Ferrari's formulas. With ``generic=True`` (keyword) the solutions
    are the generic ones, as SymPy's are (for callers which make these
    cases themselves), but for the cases of the formulas of Cardano and
    Ferrari, which fail where the equation keeps its degree
    (:func:`~sympy_extras.polys.polyroots.roots_cases`).

    >>> solveset(Eq(a*x**2 + x - 1, 0), x, Complexes)
    Union(ConditionSet(x, Eq(a, 0), {1}), ConditionSet(x, Ne(a, 0), {-sqrt(4*a + 1)/(2*a) - 1/(2*a), sqrt(4*a + 1)/(2*a) - 1/(2*a)}))
    >>> solveset(Eq(a*x**2 + x - 1, 0), x, Complexes, generic=True)
    {-sqrt(4*a + 1)/(2*a) - 1/(2*a), sqrt(4*a + 1)/(2*a) - 1/(2*a)}
    >>> solveset(x**2 - 1, x, Reals), solveset(x**2 + 1, x, Complexes), solveset(0, x, Reals)
    ({-1, 1}, {-I, I}, Reals)

    A zero of a numerator at a zero of the denominator is no solution
    (``0/0`` is undefined), and over the reals a periodic function of an
    argument which is not real is solved over the complex numbers or by
    its real and imaginary parts; ``g(u) = g(c)`` over the complex numbers
    is solved by ``c`` and its mirror images (sympy/sympy#32176 SS2, SS3;
    docs/conventions.md, "Systems and single equations (SymPy #32176,
    group B)"):

    >>> from sympy_extras.functions import cos, tan
    >>> solveset(Eq((1 - cos(x)**2)/sin(x), 0), x, Reals)
    EmptySet
    >>> solveset(Eq(cos(x + I), cos(I)), x, Reals)
    ImageSet(Lambda(_k, 2*_k*pi), Integers)
    >>> solveset(Eq(tan(x + I), tan(1 + I)), x, Complexes)
    ImageSet(Lambda(_n, _n*pi + 1), Integers)
    """
    if isinstance(relation, bool):
        relation = to_boolean(relation)
    elif not isinstance(relation, Boolean):
        # a bare expression is the equation expr = 0 (SymPy's rule; it raised TypeError)
        relation = eq(to_expr(relation), _ZERO)
    if isinstance(relation, BooleanTrue):
        return domain
    if isinstance(relation, BooleanFalse):
        return EmptySet
    unsolved = condition_set(x, relation, domain)
    if not isinstance(relation, Relational) or not relation.has(x):
        return unsolved
    if isinstance(domain, IntegersClass) and relation.rel_op == '==':
        modular = _solve_modular_exponential(_expr(relation.lhs - relation.rhs), x)
        if modular is not None:
            return modular
    real = isinstance(domain, RealsClass) or domain.is_subset(Reals) is True
    if real:
        found = _solve_real(relation, x, generic)
        if found is None:
            return unsolved
        from .domainrule import lost_conditions
        lost = lost_conditions(relation, {x} | {s for s in relation.free_symbols
                                                if isinstance(s, Symbol) and s.is_real is True})
        if lost:
            # (the conditions of definition of the terms which cancelled in the difference of the sides, which
            # _solve_real solves: sqrt(x) + x > sqrt(x) - 1 was Interval.open(-1, oo), sympy/sympy#32063 IT2)
            defined = _formula_solver(and_(*lost), x)
            if defined is None:
                return unsolved
            found = intersection(found, defined)
        return found if isinstance(domain, RealsClass) else intersection(found, domain)
    if relation.rel_op != '==':
        return unsolved
    found = _solve_complex(_expr(relation.lhs - relation.rhs), x, generic)
    if found is None:
        return unsolved
    return found if isinstance(domain, ComplexesClass) else intersection(found, domain)

